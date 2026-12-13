# Descriptor lifting: identity-row detection, and the generated Jacobian/Hessian
# against ForwardDiff on the SAME node residual (`check_derivatives`) -- the
# strongest check available for the lifting identities `M A = df_rhs/dx - T`
# etc., since a wrong sign or a mis-detected identity row moves these numbers
# away from machine precision, not merely away from an expected value.

@testset "lifting and derivatives" begin
    code = build_node_code(build_soffc(11); use_cache=false)

    # Row 1 (`qdot = v`) is state-independent identity and must be FREE; row 2
    # (`m(x) vdot = ...`) is state-dependent and must be the one lifted row.
    @test code.liftrows == [2]

    for (lbl, build) in (("det", build_det), ("sooc", build_sooc), ("soffc", build_soffc))
        c = build_node_code(build(11); use_cache=false)
        @test c.nxd == c.nx
        if lbl == "det"
            @test c.na == c.nb == c.ng == 0
            @test isempty(c.colsA) && isempty(c.colsB)
            @test c.nnode == 2c.nx + c.nu
            @test c.nflow == 2c.nx
        else
            @test c.na > 0 && c.ng > 0
            lbl == "soffc" && @test c.nb > 0
        end
        d = check_derivatives(build(11); code=c)
        @test d.ok
        @test d.jac_relerr < 1e-10
        @test d.hess_relerr < 1e-10
    end
end

# Lifted symmetric inverses: a state-dependent H (W = (HH')^-1 lifted) and a
# u-dependent R (R^-1 lifted), each carried as vech with n(n+1)/2 rows.
f2(x, u, t=0.0) = [x[2], u[1] + 0.5 * u[2] - PLANT_k * x[1] - PLANT_c * x[2]]
g2(x, t=0.0) = [x[1], x[2]]
H2(x, t=0.0) = [0.3+0.05*x[1]^2 0.0; 0.02 0.2]
l2(x, u, t=0.0) = 10x[1]^2 + x[2]^2 + 0.1u[1]^2 + 0.1u[2]^2 + 0.02u[1]^4 +
                  0.02u[2]^4 + 0.01u[1] * u[2]
data2(; kw...) = ProblemData(; problem_name="liftinv", nx=2, nu=2, nw=1, ny=2, N=21,
    T=2.0, x0=[1.0, 0.0], P0=1e-4 * Matrix(1.0I, 2, 2), x_lb=[-10.0, -10.0],
    x_ub=[10.0, 10.0], u_lb=[-50.0, -50.0], u_ub=[50.0, 50.0], kw...)

@testset "lifted inverses are symmetric (vech) and exact" begin
    prob = SOFFCProblem(data2(), f2, G_plant, g2, H2, l2, phi_plant; mass_matrix=M_plant)
    d = check_derivatives(prob)
    @test d.ok
    c = d.engine.code
    @test c.nw2 == 3 && c.nr2 == 3                      # n(n+1)/2, not n^2
    sol = solve(prob; linear_solver=:mumps, max_iter=300, tol=1e-10,
        print_level=MadNLP.ERROR)
    @test sol.status == :SOLVE_SUCCEEDED
    # Same optimum as the former full-matrix lifting (n^2 variables and rows).
    @test isapprox(sol.objective, 8.424995190271; rtol=1e-9)
    e, v = sol.engine, Array(sol.stats.solution)
    for t in (1, 10, e.M)
        o = (t - 1) * e.nnode
        W = unpack_P(v[o+c.ow+1:o+c.ow+c.nw2], 2)
        Ri = unpack_P(v[o+c.oR+1:o+c.oR+c.nr2], 2)
        Hx = H2(sol.x[:, t+1])
        @test isapprox(W, inv(Hx * Hx'); atol=1e-10)
        @test isapprox(Ri, inv(ContinuousTimeSOFFCExa._weight_R(prob, sol.x[:, t+1],
            sol.u[:, t])); atol=1e-10)
    end
    # H H' singular at x0 is refused.
    Hsing(x, t=0.0) = [x[2] 0.0; 0.0 0.2]
    @test_throws ErrorException Engine(SOFFCProblem(data2(), f2, G_plant, g2, Hsing, l2,
        phi_plant; mass_matrix=M_plant); use_cache=false)
end
