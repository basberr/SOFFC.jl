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
    @test code.fixed_Qf == Diagonal([20.0, 2.0])

    # The only state dependence in the second row is in M. Its column
    # must survive the sparsity analysis of ∂x(f_rhs − M xdot).
    force(x, u, t) = [x[2], u[1]]
    inertial = SOOCProblem(plant_data(11), force, G_plant, ell_plant, phi_plant;
        mass_matrix=M_plant)
    @test build_node_code(inertial).colsA == [1]
    @test check_derivatives(inertial).ok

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

@testset "Structurally diagonal lifted inverses" begin
    Hdiag(x, t) = [0.3 + 0.05x[1]^2 0; 0 0.2 + 0.01x[2]^2]
    cost(x, u, t) = 10x[1]^2 + x[2]^2 + sum(z -> 0.1z^2 + 0.02z^4, u)
    prob = SOFFCProblem(data2(), f2, G_plant, g2, Hdiag, cost, phi_plant)
    d = check_derivatives(prob)
    @test d.ok
    c = d.engine.code
    @test c.nr2 == c.nw2 == 2
    sol = solve(prob; linear_solver=:mumps, tol=1e-10, print_level=MadNLP.ERROR)
    @test sol.status == :SOLVE_SUCCEEDED
    # Reference objectives here and below use the full symmetric inverse lift.
    @test sol.objective ≈ 7.656014149158505 rtol=1e-8
    v = sol.stats.solution
    for k in (1, 10, 20)
        o = (k - 1) * c.nnode
        @test v[o+c.oR .+ (1:2)] ≈ inv.(0.1 .+ 0.12 .* sol.u[:, k].^2)
        @test v[o+c.ow .+ (1:2)] ≈ inv.(diag(Hdiag(sol.x[:, k+1], 0)).^2)
    end

    # Orthogonal rows make HH' diagonal, but the second column has a
    # shared derivative [1,1], which couples the channels at order one.
    Hmixed(x, t) = [1 x[1]; -x[1]^2 x[1]]
    for (H, order, count) in ((Hdiag, 1, 2), (Hmixed, 0, 2), (Hmixed, 1, 3))
        p = SOFFCProblem(data2(), f2, G_plant, g2, H, cost, phi_plant;
            formulation=:covariance, noise_order=order)
        check = check_derivatives(p)
        @test check.ok
        e, code = check.engine, check.engine.code
        @test code.nw2 == count
        @test code.nr2 == 0
        order == 0 && continue
        if H === Hdiag
            s = solve(p; engine=e, linear_solver=:sweeps, tol=1e-9, print_level=MadNLP.ERROR)
            @test s.status == :SOLVE_SUCCEEDED
            @test s.objective ≈ 7.656739585369127 rtol=1e-8
        end
        # Check the effective inverse itself. At x = (1, 0.5), the first
        # coordinate has total variance 0.3 and the second has 0.6.
        z = zeros(e.nvar)
        z[1:2] .= (1.0, 0.5)
        z[code.oP .+ (1:3)] .= [0.1, 0, 0.2] ./ scales_P(e)
        z[code.oS .+ (1:3)] .= [0.2, 0, 0.4] ./ scales_S(e)
        Hx = H(z, 0)
        correction = H === Hdiag ? Diagonal([0.3*0.1^2, 0.6*0.01^2]) : 0.3 .* [1 1; 1 5]
        W = inv(Hx * Hx' + correction)
        z[code.ow .+ (1:count)] .= count == 2 ? diag(W) : pack_vech(W)
        r = residual!(zeros(e.ncon), z, e)
        @test norm(r[e.nrow-count+1:e.nrow], Inf) < 1e-12
    end
end

@testset "Physical coefficients against ForwardDiff" begin
    ct = ContinuousTimeSOFFCExa
    fd = ct.ForwardDiff
    d = plant_data(11; nw=2, Tmin=0.5, Tmax=3.0, params=(a=1.0,))
    mass(x, t, p) = M_plant(x, t)
    f(x, u, t, p) = [x[2], p.a * x[1] * u[1] + t * x[2]]
    G(x, u, t, p) = [x[1] u[1]; 1+x[2]*u[1] p.tf*x[1]]
    g(x, t, p) = [x[1]^2 + t * x[2]]
    H(x, t, p) = H_plant(x, t)
    l(x, u, t, p) = p.tf * x[1]^2 + x[2]^2 + (t + p.a) * u[1]^2 + x[1]^2 * u[1]
    phi(x, t, p) = p.a * p.tf * x[1]^4
    prob = SOFFCProblem(d, f, G, g, H, l, phi; mass_matrix=mass,
        formulation=:covariance, noise_order=1, cross_terms=true)

    # Reuse the same kernels at two different parameter values and clocks.
    code = ct._stage_code(prob)
    x, u, t = [0.7, -0.3], [0.2], 0.4
    for p in ((a=1.0, tf=2.0), (a=3.0, tf=1.5))
        node = ct._init_node(prob, x, u, t, p, code)
        @test node.A ≈ fd.jacobian(z -> mass(z, t, p) \ f(z, u, t, p), x)
        @test node.B ≈ fd.jacobian(w -> mass(x, t, p) \ f(x, w, t, p), u)
        @test node.C ≈ fd.jacobian(z -> g(z, t, p), x)
        for k in 1:d.nw
            @test node.JG[:, :, k] ≈ fd.jacobian(z ->
                (mass(z[1:2], t, p) \ G(z[1:2], z[3:3], t, p))[:, k], [x; u])
        end
        @test [node.Q node.N; node.N' inv(node.Ri)] ≈
            fd.hessian(z -> l(z[1:2], z[3:3], t, p), [x; u]) / 2
        @test ct._qf_at(prob, x, p.tf, (a=p.a,)) ≈
            fd.hessian(z -> phi(z, p.tf, p), x) / 2
    end
    r(x, t) = [sin(x[1]) + t * x[2]]
    J = fd.jacobian(z -> r(z, t), x)
    @test gn_weight(r)(x, t) ≈ J' * J
end

@testset "Factored moment derivatives" begin
    ct = ContinuousTimeSOFFCExa
    G(x, u, t) = [x[1]*u[1]; t*x[2] + u[1];;]
    H(x, t) = [0.3 + 0.02*x[1]^2;;]
    cost(x, u, t) = ell_plant(x, u, t) + 0.3*x[1]*u[1] + u[1]^4
    coupled(order) = SOFFCProblem(plant_data(5; Tmin=1., Tmax=3.), f_plant, G,
        g_plant, H, cost, phi_plant; mass_matrix=M_plant, cross_terms=true, noise_order=order)
    for p in (build_sooc(5), coupled(0), coupled(1))
        # Check the default CPU path against AD of the residual at arbitrary
        # lifted variables, gains and moments, with unequal scales.
        @test ct.compute_cache_key(p).factored
        @test !ct.compute_cache_key(p; codegen=:eval).factored
        e = Engine(p)
        set_scales!(e; sP=[0.1, 0.2, 0.3], sS=e.hasW ? [1., 2., 3.] : nothing)
        v = randn(MersenneTwister(32), e.nvar)
        d = check_derivatives(p; engine=e, v, ndir=2, full_hess=true)
        @test d.jac_relerr < 1e-10
        @test d.hess_relerr < 1e-10
    end
end
