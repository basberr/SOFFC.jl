# The optional blocks that change the variable layout: the clock (tf a variable),
# the tail (S_N a variable) and the terminal box.  An index mistake there converges
# to a slightly wrong answer, so these lean on `check_derivatives`.

@testset "free horizon: tf is a variable and the clock block ties it" begin
    prob = SOFFCProblem(plant_data(15; T=2.0, Tmin=1.0, Tmax=4.0), f_plant, G_plant,
        g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant)
    @test ContinuousTimeSOFFCExa._free_time(prob.data)

    d = check_derivatives(prob)
    @test d.ok
    @test d.jac_relerr < 1e-10
    @test d.hess_relerr < 1e-10

    e = d.engine
    @test e.oclk != 0                       # the clock exists
    @test e.code.ntf == 1                   # one tf per node block
    # nvar = M node blocks (each one wider by tf) + the single clock variable
    @test e.nvar == e.M * e.nnode + 1

    sol = solve(prob; linear_solver=:mumps, max_iter=300, tol=1e-8,
        print_level=MadNLP.ERROR)
    @test sol.status == :SOLVE_SUCCEEDED
    # `tf` is solved for, lands strictly inside its box, and is what `times`
    # and `final_time` report.
    @test 1.0 <= final_time(sol) <= 4.0
    @test final_time(sol) != prob.data.T
    @test last(times(sol)) == final_time(sol)
end

@testset "fixed horizon is bit-identical to the pre-free-time path" begin
    # Tmin == Tmax is the default and must leave `tf` out of the problem
    # entirely -- no clock, no extra row, no extra variable.
    e = Engine(build_soffc(15))
    @test e.oclk == 0
    @test e.code.ntf == 0
    @test e.nvar == e.M * e.nnode
end

@testset "tail: a state-dependent Qf makes S_N a variable" begin
    # `gn_weight`'s map takes the same trailing arguments as every user function.
    rmap = (x, t) -> [sin(x[1]) - 0.5]
    prob = SOFFCProblem(plant_data(15; T=2.0), f_plant, G_plant, g_plant, H_plant,
        ell_plant, phi_plant; mass_matrix=M_plant)
    prob_gn = SOFFCProblem(plant_data(15; Qf=gn_weight(rmap)), f_plant, G_plant,
        g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant)

    # A quadratic phi folds to a constant weight and needs no tail; the
    # Gauss-Newton one moves with x_N and does.
    @test !ContinuousTimeSOFFCExa._tail_needed(prob)
    @test ContinuousTimeSOFFCExa._tail_needed(prob_gn)

    d = check_derivatives(prob_gn)
    @test d.ok
    @test d.jac_relerr < 1e-10
    @test d.hess_relerr < 1e-10

    e = d.engine
    np = ContinuousTimeSOFFCExa._np(2)
    @test e.code.tail !== nothing
    @test e.otail == e.M * e.nnode          # s_N sits right after node_M...
    @test e.nvar == e.M * e.nnode + np      # ...and is the only thing after it
    @test e.ncon == e.M * e.nrow + np

    sol = solve(prob_gn; linear_solver=:mumps, max_iter=300, tol=1e-8,
        print_level=MadNLP.ERROR)
    @test sol.status == :SOLVE_SUCCEEDED
    # The tail's whole job: S_N is the Gauss-Newton weight AT THE SOLVED x_N,
    # not at any value frozen when the model was built.
    SN = psdstates_cost(sol, 15)
    J = ContinuousTimeSOFFCExa._jac_any(rmap, states(sol)[:, end], 2.0)
    @test isapprox(SN, transpose(J) * J; atol=1e-6)
    @test psd_report(sol).ok
end

@testset "terminal box: xf pins x_N without touching the path" begin
    data = plant_data(21; xf=[0.2, NaN])
    # `xf` is a BOUND with lb == ub on the pinned component and free on the NaN
    # one, intersected with the path box.
    @test data.xf_lb == [0.2, -10.0]
    @test data.xf_ub == [0.2, 10.0]
    @test data.x_lb == [-10.0, -10.0]        # the path box is untouched

    prob = SOFFCProblem(data, f_plant, G_plant, g_plant, H_plant, ell_plant,
        phi_plant; mass_matrix=M_plant)
    sol = solve(prob; linear_solver=:mumps, max_iter=300, tol=1e-8,
        print_level=MadNLP.ERROR)
    @test sol.status == :SOLVE_SUCCEEDED
    # A bound, held to `bound_relax_factor = 1e-12` under RelaxBound (solver.jl).
    @test isapprox(states(sol)[1, end], 0.2; atol=1e-7)
    @test states(sol)[1, 1] == 1.0           # and only at the last node

    # `xf` and `xf_lb`/`xf_ub` are mutually exclusive, and a terminal value
    # outside the path box is named here rather than as INFEASIBLE after a build.
    @test_throws Exception ProblemData(; problem_name="x", nx=2, nu=1, nw=1, ny=1,
        N=21, T=2.0, x0=[1.0, 0.0], P0=zeros(2, 2), xf=[0.2, NaN], xf_lb=[0.0, 0.0])
    @test_throws Exception ProblemData(; problem_name="x", nx=2, nu=1, nw=1, ny=1,
        N=21, T=2.0, x0=[1.0, 0.0], P0=zeros(2, 2), xf=[99.0, NaN],
        x_lb=[-10.0, -10.0], x_ub=[10.0, 10.0])
end
