# A real solve of each problem kind, small enough to run in well under a
# second, checked against objectives pinned once from a converged run (a
# regression guard, not a claim that this is *the* optimum) plus a residual
# check that does not depend on any pinned number at all.

@testset "solve: det/sooc/soffc converge" begin
    N = 21
    sol_det = solve(build_det(N); linear_solver=:mumps, max_iter=200, tol=1e-8,
        print_level=MadNLP.ERROR)
    @test sol_det.status == :SOLVE_SUCCEEDED
    @test isapprox(sol_det.objective, 5.574746, rtol=1e-3)

    sol_sooc = solve(build_sooc(N); linear_solver=:mumps, max_iter=200, tol=1e-8,
        print_level=MadNLP.ERROR)
    @test sol_sooc.status == :SOLVE_SUCCEEDED
    @test isapprox(sol_sooc.objective, 10.123514, rtol=1e-3)

    sol_soffc = solve(build_soffc(N); linear_solver=:mumps, max_iter=200, tol=1e-8,
        print_level=MadNLP.ERROR)
    @test sol_soffc.status == :SOLVE_SUCCEEDED
    @test isapprox(sol_soffc.objective, 9.4912, rtol=1e-3)   # block-local innovation pairing

    # The stochastic objectives must bound the deterministic one from above:
    # ignoring the noise (det) can never cost more than paying to hedge it.
    @test sol_sooc.objective >= sol_det.objective
    @test sol_soffc.objective >= sol_det.objective
    # Feedback can only help relative to open loop.
    @test sol_soffc.objective <= sol_sooc.objective + 1e-6

    r = psd_report(sol_soffc)
    @test r.ok
    cte = ContinuousTimeSOFFCExa
    @test cte.is_solved(sol_soffc)
    @test cte.solver_stats(sol_soffc).iter == sol_soffc.iter
    @test cte.feedback_gains(sol_soffc) ≈ feedback_gain_cov(sol_soffc).L
    K = cte.kalman_gains(sol_soffc)
    @test size(K) == (2, 1, N)
    @test K[:,1,end] ≈ psdstates_cov(sol_soffc, N)[:,1] / 0.3^2
    @test_throws ArgumentError cte.kalman_gains(sol_sooc)
end

@testset "solve and build_solver share KKT defaults and overrides" begin
    prob = build_det(11)
    for (method, tolerance) in ((:full_kkt, 1e-6), (:reduced_kkt, 1e-8))
        engine = Engine(prob; method)
        @test !ContinuousTimeSOFFCExa.can_resolve(engine, prob.data)
        for options in ((;), (; max_iter=75, tol=1e-7))
            direct = build_solver(prob; method, engine, options...)
            sol = solve(prob; method, engine, options...)
            @test sol.status == :SOLVE_SUCCEEDED
            @test sol.engine === engine
            actual = engine.cache[].solver
            @test actual.opt.max_iter == direct.opt.max_iter == get(options, :max_iter, 500)
            @test actual.opt.tol == direct.opt.tol == get(options, :tol, tolerance)
        end
        # Reject in-place edits even if the caller passes the original data object.
        d = prob.data
        @test ContinuousTimeSOFFCExa.can_resolve(engine, d)
        d.u_ub[1] = 0.1
        @test !ContinuousTimeSOFFCExa.can_resolve(engine, d)
        @test_throws ArgumentError resolve!(engine, d)
        @test_throws ArgumentError resolve!(engine)
        d.u_ub[1] = 50.
        changed = plant_data(11; x0=[0.99, 0.0])
        next = resolve!(engine, changed)
        @test ContinuousTimeSOFFCExa.is_solved(next)
        @test states(next)[:,1] ≈ changed.x0
        @test_throws ArgumentError solve(prob; method, init=next, guess=next)
        @test_throws ArgumentError build_solver(prob; method, init=next, guess=next)
    end
end

@testset "Control initialization uses the solver grid" begin
    cte = ContinuousTimeSOFFCExa
    d = ProblemData(; nx=1, nu=2, nw=1, N=5, T=1., Tmin=0.5, Tmax=3.,
        x0=[0.2], P0=ones(1,1), u_lb=[-1.,-2.], u_ub=[1.,2.])
    f(x,u,t,p) = [u[1] + u[2] + t/p.tf - x[1]]
    p = DetProblem(d, f, (x,u,t,p)->sum(abs2,u), (x,t,p)->x[1]^2)
    @test times(d) == range(0., d.T; length=d.N)
    @test times(d; tf_guess=0f0) == range(0., d.Tmin; length=d.N)
    for method in (:full_kkt, :reduced_kkt)
        start(init) = cte.build_iniguess(p, init; method, tf_guess=2.)
        @test start(0.25).u == fill(0.25,2,4)
        @test start([3.,-4.]).u == repeat([1.,-2.],1,4)
        @test start((0.,1.)).u == start(([0.,0.],[1.,1.])).u
        nodes = [-2. -1. 0. 1. 2.; 0. 0.5 1. 1.5 2.]
        g = start(([-2.,0.],[2.,2.]))
        @test g.u == start(nodes).u
        @test g.u == start(g.u).u
        @test g.tf == 2.
        @test_throws ArgumentError cte.build_iniguess(p, g; method, tf_guess=Inf)
        @test cte.build_iniguess(p, 0.; method, tf_guess=4f0).tf === d.Tmax
        for tf_guess in (-Inf, Inf, NaN)
            @test_throws ArgumentError cte.build_iniguess(p, 0.; method, tf_guess)
        end
        @test_throws ArgumentError build_solver(p; method, tf_guess=Inf)
        # Node clipping precedes interpolation. Check the implicit residual at
        # the same state and physical time as each solver.
        θ = method === :full_kkt ? 1. : 0.5
        bounded = clamp.(nodes,d.u_lb,d.u_ub)
        for i in 1:4
            @test g.u[:,i] ≈ (1-θ)*bounded[:,i] + θ*bounded[:,i+1]
            x = (1-θ)*g.x[:,i] + θ*g.x[:,i+1]
            @test g.x[:,i+1] - g.x[:,i] ≈ 0.5 * f(x,g.u[:,i],(i-1+θ)*0.5,(;g.tf))
        end
        @test_throws DimensionMismatch start([0.])
        @test_throws DimensionMismatch start(zeros(2,6))
        @test_throws ArgumentError start(:unknown)
        det = build_det(11)
        @test build_solver(det; method, init=(0.,1.)).opt.max_iter == 500
        @test cte.is_solved(solve(det; method, init=[0.]))
    end
end

@testset "Full KKT options are checked before reduced engine reuse" begin
    prob = build_det(11)
    method = :reduced_kkt
    engine = Engine(prob; method)
    moved = [1.5, 0.0]
    update_boundary!(engine; x0=moved)
    overrides = (; structural_restoration=false,
                 structural_order=false, gain_start=:guess, sweep_dual_init=:madnlp, _chance=(;))
    for entry in (solve, build_solver), (name, value) in pairs(overrides)
        @test_throws ArgumentError entry(prob; method, engine, name => value)
    end
    @test engine.nominal.x0c == moved
    @test engine.cache[] === nothing
    defaults = (; structural_restoration=nothing,
                structural_order=true, gain_start=:auto, sweep_dual_init=:auto, _chance=nothing)
    sol = solve(prob; method, engine, autoscale=true, defaults...)
    @test sol.status == :SOLVE_SUCCEEDED
end

@testset "Only solve restores a saved warm state" begin
    prob = build_det(11)
    for method in (:full_kkt, :reduced_kkt)
        sol = solve(prob; method)
        engine = sol.engine
        previous = engine.cache[].solver
        ws = warm_state(sol)
        @test_throws ArgumentError build_solver(prob; method, engine, warm=ws)
        @test engine.cache[].solver === previous
        @test solve(prob; method, warm=ws).objective ≈ sol.objective rtol=1e-6
        @test build_solver(prob; method, warm=nothing, warm_start=true) isa MadNLP.MadNLPSolver
    end
end

@testset "resolve!: same engine, moved boundary" begin
    prob = build_soffc(21)
    e = Engine(prob)
    sol1 = solve(prob; engine=e, linear_solver=:mumps, max_iter=200, tol=1e-8,
        print_level=MadNLP.ERROR)
    @test sol1.status == :SOLVE_SUCCEEDED

    # A different starting position should not need a rebuild, and should move
    # the objective (a stiffer initial offset costs more to regulate away).
    update_boundary!(e; x0=[2.0, 0.0])
    sol2 = resolve!(e; warm=false)
    @test sol2.status == :SOLVE_SUCCEEDED
    @test sol2.objective > sol1.objective

    # `resolve!` must reproduce a fresh solve of the moved problem.
    data_moved = ProblemData(; problem_name="test_plant_moved", nx=2, nu=1, nw=1,
        ny=1, N=21, T=2.0, x0=[2.0, 0.0], P0=1e-4 * Matrix(1.0I, 2, 2),
        x_lb=[-10.0, -10.0], x_ub=[10.0, 10.0], u_lb=[-50.0], u_ub=[50.0])
    prob_moved = SOFFCProblem(data_moved, f_plant, G_plant, g_plant, H_plant,
        ell_plant, phi_plant; mass_matrix=M_plant)
    sol_fresh = solve(prob_moved; linear_solver=:mumps, max_iter=200, tol=1e-8,
        print_level=MadNLP.ERROR)
    @test sol_fresh.status == :SOLVE_SUCCEEDED
    @test isapprox(sol2.objective, sol_fresh.objective; rtol=1e-4)
    @test isapprox(states(sol2), states(sol_fresh); rtol=1e-3, atol=1e-6)
end

@testset "resolve!: no change reproduces the original solve" begin
    prob = build_soffc(21)
    e = Engine(prob)
    sol1 = solve(prob; engine=e, linear_solver=:mumps, max_iter=200, tol=1e-8,
        print_level=MadNLP.ERROR)
    @test sol1.status == :SOLVE_SUCCEEDED

    # Nothing changed: a warm `resolve!` restarts at the optimum.  The counters are
    # reset per call, so `iter` is this call's work.
    sol2 = resolve!(e)
    @test sol2.status == :SOLVE_SUCCEEDED
    @test isapprox(sol2.objective, sol1.objective; rtol=1e-6)
    @test sol2.iter <= 1     # zero, or one cheap step re-confirming optimality
end

@testset "resolve!: x0= is the full primal start, not the initial state" begin
    # `x0` means the initial STATE in `update_boundary!` but the FULL primal start
    # in `resolve!`; a wrong length must error, not be silently truncated.
    prob = build_soffc(21)
    e = Engine(prob)
    solve(prob; engine=e, linear_solver=:mumps, max_iter=50, tol=1e-8,
        print_level=MadNLP.ERROR)
    wrong_length = zeros(2)   # nx, not nvar -- the mistake this guards against
    @test_throws Exception resolve!(e; x0=wrong_length)
end

@testset "resolve!: each call gets the full max_iter" begin
    # MadNLP checks max_iter against its cumulative count; resolve! resets it, so a
    # second solve is not starved by the first one's iterations.
    prob = build_soffc(21)
    e = Engine(prob)
    sol1 = solve(prob; engine=e, linear_solver=:mumps, max_iter=200, tol=1e-8,
        print_level=MadNLP.ERROR)
    @test sol1.status == :SOLVE_SUCCEEDED
    # the whole budget is spent by the first solve: a cumulative count leaves nothing
    S = e.cache[].solver
    S.opt.max_iter = sol1.iter
    update_boundary!(e; x0=[1.1, 0.0])
    sol2 = resolve!(e)
    @test sol2.status == :SOLVE_SUCCEEDED
    @test 1 <= sol2.iter < sol1.iter
    @test S.cnt.k == sol2.iter
end

@testset "solve(prob; engine = e) solves prob, not the engine's last values" begin
    pk(; kw...) = SOFFCProblem(plant_data(15; kw...), f_plant, G_plant, g_plant,
        H_plant, ell_plant, phi_plant; mass_matrix=M_plant)
    opts = (; linear_solver=:mumps, max_iter=200, tol=1e-8, print_level=MadNLP.ERROR)
    e = Engine(pk())
    solve(pk(); engine=e, opts...)
    # a moved boundary on the engine does not leak into a solve of the original prob
    update_boundary!(e; x0=[2.0, 0.0])
    s_reuse = solve(pk(); engine=e, opts...)
    @test states(s_reuse)[:, 1] == [1.0, 0.0]
    @test isapprox(s_reuse.objective, solve(pk(); opts...).objective; rtol=1e-8)
    # a prob with another x0 is solved from its own x0
    moved = pk(; x0=[2.0, 0.0])
    @test isapprox(solve(moved; engine=e, opts...).objective,
        solve(moved; opts...).objective; rtol=1e-8)
    # anything else that differs is still refused
    @test_throws ErrorException solve(pk(; u_ub=[40.0]); engine=e, opts...)
end
