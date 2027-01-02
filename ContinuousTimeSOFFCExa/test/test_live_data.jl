@testset "observation noise and saved parameter values" begin
    data(h) = ProblemData(; nx=1, nu=1, nw=1, ny=1, N=6, T=1.0,
        x0=[0.0], P0=ones(1, 1), params=(h=h, q=1.0))
    plant(h) = SOFFCProblem(data(h), (x, u, t, p) -> [u[1]], (x, u, t, p) -> ones(1, 1),
        (x, t, p) -> [x[1]], (x, t, p) -> reshape([p.h], 1, 1),
        (x, u, t, p) -> p.q*x[1]^2 + u[1]^2, (x, t, p) -> x[1]^2)
    @test_throws ErrorException Engine(plant(0.0))
    e = Engine(plant(1.0))
    @test_throws ErrorException update_params!(e; h=0.0, q=5.0)
    @test params(e) == (h=1.0, q=1.0)
    sols = solve_continuation(plant(1.0), :q => [1.0, 2.0]; engine=e)
    @test length(sols) == 2
    @test [s.params.q for s in sols] == [1.0, 2.0]
    @test [weights_report(s).Q.worst for s in sols] == [1.0, 2.0]

    # Only a constant terminal weight may be frozen into a NodeCode.
    base = plant(1.0)
    varying = SOFFCProblem(base.data, base.f_rhs, base.G_rhs, base.g, base.H,
        base.l, (x, t, p) -> p.q * x[1]^4)
    live = Engine(varying)
    @test isnothing(live.code.fixed_Qf)
    update_boundary!(live; x0=[0.5])
    update_params!(live; q=2.0)
    @test ContinuousTimeSOFFCExa._terminal_S(live) ≈ [3.0;;]

    base = plant(2.0)
    timed = SOFFCProblem(base.data, base.f_rhs, base.G_rhs, base.g,
        (x, t, p) -> reshape([p.h - t], 1, 1), base.l, base.phi)
    trajectory = solve(timed)
    update_params!(trajectory.engine; h=0.4)
    @test_throws ErrorException resolve!(trajectory.engine)
    @test_throws ErrorException ContinuousTimeSOFFCExa._check_HHt_pd(fill(2.0, 2, 2), 2, 0.0, nothing)
end

@testset "initial state respects the state box" begin
    data(x0) = ProblemData(; nx=1, nu=1, nw=1, N=5, T=1.0, x0,
        P0=[0.1;;], x_lb=[-1.0])
    f(x, u, t) = [u[1]]
    cost(x, u, t) = x[1]^2 + u[1]^2
    terminal(xf, T) = xf[1]^2

    @test_throws ArgumentError data([-2.0])
    e = Engine(DetProblem(data([0.0]), f, cost, terminal))
    @test_throws ArgumentError update_boundary!(e; x0=[-2.0])
    @test e.x0c == [0.0]
    @test_throws ErrorException update_boundary!(e; x0=[1.0], P0=[0.1;;])
    @test e.x0c == [0.0] && e.x0 == [0.0]
end

@testset "free terminal clock in weights and flow projection" begin
    CTclock = ContinuousTimeSOFFCExa
    d = ProblemData(; nx=1, nu=1, nw=1, ny=1, N=6, T=1.0, Tmin=0.5, Tmax=2.0,
        x0=[0.1], P0=ones(1, 1), Qf=(x, t, p) -> reshape([p.tf], 1, 1))
    prob = SOFFCProblem(d, (x, u, t, p) -> [p.tf+u[1]], (x, u, t) -> ones(1, 1),
        (x, t) -> [x[1]], (x, t, p) -> reshape([p.tf], 1, 1),
        (x, u, t, p) -> p.tf*x[1]^2+u[1]^2, (x, t) -> x[1]^2;
        phi_mean=(x, t, p) -> 1000*(p.tf-1.5)^2)
    gn = gn_weight((x, t) -> [t * x[1]])
    @test CTclock._u1(prob, gn, [0.1], 1.5, (tf=1.5,)) == fill(2.25, 1, 1)
    e = Engine(prob)
    @test e.otail > 0
    sol = solve(prob; engine=e)
    @test sol.status == :SOLVE_SUCCEEDED
    @test final_time(sol) > 1.1
    @test sol.S[1, end] ≈ final_time(sol) atol=1e-6
    @test CTclock.kalman_gains(sol)[1,1,end] ≈ sol.P[1,end] / sol.tf^2
    completed = complete_guess(prob, sol)
    @test completed.tf == sol.tf
    @test completed.S[1,end] ≈ sol.tf
    rolled = complete_guess(prob, 0.; tf=1.5)
    @test rolled.x[1,end] ≈ d.x0[1] + 1.5^2
    @test rolled.S[1,end] ≈ 1.5
    @test complete_guess(prob, 0.; tf=1.5f0) == rolled
    @test complete_guess(prob, rolled.x, rolled.u; tf=1.5f0) == rolled
    @test_throws ArgumentError complete_guess(prob, 0.; tf=Inf)
    v = copy(build_model(e).meta.x0)
    v[e.oclk+1] = 1.5
    for b in 1:e.M
        v[(b - 1) * e.nnode + e.code.otf + 1] = 1.5
    end
    w, nfell = CTclock._project_flows(e, v; roll=true)
    @test nfell == 0
    @test w[e.otail+1] ≈ 1.5
    @test norm(residual_oop(w, e), Inf) < 1e-8
    w, nfell = CTclock._project_flows(e, w; roll=false)
    @test nfell == 0
    @test norm(residual_oop(w, e), Inf) < 1e-8

    # Trial clocks can disagree before the NLP restores their equality.
    for b in 1:e.M
        w[(b - 1) * e.nnode + e.code.otf + 1] = 1.0 + 0.1 * b
    end
    for roll in (true, false)
        w, nfell = CTclock._project_flows(e, w; roll=roll)
        r = residual_oop(w, e)
        r[e.code.nPS:e.nrow:e.M*e.nrow] .= 0   # skip only the clock equalities
        @test nfell == 0
        @test norm(r, Inf) < 1e-8
    end
end

@testset "Full covariance starts use the initial physical duration" begin
    d = plant_data(10; Tmin=.5, Tmax=3.)
    p = SOFFCProblem(d,f_plant,G_plant,g_plant,H_plant,ell_plant,phi_plant;
                     mass_matrix=M_plant,formulation=:covariance)
    e = Engine(p)
    function start(; kwargs...)
        build_solver(p; engine=e, autoscale=false, kwargs...)
        copy(e.cache[].model.meta.x0)
    end
    g = complete_guess(p, 0.; tf=1.5)
    expected = start(; guess=g)
    @test start(; tf_guess=1.5f0) ≈ expected
    @test start(; x_guess=g.x, tf_guess=1.5) ≈ expected
    @test start(; tf_guess=4.) ≈ start(; guess=complete_guess(p, 0.; tf=d.Tmax))
    # A nominal trajectory without gains must be completed before recursion.
    nominal = (; g.x, g.u, tf=d.T)
    @test start(; guess=nominal, tf_guess=1.5, gain_start=:recursion) ≈
          start(; guess=g, gain_start=:recursion)
end
