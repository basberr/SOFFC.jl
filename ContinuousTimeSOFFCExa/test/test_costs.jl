# The two-part cost: `l`/`phi` give the second-order weights, `l_mean`/`phi_mean`
# are costed along the mean only; and the checks on hypothesis (H).

const CTC = ContinuousTimeSOFFCExa
qsolve(p) = solve(p; linear_solver=:mumps, max_iter=300, tol=1e-8, print_level=MadNLP.ERROR)
soffc_with(; l=ell_plant, kw...) = SOFFCProblem(plant_data(21), f_plant, G_plant, g_plant,
    H_plant, l, phi_plant; mass_matrix=M_plant, kw...)

@testset "l_mean/phi_mean: costed along the mean, no weight" begin
    # Constants shift the objective by exactly T*c + c' and move nothing else.
    s0 = qsolve(build_soffc(21))
    s1 = qsolve(soffc_with(; l_mean=(x, u, t) -> 5.0, phi_mean=(x, t) -> 3.0))
    @test s1.status == :SOLVE_SUCCEEDED
    @test isapprox(s1.objective, s0.objective + 5.0 * 2.0 + 3.0; rtol=1e-8)
    @test isapprox(states(s1), states(s0); rtol=1e-6, atol=1e-8)

    # A non-convex term: harmless in l_mean, flagged when it is put in l.
    bump = (x, u, t) -> 3.0 * cos(3 * x[1])
    pm = soffc_with(; l_mean=bump)
    @test check_derivatives(pm).ok
    sm = qsolve(pm)
    @test sm.status == :SOLVE_SUCCEEDED
    @test weights_report(sm).ok
    pl = soffc_with(; l=(x, u, t) -> ell_plant(x, u, t) + bump(x, u, t))
    el = Engine(pl)
    X = zeros(2, 21); X[1, :] .= 0.0          # cos(0) = 1: Q11 = 10 - 13.5 < 0
    w = CTC._weights_scan(el, X, zeros(1, 20), 2.0)
    @test !w.ok && !w.Q.ok && w.Q.worst < 0

    # The cache key sees l_mean.
    @test CTC.compute_cache_key(pm) != CTC.compute_cache_key(build_soffc(21))
end

@testset "x-u cross term: costed by the feedback, checked by weights_report" begin
    # N = 1/2 d2l/dxdu = [0.25; -0.15]: Q - N R^-1 N' stays positive definite
    lx = (x, u, t) -> ell_plant(x, u, t) + 0.5 * x[1] * u[1] - 0.3 * x[2] * u[1]
    default = soffc_with(; l=lx)
    enabled = soffc_with(; l=lx, cross_terms=true)
    @test_logs min_level=Base.CoreLogging.Warn build_node_code(enabled; use_cache=false)
    @test !Engine(default).code.cross
    @test Engine(enabled).code.cross
    @test CTC.compute_cache_key(default) != CTC.compute_cache_key(enabled)
    @test !CTC._engine_fits(enabled, Engine(default))
    @test !CTC._engine_fits(default, Engine(enabled))
    @testset "Changing mixed costs rebuilds the reduced engine" begin
        opts = (; method=:reduced_kkt, substeps=ones(Int, 20))
        off = solve(default; opts...)
        on = solve(enabled; opts...)
        @test off.status == on.status == :SOLVE_SUCCEEDED
        @test !isapprox(off.objective, on.objective)
        # Both solves have the same nominal trace. The stochastic trace
        # must distinguish their weight kernels, even after a cache hit.
        @test iszero(weights_report(off).cross.max)
        @test weights_report(on).cross.max ≈ hypot(0.25, 0.15)
        @test_throws ArgumentError solve(enabled; engine=off.engine, opts...)
        @test_throws ArgumentError solve(default; engine=on.engine, opts...)
        @test_throws ArgumentError check_derivatives(default; engine=off.engine)
        for reuse in (true, false)
            sols = solve_continuation(identity, [default, enabled, default]; reuse, opts...)
            @test length(sols) == 3
            @test all(s -> s.status == :SOLVE_SUCCEEDED, sols)
            @test [s.objective for s in sols] ≈ [off.objective, on.objective, off.objective] rtol=1e-8
        end
    end
    wdefault = CTC._weights_scan(Engine(default), ones(2, 21), ones(1, 20), 2.0)
    @test wdefault.ok && iszero(wdefault.cross.max)
    @test !Engine(build_soffc(11)).code.cross
    # SOOC has no feedback, so the cross weight changes nothing there
    @test !Engine(SOOCProblem(plant_data(11), f_plant, G_plant, lx, phi_plant;
        mass_matrix=M_plant)).code.cross

    e = Engine(enabled)
    w = CTC._weights_scan(e, ones(2, 21), ones(1, 20), 2.0)
    @test w.ok && w.cross.ok && w.cross.max ≈ sqrt(0.25^2 + 0.15^2)
    @test w.cross.worst ≈ eigmin([10 0; 0 1] - [0.25, -0.15] * [0.25, -0.15]' / 0.1)
    # too strong a coupling: Q - N R^-1 N' indefinite (10 - 1.5^2 / 0.1 < 0)
    wbad = CTC._weights_scan(Engine(soffc_with(; cross_terms=true, l=(x, u, t) -> ell_plant(x, u, t) + 3.0 * x[1] * u[1])),
        ones(2, 21), ones(1, 20), 2.0)
    @test !wbad.ok && !wbad.cross.ok && wbad.cross.worst < 0
    @test weights_report(qsolve(build_soffc(21))).ok

    # The discrete equivalence holds with N: the Riccati gain R^-1 (B'S + N') put into
    # the covariance formulation gives the cost-to-go objective, and is its optimum.
    ctg = qsolve(enabled)
    @test ctg.status == :SOLVE_SUCCEEDED && weights_report(ctg).ok
    pc = soffc_with(; l=lx, formulation=:covariance, cross_terms=true)
    for ls in (:mumps, :sweeps)
        c = solve(pc; linear_solver=ls, tol=1e-10, print_level=MadNLP.ERROR)
        @test c.status == :SOLVE_SUCCEEDED
        @test c.objective ≈ ctg.objective rtol=1e-10
        @test c.L ≈ feedback_gain_cov(ctg).L rtol=1e-8
        s = solve(enabled; linear_solver=ls, tol=1e-10, print_level=MadNLP.ERROR)
        @test s.objective ≈ ctg.objective rtol=1e-10
    end
    # complete_guess satisfies the cost-to-go rows with N
    p = enabled; ep = Engine(p)
    g = complete_guess(p, states(ctg), controls(ctg))
    m = build_model(ep; x_guess=g.x, u_guess=g.u, P_guess=g.P, S_guess=g.S)
    r = zeros(ep.ncon); residual!(r, m.meta.x0, ep)
    @test norm(r, Inf) < 1e-10
    @test CTC.obj_val(m.meta.x0, ep) ≈ ctg.objective rtol=1e-10
    # the gains that ignore N, costed with it at the same mean, cost more
    g0 = complete_guess(build_soffc(21), states(ctg), controls(ctg))
    ec = Engine(pc)
    f0 = CTC._feedback_roll(pc, g0.x, g0.u, g0.P, g0.S, fill(0.1, 20), CTC.params(ec); cross=false)
    m0 = build_model(ec; x_guess=g0.x, u_guess=g0.u, P_guess=g0.P, Σ_guess=f0.Σ, L_guess=f0.L)
    @test CTC.obj_val(m0.meta.x0, ec) > ctg.objective * (1 + 1e-4)
end
