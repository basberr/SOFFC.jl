@testset "first-order initial gain spike" begin
    data = ProblemData(nx=2, nu=1, nw=1, ny=1, N=11, T=0.01, x0=[0.1, 0.2],
        P0=diagm([0.001, 0.002]))
    f(x, u, t) = [u[1], zero(x[2])]
    G(x, u, t) = reshape([0.15 + 0.01u[1], zero(x[2])], 2, 1)
    g(x, t) = [x[1]]
    H(x, t) = reshape([0.1], 1, 1)
    ell(x, u, t) = sum(abs2, x) + 0.2u[1]^2
    phi(x, t) = sum(abs2, x)
    prob = SOFFCProblem(data, f, G, g, H, ell, phi; formulation=:covariance, noise_order=1)
    tol = 1e-8
    sol = solve(prob; tol, use_cache=false)
    @test sol.status === :SOLVE_SUCCEEDED
    e = sol.engine
    gainmap = CTC._gain_map(e)
    v = copy(sol.stats.solution)
    # The second state has no estimate variance, so its first gain is undetermined.
    v[last(gainmap.idx[1])] = 1000.0
    @test CTC._moments_valid!(gainmap, e, v, CTC._closed_loop_domain(e))
    raw = (; solution=v, objective=CTC.obj_val(v, e), status=MadNLP.SOLVE_SUCCEEDED, iter=sol.iter)
    last_solve = copy(e.cache[].last)
    repaired = CTC._finish(e, raw, sol.time, true, true)
    @test repaired.L[:, :, 1] == repaired.L[:, :, 2]
    @test abs(repaired.objective - raw.objective) <= tol
    @test psd_report(repaired).ok
    @test repaired.stats === raw
    @test raw.solution[last(gainmap.idx[1])] == 1000.0
    @test e.cache[].last == last_solve
end

# noise_order = 1: the noise maps G(x, u) and H(x) expanded to first order around the
# mean, so the second moments see the multiplicative noise the feedback causes.
@testset "first-order (multiplicative) noise" begin
    data = ProblemData(nx=2, nu=1, nw=2, ny=1, N=41, T=1.0, x0=[0.0, 0.0],
        P0=1e-4 * Matrix(I, 2, 2))
    f(x, u, t) = [x[2], u[1] - 0.5 * x[2]]
    l(x, u, t) = 0.1 * u[1]^2
    phi(x, t) = 10 * (x[1] - 1)^2 + x[2]^2
    g(x, t) = [x[1]]
    # affine in (x, u): force noise 0.05 + 0.5 u, state noise 0.3 x1, sensor 0.02 + 0.1 x1
    Gm(x, u, t) = [0 0; (0.05 + 0.5 * u[1]) (0.3 * x[1])]
    Hm(x, t) = reshape([0.02 + 0.1 * x[1]], 1, 1)
    Gc(x, u, t) = [0 0; 0.05 0.03]
    Hc(x, t) = reshape([0.02 + 0 * x[1]], 1, 1)
    mk(G, H, o) = SOFFCProblem(data, f, G, g, H, l, phi; formulation=:covariance, noise_order=o)

    @test SOFFCProblem(data, f, Gm, g, Hm, l, phi).formulation === :cost_to_go
    auto = SOFFCProblem(data, f, Gm, g, Hm, l, phi; noise_order=1)
    @test CTC._same_problem(auto, mk(Gm, Hm, 1))
    @test_throws ArgumentError SOFFCProblem(data, f, Gm, g, Hm, l, phi;
        noise_order=1, formulation=:cost_to_go)
    @test_throws ArgumentError SOFFCProblem(data, f, Gm, g, Hm, l, phi;
        formulation=:covariance, noise_order=2)
    @test !CTC._engine_fits(mk(Gm, Hm, 0), Engine(mk(Gm, Hm, 1)))

    # constant noise maps: nothing to expand, the same optimum
    c0 = solve(mk(Gc, Hc, 0); linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    c1 = solve(mk(Gc, Hc, 1); linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    @test c0.status == :SOLVE_SUCCEEDED && c1.status == :SOLVE_SUCCEEDED
    @test c1.objective ≈ c0.objective rtol=1e-8
    # ... also with an x-u cross weight, which the gain stationarity then carries
    lx(x, u, t) = l(x, u, t) + 0.05 * x[2] * u[1] + 0.1 * x[2]^2    # [Q N; N' R] >= 0
    cx = solve(SOFFCProblem(data, f, Gc, g, Hc, lx, phi; cross_terms=true); linear_solver=:mumps, tol=1e-9,
        print_level=MadNLP.ERROR)
    for ls in (:mumps, :sweeps)
        c1x = solve(SOFFCProblem(data, f, Gc, g, Hc, lx, phi; formulation=:covariance,
            noise_order=1, cross_terms=true); linear_solver=ls, tol=1e-9, print_level=MadNLP.ERROR)
        @test c1x.status == :SOLVE_SUCCEEDED
        @test c1x.objective ≈ cx.objective rtol=1e-8
    end

    # multiplicative noise: the noise_order = 0 policy's moments re-solved from the
    # first-order rows (exactly: Newton on P, Σ, W per stage), then optimised from it
    s0 = solve(mk(Gm, Hm, 0); linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    @test s0.status == :SOLVE_SUCCEEDED
    p1 = mk(Gm, Hm, 1)
    e1 = Engine(p1)
    @test e1.code.nw2 == 1                       # W = E[HH']^-1 lifted: it reads P and Σ
    gm = CTC._gain_map(e1)
    @test length(gm.srows[1]) == 2 * e1.npx + 1
    v = copy(build_model(e1; CTC._guess_from(e1, s0)...).meta.x0)
    v0 = copy(v)
    w = CTC._sigma_newton!(gm, e1, v)
    r = zeros(e1.ncon); residual!(r, w, e1)
    @test norm(r, Inf) < 1e-12
    # the stage blocks bordered by W's (momentblocks.jl) against the dense LU
    @test gm.ml isa CTC._MomentLyap && gm.ml.nw == 1 && gm.ml.ndense == 0
    gd1 = CTC._gain_map(e1); gd1.ml = nothing
    wd1 = CTC._sigma_newton!(gd1, e1, copy(v0))
    @test maximum(abs, w - wd1) <= 1e-12 * maximum(abs, wd1)
    fixed_gain_cost = CTC.obj_val(w, e1)
    @test fixed_gain_cost > s0.objective                # the noise along the mean underestimates
    s1 = solve(p1; engine=e1, guess=s0, linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    @test s1.status == :SOLVE_SUCCEEDED
    K = CTC.kalman_gains(s1)
    j = 21
    variance = (0.02 + 0.1s1.x[1,j])^2 + 0.1^2 * (s1.P[1,j] + s1.Σ[1,j])
    @test K[:,1,j] ≈ psdstates_cov(s1, j)[:,1] / variance
    # (s1's point and MadNLP's multipliers, for the gain_start checks below: later solves
    # and check_derivatives rebuild the engine's solver)
    wo = Vector{Float64}(e1.cache[].last)
    yma = Vector{Float64}(e1.cache[].solver.y)
    @test s1.objective < fixed_gain_cost
    @test psd_report(s1).ok
    @test check_derivatives(p1; engine=e1).ok
    # gain_start = :recursion (gainstart.jl).  The adjoint of the moment rows, by the
    # transposed stage blocks (Lyapunov + Woodbury + the lifted W's Schur complement),
    # against the dense LU, and its stationarity; at the optimum it is MadNLP's multipliers
    ga = CTC._gain_map(e1)
    ya = CTC._moment_adjoint(ga, e1, wo)
    gad = CTC._gain_map(e1); gad.ml = nothing
    yad = CTC._moment_adjoint(gad, e1, wo)
    @test ga.ml.ndense == 0
    @test maximum(abs, ya - yad) <= 1e-12 * maximum(abs, yad)
    Ia, Ja = Int[], Int[]; CTC.jac_structure!(Ia, Ja, e1)
    jva = zeros(length(Ia)); CTC.jacobian!(jva, wo, e1)
    gra = zeros(e1.nvar); CTC.obj_grad!(gra, wo, e1)
    sta = copy(gra)
    for k in eachindex(Ia); sta[Ja[k]] += jva[k] * ya[Ia[k]]; end
    moma = reduce(vcat, ga.svars)
    @test maximum(abs, sta[moma]) <= 1e-12 * maximum(abs, gra[moma])
    rowa = reduce(vcat, ga.srows)
    @test maximum(abs, ya[rowa] - yma[rowa]) <= 1e-6 * maximum(abs, yma[rowa])
    # the recursion from L = 0 at the optimum's mean: the optimum's gains (the IPM's KKT
    # point is the recursion's fixed point)
    gidx = reduce(vcat, collect.(ga.idx))
    vz = copy(wo); vz[gidx] .= 0.0
    wz, rz = CTC._gain_recursion(e1, vz)
    @test rz.converged && rz.passes <= 20
    @test maximum(abs, wz[gidx] - wo[gidx]) <= 1e-7 * maximum(abs, wo[gidx])
    @test CTC.obj_val(wz, e1) ≈ s1.objective rtol=1e-9
    @test CTC._gain_start_mode(:auto, p1, s0, nothing) === :recursion       # noise-0 gains
    @test CTC._gain_start_mode(:auto, p1, s1, nothing) === :guess           # noise-1 gains
    @test CTC._gain_start_mode(:auto, p1, nothing, s1.L) === :guess         # explicit gains
    @test CTC._gain_start_mode(:auto, mk(Gm, Hm, 0), s0, nothing) === :guess
    @test CTC._gain_start_mode(:recursion, SOFFCProblem(data, f, Gm, g, Hm, l, phi)) === :guess
    @test_throws ArgumentError CTC._gain_start_mode(:riccati, p1)
    # from a deterministic Solution (no moments, no gains): completed along its mean,
    # then the recursion; the same optimum
    sdet = solve(DetProblem(data, f, l, phi); linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    sr = solve(p1; engine=e1, guess=sdet, linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    @test sr.status == :SOLVE_SUCCEEDED
    @test sr.objective ≈ s1.objective rtol=1e-7
    @test restoration_stats(e1).gain_start.converged
    # a lifted W (H depending on x) reads P and Σ: :sweeps takes it as a third part of
    # each stage block, by a Schur complement on W (sweeps/coupled.jl)
    s2 = solve(p1; engine=e1, guess=s0, linear_solver=:sweeps, tol=1e-9, print_level=MadNLP.ERROR)
    @test s2.status == :SOLVE_SUCCEEDED
    @test s2.objective ≈ s1.objective rtol=1e-7
    S2 = s2.engine.cache[].solver.kkt.linear_solver
    @test S2 isa CTC.SweepSolver && S2.cpl !== nothing && S2.cpl.nw == 1
    @test sweep_stats(S2).fallbacks == 0
    ipw = build_solver(p1; engine=e1, linear_solver=:sweeps, max_iter=4, print_level=MadNLP.ERROR)
    @test ipw.opt.dual_initialization_method === MadNLP.DualInitializeLeastSquares
    MadNLP.solve!(ipw)
    Sw = ipw.kkt.linear_solver
    MadNLP.factorize!(Sw)
    @test !Sw.mode_direct
    @test length(Sw.Zv) == e1.M * (2 * e1.npx + 1)
    Jw = Matrix(Sw.csc[Sw.Zc, Sw.Zv])
    rngw = Random.Xoshiro(5)
    nw_ = size(Sw.csc, 1)
    rw = zeros(nw_); rw[Sw.Zc] = randn(rngw, length(Sw.Zc))
    xw = CTC._zsolve!(zeros(nw_), Sw, rw)
    @test norm(xw[Sw.Zv] - Jw \ rw[Sw.Zc]) <= 1e-12 * norm(xw[Sw.Zv])
    dw = zeros(nw_); dw[Sw.Zv] = randn(rngw, length(Sw.Zv))
    yw = CTC._ztsolve!(zeros(nw_), Sw, dw)
    @test norm(yw[Sw.Zc] - Jw' \ dw[Sw.Zv]) <= 1e-12 * norm(yw[Sw.Zc])

    # constant H: :sweeps, the P <- Σ coupling (and G's x-dependence in the P block)
    # taken by Woodbury per stage (sweeps/coupled.jl)
    pc = mk(Gm, Hc, 1)
    ec = Engine(pc)
    @test ec.code.nw2 == 0
    ips = build_solver(pc; engine=ec, linear_solver=:sweeps, max_iter=4, print_level=MadNLP.ERROR)
    MadNLP.solve!(ips)
    S = ips.kkt.linear_solver
    @test S isa CTC.SweepSolver && S.cpl !== nothing
    MadNLP.factorize!(S)
    @test !S.mode_direct
    @test all(length.(S.cpl.R) .== 1)            # the force-noise variance P_22 only
    # the structural restoration is on (it re-solves P, Σ by the moment Newton)
    @test ips.intermediate_callback isa CTC._Restorer
    Jzz = Matrix(S.csc[S.Zc, S.Zv])
    rng = Random.Xoshiro(3)
    n = size(S.csc, 1)
    rz = zeros(n); rz[S.Zc] = randn(rng, length(S.Zc))
    x = CTC._zsolve!(zeros(n), S, rz)
    @test norm(x[S.Zv] - Jzz \ rz[S.Zc]) <= 1e-12 * norm(x[S.Zv])
    dz = zeros(n); dz[S.Zv] = randn(rng, length(S.Zv))
    y = CTC._ztsolve!(zeros(n), S, dz)
    @test norm(y[S.Zc] - Jzz' \ dz[S.Zv]) <= 1e-12 * norm(y[S.Zc])
    # the moment Newton on the same blocks: Lyapunov + Woodbury per
    # stage (momentblocks.jl) against the dense LU
    vc = copy(build_model(ec; CTC._guess_from(ec, s0)...).meta.x0)
    gs = CTC._gain_map(ec)
    @test gs.ml isa CTC._MomentLyap
    ws = CTC._sigma_newton!(gs, ec, copy(vc))
    @test gs.ml.ndense == 0 && gs.ml.nrank == ec.M
    gd = CTC._gain_map(ec); gd.ml = nothing
    wd = CTC._sigma_newton!(gd, ec, copy(vc))
    @test maximum(abs, ws - wd) <= 1e-12 * maximum(abs, wd)
    # Keep a default-start check for sweeps, then compare both solvers from
    # the same noise-order-zero solution with the constant sensor noise Hc.
    cold = solve(pc; engine=ec, linear_solver=:sweeps, tol=1e-9, print_level=MadNLP.ERROR)
    @test cold.status == :SOLVE_SUCCEEDED
    @test sweep_stats(ec.cache[].solver.kkt.linear_solver).fallbacks == 0
    sc = solve(mk(Gm, Hc, 0); linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    @test sc.status == :SOLVE_SUCCEEDED
    t1 = solve(pc; engine=ec, guess=sc, linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    t2 = solve(pc; engine=ec, guess=sc, linear_solver=:sweeps, tol=1e-9, print_level=MadNLP.ERROR)
    @test t1.status == :SOLVE_SUCCEEDED && t2.status == :SOLVE_SUCCEEDED
    @test psd_report(t1).ok && psd_report(t2).ok
    @test cold.objective ≈ t2.objective rtol=1e-8
    @test t2.objective ≈ t1.objective rtol=1e-8
    @test sweep_stats(t2.engine.cache[].solver.kkt.linear_solver).fallbacks == 0
    # the structural projections under noise_order = 1: P, Σ (and W) re-solved on their own
    # rows by the moment Newton, x, u and the gains kept; with `roll`, x rolled out too
    for (pp, ee) in ((pc, ec), (p1, e1))
        sol = solve(pp; engine=ee, guess=s0, linear_solver=:mumps, tol=1e-10, print_level=MadNLP.ERROR)
        @test sol.status == :SOLVE_SUCCEEDED
        vs = Vector{Float64}(ee.cache[].last)
        gp = CTC._gain_map(ee)
        mom = reduce(vcat, gp.svars)
        keep = setdiff(1:ee.nvar, mom)
        vp = copy(vs); vp[mom] .*= 1.1
        wp, _ = CTC._project_flows(ee, vp; roll=false, gm=gp)
        @test wp[keep] == vp[keep]
        @test maximum(abs, wp[mom] - vs[mom]) <= 1e-7 * maximum(abs, vs[mom])
        wr, _ = CTC._project_flows(ee, vs; roll=true)
        @test norm(residual_oop(wr, ee), Inf) < 1e-8
    end

    # a mass matrix: the noise Jacobians of G = M^-1 G_rhs lifted on the mass rows; the
    # same NLP as the explicit form (M inverted by hand), so the same optimum
    mq(x) = 1 + 0.2 * cos(x[1])
    Mmass(x, t) = [1 0; 0 mq(x)]
    fe(x, u, t) = [x[2], (u[1] - 0.5 * x[2]) / mq(x)]
    Ge(x, u, t) = Gm(x, u, t) ./ [1, mq(x)]
    pe = SOFFCProblem(data, fe, Ge, g, Hc, l, phi; formulation=:covariance, noise_order=1)
    pm = SOFFCProblem(data, f, Gm, g, Hc, l, phi; mass_matrix=Mmass, formulation=:covariance,
        noise_order=1)
    em = Engine(pm)
    @test em.code.liftrows == [2] && em.code.njg == 3     # dG/dx1 of both columns, dG1/du
    @test check_derivatives(pm; engine=em).ok
    mm = solve(pm; engine=em, linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    ms = solve(pm; engine=em, linear_solver=:sweeps, tol=1e-9, print_level=MadNLP.ERROR)
    # (the explicit form from the descriptor optimum: this checks that the two are one
    # NLP; from its own start this :covariance, noise-1 solve does not converge)
    me = solve(pe; guess=mm, linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    @test me.status == mm.status == ms.status == :SOLVE_SUCCEEDED
    @test mm.objective ≈ me.objective rtol=1e-8
    @test ms.objective ≈ me.objective rtol=1e-8
end
