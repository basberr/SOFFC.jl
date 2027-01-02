# linear_solver = :sweeps (src/sweeps/): P and S eliminated by Lyapunov sweeps,
# projected PCG on the exact KKT.  The Newton steps are exact, so with MadNLP's own
# regularisation rule (`sweep_reduced_regularization = false`) the iterates must be
# those of a direct solver: same iteration count, same objective to rounding.  The
# default regularises in the reduced space, a different (valid) regularisation, so
# there only the optimum is compared.

using SparseArrays

@testset "PCG chunk reductions" begin
    ct = ContinuousTimeSOFFCExa
    values = Float32[-7, -3, -9, -1]
    partial_sum(lo, hi) = sum(@view values[lo:hi])
    partial_max(lo, hi) = maximum(@view values[lo:hi])
    for nch in (1, 2, 4)
        bounds = ct._balanced(ones(Int, length(values)), nch)
        part = fill(NaN, nch)
        @test (@inferred ct._pfor_sum(partial_sum, bounds, part)) === -20.0
        @test (@inferred ct._pfor_max(partial_max, bounds, part)) === -1.0
    end
end

const MADNLP_RULE = (; sweep_reduced_regularization=false, sweep_dual_init=:madnlp,
    sweep_mreg=true)

solve_with(prob, ls; kw...) = solve(prob; linear_solver=ls, max_iter=200, tol=1e-8,
    print_level=MadNLP.ERROR, kw...)

@testset "sweeps multiplier initialization" begin
    cte = ContinuousTimeSOFFCExa
    # A constant terminal weight folds away, so make Qf state-dependent.
    tail = SOFFCProblem(plant_data(11; Qf=(x,t) -> [1.0 + 0.1*x[1]^2 0.0; 0.0 1.0]),
        f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant)
    for prob in (build_sooc(11), build_soffc(11), tail,
        SOFFCProblem(plant_data(11), f_plant, G_plant, g_plant, H_plant, ell_plant,
            phi_plant; mass_matrix=M_plant, formulation=:covariance))
        ips = build_solver(prob; linear_solver=:sweeps, sweep_dual_init=:adjoint, autoscale=true)
        MadNLP.initialize!(ips)
        S = ips.kkt.linear_solver
        J = Matrix(ips.kkt.jac_com)
        g = MadNLP.primal(MadNLP.get_f(ips))
        yc, zc = S.Yc .- S.L.nvar, S.Zc .- S.L.nvar
        # Independent dense reference for the moment equations and the
        # rectangular least-squares problem on the remaining columns.
        λz = J[zc, S.Zv]' \ -g[S.Zv]
        λy = J[yc, S.Yv]' \ (-g[S.Yv] - J[zc, S.Yv]' * λz)
        st = sweep_stats(S)
        @test st.dual_init.accepted
        @test st.solves == 0
        @test ips.y[zc] ≈ λz
        @test ips.y[yc] ≈ λy
        @test st.dual_init.after ≈ norm(g + J' * ips.y, Inf)

        if prob === tail
            @test !isempty(S.L.vT)
            # With multiple threads @batch passes a pointer-backed vector to
            # the S sweep. The terminal coupling must not overwrite its input.
            rhs = randn(MersenneTwister(44), S.L.n)
            original = copy(rhs)
            out = cte._ztsolve!(zeros(S.L.n), S, rhs)
            @test rhs == original
            @test J[zc, S.Zv]' * out[S.Zc] ≈ original[S.Zv]
        end

        # A large but exactly representable stationarity correction should
        # survive the default least-squares cutoff. Reject a zero improvement.
        λ = 1e5 .* randn(MersenneTwister(42), length(ips.y))
        y = similar(λ)
        @test cte._initial_adjoint!(S, y, -(J' * λ))
        @test y ≈ λ
        @test !cte._initial_adjoint!(S, y, zero(g))
        @test y ≈ λ
    end
    prob = build_soffc(11)
    init(; kw...) = build_solver(prob; linear_solver=:sweeps, kw...).opt.dual_initialization_method
    @test init() === cte._SweepAdjoint
    @test init(constr_mult_init_max=1e6) === MadNLP.DualInitializeLeastSquares
    @test init(sweep_dual_init=:madnlp) === MadNLP.DualInitializeLeastSquares
    @test init(dual_initialization_method=MadNLP.DualInitializeSetZero) === MadNLP.DualInitializeSetZero
    @test_throws ArgumentError init(sweep_dual_init=:invalid)
    sol = solve_with(prob, :sweeps)
    restarted = solve_with(prob, :sweeps; warm=warm_state(sol))
    @test restarted.status === :SOLVE_SUCCEEDED
    @test sweep_stats(restarted.engine).dual_init === nothing
end

@testset "sweeps adaptive regularization" begin
    cte = ContinuousTimeSOFFCExa
    @test_throws ArgumentError build_solver(build_soffc(11); linear_solver=:sweeps,
        sweep_mreg=:invalid)
    m = cte._SweepRegularization()
    @test m.local_shift && !m.trial
    cte._advance_mreg!(m, 0, 0., 1., 0.01, 0.)
    @test !m.local_shift && m.trial
    # A short step, a large improvement, or no delegated correction
    # breaks the streak. One step can include several factorisations.
    for (alpha, pr, delegated) in ((0.1, 1., true), (1., 0.1, true), (1., 1., false))
        m.stalled = 7
        m.delegated = delegated
        cte._advance_mreg!(m, 1, alpha, pr, 0.01, 0.)
        @test !m.local_shift && m.stalled == 0
    end
    for k in 1:8
        m.delegated = true
        cte._advance_mreg!(m, k, 1., 1., 0.01, 0.)
        @test m.local_shift == (k == 8)
        @test !m.delegated
    end
    # A new solve on the same engine starts with a fresh history.
    cte._advance_mreg!(m, 0, 0., 1., 1., 0.)
    @test !m.local_shift && m.stalled == 0
    m.stalled = 7
    m.delegated = true
    cte._advance_mreg!(m, 1, 1., 1., 1., 0.)
    @test !m.local_shift
end

@testset "sweeps: same iterates as MUMPS" begin
    cases = [
        "soffc" => () -> build_soffc(21),
        "sooc" => () -> build_sooc(21),
        "soffc, tail" => () -> SOFFCProblem(plant_data(21; Qf=gn_weight((x, t) -> [x[1], x[2]])),
            f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant),
        "soffc, free horizon" => () -> SOFFCProblem(plant_data(21; Tmin=1.5, Tmax=3.0),
            f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant),
    ]
    for (name, mk) in cases
        @testset "$name" begin
            ref = solve_with(mk(), :mumps)
            sol = solve_with(mk(), :sweeps; MADNLP_RULE...)
            @test sol.status == :SOLVE_SUCCEEDED
            @test sol.iter == ref.iter
            @test isapprox(sol.objective, ref.objective; rtol=1e-10)
            st = sweep_stats(sol.engine)
            @test st.unconverged == 0
            @test st.fallbacks == 0
            @test st.max < 30                      # a handful of PCG steps per solve
        end
    end
end

@testset "sweeps: an indefinite H_yy is M's to shift, not MadNLP's" begin
    # A smooth saturation of the control (here with u at its lower bound) makes the
    # deterministic Hessian block H_yy indefinite while K's own inertia is fine.  M
    # shifts H_yy itself (`sweep_mreg`), so MadNLP regularises K only as much as K
    # needs: the iterates are a direct solver's, and every inertia verdict holds.
    satc(u) = 0.5 + (sqrt(u^2 + 1e-4) - sqrt((u - 1)^2 + 1e-4)) / 2
    fs(x, u, t=0.0) = [x[2], 4 * satc(u[1]) - PLANT_k * x[1] - PLANT_c * x[2]]
    Gs(x, u, t=0.0) = reshape([0.0, 0.2 + 0.5 * satc(u[1])], 2, 1)
    mk() = SOFFCProblem(plant_data(21; u_lb=[0.0], u_ub=[1.0]), fs, Gs, g_plant, H_plant,
        ell_plant, phi_plant; mass_matrix=M_plant)
    ref = solve_with(mk(), :mumps; max_iter=300)
    sol = solve_with(mk(), :sweeps; max_iter=300, sweep_check_inertia=true, MADNLP_RULE...)
    @test sol.status == :SOLVE_SUCCEEDED
    @test sol.iter == ref.iter
    @test isapprox(sol.objective, ref.objective; rtol=1e-8)
    st = sweep_stats(sol.engine)
    @test st.m_shifts > 0                          # the case this test is about
    @test st.fallbacks == 0
    @test !haskey(st.inertia_check, :converged_inertia_wrong)
    @test !haskey(st.inertia_check, :negcurv_false_alarm)

    # With inertia-based regularization, MadNLP can also handle the indefinite
    # inner block itself. The steps may change, but the optimum should agree.
    unshifted = solve_with(mk(), :sweeps; sweep_mreg=false, max_iter=300)
    @test unshifted.status === :SOLVE_SUCCEEDED
    @test unshifted.objective ≈ ref.objective rtol=1e-8
    @test psd_report(unshifted).ok
    stats = sweep_stats(unshifted.engine)
    @test stats.m_shifts == 0
    @test stats.fallbacks == stats.direct_factorizations == 0
    @test stats.delegated == stats.recoveries == stats.pcg_retries == 0
    automatic = solve_with(mk(), :sweeps; max_iter=300)
    @test automatic.status === :SOLVE_SUCCEEDED
    @test automatic.objective ≈ ref.objective rtol=1e-8
    @test sweep_stats(automatic.engine).delegated > 0

    # inertia-free: no inertia needed; its dual regularisation is turned off for
    # :sweeps (otherwise the direct fallback at every factorisation), unless set explicitly
    ifree = (; inertia_correction_method=MadNLP.InertiaFree)
    sf = solve_with(mk(), :sweeps; max_iter=300, ifree...)
    @test sf.status == :SOLVE_SUCCEEDED
    @test isapprox(sf.objective, ref.objective; rtol=1e-6)
    @test sf.engine.cache[].solver.opt.jacobian_regularization_value == 0.0
    sfs = sweep_stats(sf.engine)
    @test sfs.fallbacks == 0
    @test sfs.delegated == sfs.pcg_retries == 0
    @test sfs.m_shifts > 0
    ips = build_solver(mk(); linear_solver=:sweeps, ifree..., jacobian_regularization_value=1e-9)
    @test ips.opt.jacobian_regularization_value == 1e-9
end

@testset "sweeps: MadNLP's delta_w in the reduced space (the default)" begin
    # delta_w on the y variables only (MadNLP passes increments); MadNLP's own rule puts
    # it on every variable
    ips = build_solver(build_soffc(21); linear_solver=:sweeps, print_level=MadNLP.ERROR)
    kkt = ips.kkt
    S = kkt.linear_solver
    MadNLP.initialize!(kkt)
    @test all(kkt.reg .== 1)
    MadNLP.regularize_diagonal!(kkt, 0.5, 0.0)
    MadNLP.regularize_diagonal!(kkt, 3.5, 0.0)
    @test all(kkt.reg[S.Yv] .== 5) && all(kkt.reg[S.Zv] .== 1)
    ips = build_solver(build_soffc(21); linear_solver=:sweeps, print_level=MadNLP.ERROR, MADNLP_RULE...)
    kkt = ips.kkt
    MadNLP.initialize!(kkt)
    MadNLP.regularize_diagonal!(kkt, 4.0, 0.0)
    @test all(kkt.reg .== 5)
    # and the solves converge to a direct solver's optimum, every inertia verdict right
    satc(u) = 0.5 + (sqrt(u^2 + 1e-4) - sqrt((u - 1)^2 + 1e-4)) / 2
    fs(x, u, t=0.0) = [x[2], 4 * satc(u[1]) - PLANT_k * x[1] - PLANT_c * x[2]]
    Gs(x, u, t=0.0) = reshape([0.0, 0.2 + 0.5 * satc(u[1])], 2, 1)
    sat() = SOFFCProblem(plant_data(21; u_lb=[0.0], u_ub=[1.0]), fs, Gs, g_plant, H_plant,
        ell_plant, phi_plant; mass_matrix=M_plant)
    for (name, mk) in ("soffc" => () -> build_soffc(21), "sooc" => () -> build_sooc(21),
        "saturated control" => sat)
        @testset "$name" begin
            ref = solve_with(mk(), :mumps; max_iter=300)
            sol = solve_with(mk(), :sweeps; max_iter=300, sweep_check_inertia=true)
            @test sol.status == :SOLVE_SUCCEEDED
            @test isapprox(sol.objective, ref.objective; rtol=1e-8)
            st = sweep_stats(sol.engine)
            @test st.fallbacks == 0
            @test !haskey(st.inertia_check, :converged_inertia_wrong)
        end
    end
end

@testset "sweeps: autoscale keeps the Lyapunov form" begin
    # autoscale is a congruence P = D P~ D, so the sweeps stay exact.  On this plant
    # it also makes the solve hard and regularised (MUMPS: ~90 iterations instead of
    # 9); there the inertia proxy can decide the regularisation differently from a
    # full factorisation, so only the optimum is compared, not the path.
    ref = solve_with(build_soffc(21), :mumps; autoscale=true)
    sol = solve_with(build_soffc(21), :sweeps; autoscale=true)
    @test sol.status == :SOLVE_SUCCEEDED
    @test isapprox(sol.objective, ref.objective; rtol=1e-8)
end

@testset "sweeps: the P/S blocks are exact Lyapunov operators" begin
    # what the sweeps rely on; the solver checks it once and falls back if it breaks
    for prob in (build_soffc(21), build_sooc(21))
        sol = solve_with(prob, :sweeps)
        S = sol.engine.cache[].solver.kkt.linear_solver
        @test ContinuousTimeSOFFCExa._check_lyapunov!(S) < 1e-12
    end
end

@testset "sweeps: a diagonal on the rows goes direct" begin
    # MadNLP's delta_c, or its restoration terms: such a factorisation goes to the
    # direct solver, which must solve it exactly
    sol = solve_with(build_soffc(21), :sweeps)
    Sv = sol.engine.cache[].solver.kkt.linear_solver
    K, n = Sv.csc, Sv.L.n
    for q in Sv.cdp
        K.nzval[q] = -1e-3
    end
    MadNLP.factorize!(Sv)
    @test Sv.dualreg && Sv.mode_direct
    Kf = Matrix(Symmetric(Matrix(K), :L))
    rhs = randn(MersenneTwister(1), n)
    x = MadNLP.solve_linear_system!(Sv, copy(rhs))
    @test norm(x - Kf \ rhs) <= 1e-8 * norm(Kf \ rhs)
end

@testset "sweeps: the direct fallback" begin
    # one Krylov iteration cannot converge: solves go to the direct solver on the full KKT
    ref = solve_with(build_soffc(21), :mumps)
    sol = solve_with(build_soffc(21), :sweeps; sweep_maxit=1)
    @test sol.status == :SOLVE_SUCCEEDED
    @test isapprox(sol.objective, ref.objective; rtol=1e-8)
    st = sweep_stats(sol.engine)
    @test st.fallbacks > 0
    # a factorisation that fell back stays direct for its later solves (MadNLP's
    # refinement passes): at most one fallback per factorisation
    @test st.fallbacks <= sol.engine.cache[].solver.cnt.factorization_cnt - st.direct_factorizations
end

@testset "sweeps: PCG stops at a direct solver's accuracy" begin
    # MadNLP's own acceptance (tol^(5/4)) is looser than the 1e-12 build_solver asks
    lsopt(ips) = ips.kkt.linear_solver.opt
    @test lsopt(build_solver(build_soffc(21); linear_solver=:sweeps, tol=1e-6)).sweep_rtol == 1e-12
    @test lsopt(build_solver(build_soffc(21); linear_solver=:sweeps, tol=1e-12)).sweep_rtol ≈ 1e-15
    @test lsopt(build_solver(build_soffc(21); linear_solver=:sweeps, sweep_rtol=1e-9)).sweep_rtol == 1e-9
end

@testset "sweeps: cancellation in the projected residual" begin
    cte = ContinuousTimeSOFFCExa
    # One free variable y and a scalar moment z with c*y + d*z = 0.
    # Dropping the large z curvature in M produces an enormous initial
    # residual. The first projection can then give a negative or zero
    # product while the original equations are still far from solved.
    L = cte.SweepLayout(false, 5, 3, 1, 1, 1, 3, 2, 1:0, [3:3], [5:5],
        UnitRange{Int}[], UnitRange{Int}[], 1:0, 1:0, false, UnitRange{Int}[], UnitRange{Int}[], ContinuousTimeSOFFCExa.StateStages())
    function system(c, d, h; maxit=10)
        A = [1.0 0 0 0 0; 0 1 0 0 0; 0 0 h 0 0; 1 0 0 0 0; 0 c d 0 0]
        opt = cte.SweepOptions(sweep_layout=L, sweep_inner=:mumps, sweep_threads=1,
            sweep_rtol=1e-12, sweep_maxit=maxit)
        S = cte.SweepSolver(SparseMatrixCSC{Float64,Int32}(sparse(A)); opt)
        MadNLP.factorize!(S)
        S, Symmetric(A, :L)
    end
    b = [0., 1., 0., 0., 0.]
    for (c, d) in ((0.1, 9.7), (1., 1.))
        S, K = system(c, d, 1e16)
        x = MadNLP.solve_linear_system!(S, copy(b))
        @test norm(K * x - b, Inf) < 1e-12
        @test sweep_stats(S).pcg_restarts == 1
        @test sweep_stats(S).fallbacks == sweep_stats(S).pcg_retries == 0
    end
    S, _ = system(1., 1., 1e16; maxit=1)
    @test cte._ppcg!(S, copy(b)) === :maxit
    @test sweep_stats(S).iterations == 1 && sweep_stats(S).pcg_restarts == 0
    S, _ = system(1., 1., -2.)
    @test cte._ppcg!(S, copy(b)) === :negcurv
    @test sweep_stats(S).pcg_restarts == 0
end

@testset "sweeps: det and guards" begin
    # The default deterministic layout goes straight to the block-tridiagonal solver.
    sol = solve_with(build_det(21), :sweeps)
    @test sol.status == :SOLVE_SUCCEEDED
    det_solver = ContinuousTimeSOFFCExa._unwrap_ls(sol.engine.cache[].solver.kkt.linear_solver)
    @test det_solver isa ContinuousTimeSOFFCExa.BlockTridiagSolver
    @test sweep_stats(sol.engine) === nothing
    # MadNLP's row scaling would break the Lyapunov form: warn and override to false
    sol_ns = @test_logs (:warn, r"nlp_scaling = false") solve_with(build_soffc(21), :sweeps; nlp_scaling=true)
    @test sol_ns.status == :SOLVE_SUCCEEDED
    @test sol_ns.engine.cache[].solver.kkt.linear_solver.inner isa ContinuousTimeSOFFCExa.BlockTridiagSolver
    @test !sol_ns.engine.cache[].solver.opt.nlp_scaling
    # the layout matches the engine
    e = Engine(build_soffc(21))
    L = ContinuousTimeSOFFCExa.sweep_layout(e)
    @test length(L.vP) == length(L.vS) == e.M
    @test all(length.(L.vP) .== e.npx) && all(length.(L.rS) .== e.npx)
    @test isempty(L.vT)
end

@testset "sweeps: the fallback's structural order" begin
    # each constraint row next to its own variable, every KKT index once, only the
    # controls (and the clock) unpaired (kktorder.jl).  MA97 takes it as a user order
    # (ext/MadNLPHSLExt.jl, METIS inside a stage); here the natural order inside one.
    cases = [
        "soffc" => () -> build_soffc(21),
        "sooc" => () -> build_sooc(21),
        "soffc, tail" => () -> SOFFCProblem(plant_data(21; Qf=gn_weight((x, t) -> [x[1], x[2]])),
            f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant),
        "soffc, free horizon" => () -> SOFFCProblem(plant_data(21; Tmin=1.5, Tmax=3.0),
            f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant),
    ]
    for (name, mk) in cases
        @testset "$name" begin
            prob = mk()
            e = Engine(prob)
            ips = build_solver(prob; engine=e, linear_solver=:sweeps, print_level=MadNLP.ERROR)
            Sv = ips.kkt.linear_solver
            pr = Sv.opt.sweep_pairing
            @test pr isa ContinuousTimeSOFFCExa.KKTPairing
            n = size(Sv.csc, 1)
            @test n == e.nvar + e.ncon
            @test count(==(0), view(pr.partner, 1:e.nvar)) == e.nu * e.M + (e.oclk != 0)
            @test all(>(0), view(pr.partner, e.nvar+1:n))
            o = ContinuousTimeSOFFCExa._structural_order(Sv.csc, pr, G -> collect(1:size(G, 1)))
            @test sort(o) == 1:n
            @test all(i -> pr.partner[i] == 0 || abs(o[i] - o[pr.partner[i]]) == 1, 1:n)
        end
    end
end

@testset "sweeps: MadNLP's refinement product K x, threaded, equals MadNLP's own" begin
    for (name, prob) in ("soffc" => build_soffc(21),
        "soffc, tail" => SOFFCProblem(plant_data(21; Qf=gn_weight((x, t) -> [x[1], x[2]])),
            f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant))
        @testset "$name" begin
            ips = build_solver(prob; linear_solver=:sweeps, max_iter=5, print_level=MadNLP.ERROR)
            MadNLP.solve!(ips)                      # real Hessian, Jacobian and diagonals
            kkt = ips.kkt
            rng = Random.MersenneTwister(7)
            x = deepcopy(ips.d)
            MadNLP.full(x) .= randn(rng, length(MadNLP.full(x)))
            w0 = randn(rng, length(MadNLP.full(x)))
            # the KKT type with its linear solver left free: MadNLP's method only
            Tg = Tuple{typeof(x),MadNLP.SparseKKTSystem{typeof(kkt).parameters[1:4]...},
                typeof(x),Float64,Float64}
            for (a, b) in ((1.0, 0.0), (-1.0, 1.0), (0.5, 2.0))
                w1 = deepcopy(x)
                MadNLP.full(w1) .= w0
                w2 = deepcopy(x)
                MadNLP.full(w2) .= w0
                MadNLP.mul!(w1, kkt, x, a, b)                     # threaded
                invoke(MadNLP.mul!, Tg, w2, kkt, x, a, b)         # MadNLP's generic
                @test isapprox(MadNLP.full(w1), MadNLP.full(w2); rtol=1e-13)
            end
            @test kkt.linear_solver.kmul isa ContinuousTimeSOFFCExa._KMul
        end
    end
end

@testset "sweeps: pure-Julia BlockTridiagSolver inner and :det direct" begin
    # :blocktridiag inner solver matches :mumps inner solver across all problem shapes
    for prob in (
        build_sooc(21),
        build_soffc(21),
        SOFFCProblem(plant_data(21; Tmin=0.3, Tmax=3.0), f_plant, G_plant, g_plant, H_plant,
            ell_plant, phi_plant; mass_matrix=M_plant),
        SOFFCProblem(plant_data(21; Qf=(x, t) -> [1.0+0.1*x[1]^2 0.0; 0.0 1.0]), f_plant,
            G_plant, g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant),
        SOFFCProblem(plant_data(15), f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant;
            mass_matrix=M_plant, formulation=:covariance),
    )
        s_mp = solve(prob; linear_solver=:sweeps, sweep_inner=:mumps, tol=1e-8)
        s_bt = solve(prob; linear_solver=:sweeps, sweep_inner=:blocktridiag, tol=1e-8)
        @test s_bt.status == :SOLVE_SUCCEEDED
        @test isapprox(s_bt.objective, s_mp.objective; rtol=1e-7)
        @test s_bt.iter == s_mp.iter
    end
    # Standalone :blocktridiag on :det (fixed and free horizon) matches :mumps
    for prob in (
        build_det(21),
        DetProblem(plant_data(21; Tmin=0.3, Tmax=3.0), f_plant, ell_plant, phi_plant; mass_matrix=M_plant),
    )
        s_mp = solve(prob; linear_solver=:mumps, tol=1e-8)
        s_bt = solve(prob; linear_solver=:blocktridiag, tol=1e-8)
        @test s_bt.status == :SOLVE_SUCCEEDED
        @test isapprox(s_bt.objective, s_mp.objective; rtol=1e-7)
        @test s_bt.iter == s_mp.iter
    end
    # Standalone :blocktridiag with nlp_scaling = true (non-unit inter-stage couplings)
    let prob = build_det(21)
        s_mp = solve(prob; linear_solver=:mumps, nlp_scaling=true,
            nlp_scaling_max_gradient=0.1, tol=1e-8)
        s_bt = solve(prob; linear_solver=:blocktridiag, nlp_scaling=true,
            nlp_scaling_max_gradient=0.1, tol=1e-8)
        @test s_bt.status == :SOLVE_SUCCEEDED
        @test isapprox(s_bt.objective, s_mp.objective; rtol=1e-7)
        @test s_bt.iter == s_mp.iter
    end
    # Invertible 2-stage KKT with a singular stage-1 pivot triggers sparse fallback cleanly
    let
        # Order: [x_1, x_2, lam_1, lam_2]; M_1 = [1 1; 1 1] (singular), full KKT det = -1
        I_idx = Int32[1, 3, 4, 2, 4, 3]
        J_idx = Int32[1, 1, 1, 2, 2, 3]
        V_val = Float64[1.0, 1.0, -1.0, 1.0, 1.0, 1.0]
        csc = SparseMatrixCSC{Float64,Int32}(sparse(I_idx, J_idx, V_val, 4, 4))
        L = ContinuousTimeSOFFCExa.SweepLayout(false, 4, 2, 1, 0, 2, 1, 1, 1:0,
            UnitRange{Int}[], UnitRange{Int}[], UnitRange{Int}[], UnitRange{Int}[],
            1:0, 1:0, false, UnitRange{Int}[], UnitRange{Int}[], ContinuousTimeSOFFCExa.StateStages())
        bt = ContinuousTimeSOFFCExa.BlockTridiagSolver(csc, [1, 2], [3, 4], L, 1)
        MadNLP.factorize!(bt)
        @test bt.use_fallback
        A_full = Symmetric(Matrix(csc), :L)
        eigs = eigvals(A_full)
        @test MadNLP.inertia(bt) == (count(>(1e-12), eigs), count(x -> abs(x) <= 1e-12, eigs), count(<(-1e-12), eigs))
        rhs = [1.0, -2.0, 3.0, 0.5]
        x = MadNLP.solve_linear_system!(bt, copy(rhs))
        @test all(isfinite, x)
        @test isapprox(x, A_full \ rhs; rtol=1e-12)
        # Also verify AbstractVector view works when sparse fallback is active
        buf = vcat(0.0, rhs, 0.0)
        xv = MadNLP.solve_linear_system!(bt, view(buf, 2:5))
        @test isapprox(xv, A_full \ rhs; rtol=1e-12)
    end
    # Tiny J_ww pivot (1e-8) in defining-row elimination must fall back to dense K_II
    # rather than amplifying S_b' H_ww S_b
    let
        # 2 stages, nc=1 (x), nu=1 (u), nw=1 (w, c_def); nnode=3, nrow=2, nvar=6, n=10
        I_idx = Int32[]
        J_idx = Int32[]
        V_val = Float64[]
        add_sym!(r, c, v) = (r >= c ? (push!(I_idx, r); push!(J_idx, c); push!(V_val, v)) :
                             (push!(I_idx, c); push!(J_idx, r); push!(V_val, v)))
        for b in 1:2
            vo = (b - 1) * 3
            ro = 6 + (b - 1) * 2
            add_sym!(vo + 1, vo + 1, 2.0)   # H_xx
            add_sym!(vo + 2, vo + 2, 1.5)   # H_uu
            add_sym!(vo + 3, vo + 3, 1.0)   # H_ww
            add_sym!(ro + 1, vo + 1, 1.0)   # c_x: x_b
            b > 1 && add_sym!(ro + 1, vo - 2, -1.0) # -x_{b-1}
            add_sym!(ro + 1, vo + 3, -0.5)  # -0.5 w_b
            # c_def: 1e-8 * w_b + 1.0 * u_b + 1.0 * x_b = 0 (tiny J_ww pivot!)
            add_sym!(ro + 2, vo + 3, b == 1 ? 1e-8 : 1.0)
            add_sym!(ro + 2, vo + 2, 1.0)
            add_sym!(ro + 2, vo + 1, 1.0)
        end
        csc = SparseMatrixCSC{Float64,Int32}(sparse(I_idx, J_idx, V_val, 10, 10))
        L = ContinuousTimeSOFFCExa.SweepLayout(false, 10, 6, 1, 0, 2, 3, 2, 1:0,
            UnitRange{Int}[], UnitRange{Int}[], UnitRange{Int}[], UnitRange{Int}[],
            1:0, 1:0, false, UnitRange{Int}[], UnitRange{Int}[], ContinuousTimeSOFFCExa.StateStages())
        bt = ContinuousTimeSOFFCExa.BlockTridiagSolver(csc, collect(1:6), collect(7:10), L, 1)
        @test bt.def !== nothing
        MadNLP.factorize!(bt)
        @test !bt.use_def          # growth guard fell back to dense K_II
        @test bt.condensed
        @test !bt.use_fallback
        A_full = Symmetric(Matrix(csc), :L)
        rhs = collect(1.0:10.0)
        x = MadNLP.solve_linear_system!(bt, copy(rhs))
        @test norm(A_full * x - rhs) / norm(rhs) < 1e-13
    end
    # Exercise both threaded stage solves. Growth in the second chain triggers
    # the Frobenius-norm guard and switches to dense interior elimination.
    for growth in (0.75, 1.15)
        M, nc, nu, nw = 2, 2, 2, 64
        nnode = nc + nu + nw
        nrow = nc + nw
        nvar = M * nnode
        n = nvar + M * nrow
        I_idx = Int32[]
        J_idx = Int32[]
        V_val = Float64[]
        add_sym!(r, c, v) = (r >= c ? (push!(I_idx, r); push!(J_idx, c); push!(V_val, v)) :
                             (push!(I_idx, c); push!(J_idx, r); push!(V_val, v)))
        for b in 1:M
            vo = (b - 1) * nnode
            ro = nvar + (b - 1) * nrow
            for i in 1:nc
                add_sym!(vo + i, vo + i, 2.0)
            end
            for i in 1:nu
                add_sym!(vo + nc + i, vo + nc + i, 1.5)
            end
            for i in 1:nw
                add_sym!(vo + nc + nu + i, vo + nc + nu + i, 1.0)
            end
            for i in 1:nc
                add_sym!(ro + i, vo + i, 1.0)
                b > 1 && add_sym!(ro + i, (b - 2) * nnode + i, -1.0)
            end
            for i in 1:nw
                add_sym!(ro + nc + i, vo + nc + nu + i, 1.0)
                i > 1 && add_sym!(ro + nc + i, vo + nc + nu + i - 1, -growth)
                i == 1 && add_sym!(ro + nc + 1, vo + nc + 1, 1.0)
            end
        end
        csc = SparseMatrixCSC{Float64,Int32}(sparse(I_idx, J_idx, V_val, n, n))
        L = ContinuousTimeSOFFCExa.SweepLayout(false, n, nvar, nc, 0, M, nnode, nrow, 1:0,
            UnitRange{Int}[], UnitRange{Int}[], UnitRange{Int}[], UnitRange{Int}[],
            1:0, 1:0, false, UnitRange{Int}[], UnitRange{Int}[], ContinuousTimeSOFFCExa.StateStages())
        bt = ContinuousTimeSOFFCExa.BlockTridiagSolver(csc, collect(1:nvar), collect(nvar+1:n), L, M)
        MadNLP.factorize!(bt)
        @test bt.use_def == (growth < 1)
        @test bt.condensed && !bt.use_fallback
        A_full = Symmetric(Matrix(csc), :L)
        rng = MersenneTwister(123)
        worst = 0.0
        for _ in 1:20
            rhs = randn(rng, n)
            x = MadNLP.solve_linear_system!(bt, copy(rhs))
            worst = max(worst, norm(A_full * x - rhs) / norm(rhs))
        end
        @test worst < 1e-11
    end
    # Alternate kkt_system on :det + :sweeps routes to sparse solver; explicit :blocktridiag rejects it
    let prob = build_det(21)
        su = solve(prob; linear_solver=:sweeps, kkt_system=MadNLP.SparseUnreducedKKTSystem, tol=1e-8)
        @test su.status == :SOLVE_SUCCEEDED
        # Exercise MUMPS even when :sweeps routes to a licensed HSL solver.
        for ls in (:sweeps, :mumps)
            sc = solve(prob; linear_solver=ls, kkt_system=MadNLP.SparseCondensedKKTSystem,
                equality_treatment=MadNLP.RelaxEquality, bound_relax_factor=1e-8,
                inertia_correction_method=MadNLP.InertiaFree, tol=1e-6)
            @test sc.status == :SOLVE_SUCCEEDED
        end
        for ks in (MadNLP.SparseCondensedKKTSystem, MadNLP.SparseUnreducedKKTSystem)
            @test_throws ArgumentError build_solver(prob; linear_solver=:blocktridiag, kkt_system=ks)
        end
    end
    # sweep_inner_opts = Dict(:sweep_threads => 1) is honored by :blocktridiag
    let prob = build_soffc(21)
        ips = build_solver(prob; linear_solver=:sweeps, sweep_inner=:blocktridiag,
            sweep_inner_opts=Dict{Symbol,Any}(:sweep_threads => 1),
            max_iter=2, print_level=MadNLP.ERROR)
        MadNLP.solve!(ips)
        @test ips.kkt.linear_solver.inner.nch == 1
    end
    # sweep_fallback_solver = :blocktridiag is rejected at setup
    @test_throws ArgumentError build_solver(build_soffc(21);
        linear_solver=:sweeps, sweep_fallback_solver=:blocktridiag)
    # fixed_variable_treatment = MakeParameter on :det + :sweeps routes to sparse solver;
    # explicit :blocktridiag rejects MakeParameter and RelaxEquality
    let d = ProblemData(nx=1, nu=1, nw=0, N=5, T=1.0, x0=[1.0], P0=zeros(1, 1), xf=[0.0]),
        p = DetProblem(d, (x, u, t) -> [u[1]], (x, u, t) -> u[1]^2, (x, t) -> x[1]^2)

        sm = solve(p; linear_solver=:mumps, fixed_variable_treatment=MadNLP.MakeParameter,
            tol=1e-8, use_cache=false)
        ss = solve(p; linear_solver=:sweeps, fixed_variable_treatment=MadNLP.MakeParameter,
            tol=1e-8, use_cache=false)
        @test ss.status == :SOLVE_SUCCEEDED
        @test isapprox(ss.objective, sm.objective; rtol=1e-8)
        @test_throws ArgumentError build_solver(p; linear_solver=:blocktridiag,
            fixed_variable_treatment=MadNLP.MakeParameter, use_cache=false)
        @test_throws ArgumentError build_solver(p; linear_solver=:blocktridiag,
            equality_treatment=MadNLP.RelaxEquality, use_cache=false)
    end
    # Nearly singular stage pivot on well-conditioned global KKT triggers residual-based sparse fallback
    let R = UnitRange{Int}[],
        L = ContinuousTimeSOFFCExa.SweepLayout(false, 6, 4, 1, 0, 2, 2, 1, 1:0,
            R, R, R, R, 1:0, 1:0, false, R, R, ContinuousTimeSOFFCExa.StateStages()),
        rhs = [1.0, -2.0, 3.0, 0.5, 1.2, 0.91]

        @test_throws ErrorException ContinuousTimeSOFFCExa.BlockTridiagSolver(
            SparseMatrixCSC{Float64,Int32}(sparse(I, 5, 5));
            opt=ContinuousTimeSOFFCExa.BlockTridiagOptions(sweep_layout=L))

        for δ in (1e-10, 1e-12, 1e-14, 0.0)
            A = Matrix(Diagonal([δ, 0.0, 1.0, 1.0, 0.0, 0.0]))
            A[5, 1] = 1.0
            A[5, 2] = 1.0
            A[6, 1] = -1.0
            A[6, 3] = 1.0
            A[6, 4] = 1.0
            csc = SparseMatrixCSC{Float64,Int32}(sparse(A))
            exact = Symmetric(A, :L)
            bt = ContinuousTimeSOFFCExa.BlockTridiagSolver(csc, collect(1:4), collect(5:6), L, 1)
            MadNLP.factorize!(bt)
            x = MadNLP.solve_linear_system!(bt, copy(rhs))
            @test bt.use_fallback
            @test bt.nfallback == 1
            @test norm(exact * x - rhs, Inf) < 1e-14
            @test MadNLP.inertia(bt) == (4, 0, 2)
        end
    end
    # sweep_stats reports inner_fallbacks for :sweeps with :blocktridiag
    let sol = solve(build_soffc(21); linear_solver=:sweeps, sweep_inner=:blocktridiag, tol=1e-8)
        st = sweep_stats(sol.engine)
        @test haskey(st, :inner_fallbacks)
        @test st.inner_fallbacks == 0
    end
end
