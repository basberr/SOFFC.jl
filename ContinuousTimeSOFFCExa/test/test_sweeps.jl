# linear_solver = :sweeps (src/sweeps*.jl): P and S eliminated by Lyapunov sweeps,
# projected PCG on the exact KKT.  The Newton steps are exact, so with MadNLP's own
# regularisation rule (`sweep_reduced_regularization = false`) the iterates must be
# those of a direct solver: same iteration count, same objective to rounding.  The
# default regularises in the reduced space, a different (valid) regularisation, so
# there only the optimum is compared.

const MADNLP_RULE = (; sweep_reduced_regularization=false)

solve_with(prob, ls; kw...) = solve(prob; linear_solver=ls, max_iter=200, tol=1e-8,
    print_level=MadNLP.ERROR, kw...)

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

    # inertia-free: no inertia needed; its dual regularisation is turned off for
    # :sweeps (otherwise the direct fallback at every factorisation), unless set explicitly
    ifree = (; inertia_correction_method=MadNLP.InertiaFree)
    sf = solve_with(mk(), :sweeps; max_iter=300, ifree...)
    @test sf.status == :SOLVE_SUCCEEDED
    @test isapprox(sf.objective, ref.objective; rtol=1e-6)
    @test sf.engine.cache[].solver.opt.jacobian_regularization_value == 0.0
    sfs = sweep_stats(sf.engine)
    @test sfs.fallbacks == 0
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
    for q in Sv.cdp; K.nzval[q] = -1e-3; end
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

@testset "sweeps: det and guards" begin
    # nothing to sweep without P: the deterministic KKT goes to a direct solver
    # (MA97 when HSL is licensed, MUMPS otherwise)
    sol = solve_with(build_det(21), :sweeps)
    @test sol.status == :SOLVE_SUCCEEDED
    @test sweep_stats(sol.engine) === nothing
    # MadNLP's row scaling would break the Lyapunov form: warn and override to false
    sol_ns = @test_logs (:warn, r"nlp_scaling = false") solve_with(build_soffc(21), :sweeps; nlp_scaling=true)
    @test sol_ns.status == :SOLVE_SUCCEEDED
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
            x = deepcopy(ips.d); MadNLP.full(x) .= randn(rng, length(MadNLP.full(x)))
            w0 = randn(rng, length(MadNLP.full(x)))
            # the KKT type with its linear solver left free: MadNLP's method only
            Tg = Tuple{typeof(x),MadNLP.SparseKKTSystem{typeof(kkt).parameters[1:4]...},
                typeof(x),Float64,Float64}
            for (a, b) in ((1.0, 0.0), (-1.0, 1.0), (0.5, 2.0))
                w1 = deepcopy(x); MadNLP.full(w1) .= w0
                w2 = deepcopy(x); MadNLP.full(w2) .= w0
                MadNLP.mul!(w1, kkt, x, a, b)                     # threaded
                invoke(MadNLP.mul!, Tg, w2, kkt, x, a, b)         # MadNLP's generic
                @test isapprox(MadNLP.full(w1), MadNLP.full(w2); rtol=1e-13)
            end
            @test kkt.linear_solver.kmul isa ContinuousTimeSOFFCExa._KMul
        end
    end
end
