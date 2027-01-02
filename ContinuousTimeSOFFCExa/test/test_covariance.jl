@testset "implicit Euler feedback formulations" begin
    scalar = ProblemData(nx=1, nu=1, nw=1, ny=1, N=5, T=4.0,
        x0=[0.0], P0=ones(1,1))
    scalar_problem(form) = SOFFCProblem(scalar, (x,u,t)->[u[1]], (x,u,t)->ones(1,1),
        (x,t)->x, nothing, (x,u,t)->u[1]^2, (x,t)->2x[1]^2; formulation=form)
    plant_problem(form) = SOFFCProblem(plant_data(21), f_plant, G_plant, g_plant,
        H_plant, ell_plant, phi_plant; mass_matrix=M_plant, formulation=form)

    for problem in (scalar_problem, plant_problem)
        ref = qsolve(problem(:cost_to_go))
        @test ref.status == :SOLVE_SUCCEEDED
        direct = problem(:covariance)
        e = Engine(direct)
        g = CTC._guess_from(e, ref)
        @test !CTC._engine_fits(problem(:cost_to_go), e)
        @test feedback_gain_cov(ref).Σ ≈ g.Σ_guess
        model = build_model(e; g...)
        @test e.nvar - e.ncon == e.M * (e.nu + e.nu * e.nx)
        np = e.npx
        lo = model.meta.lvar[e.code.oS+1:e.code.oS+np]
        @test all(==(-Inf), lo)          # Σ is unboxed
        @test all(isinf, model.meta.uvar[e.code.oS+1:e.code.oS+np])
        v = model.meta.x0
        residual = zeros(e.ncon)
        residual!(residual, v, e)
        @test norm(residual, Inf) < 1e-6
        @test CTC.obj_val(v, e) ≈ ref.objective rtol=1e-7
        @test check_derivatives(direct).ok

        for solver in (:mumps, :sweeps)
            # Perturb the gain to exercise optimization as well as reconstruction.
            s = solve(direct; engine=e, guess=ref, L_guess=0.8 .* g.L_guess,
                linear_solver=solver, tol=1e-9, print_level=MadNLP.ERROR)
            @test s.status in (:SOLVE_SUCCEEDED, :SOLVED_TO_ACCEPTABLE_LEVEL)
            @test s.objective ≈ ref.objective rtol=1e-6
            gain_error = sum(axes(s.L, 3)) do k
                delta = s.L[:, :, k] - g.L_guess[:, :, k]
                tr(delta * unpack_P(g.Σ_guess[:, k+1], e.nx) * delta')
            end
            @test gain_error / e.M < 1e-6
            @test isempty(s.S)
            @test size(s.L) == size(g.L_guess)
            @test iszero(s.Σ[:,1])
            @test psd_report(s).ok
            if solver === :sweeps
                sw = e.cache[].solver.kkt.linear_solver
                J = sw.csc[sw.Zc, sw.Zv]
                rhs = randn(MersenneTwister(5), sw.L.n)
                out = zeros(sw.L.n)
                CTC._zsolve!(out, sw, rhs)
                @test J * out[sw.Zv] ≈ rhs[sw.Zc] rtol=1e-9
                CTC._ztsolve!(out, sw, rhs)
                @test J' * out[sw.Zc] ≈ rhs[sw.Zv] rtol=1e-9
            end
        end
    end

    @testset "gain coordinates follow the estimate covariance scale" begin
        p = plant_problem(:covariance)
        e = Engine(p)
        ref = qsolve(plant_problem(:cost_to_go))
        g = CTC._guess_from(e, ref)
        d = [0.125, 4.0]
        set_scales!(e; sS=pack_vech(d * d'))
        model = build_model(e; g...)
        gain_idx = e.code.ou+e.nu+1:e.code.oxd
        @test all(==(-Inf), model.meta.lvar[gain_idx])
        @test all(==(Inf), model.meta.uvar[gain_idx])
        # the gain variables hold -L (public sign: u = ū - L (x̂ - x̄))
        @test model.meta.x0[gain_idx] ≈ vec(.-g.L_guess[:, :, 1] .* d')
        @test CTC.obj_val(model.meta.x0, e) ≈ ref.objective rtol=1e-7
        @test norm(residual_oop(model.meta.x0, e), Inf) < 1e-6
        @test check_derivatives(p; engine=e).ok
        sol = solve(p; guess=ref, autoscale=true, linear_solver=:sweeps, tol=1e-9)
        @test sol.status == :SOLVE_SUCCEEDED
        @test sol.objective ≈ ref.objective rtol=1e-7
        @test psd_report(sol).ok
        ws = warm_state(sol)
        @test ws.x[gain_idx] ≈ vec(.-sol.L[:, :, 1])
        @test ws.sS != ones(e.npx)
        restarted = solve(p; warm=ws, tol=1e-9)
        @test restarted.status == :SOLVE_SUCCEEDED
        @test restarted.objective ≈ sol.objective rtol=1e-7
    end

    # Σ is unboxed and P only on its diagonal. The posterior check must catch
    # indefinite matrices with positive diagonal entries.
    invalid = CTC._psd_scan(hcat(zeros(3), [1.0, 2.0, 1.0]), 2, 1e-8)
    @test !invalid.ok && invalid.at == 2 && invalid.worst ≈ -1.0
    fine_ref = qsolve(build_soffc(101))
    fine = SOFFCProblem(plant_data(101), f_plant, G_plant, g_plant, H_plant,
        ell_plant, phi_plant; mass_matrix=M_plant, formulation=:covariance)
    efine = Engine(fine)
    fine_sol = solve(fine; engine=efine, linear_solver=:sweeps, tol=1e-8)
    @test fine_sol.status == :SOLVE_SUCCEEDED
    @test psd_report(fine_sol).ok
    @test fine_sol.objective ≈ fine_ref.objective rtol=1e-8

    endpoint = plant_data(11; Tmin=1.0, Tmax=3.0, Qf=(x,t)->[t 0; 0 1+x[1]^2])
    free = SOFFCProblem(endpoint, f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant;
        mass_matrix=M_plant, formulation=:covariance)
    efree = Engine(free)
    @test efree.otail == 0
    @test check_derivatives(free; engine=efree).ok

    p = scalar_problem(:covariance)
    @test_throws "Feedback gains are unbounded" solve(p; L_lb=zeros(1,1))
    @test_throws "Feedback gains are unbounded" build_solver(p; L_ub=zeros(1,1))

    # With xdot = u and u = ū - L (x̂ - x̄), the stabilising gain is positive.
    Lctg = feedback_gain_cov(qsolve(scalar_problem(:cost_to_go))).L
    @test all(>(0), Lctg)
    signed = solve(p; linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    @test signed.status in (:SOLVE_SUCCEEDED, :SOLVED_TO_ACCEPTABLE_LEVEL)
    @test all(>(0), signed.L)
    @test signed.L ≈ Lctg rtol=1e-5
end

@testset "Riccati start transfers initial bound multipliers" begin
    d = plant_data(8; x0=nothing, x0_lb=[.35,0.], x0_ub=[1.,0.], x0_guess=[.8,0.])
    problem(formulation) = SOFFCProblem(d, f_plant, G_plant, g_plant, H_plant,
        ell_plant, phi_plant; mass_matrix=M_plant, formulation)
    ref = qsolve(problem(:cost_to_go))
    @test ref.status === :SOLVE_SUCCEEDED
    @test ref.x[1,1] ≈ .35 atol=1e-5
    p = problem(:covariance)
    e = Engine(p)
    ips = build_solver(p; engine=e, guess=ref, warm_start=true)
    @test CTC._can_seed_covariance_duals(e, ref, (; warm_start=true))
    seed = CTC._covariance_dual_seed(e, ips, ref)
    src = warm_state(ref)
    i, j = CTC._initial_columns(e), CTC._initial_columns(ref.engine)
    @test src.zl[first(j)] > 0
    @test seed.zl[i] == src.zl[j]
    @test seed.zu[i] == src.zu[j]
end

@testset "Riccati primal-dual start for covariance solves" begin
    data = plant_data(21)
    G(x, u, t) = reshape([0.0, 1.0 + 0.01 * u[1]], 2, 1)
    problem(; kw...) = SOFFCProblem(data, f_plant, G, g_plant, H_plant,
        ell_plant, phi_plant; mass_matrix=M_plant, kw...)
    ref = qsolve(problem())
    @test ref.status === :SOLVE_SUCCEEDED
    for noise_order in (0, 1)
        p = problem(; formulation=:covariance, noise_order)
        e = Engine(p)
        # Multipliers must be transferred between the two P scales.
        set_scales!(e; sP=fill(0.25, e.npx))
        shift = 1e-5
        sol = solve(p; engine=e, guess=ref, warm_start=true, linear_solver=:sweeps,
            sweep_gain_regularization=shift, tol=1e-8)
        @test sol.status === :SOLVE_SUCCEEDED
        ips = e.cache[].solver
        @test ips.opt.dual_initialized
        MadNLP.set_aug_diagonal!(ips.kkt, ips)
        gain_columns = [((b-1) * e.nnode + j)
                        for b in 1:e.M for j in e.code.ou+e.nu+1:e.code.oxd]
        @test all(==(shift), ips.kkt.reg[gain_columns])
        @test count(!iszero, ips.kkt.reg) == length(gain_columns)
        @test psd_report(sol).ok
        @test !isempty(sol.L) && !isempty(sol.Σ)
        @test noise_order == 0 ? isapprox(sol.objective, ref.objective; rtol=1e-8) :
            sol.objective > ref.objective
    end
    # If a later retry on `ref.engine` fails (e.g. hits max_iter=0) while leaving `ca.last`
    # equal to `ref.stats.solution`, dual seeding must fall back cleanly to primal start
    # rather than throwing inside `warm_state`.
    retry = solve(problem(); engine=ref.engine, guess=ref, max_iter=0, print_level=MadNLP.ERROR)
    @test retry.status !== :SOLVE_SUCCEEDED
    sol_fb = solve(problem(; formulation=:covariance); guess=ref, warm_start=true,
        linear_solver=:sweeps, sweep_gain_regularization=1e-5, tol=1e-8, print_level=MadNLP.ERROR)
    @test sol_fb.status === :SOLVE_SUCCEEDED
end
