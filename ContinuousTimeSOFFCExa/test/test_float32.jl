@testset "Float32 roundoff near rank deficiency" begin
    ct = ContinuousTimeSOFFCExa
    v = Float32[1,3] ./ 64
    D,piv,_ = LinearAlgebra.LAPACK.sytrf!('L',v*v')
    @test ct._bk_inertia(D,piv) == (1,1,0)
    # A resolved negative pivot must still be counted, even near a large barrier.
    D,piv,_ = LinearAlgebra.LAPACK.sytrf!('L',Float32[1e9 0; 0 -1e-5])
    @test ct._bk_inertia(D,piv) == (1,0,1)

    a = Float32[1,-1]
    for scale in (1f0,1f-6)
        P = scale .* Float32[1 1; 1 prevfloat(1f0)]
        @test ct.Midpoint.projected_variance(a,P*a,P) == 0
        P[2,2] = 0.99f0*scale
        @test isnan(ct.Midpoint.projected_variance(a,P*a,P))
    end
end

# Float32 support: AST literal conversion, Engine{Float32}, :mumps & :sweeps in Float32,
# and mixed-precision warm starts (Float32 -> WarmState -> Float64 polish).

@testset "Float32 solves and mixed-precision warm start" begin
    @testset "Det, SOOC, SOFFC with :mumps" begin
        for (name, prob) in [("det", build_det(21)), ("sooc", build_sooc(21)), ("soffc", build_soffc(21))]
            sol64 = solve(prob; linear_solver=:mumps, tol=1e-8, print_level=MadNLP.ERROR)
            sol32 = solve(prob; eltype=Float32, linear_solver=:mumps, tol=1e-4, print_level=MadNLP.ERROR)
            @test ContinuousTimeSOFFCExa._eltype(sol32.engine) === Float32
            @test sol32.status in (:SOLVE_SUCCEEDED, :SOLVED_TO_ACCEPTABLE_LEVEL)
            @test isapprox(sol32.objective, sol64.objective; rtol=1e-3)
        end
    end

    @testset "SOFFC with :sweeps in Float32" begin
        prob = build_soffc(21)
        sol64 = solve(prob; linear_solver=:sweeps, tol=1e-8, print_level=MadNLP.ERROR)
        sol32 = solve(prob; eltype=Float32, linear_solver=:sweeps, tol=1e-4, print_level=MadNLP.ERROR)
        @test sol32.status in (:SOLVE_SUCCEEDED, :SOLVED_TO_ACCEPTABLE_LEVEL)
        @test isapprox(sol32.objective, sol64.objective; rtol=1e-3)
        st = sweep_stats(sol32.engine)
        @test st !== nothing
        @test st.fallbacks == 0
    end

    @testset "Float32 block factorizations and initialization" begin
        det = build_det(21)
        sol64 = solve(det; linear_solver=:sweeps, tol=1e-8, print_level=MadNLP.ERROR)
        sol32 = solve(det; eltype=Float32, linear_solver=:sweeps, tol=1e-4, print_level=MadNLP.ERROR)
        @test sol32.status in (:SOLVE_SUCCEEDED, :SOLVED_TO_ACCEPTABLE_LEVEL)
        @test isapprox(sol32.objective, sol64.objective; rtol=1e-3)
        block = solve(det; eltype=Float32, linear_solver=:blocktridiag)
        @test block.status === :SOLVE_SUCCEEDED
        @test block.objective ≈ sol64.objective rtol=1e-3
        soffc = build_soffc(21)
        swept = solve(soffc; eltype=Float32, linear_solver=:sweeps, sweep_inner=:blocktridiag)
        @test swept.status === :SOLVE_SUCCEEDED
        @test sweep_stats(swept.engine).fallbacks == 0
        # Reused NodeCode / Engine precision mismatch must be rejected
        cd64 = build_node_code(det; eltype=Float64)
        @test_throws ArgumentError Engine(det; code=cd64, eltype=Float32)
        e64 = Engine(det; code=cd64, eltype=Float64)
        @test_throws ArgumentError solve(det; engine=e64, eltype=Float32, print_level=MadNLP.ERROR)
        @test_throws ArgumentError build_solver(det; engine=e64, eltype=Float32, print_level=MadNLP.ERROR)
        # The gain recursion initializes the single-precision model on the host.
        cov1 = SOFFCProblem(plant_data(21), f_plant, (x, u, t) -> reshape([0.0, 1.0 + 0.01 * u[1]], 2, 1),
            g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant,
            formulation=:covariance, noise_order=1)
        started = solve(cov1; eltype=Float32, linear_solver=:mumps, gain_start=:recursion)
        @test started.status === :SOLVE_SUCCEEDED
    end

    @testset "SOFFC with autoscale=true in Float32" begin
        prob = build_soffc(21)
        sol64 = solve(prob; linear_solver=:mumps, tol=1e-8, print_level=MadNLP.ERROR)
        for ls in (:mumps, :sweeps)
            sol32 = solve(prob; eltype=Float32, autoscale=true, linear_solver=ls,
                max_iter=200, print_level=MadNLP.ERROR)
            @test sol32.status === :SOLVE_SUCCEEDED
            @test any(!=(1.0), scales_P(sol32.engine))
            @test isapprox(sol32.objective, sol64.objective; rtol=1e-3)
        end
    end

    @testset "Mixed-precision warm start (Float32 -> Float64 :sweeps polish)" begin
        prob = build_soffc(21)
        sol32 = solve(prob; eltype=Float32, linear_solver=:sweeps, tol=1e-4, print_level=MadNLP.ERROR)
        ws32 = warm_state(sol32)
        sol64_pol = solve(prob; warm=ws32, linear_solver=:sweeps, tol=1e-8, print_level=MadNLP.ERROR)
        sol64_ref = solve(prob; linear_solver=:sweeps, tol=1e-8, print_level=MadNLP.ERROR)
        @test sol64_pol.status == :SOLVE_SUCCEEDED
        @test sol64_pol.iter < sol64_ref.iter
        @test isapprox(sol64_pol.objective, sol64_ref.objective; rtol=1e-8)
    end
end

@testset "Float32 reduced KKT" begin
    ct = ContinuousTimeSOFFCExa
    method = :reduced_kkt
    cov = SOFFCProblem(plant_data(11),f_plant,(x,u,t)->reshape([0.,1.0+.01u[1]],2,1),
        g_plant,H_plant,ell_plant,phi_plant;mass_matrix=M_plant,noise_order=1)
    free = SOFFCProblem(plant_data(11;Tmin=1.,Tmax=3.),f_plant,G_plant,g_plant,H_plant,
        ell_plant,phi_plant;mass_matrix=M_plant)
    for (p,opts) in ((build_det(11),(;)), (build_sooc(11),(;)), (build_soffc(11),(;)),
                     (build_soffc(11),(;hessian=:exact)), (free,(;)),
                     (cov,(;gain_policy=:eliminated)), (cov,(;gain_policy=:explicit)))
        ref = solve(p;method,opts...)
        sol = solve(p;method,eltype=Float32,opts...)
        @test sol.status in (:SOLVE_SUCCEEDED,:SOLVED_TO_ACCEPTABLE_LEVEL)
        @test sol.objective ≈ ref.objective rtol=1e-3
        @test eltype(sol.stats.solution) === Float32
        ca = sol.engine.cache[]
        @test ca.solver.kkt.linear_solver isa MadNLP.AbstractLinearSolver{Float32}
        if ca.a.w !== nothing
            @test eltype(first(ca.a.w.r.P)) === Float32
            @test eltype(first(ca.a.w.grads)) === Float32
            @test sol.P ≈ ref.P rtol=2e-3
        end
        @test_throws ArgumentError solve(p;method,engine=sol.engine,eltype=Float64)
    end
    # Constant coefficients give the exact Hessian an empty local block.
    d = ProblemData(;nx=1,nu=1,nw=1,N=12,T=2.,x0=[0.],P0=fill(0.1,1,1))
    q = SOOCProblem(d,(x,u,t)->[u[1]],(x,u,t)->fill(0.5,1,1),
        (x,u,t)->x[1]^2,(x,t)->2x[1]^2;l_mean=(x,u,t)->u[1]^2)
    constant = solve(q;method,eltype=Float32)
    @test constant.status === :SOLVE_SUCCEEDED
    @test constant.objective ≈ 1.9 rtol=1e-4

    p = build_soffc(11)
    sol = solve(p;method,eltype=Float32,linear_solver=:mumps)
    @test resolve!(sol.engine).objective ≈ sol.objective rtol=1e-4
    polished = solve(p;method,warm=warm_state(sol))
    @test polished.status === :SOLVE_SUCCEEDED
    @test eltype(polished.stats.solution) === Float64
    @test_throws ArgumentError Engine(p;method,eltype=Float16)
    @test_throws "eval_on=:host or :auto" Engine(p;method,eval_on=:device)
    @test_throws "codegen=:auto or :rgf" Engine(p;method,codegen=:eval)
end

@testset "Float32 chance constraints" begin
    p = ChanceExperiment.integrator(21)
    target = InRegion(ChanceExperiment.terminal,Interval(-Inf,0.))
    for (method,linear_solver) in ((:reduced_kkt,:auto),(:full_kkt,:mumps),(:full_kkt,:sweeps))
        result = solve_chance(p;method,linear_solver,eltype=Float32,
            chance_terminal=target,terminal_probability=.95)
        @test result.status === :SOLVE_SUCCEEDED
        @test result.violation <= 1e-4
        @test eltype(result.solution.stats.solution) === Float32
        @test result.objective ≈ ChanceExperiment.reference().J rtol=0.02
    end
end
