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

    @testset "Det with :sweeps and :blocktridiag Float32 guards" begin
        det = build_det(21)
        sol64 = solve(det; linear_solver=:sweeps, tol=1e-8, print_level=MadNLP.ERROR)
        sol32 = solve(det; eltype=Float32, linear_solver=:sweeps, tol=1e-4, print_level=MadNLP.ERROR)
        @test sol32.status in (:SOLVE_SUCCEEDED, :SOLVED_TO_ACCEPTABLE_LEVEL)
        @test isapprox(sol32.objective, sol64.objective; rtol=1e-3)
        @test_throws ArgumentError solve(det; eltype=Float32, linear_solver=:blocktridiag,
            print_level=MadNLP.ERROR)
        soffc = build_soffc(21)
        @test_throws ArgumentError solve(soffc; eltype=Float32, linear_solver=:sweeps,
            sweep_inner=:blocktridiag, print_level=MadNLP.ERROR)
        # Reused NodeCode / Engine precision mismatch must be rejected
        cd64 = build_node_code(det; eltype=Float64)
        @test_throws ArgumentError Engine(det; code=cd64, eltype=Float32)
        e64 = Engine(det; code=cd64, eltype=Float64)
        @test_throws ArgumentError solve(det; engine=e64, eltype=Float32, print_level=MadNLP.ERROR)
        @test_throws ArgumentError build_solver(det; engine=e64, eltype=Float32, print_level=MadNLP.ERROR)
        # Explicit gain_start = :recursion on Float32 covariance must be rejected
        cov1 = SOFFCProblem(plant_data(21), f_plant, (x, u, t) -> reshape([0.0, 1.0 + 0.01 * u[1]], 2, 1),
            g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant,
            formulation=:covariance, noise_order=1)
        @test_throws ArgumentError solve(cov1; eltype=Float32, linear_solver=:mumps,
            gain_start=:recursion, print_level=MadNLP.ERROR)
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
