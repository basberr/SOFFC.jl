module ExaConstraintsTests
using Test, ContinuousTimeSOFFC
import ContinuousTimeSOFFCExa

@testset "Exa state constraints" begin
    @test_throws ArgumentError ExaBackend(chance_path=false)
    @test_throws ArgumentError ExaBackend(chance_terminal=true)
    args = (; dim=(; N=5, nx=1, nu=1, ny=1, nw=1), T=1.0, x0=[0.0],
        dynamics=(x,u,t,p) -> ([u[1]], [0.1;;]),
        costs=(x,u,t,p) -> (u[1]^2, 0.0),
        outputs=(x,t,p) -> (x, [0.2;;]), par=(; center=2.0, radius=1.0))
    prob = build_problem(; args...,
        path=(x,t,p) -> x[1]^2 - (0.25 + 8*(t-0.5)^2)^2, path_max=0.0,
        terminal=(x,t,p) -> (x[1]-p.center)^2, term_max=p -> p.radius^2)
    free = build_problem(; args..., T_min=0.5, T_max=3.0, xf=[1.0],
        terminal=(x,t,p) -> x[1]^2 + t*p.T, term_max=5.0)

    @testset "Nominal $method" for method in (:full_kkt, :reduced_kkt)
        b = ExaBackend(; method)
        # For this linear system with additive noise the mean minimizes
        # control effort on either side of the active midpoint constraint.
        deter = build_det(prob, b)
        for q in (deter, build_sooc(prob, b), build_soffc(prob, b))
            solve!(q; init=1.0, print_iter=false, tol=1e-8)
            @test is_solved(q)
            @test q.cost ≈ 1.25 atol=1e-4
            @test vec(q.sol.x) ≈ [0.0, 0.125, 0.25, 0.625, 1.0] atol=1e-4
        end
        set_par!(prob; radius=1.25)
        solve!(deter; iterative=true, print_iter=false)
        @test is_solved(deter)
        @test deter.sol.x[1,end] ≈ 0.75 atol=1e-4
        set_par!(prob; radius=1.0)

        bad = build_problem(; args..., path=(x,t,p) -> x[1], path_min=0.1)
        @test_throws ArgumentError solve!(build_det(bad, b); init=1.0, print_iter=false)

        q = build_det(free, b)
        solve!(q; init=1.0, print_iter=false)
        @test is_solved(q)
        @test q.sol.T ≈ 2.0 atol=1e-4
    end

    noisy = (; args..., dim=(; args.dim..., N=6), P0=[0.04;;], par=(; κ=1.0),
        dynamics=(x,u,t,p) -> ([u[1]], [0.0;;]), costs=(x,u,t,p) -> ((u[1]-2)^2, 0.0),
        outputs=(x,t,p) -> (x, [10.0;;]))
    constraints = (; path=(x,t,p) -> x[1]^2, path_max=1.0,
        terminal=(x,t,p) -> x[1], term_min=-1.0, term_max=1.0)
    @testset "Chance $method" for method in (:full_kkt, :reduced_kkt)
        b = ExaBackend(; method)
        for mode in (false, :path, :terminal, true)
            stochastic = build_problem(; noisy..., constraints...,
                chance_path=mode === true || mode === :path,
                chance_terminal=mode === true || mode === :terminal)
            q = build_soffc(stochastic, b)
            solve!(q; init=0.5, print_iter=false, tol=1e-8)
            @test is_solved(q)
            x = q.sol.x[1,end]
            if mode === false
                @test x ≈ 1.0 atol=1e-4
            else
                σ = sqrt(q.sol.p[1,end] + q.sol.σ[1,end])
                @test q.chance.violation <= 1e-5
                @test (mode === :path ? x^2 + 2*x*σ : x + σ) ≈ 1.0 atol=1e-4
            end
            if mode === true
                set_par!(stochastic; κ=0.0)
                solve!(q; init=0.5, print_iter=false, tol=1e-8)
                @test is_solved(q)
                @test isnothing(q.chance)
                @test q.sol.x[1,end] ≈ 1.0 atol=1e-4
            end
        end
        # Open-loop state constraints use P. Controls retain their nominal limits.
        for event in ((; x_max=[1.0], chance_bounds=true),
                      (; path=constraints.path, path_max=1.0, chance_path=true),
                      (; terminal=constraints.terminal, term_max=1.0, chance_terminal=true))
            open = build_problem(; noisy..., event..., u_min=[-1.0], u_max=[1.5])
            q = build_sooc(open, b)
            solve!(q; init=0.5, print_iter=false, tol=1e-8)
            @test is_solved(q)
            @test q.sol.x[1,end] ≈ (open.chance_path ? sqrt(1.04)-0.2 : 0.8) atol=1e-4
        end

        # At a fixed initial state with P0=0, an active inequality is feasible.
        # The same mean with positive variance violates the initial margin.
        initial = (; args..., costs=(x,u,t,p) -> ((u[1]-1)^2, 0.0),
            path=(x,t,p) -> x[1], path_min=0.0, chance_path=true)
        q = build_sooc(build_problem(; initial..., P0=[0.0;;]), b)
        solve!(q; init=0.9, print_iter=false)
        @test is_solved(q)
        @test q.sol.x[1,end] ≈ 1.0 atol=1e-4
        bad = build_sooc(build_problem(; initial..., P0=[0.04;;]), b)
        @test_throws ArgumentError solve!(bad; init=0.9, print_iter=false)

        # A half-line becomes a single scalar event with its own quantile.
        # Its probability and the separate terminal margin must stay distinct.
        half = InRegion((x,t,p) -> x[1], Interval(-Inf,1); probability=0.95)
        mixed = build_problem(; noisy..., terminal=constraints.terminal, term_max=1.0,
            chance_terminal=true, target=half)
        q = build_soffc(mixed, b)
        solve!(q; init=0.5, print_iter=false, tol=1e-8)
        @test is_solved(q)
        σ = sqrt(q.sol.p[1,end] + q.sol.σ[1,end])
        @test q.sol.x[1,end] + 1.64485363*σ ≈ 1.0 atol=1e-4
        @test length(q.chance.margins) == 2

        target = InRegion((x,t,p) -> x[1], Interval(-1,1); probability=0.95)
        prob = build_problem(; noisy..., constraints..., chance_path=true, chance_terminal=true,
            x_max=[2.0], chance_bounds=true, target)
        for build in (build_det, build_sooc, build_soffc)
            q = build(prob, b)
            solve!(q; init=0.5, print_iter=false, tol=1e-8)
            @test is_solved(q)
            @test q.sol.x[1,end] ≈ (build === build_det ? 1.0 : 1-1.64485*0.2) atol=2e-4
            if build === build_soffc
                @test last(q.chance.history).hit ≈ 0.95 atol=1e-5
            end
        end
    end
end
end
