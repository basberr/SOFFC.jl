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
        terminal=(xf,T,p) -> (xf[1]-p.center)^2, terminal_max=p -> p.radius^2)
    free = build_problem(; args..., T_min=0.5, T_max=3.0, xf=[1.0],
        terminal=(xf,T,p) -> xf[1]^2 + T*p.T, terminal_max=5.0)

    @testset "Nominal $method" for method in (:full_kkt, :reduced_kkt)
        b = ExaBackend(; method)
        # For this linear system with additive noise the mean minimizes
        # control effort on either side of the active midpoint constraint.
        deter = build_det(prob, b)
        soffc = build_soffc(prob, b)
        for q in (deter, build_sooc(prob, b), soffc)
            solve!(q; init=1.0, print_iter=false, tol=1e-8)
            @test is_solved(q)
            @test q.cost ≈ 1.25 atol=1e-4
            @test vec(q.sol.x) ≈ [0.0, 0.125, 0.25, 0.625, 1.0] atol=1e-4
        end
        # :auto keeps the inequality slacks local to the time blocks.
        exa = ContinuousTimeSOFFCExa
        engine = soffc.engine.engine
        ls = engine.cache[].solver.kkt.linear_solver
        chain = method === :full_kkt ? ls.inner : ls.base
        @test chain isa exa.ChainSolver
        @test length(chain.stages) == args.dim.N - 1
        @test chain.nfallback == 0
        if method === :full_kkt
            @test exa.sweep_stats(engine).direct_factorizations == 0
        end

        # A scalar path equality fixes each state. The fixed initial row is
        # checked at construction and has no multiplier in the KKT system.
        linear_solver = method === :full_kkt ? :sweeps : :blocktridiag
        structured = ExaBackend(; method, linear_solver)
        follow = build_problem(; args..., path=(x,t,p) -> x[1] - t)
        q = build_sooc(follow, structured)
        solve!(q; init=0.5, print_iter=false, tol=1e-8)
        @test is_solved(q)
        @test vec(q.sol.x) ≈ collect(0.:0.25:1.) atol=1e-6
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
        terminal=(xf,T,p) -> xf[1], terminal_min=-1.0, terminal_max=1.0)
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
                      (; terminal=constraints.terminal, terminal_max=1.0, chance_terminal=true))
            open = build_problem(; noisy..., event..., u_min=[-1.0], u_max=[1.5])
            q = build_sooc(open, b)
            solve!(q; init=0.5, print_iter=false, tol=1e-8)
            @test is_solved(q)
            @test q.sol.x[1,end] ≈ (open.chance_path ? sqrt(1.04)-0.2 : 0.8) atol=1e-4
        end

        # Direct backend events use the same open-loop covariance.
        direct = ExaBackend(b; chance_bounds=0.95)
        open = build_problem(; noisy..., x_max=[1.0])
        q = build_sooc(open, direct)
        solve!(q; init=0.5, print_iter=false, tol=1e-8)
        @test is_solved(q)
        @test q.sol.x[1,end] ≈ 1 - 1.64485363*0.2 atol=1e-4
        duplicate = build_problem(; noisy..., x_max=[1.0], chance_bounds=true)
        @test_throws ArgumentError build_sooc(duplicate, direct)
        @test_throws ArgumentError build_soffc(duplicate, direct)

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
        mixed = build_problem(; noisy..., terminal=constraints.terminal, terminal_max=1.0,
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

@testset "Planar feedback targets" begin
    for shape in (Disk((0,0),1), Rectangle((-1,-1),(1,1)))
        prob = build_problem(; dim=(;N=7,nx=2,nu=2,nw=2,ny=2), T=1., x0=zeros(2),
            P0=0.04*eye(2), dynamics=(x,u,t,p) -> (u, 0.1*eye(2)),
            outputs=(x,t,p) -> (x, 0.3*eye(2)),
            costs=(x,u,t,p) -> (sum(abs2,u), 5*(x[1]-1.5)^2 + x[2]^2),
            target=InRegion((x,t,p)->x, shape; probability=0.95))
        jump, exa = map((JuMPBackend(), ExaBackend())) do backend
            q = build_soffc(prob, backend)
            solve!(q; init=[0.6,0.0], print_iter=false, tol=1e-8)
            @test is_solved(q)
            V = q.sol.p[:,end] + q.sol.σ[:,end]
            @test ContinuousTimeSOFFC._target_mass(shape, q.sol.x[:,end]..., V...) ≈ 0.95 atol=1e-5
            q
        end
        @test jump.cost ≈ exa.cost atol=1e-5
    end
end

@testset "JuMP and full KKT optimize the same feedback" begin
    prob = build_problem(;dim=(;N=11,nx=1,nw=1,ny=1,nu=1), x0=[0.0], P0=[0.03;;], T=1.,
        dynamics=(x,u,t,p) -> ([u[1]-0.25x[1]], [0.25+0.04x[1]+0.03u[1];;]),
        outputs=(x,t,p) -> (x, [0.2+0.02x[1];;]),
        costs=(x,u,t,p) -> (u[1]^2+0.2x[1]^2+0.2x[1]*u[1], 6*(x[1]-1.6)^2),
        terminal=(xf,T,p) -> xf[1]^2, terminal_max=1., chance_terminal=true)
    @test_throws ArgumentError build_soffc(prob, ExaBackend(formulation=:cost_to_go))
    for order in (0, 1)
        jump, exa = map((JuMPBackend, ExaBackend)) do backend
            q = build_soffc(prob, backend(noise_order=order, cross_terms=true))
            @test q.formulation === :covariance
            solve!(q; init=0.6, tol=1e-8, print_iter=false)
            @test is_solved(q)
            @test only(q.lqg.L[end]) > 6.1  # terminal risk changes the regulator
            q
        end
        @test jump.cost ≈ exa.cost rtol=1e-6
        @test jump.sol.x ≈ exa.sol.x atol=1e-5
        @test jump.sol.u ≈ exa.sol.u atol=1e-5
        @test jump.sol.p ≈ exa.sol.p atol=1e-6
        @test jump.sol.σ ≈ exa.sol.σ atol=1e-6
        @test jump.sol.L ≈ exa.sol.L rtol=1e-4
        @test stack(jump.lqg.K) ≈ stack(exa.lqg.K) rtol=1e-5
    end
end
end
