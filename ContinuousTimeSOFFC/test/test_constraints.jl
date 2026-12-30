using Test, ContinuousTimeSOFFC
import JuMP

@testset "Nominal state constraints" begin
    args = (; dim=(; N=3, nx=1, nu=1, ny=1, nw=1), T=1.0, x0=[0.0],
        dynamics=(x,u,t,p) -> ([u[1]], [0.1;;]),
        costs=(x,u,t,p) -> (u[1]^2, 0.0),
        outputs=(x,t,p) -> (x, [0.2;;]), par=(; center=2.0, radius=1.0))
    path(x,t,p) = x[1]^2 - (0.25 + 4*(t-0.5)^2)^2
    terminal(x,t,p) = (x[1] - p.center)^2
    target = (; terminal, term_max=p -> p.radius^2)
    backend = JuMPBackend(discretization=:euler)

    @testset "Active terminal and interior rows" begin
        final = build_problem(; args..., target...)
        alone = build_det(final, backend)
        solve!(alone; init=1.0, print_iter=false)
        @test is_solved(alone)
        @test alone.sol.x[:] ≈ [0.0, 0.5, 1.0] atol=1e-5
        @test JuMP.objective_value(alone.mod) ≈ 1.0 atol=1e-5

        prob = build_problem(; args..., target..., path, path_max=0.0)
        for build in (build_det, build_sooc, build_soffc)
            form = build(prob, backend)
            solve!(form; init=1.0, print_iter=false)
            @test is_solved(form)
            @test form.sol.x[:] ≈ [0.0, 0.25, 1.0] atol=1e-5
            @test JuMP.objective_value(form.mod) ≈ 1.25 atol=1e-5
        end
    end
    @testset "Validation and updates" begin
        for bad in ((; path), (; term_min=1.0), (; path, path_max=Inf),
                    (; path, path_min=2.0, path_max=1.0), (; path, path_max=NaN),
                    (; path, path_min=Float64[]), (; terminal, term_max=[1.0;;]),
                    (; path=(x,u,t,p) -> x[1], path_max=1.0),
                    (; terminal=(x,t,p) -> Inf, term_min=0.0),
                    (; terminal=(x,t,p) -> [x[1];;], term_min=0.0))
            @test_throws ArgumentError build_problem(; args..., bad...)
        end
        @test_throws DimensionMismatch build_problem(; args..., path, path_max=[1.0, 2.0])
        @test_throws DimensionMismatch build_problem(; args..., terminal, term_min=0.0, term_max=[1.0, 2.0])
        prob = build_problem(; args..., terminal,
            term_max=p -> p.radius > 0 ? [p.radius^2] : [1.0, 2.0])
        @test prob.term_min == [-Inf]
        @test_throws ArgumentError prob.term_max[1] = 2.0
        @test_throws DimensionMismatch set_par!(prob; radius=-1.0)
        @test prob.par.radius == 1 && prob.term_max == [1.0]

        form = build_det(prob, backend)
        solve!(form; init=1.0, print_iter=false)
        xvars = form.mod[:x]
        set_par!(form; center=2.25)
        solve!(form; print_iter=false)
        @test is_solved(form) && form.mod[:x] === xvars
        @test form.sol.x[1,end] ≈ 1.25 atol=1e-5
        set_par!(prob; radius=0.75)
        solve!(form; print_iter=false)
        @test is_solved(form) && form.mod[:x] !== xvars
        @test form.sol.x[1,end] ≈ 1.5 atol=1e-5
        fresh = build_det(prob, backend)
        solve!(fresh; init=1.0, print_iter=false)
        @test fresh.sol.x ≈ form.sol.x atol=1e-5
    end

    @testset "Mixed bounds and fixed rows" begin
        # The equality at the fixed initial state must be checked, then omitted.
        prob = build_problem(; args..., path=(x,t,p) -> [x[1] - t, x[1]^2 + p.center],
            path_min=[0.0, 1.0], path_max=[0.0, 3.5],
            terminal=(x,t,p) -> 0.1 + 0.2, term_min=0.3, term_max=0.3)
        form = build_det(prob, backend)
        solve!(form; init=1.0, print_iter=false)
        @test is_solved(form)
        @test form.sol.x[:] ≈ [0.0, 0.5, 1.0] atol=1e-5
        set_par!(prob; center=0.5)
        @test_throws ArgumentError solve!(form; print_iter=false)

        # Only the first coordinate is fixed at the terminal node.
        mass(x,u,t,p) = ([u[1], u[1]], [0.1; 0.0;;], [2.0 0.0; 0.0 1.0])
        mixed = build_problem(; dim=(; N=5, nx=2, nu=1, nw=1), T=1.0,
            dynamics=mass, costs=args.costs, x0=zeros(2), xf=[0.5, NaN],
            terminal=(x,t,p) -> [x[1]^2, x[2]^2], term_min=[0.25, 0.5], term_max=[0.25, Inf])
        q = build_det(mixed, JuMPBackend(helper_path=:oracle))
        solve!(q; init=1.0, print_iter=false)
        @test is_solved(q)
        @test q.sol.x[:,end] ≈ [0.5, 1.0] atol=1e-5
    end

    @testset "Free horizon and solver grids" begin
        # The fixed final state leaves a decision through both t and p.T.
        prob = build_problem(; args..., T_min=0.5, T_max=3.0, xf=[1.0],
            terminal=(x,t,p) -> x[1]^2 + t * p.T, term_max=5.0)
        for helper_path in (:tracing, :oracle)
            form = build_det(prob, JuMPBackend(; helper_path, discretization=:trapz))
            solve!(form; init=1.0, print_iter=false)
            @test is_solved(form)
            @test form.sol.T ≈ 2.0 atol=1e-5
        end
        @test_throws ArgumentError build_det(prob, ExaBackend())
        @test_throws ArgumentError solve!(build_det(prob), ExaBackend())

        grid = build_problem(; args..., dim=(; args.dim..., Nmeshes=2, Nnodes=2),
            path=(x,t,p) -> x[1] - t^2, path_max=0.0, target...)
        q = build_det(grid, JuMPBackend(discretization=:gausslegendre))
        solve!(q; init=1.0, print_iter=false)
        @test is_solved(q)
        @test length(q.sol.t) > grid.dim.N
        @test all(q.sol.x[:] .<= q.sol.t.^2 .+ 1e-6)
    end
end
