@testset "Initial means and coupled endpoints" begin
    args = (; dim=(;N=4, nx=1, nu=1, nw=1, ny=1), T=1.0, par=(; target=1.2),
        dynamics=(x,u,t,p) -> ([u[1]], [0.1;;]),
        outputs=(x,t,p) -> (x, [0.25;;]),
        costs=(x,u,t,p) -> ((u[1]-1)^2, (x[1]-p.target)^2))
    periodic(x0,xf,T,p) = xf - x0
    @test_throws ArgumentError build_problem(; args..., boundary_min=0.0)
    @test_throws DimensionMismatch build_problem(; args..., boundary=periodic, boundary_max=zeros(2))

    # For x' = u, periodicity forces zero average control despite the preference for u = 1.
    @testset "$backend" for backend in (JuMPBackend(discretization=:euler_implicit),
            ExaBackend(method=:full_kkt), ExaBackend(method=:reduced_kkt))
        prob = build_problem(; args..., x0=[NaN], boundary=periodic)
        @test prob.boundary_min == prob.boundary_max == [0.0]
        deter = build_det(prob, backend)
        soffc = build_soffc(prob, backend)
        for q in (deter, build_sooc(prob, backend), soffc)
            solve!(q; init=0.25, print_iter=false, tol=1e-8)
            @test is_solved(q)
            @test q.sol.x[1,1] ≈ q.sol.x[1,end] atol=1e-5
            @test q.sol.x[1,end] ≈ 1.2 atol=1e-5
        end
        if backend isa ExaBackend && backend.method === :full_kkt
            stats = ContinuousTimeSOFFCExa.sweep_stats(soffc.engine.engine)
            @test stats.solves > 0
            @test stats.direct_factorizations == stats.inner_fallbacks == 0
        end
        set_par!(prob; target=1.5)
        solve!(deter; iterative=true, print_iter=false)
        @test is_solved(deter)
        @test deter.sol.x[1,1] ≈ 1.5 atol=1e-4

        box = build_problem(; args..., x0_min=[0.1], x0_max=[1.0],
            costs=(x,u,t,p) -> (u[1]^2, (x[1]-p.target)^2),
            path=(x,t,p) -> x[1]-t, path_max=0.6)
        d = build_det(box, backend)
        solve!(d; init=0.25, print_iter=false, tol=1e-8)
        @test is_solved(d)
        @test d.sol.x[1,1] ≈ 0.6 atol=1e-5

        # With positive periodic endpoints, x0*xf = T² gives x0 = xf = T.
        clock = build_problem(; args..., T_min=0.5, T_max=2.0, x0_min=[0.1],
            costs=(x,u,t,p) -> (u[1]^2, (x[1]-p.target)^2),
            boundary=(x0,xf,T,p) -> [xf[1]-x0[1], x0[1]*xf[1]-T*p.T])
        structured = backend isa JuMPBackend ? backend : ExaBackend(; method=backend.method,
            linear_solver=backend.method === :full_kkt ? :sweeps : :blocktridiag)
        d = build_det(clock, structured)
        solve!(d; init=0.5, print_iter=false, tol=1e-8)
        @test is_solved(d)
        @test d.sol.T ≈ 1.2 atol=1e-5
        @test d.sol.x[1,1] ≈ d.sol.x[1,end] atol=1e-5

        # Periodicity turns the inequality into x0² ≤ 0.64. Its slack shifts
        # the dual rows, including those for the covariance equations.
        limited = build_problem(; args..., path=(x,t,p) -> x[1]-t, path_max=0.95,
            boundary=(x0,xf,T,p) -> [xf[1]-x0[1], x0[1]*xf[1]],
            boundary_min=[0.,-Inf], boundary_max=[0.,0.64])
        q = build_sooc(limited, structured)
        solve!(q; init=0.25, print_iter=false, tol=1e-8)
        @test is_solved(q)
        @test q.sol.x[1,1] ≈ 0.8 atol=1e-5
        @test q.sol.x[1,end] ≈ 0.8 atol=1e-5
    end

    # Mix a periodic equality and a nominal inequality with chance slacks.
    # The free initial mean also enters the projected initial variance.
    prob = build_problem(; args..., dim=(; args.dim..., N=8), x0_min=[0.1],
        P0=[0.01;;], boundary=periodic, terminal=(xf,T,p) -> xf[1], terminal_min=0.1,
        path=(x,t,p) -> x[1]^2, path_max=1.0, chance_path=true,
        costs=(x,u,t,p) -> (u[1]^2, (x[1]-p.target)^2))
    for build in (build_sooc, build_soffc)
        swept, reference = map((:sweeps, :mumps)) do linear_solver
            backend = ExaBackend(; method=:full_kkt, linear_solver, kwargs=(; chance_update=:native))
            q = build(prob, backend)
            solve!(q; init=0.1, tol=1e-8, print_iter=false)
            @test is_solved(q)
            q
        end
        @test swept.cost ≈ reference.cost atol=2e-6
        @test swept.sol.x ≈ reference.sol.x atol=2e-5
        if build === build_soffc
            h = only(swept.chance.history)
            @test h.update === :native
            @test h.linear_stats.solves > 0
            @test h.violation <= 1e-6
        end
    end
end
