using Test, DiscreteTimeSOFFC
import JuMP

@testset "Nominal state constraints" begin
    args = (; dim=(; N=3, nx=1, nu=1, ny=1, nw=1), T=1.0, x0=[0.0],
        dynamics=(x,u,t,p) -> ([u[1]], [0.1;;]),
        costs=(x,u,t,p) -> (u[1]^2, 0.0),
        outputs=(x,t,p) -> (x, [0.2;;]), par=(; center=2.0, radius=1.0))
    path(x,t,p) = x[1]^2 - (0.25 + 4*(t-0.5)^2)^2
    terminal(xf,T,p) = (xf[1] - p.center)^2
    target = (; terminal, terminal_max=p -> p.radius^2)
    backend = JuMPBackend()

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
    @testset "Default zero equalities" begin
        fixed = build_problem(; args..., path=(x,t,p) -> x[1] - t)
        @test fixed.path_min == fixed.path_max == [0.0]
        q = build_det(fixed, backend)
        solve!(q; init=1.0, print_iter=false)
        @test is_solved(q)
        @test q.sol.x[1,:] ≈ [0., 0.5, 1.] atol=1e-5

        final = build_problem(; args..., terminal=(xf,T,p) -> xf[1] - p.center)
        set_par!(final; center=1.25)
        @test final.terminal_min == final.terminal_max == [0.0]
        q = build_det(final, backend)
        solve!(q; init=1.0, print_iter=false)
        @test is_solved(q)
        @test q.sol.x[1,end] ≈ 1.25 atol=1e-5

        both = build_problem(; args..., path=(x,t,p) -> [x[1],t],
            terminal=(xf,T,p) -> [xf[1],T], path_min=[0.,1.])
        @test both.path_max == [Inf,Inf]
        @test both.terminal_min == both.terminal_max == zeros(2)
        @test_throws ArgumentError build_problem(; args..., path, chance_path=true)
        @test_throws ArgumentError build_problem(; args..., terminal, chance_terminal=true)
    end
    @testset "Validation and updates" begin
        for bad in ((; path=(x,t,p) -> Float64[]), (; terminal_min=1.0), (; path, path_max=Inf),
                    (; path, path_min=2.0, path_max=1.0), (; path, path_max=NaN),
                    (; path, path_min=Float64[]), (; terminal, terminal_max=[1.0;;]),
                    (; path=(x,u,t,p) -> x[1], path_max=1.0),
                    (; terminal=(xf,T,p) -> Inf, terminal_min=0.0),
                    (; terminal=(xf,T,p) -> [xf[1];;], terminal_min=0.0))
            @test_throws ArgumentError build_problem(; args..., bad...)
        end
        @test_throws DimensionMismatch build_problem(; args..., path, path_max=[1.0, 2.0])
        @test_throws DimensionMismatch build_problem(; args..., terminal, terminal_min=0.0, terminal_max=[1.0, 2.0])
        prob = build_problem(; args..., terminal,
            terminal_max=p -> p.radius > 0 ? [p.radius^2] : [1.0, 2.0])
        @test prob.terminal_min == [-Inf]
        @test_throws ArgumentError prob.terminal_max[1] = 2.0
        @test_throws DimensionMismatch set_par!(prob; radius=-1.0)
        @test prob.par.radius == 1 && prob.terminal_max == [1.0]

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
            terminal=(xf,T,p) -> 0.1 + 0.2, terminal_min=0.3, terminal_max=0.3)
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
            terminal=(xf,T,p) -> [xf[1]^2, xf[2]^2], terminal_min=[0.25, 0.5], terminal_max=[0.25, Inf])
        q = build_det(mixed, JuMPBackend(helper_path=:oracle))
        solve!(q; init=1.0, print_iter=false)
        @test is_solved(q)
        @test q.sol.x[:,end] ≈ [0.5, 1.0] atol=1e-5
    end

    @testset "Bi-level feedback uses the same nominal rows" begin
        prob = build_problem(; args..., target..., path, path_max=0.0)
        form = build_soffc(prob, backend)
        solve!(form; init=1.0, λ=0.5, print_iter=false)
        @test is_solved(form)
        @test form.sol.x[:] ≈ [0.0, 0.25, 1.0] atol=1e-5
    end
end

@testset "Coupled endpoint means" begin
    args = (; dim=(; N=4, nx=1, nu=1, nw=1, ny=1), T=1.0, par=(; target=1.2, limit=.64),
        dynamics=(x,u,t,p) -> ([u[1]], [.1;;]),
        outputs=(x,t,p) -> (x, [.25;;]),
        costs=(x,u,t,p) -> ((u[1]-1)^2, (x[1]-p.target)^2))
    periodic(x0,xf,T,p) = xf - x0
    @test_throws ArgumentError build_problem(; args..., boundary_min=0.)
    @test_throws ArgumentError build_problem(; args..., boundary=(x,t,p) -> x)
    @test_throws DimensionMismatch build_problem(; args..., boundary=periodic, boundary_max=zeros(2))

    # Periodicity forces zero average control despite the preference for u = 1.
    prob = build_problem(; args..., boundary=periodic)
    @test prob.boundary_min == prob.boundary_max == [0.]
    for build in (build_det, build_sooc, build_soffc)
        q = build(prob)
        solve!(q; init=.25, print_iter=false, tol=1e-8)
        @test is_solved(q)
        @test q.sol.x[1,1] ≈ q.sol.x[1,end] atol=1e-5
        @test q.sol.x[1,end] ≈ 1.2 atol=1e-5
    end

    # With positive periodic endpoints the second row caps x at sqrt(limit).
    limited = build_problem(; args..., x0_min=[.1],
        boundary=(x0,xf,T,p) -> [xf[1]-x0[1], x0[1]*xf[1]],
        boundary_min=[0.,-Inf], boundary_max=p -> [0.,p.limit])
    q = build_det(limited)
    for limit in (.64,.81)
        set_par!(q; limit)
        solve!(q; init=.25, print_iter=false, tol=1e-8)
        @test is_solved(q)
        @test q.sol.x[1,1] ≈ sqrt(limit) atol=1e-5
    end

    # Fully prescribed rows are checked again after a horizon update.
    fixed = build_problem(; args..., x0=[0.], xf=[1.],
        boundary=(x0,xf,T,p) -> xf[1]-x0[1]-T)
    q = build_det(fixed)
    solve!(q; init=1., print_iter=false)
    @test is_solved(q)
    set_par!(q; T=2.)
    @test_throws ArgumentError solve!(q; print_iter=false)
end

@testset "Nonlinear state chance constraints" begin
    # The sensor carries no information. Var(x) = P₀ = 0.04 throughout,
    # so the upper margin on x² is 2|x|*0.2 for κ = 1.
    args = (; dim=(;N=6, nx=1, nu=1, ny=1, nw=1), T=1.0, x0=[0.0], P0=[0.04;;],
        par=(; κ=1.0), dynamics=(x,u,t,p) -> ([u[1]], [0.0;;]),
        costs=(x,u,t,p) -> ((u[1]-2)^2, 0.0), outputs=(x,t,p) -> ([0.0], [1.0;;]))
    function constrained(chance_path, chance_terminal)
        build_problem(; args..., path=(x,t,p) -> x[1]^2, path_max=1.0, chance_path,
            terminal=(xf,T,p) -> xf[1], terminal_min=-1.0, terminal_max=1.0, chance_terminal)
    end
    for (path, term, endpoint) in ((false,false,1.0), (true,false,sqrt(1.04)-0.2),
                                   (false,true,0.8), (true,true,0.8))
        prob = constrained(path, term)
        @test prob.chance_path === path && prob.chance_terminal === term
        for build in (build_sooc, build_soffc)
            q = build(prob)
            solve!(q; init=0.5, print_iter=false, tol=1e-8)
            @test is_solved(q)
            @test q.sol.x[1,end] ≈ endpoint atol=1e-4
        end
    end
    prob = constrained(true, true)
    q = build_soffc(prob)
    @test_throws ArgumentError solve!(q; λ=0.5)
    set_par!(prob; κ=0.5)
    solve!(q; init=0.5, print_iter=false, autoscale=true)
    @test is_solved(q)
    @test q.sol.x[1,end] ≈ 0.9 atol=1e-4
    @test_throws ArgumentError build_problem(; args..., chance_path=:path)
    @test_throws ArgumentError build_problem(; args..., chance_path=true)
    @test_throws ArgumentError build_problem(; args..., chance_terminal=true)
    @test_throws ArgumentError build_problem(; args..., path_max=1.0, chance_path=true)
    @test_throws ArgumentError build_problem(; args..., terminal_max=1.0, chance_terminal=true)
    @test_throws ArgumentError build_problem(; args..., chance_bounds=1)
    bad = build_problem(; args..., path=(x,t,p) -> x[1], path_max=0.05, chance_path=true)
    @test_throws ArgumentError solve!(build_soffc(bad))
    @test_throws ArgumentError build_problem(; args..., terminal=(xf,T,p) -> xf[1],
        terminal_min=1., terminal_max=1., chance_terminal=true)
    for old in (:state, :control)
        @test_throws ArgumentError build_problem(; args..., chance_bounds=old)
        @test_throws ArgumentError JuMPBackend(; chance_bounds=old)
    end
    # 0.1 + sqrt(0.04) rounds just above 0.3.
    initial(hi) = build_sooc(build_problem(; args..., x0=[0.1], x_max=[hi], chance_bounds=true))
    tight = initial(0.3)
    solve!(tight; init=0.0, print_iter=false)
    @test is_solved(tight)
    @test all(m -> JuMP.start_value(first(m)) ≈ 0.2, tight.mod.ext[:margin_starts])
    @test_throws ArgumentError solve!(initial(0.3-1e-8); init=0.0, print_iter=false)

    box = build_problem(; args..., x_max=[1.0], u_min=[-1.0], u_max=[1.5], chance_bounds=true)
    @test build_soffc(box).chance_bounds
    for build in (build_det, build_sooc, build_soffc)
        q = build(box)
        solve!(q; init=0.5, print_iter=false, tol=1e-8)
        @test is_solved(q)
        @test q.sol.x[1,end] ≈ (build === build_det ? 1.0 : 0.8) atol=1e-4
        @test all(v -> JuMP.lower_bound(v) == -1 && JuMP.upper_bound(v) == 1.5, q.mod[:u])
        @test !haskey(q.mod, :σ_u)
    end
    # A change in the backend switch must rebuild an existing SOOC model.
    q = build_sooc(build_problem(; args..., x_max=[1.0]))
    for enabled in (false, true, false)
        solve!(q, JuMPBackend(chance_bounds=enabled); init=0.5, print_iter=false)
        @test is_solved(q)
        @test q.sol.x[1,end] ≈ (enabled ? 0.8 : 1.0) atol=1e-4
    end
    set_par!(box; κ=0.0)
    @test build_soffc(box).chance_bounds === false
end

@testset "Explicit actuator saturation" begin
    @test 0 < saturation(-2.0) < 1e-4
    @test 1-1e-4 < saturation(2.0) < 1
    @test saturation(0., -2., 2.) == 0.
    @test_throws ArgumentError saturation(0., 1., 0.)
    @test_throws ArgumentError saturation(0.; ϵ=0.)
    prob = build_problem(; dim=(;N=5,nx=1,nu=1), T=1.0, x0=[0.0], par=(; limit=1.0),
        u_max=[2.0], dynamics=(x,u,t,p) -> [saturation(u[1], -p.limit, p.limit)],
        costs=(x,u,t,p) -> ((u[1]-3)^2, 0.0))
    q = build_det(prob)
    solve!(q; init=1.0, print_iter=false)
    @test is_solved(q)
    @test q.sol.x[1,end] ≈ saturation(2.,-1.,1.) atol=1e-5
end

@testset "Terminal region probability" begin
    args = (; dim=(;N=6, nx=1, nu=1, ny=1, nw=1), T=1.0, x0=[0.0], P0=[0.04;;],
        dynamics=(x,u,t,p) -> ([u[1]], [0.0;;]), outputs=(x,t,p) -> ([0.0], [1.0;;]),
        costs=(x,u,t,p) -> ((u[1]-2)^2, 0.0))
    coord(x,t,p) = x[1]
    region = Interval(-1,1)
    @test_throws ArgumentError InRegion(coord, region; probability=1.0)
    @test_throws DimensionMismatch build_problem(; args...,
        target=InRegion(coord, Disk((0,0), 1); probability=0.9))
    target = InRegion(coord, region; probability=0.95)
    prob = build_problem(; args..., target)
    @test prob.target === target
    @test !prob.chance_path && !prob.chance_terminal
    @test_throws ArgumentError build_problem(; args..., target, chance_terminal=true)
    for build in (build_det, build_sooc, build_soffc)
        q = build(prob)
        solve!(q; init=0.5, print_iter=false, tol=1e-8)
        @test is_solved(q)
        @test q.sol.x[1,end] ≈ (build === build_det ? 1.0 : 1 - 1.64485363*0.2) atol=1e-4
    end
    # Setting κ to zero removes only the per-side margins.
    half = InRegion(coord, Interval(-Inf,1); probability=0.95)
    mixed = build_problem(; args..., target=half, par=(; κ=0.0),
        terminal=coord, terminal_max=1.0, chance_terminal=true)
    feedback = build_soffc(mixed)
    solve!(feedback; init=0.5, print_iter=false)
    @test is_solved(feedback)
    @test feedback.sol.x[1,end] ≈ 1 - 1.64485363*0.2 atol=1e-4
    mass = DiscreteTimeSOFFC._target_mass
    @test mass(Disk((0,0),1),0.,0.,1.,0.,1.) ≈ 1-exp(-0.5) atol=1e-9
    @test mass(Rectangle((-1,-1),(1,1)),0.,0.,1.,0.,1.) ≈ 0.682689492^2 atol=1e-8
    # At zero cross-covariance a conditional quadrature cut can coincide
    # with a disk endpoint. Both first and second derivatives must stay finite.
    z = [0.6, 0.0, 0.04, 0.0, 0.04]
    for shape in (Disk((0,0),1), Rectangle((-1,-1),(1,1)))
        hit(v) = mass(shape, v...)
        @test all(isfinite, DiscreteTimeSOFFC.ForwardDiff.gradient(hit,z))
        @test all(isfinite, DiscreteTimeSOFFC.ForwardDiff.hessian(hit,z))
    end
    # An interior split approaches a double root at disk tangency.
    y = 1.0 - 1e-15
    disk_hit(y) = mass(Disk((0,0),1), 0., y, 0.04, 0., 0.04)
    h = 1e-4
    fd = (disk_hit(y+h) - 2*disk_hit(y) + disk_hit(y-h))/h^2
    @test DiscreteTimeSOFFC.ForwardDiff.hessian(v -> disk_hit(v[1]), [y])[1,1] ≈ fd atol=1e-5

    # A joint probability and nominal terminal equality can both be active.
    reach = build_problem(; dim=(;N=5,nx=2,nu=2,nw=2), T=1.0, x0=zeros(2),
        P0=0.04*eye(2), par=(; bias=0.0),
        dynamics=(x,u,t,p) -> (u, zeros(2,2)),
        costs=(x,u,t,p) -> ((u[1]-1.2)^2 + u[2]^2, 0.0),
        terminal=(xf,T,p) -> xf[2], terminal_min=0.0, terminal_max=0.0,
        target=InRegion((x,t,p) -> [x[1]+p.bias,x[2]], Disk((0,0),1); probability=0.95))
    q = build_sooc(reach)
    solve!(q; init=[0.6,0.0], print_iter=false, tol=1e-8)
    @test is_solved(q)
    @test q.sol.x[1,end] ≈ 0.646097 atol=1e-4
    set_par!(reach; bias=0.1)
    solve!(q; iterative=true, print_iter=false, tol=1e-8)
    @test is_solved(q)
    @test q.sol.x[1,end] ≈ 0.546097 atol=1e-4
end

@testset "Planar feedback targets" begin
    for shape in (Disk((0,0),1), Rectangle((-1,-1),(1,1)))
        prob = build_problem(; dim=(;N=7,nx=2,nu=2,nw=2,ny=2), T=1., x0=zeros(2),
            P0=0.04*eye(2), dynamics=(x,u,t,p) -> (u, 0.1*eye(2)),
            outputs=(x,t,p) -> (x, 0.3*eye(2)),
            costs=(x,u,t,p) -> (sum(abs2,u), 5*(x[1]-1.5)^2 + x[2]^2),
            target=InRegion((x,t,p)->x, shape; probability=0.95))
        q = build_soffc(prob)
        solve!(q; init=[0.6,0.0], print_iter=false, tol=1e-8)
        @test is_solved(q)
        V = q.lqg.P⁺[end] + q.lqg.Σ[end]
        @test DiscreteTimeSOFFC._target_mass(shape, q.sol.x[:,end]..., V[1,1], V[2,1], V[2,2]) ≈ 0.95 atol=1e-5
    end
end

@testset "Moving quadrature endpoints" begin
    ct = DiscreteTimeSOFFC
    disk = Disk((0,0),1)
    rect = Rectangle((-1,-1),(1,1))
    hit(shape, v) = ct._target_mass(shape, v...)
    vxy = (0.04 + 1e-12)/2
    # Conditional cuts on the rim, a few ulps away, or just inside the disk.
    δ = [1e-4, 0., 0., 0., 0.]
    for x in (0., 0.2, 0.7, 0.9), y in (0., 1e-6, 1e-4)
        z = [x, y, 0.04, 0., 0.04]
        H = ct.ForwardDiff.hessian(v -> hit(disk, v), z)
        fd = (hit(disk, z+δ) - 2*hit(disk, z) + hit(disk, z-δ))/δ[1]^2
        @test H[1,1] ≈ fd atol=1e-5
    end
    # A rectangle cut almost coincident with either endpoint must still
    # carry the derivative of the moving integration limit.
    for sign in (-1, 1)
        z = [sign*0.9, sign*(0.95+1e-15), 0.04, vxy, 0.04]
        g = ct.ForwardDiff.gradient(v -> hit(rect, v), z)
        fd = (hit(rect, z+δ) - hit(rect, z-δ))/(2δ[1])
        @test g[1] ≈ fd atol=1e-6
    end
end

@testset "Fixed values in auxiliary starts" begin
    model = JuMP.Model()
    JuMP.@variable(model, x, start=0.3)
    JuMP.fix(x, 0.0)
    JuMP.@variable(model, margin)
    model.ext[:margin_starts] = [(margin, 0.04 + x^2)]
    DiscreteTimeSOFFC._set_auxiliary_starts!(model, 1e-6)
    @test JuMP.start_value(margin) ≈ 0.2
end
