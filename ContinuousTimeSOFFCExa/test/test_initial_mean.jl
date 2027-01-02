@testset "Free and bounded initial means" begin
    ct = ContinuousTimeSOFFCExa
    d = plant_data(8; x0=[NaN,0.0], x0_guess=[0.6,0.3])
    @test d.x0 == [0.6,0.0]
    @test d.x0_lb == [-10.,0.] && d.x0_ub == [10.,0.]
    @test_throws ErrorException plant_data(8; x0=nothing, x0_lb=[11.,0.])
    @test_throws ErrorException plant_data(8; x0_lb=[0.,0.])
    p = DetProblem(d, f_plant, ell_plant, phi_plant; mass_matrix=M_plant)
    @test check_derivatives(p).ok
    for method in (:full_kkt,:reduced_kkt)
        linear_solver = method === :full_kkt ? :sweeps : :blocktridiag
        s = solve(p; method, linear_solver, tol=1e-8)
        @test s.status == :SOLVE_SUCCEEDED
        @test norm(s.x[:,1], Inf) < 1e-5
        @test ct.can_resolve(s.engine, d)
        @test !ct.can_resolve(s.engine, plant_data(8))
        r = resolve!(s.engine; warm=true)
        @test r.status == :SOLVE_SUCCEEDED
        @test norm(r.x[:,1], Inf) < 1e-5
    end

    # One free coordinate in the initial block, with the other pinned.
    open = SOOCProblem(d, f_plant, G_plant, ell_plant, phi_plant; mass_matrix=M_plant)
    s = solve(open; linear_solver=:sweeps, tol=1e-8)
    ref = solve(open; linear_solver=:mumps, tol=1e-8)
    @test s.status == ref.status == :SOLVE_SUCCEEDED
    @test s.objective ≈ ref.objective atol=1e-6
    @test s.x ≈ ref.x atol=1e-5
    @test ct.sweep_stats(s.engine).solves > 0

    # Free duration and a moving initial mean both feed the first midpoint.
    # State-dependent noise makes the covariance cost sensitive to x(0).
    data = plant_data(8; x0=[NaN,0.0], Tmin=0.8, Tmax=3.0, x0_guess=[0.4,0.])
    noise(x,u,t) = reshape([0.,0.1+0.2x[1]],2,1)
    prob = SOOCProblem(data,f_plant,noise,ell_plant,phi_plant)
    a = ct.Midpoint.problem(prob)
    v = copy(a.meta.x0)
    j = first(ct._initial_columns(a.e))
    dv = zeros(length(v))
    dv[j] = 1e-6
    g = a.cb.grad!(similar(v),v)
    fd = (a.cb.obj(v+dv)-a.cb.obj(v-dv))/2e-6
    @test g[j] ≈ fd rtol=2e-5 atol=1e-7
    @test check_derivatives(prob).ok
end

@testset "A feasible start can still have a suboptimal initial mean" begin
    d = ProblemData(nx=2, nu=1, nw=0, N=8, T=1., x0=[NaN, 1.], P0=zeros(2,2))
    p = DetProblem(d, (x,u,t)->[u[1], 0.], (x,u,t)->u[1]^2, (x,t)->(x[1]-.5)^2)
    for method in (:full_kkt, :reduced_kkt)
        s = solve(p; method, init=0., tol=1e-6)
        @test s.status === :SOLVE_SUCCEEDED
        @test s.x[:,1] ≈ [.5, 1.] atol=1e-5
        @test s.objective < 1e-10
    end
end

@testset "Float32 boundary updates preserve a pinned coordinate" begin
    d = ProblemData(nx=2, nu=1, nw=0, N=6, T=1., x0=[NaN, 0.1], P0=zeros(2,2))
    p = DetProblem(d, (x,u,t)->[u[1], 0.], (x,u,t)->u[1]^2, (x,t)->(x[1]-.5)^2)
    for method in (:full_kkt, :reduced_kkt)
        s = solve(p; method, eltype=Float32, init=0., tol=1e-4)
        @test s.status === :SOLVE_SUCCEEDED
        @test update_boundary!(s.engine; x0=s.x[:,1]) === s.engine
        @test_throws ArgumentError update_boundary!(s.engine; x0=[0.5f0, nextfloat(0.1f0)])
    end
end

@testset "Initial chance margin moves with the mean" begin
    d = ProblemData(nx=1,nu=1,nw=1,N=8,T=1.,x0=[NaN],xf=[1.0],P0=[0.04;;])
    p = SOOCProblem(d,(x,u,t)->[u[1]],(x,u,t)->[0.0;;],(x,u,t)->u[1]^2,(x,t)->0.0)
    for method in (:full_kkt,:reduced_kkt)
        # One standard deviation gives x(0) ≤ 0.7 - 0.2 = 0.5.
        c = solve_chance(p; method, chance_path=(x,t)->x[1]-0.7-2t,
            path_probability=0.8413447460685429, tol=1e-8)
        @test c.status == :SOLVE_SUCCEEDED
        @test c.solution.x[1,1] ≈ 0.5 atol=1e-4
    end
end
