@testset "Open-loop state covariance derivatives" begin
    ct = ContinuousTimeSOFFCExa
    data = ProblemData(;nx=1,nu=1,nw=1,N=6,T=1.,x0=[0.],P0=[.04;;])
    p = SOOCProblem(data,(x,u,t)->[u[1]],(x,u,t)->[.1+.05u[1];;],
                    (x,u,t)->(u[1]-2)^2,(x,t)->0.)
    event = InRegion((x,t)->x[1],Interval(-1,1))
    _,region = ct._terminal_event(p,event,.95,1e-12)
    a = ct.Midpoint.problem(p;substeps=[1,2,3,2,1])
    region.W[1,1] = .7
    region.g[1] = .3
    v = a.meta.x0 .+ .1
    d = collect(range(.2,1.,length=length(v)))
    # Control-dependent noise makes each intermediate variance depend on
    # earlier controls. Include both path and terminal prices.
    for lagged in (true,false)
        b = ct.Midpoint.chance_oracle(a,p;region,lagged,
            chance_path=(x,t)->x[1]^2-.05, path_probability=.95)
        b.w.chance.λ .= .4
        b.w.chance.anchor .= .1
        g = b.cb.grad!(similar(v),v)
        fd = (b.cb.obj(v + 1e-5*d) - b.cb.obj(v - 1e-5*d))/2e-5
        @test dot(g,d) ≈ fd atol=1e-8
    end
end

@testset "Open-loop control-dependent state spread" begin
    # The optimum is constant by Cauchy-Schwarz. With one standard deviation
    # of clearance, u + 0.25u = 1 at the final node.
    data = ProblemData(;nx=1,nu=1,nw=1,N=6,T=1.,x0=[0.],P0=[0.;;],x_ub=[1.])
    p = SOOCProblem(data,(x,u,t)->[u[1]],(x,u,t)->[.25u[1];;],
                    (x,u,t)->(u[1]-2)^2,(x,t)->0.)
    for opts in ((;method=:full_kkt), (;method=:reduced_kkt),
                 (;method=:full_kkt, linear_solver=:sweeps))
        r = solve_chance(p; opts..., chance_bounds=.8413447460685429, init=.7)
        @test r.status === :SOLVE_SUCCEEDED
        @test r.solution.x[1,end] ≈ .8 atol=1e-5
        @test r.solution.P[1,end] ≈ .04 atol=1e-5
    end
end

@testset "Open-loop interval at an active state limit" begin
    # Without the target the optimum is the upper endpoint. The joint
    # target must move the mean inward even if the cost units change.
    event = InRegion((x,t)->x[1],Interval(-1,1))
    for scale in (1.,100.)
        data = ProblemData(;nx=1,nu=1,nw=1,N=6,T=1.,x0=[0.],P0=[.04;;],
                           x_ub=[1.],x_lb=[-1.],params=(;scale))
        p = SOOCProblem(data,(x,u,t,p)->[u[1]],(x,u,t,p)->[0.0;;],
                        (x,u,t,p)->p.scale*(u[1]-2)^2,(x,t,p)->0.)
        r = solve_chance(p;chance_terminal=event,terminal_probability=.95)
        @test r.status === :SOLVE_SUCCEEDED
        @test r.solution.x[1,end] ≈ 1-.2*1.64485363 atol=1e-5
        @test last(r.history).hit ≈ .95 atol=1e-6
    end
end

@testset "Starting outside a bounded interval" begin
    p = ChanceProblems.integrator(21)
    target = InRegion((x,t,p)->x[1],Interval(.2,1.))
    for solver in (:eliminated,:mumps)
        r = solve_chance(p;ChanceProblems.solver_options(solver)...,
            chance_terminal=target,terminal_probability=.95,tol=1e-7)
        @test r.status == :SOLVE_SUCCEEDED
        if solver === :mumps
            @test only(r.history).update === :native
            @test length(r.solution.stats.constraints) == r.solution.engine.ncon + 1
            @test only(r.multipliers) > 0
            direct = solve_chance(p; method=:full_kkt, linear_solver=:sweeps,
                chance_update=:native, chance_terminal=target, terminal_probability=.95, tol=1e-7)
            @test direct.status === :SOLVE_SUCCEEDED
            @test only(direct.history).update === :native
            @test direct.objective ≈ r.objective atol=5e-6
            @test direct.multipliers ≈ r.multipliers atol=2e-4
            # Compare the native multiplier and the outer update on the same grid.
            swept = solve_chance(p;method=:full_kkt,linear_solver=:sweeps,
                chance_terminal=target,terminal_probability=.95,tol=1e-7)
            @test swept.status === :SOLVE_SUCCEEDED
            @test length(swept.history) > 1
            @test swept.objective ≈ r.objective atol=5e-6
            @test swept.multipliers ≈ r.multipliers atol=2e-4
        else
            @test first(r.history).hit < .5
        end
        @test psd_report(r.solution).ok
        s = r.solution
        σ = sqrt(s.P[1,end]+s.Σ[1,end]+1e-12)
        cdf(z) = ContinuousTimeSOFFCExa._normal_cdf((z-s.x[1,end])/σ)
        @test cdf(1.)-cdf(.2) ≈ .95 atol=1e-6
        @test only(r.margins) ≈ .95-last(r.history).hit
    end
    # The path has zero residual throughout the terminal iteration.
    mixed = solve_chance(p;chance_path=(x,t,p)->t-2,chance_update=:anderson,
                         chance_terminal=target,terminal_probability=.95)
    @test mixed.status == :SOLVE_SUCCEEDED
    @test last(mixed.history).hit ≈ .95 atol=1e-6
    device = solve_chance(p;method=:full_kkt,backend=KernelAbstractions.CPU(),
        eval_on=:device,eltype=Float32,chance_terminal=target,terminal_probability=.95)
    @test device.status === :SOLVE_SUCCEEDED
    @test only(device.history).hit ≈ .95 atol=1e-4
    scaled = solve_chance(p;method=:full_kkt,autoscale=true,chance_terminal=target,terminal_probability=.95)
    @test scaled.status === :SOLVE_SUCCEEDED
    @test only(scaled.history).hit ≈ .95 atol=1e-6

    # Even a start deep in the tail has a search direction. A failed
    # solve still reports the physical probability and margin.
    far = InRegion((x,t,p)->x[1],Interval(3.,4.))
    for limit in (0,500)
        r = solve_chance(p;method=:full_kkt,chance_terminal=far,terminal_probability=.95,max_iter=limit)
        @test (r.status === :SOLVE_SUCCEEDED) == (limit > 0)
        @test only(r.history).hit ≈ (limit == 0 ? 0. : .95) atol=1e-6
        @test only(r.margins) ≈ .95-only(r.history).hit
    end
end

@testset "Terminal probability and cost units" begin
    target = InRegion((x,t,p)->x[1],Interval(.2,1.))
    for opts in ((;),(;gain_policy=:explicit),(;method=:full_kkt))
        run(scale) = solve_chance(ChanceProblems.integrator(21;scale);
            chance_terminal=target,opts...)
        base,scaled = run(1.),run(1000.)
        for r in (base,scaled)
            @test r.status == :SOLVE_SUCCEEDED
            @test last(r.history).hit ≈ .99 atol=1e-6
            @test max(r.residual,r.price_residual) <= 1e-6
        end
        @test base.objective ≈ scaled.objective/1000 rtol=1e-5
        @test base.solution.x ≈ scaled.solution.x atol=1e-5
        if isempty(opts)
            e = base.solution.engine
            @test e.gain_policy == :eliminated
            @test e.cache[].a.counts == ContinuousTimeSOFFCExa.Midpoint.problem(e.prob).counts
        end
    end
    # Even perfect regulation leaves the filter error variance of .02.
    r = solve_chance(ChanceProblems.integrator(21);chance_terminal=target,terminal_probability=.999)
    @test r.status != :SOLVE_SUCCEEDED
    @test r.violation > 1e-6
end

@testset "Combined bounds, path and terminal region" begin
    d = ProblemData(;nx=2,nu=2,ny=2,nw=2,N=21,T=1.,x0=zeros(2),
        P0=.02Matrix{Float64}(I,2,2),x_lb=[-1.,-Inf],x_ub=[1.,1.],params=(;k=.15))
    p = SOFFCProblem(d,(x,u,t,p)->u,(x,u,t,p)->[.2 0.;0. .2],(x,t,p)->x,
        (x,t,p)->[.1 0.;0. .1],(x,u,t,p)->sum(abs2,u),(x,t,p)->.2sum(abs2,x);
        formulation=:covariance)
    path(x,t,p) = x[2]+p.k*x[1]^2-1+t/20
    position(x,t,p) = x
    @test_throws DimensionMismatch solve_chance(p;chance_terminal=InRegion(path,Disk((0.,0.),.5)))
    @test_throws ArgumentError solve_chance(p;chance_bounds=.95,chance_path=(x,t,p)->x[2]+1)
    for (solver,shape) in ((:eliminated,Disk((0.,0.),.5)),(:explicit,Rectangle((-.48,-.48),(.48,.48))),
                           (:mumps,Disk((0.,0.),.5)),(:mumps,Rectangle((-.48,-.48),(.48,.48))),
                           (:sweeps,Rectangle((-.48,-.48),(.48,.48))))
        r = solve_chance(p;ChanceProblems.solver_options(solver)...,
            chance_bounds=.95,chance_path=path,path_probability=.99,
            chance_terminal=InRegion(position,shape),terminal_probability=.95,tol=1e-7)
        @test r.status == :SOLVE_SUCCEEDED
        @test max(r.violation,r.residual,r.price_residual) <= 1e-6
        @test length(r.margins) == 4d.N+1
        if solver === :mumps
            @test only(r.history).update === :native
            @test length(r.solution.stats.constraints) == r.solution.engine.ncon + 4*(d.N-1)+1
        else
            @test length(r.history) > 1
        end
        if solver in (:eliminated,:explicit)
            rows = r.solution.engine.cache[].a.w.chance.rows
            @test all(row -> length(row.data) == 1+d.nx, rows[1:3d.N])
        end
        @test r.margins[1] ≈ -1+1.959963985*sqrt(.02) atol=1e-8
        @test r.margins[2d.N+1] ≈ -1+ChanceProblems.κ*sqrt(.02) atol=1e-8
        @test r.multipliers[end] > 0
        @test psd_report(r.solution).ok
        σ = sqrt(r.solution.P[1,end]+r.solution.Σ[1,end]+1e-12)
        hit = shape isa Disk ? 1-exp(-.5^2/(2σ^2)) : (2ContinuousTimeSOFFCExa._normal_cdf(.48/σ)-1)^2
        @test hit ≈ .95 atol=2e-6
        @test last(r.history).hit ≈ hit atol=1e-7
    end

    # Change the first component only at T. Both this inequality and
    # the independent interval for the second state should be active.
    switched(x,t,p) = [ifelse(t >= .975,p.k-x[1],x[1]-1.), x[2]-1.]
    target = InRegion((x,t,p)->x[2],Interval(-.42,.42))
    for solver in (:eliminated,:mumps)
        r = solve_chance(p;ChanceProblems.solver_options(solver)...,
            chance_bounds=.95,chance_path=switched,path_probability=[.95,.99],
            chance_terminal=target,terminal_probability=.95,tol=1e-7)
        @test r.status == :SOLVE_SUCCEEDED
        @test length(r.margins) == 5d.N+1
        @test maximum(abs,r.margins[[4d.N,end]]) <= 1e-6
        @test all(>(0),r.multipliers[[4d.N,end]])
    end
end

@testset "Conditional Gaussian derivatives at tangency" begin
    ct = ContinuousTimeSOFFCExa
    z = [0., 1-1e-15, 0.04, 0., 0.04]
    for shape in (Disk((0,0),1), Rectangle((-1,-1),(1,1)))
        rule = ct._rule(shape)
        function hit(v)
            C = [v[3] v[4]; v[4] v[5]]
            return first(ct._conditional_mass(rule, v[1:2], C))
        end
        H = ct.ForwardDiff.hessian(hit, z)
        @test all(isfinite, H)
        for i in (2,4)
            δ = zeros(5)
            δ[i] = 1e-5
            fd = (hit(z+δ) - 2*hit(z) + hit(z-δ)) / δ[i]^2
            @test H[i,i] ≈ fd atol=1e-4
        end
    end
end
