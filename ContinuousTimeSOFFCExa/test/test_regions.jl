@testset "Terminal region integration" begin
    ct = ContinuousTimeSOFFCExa
    tail = ct._mass(Interval(9.,10.),[0.],ones(1,1))[1]
    @test tail > 0
    @test tail == ct._mass(Interval(-10.,-9.),[0.],ones(1,1))[1]
    @test_throws ArgumentError Disk((0.,0.),0.)
    @test_throws ArgumentError Interval(-Inf,Inf)
    @test_throws ArgumentError Rectangle([0.,0.],[0.,1.])
    @test_throws ArgumentError InRegion(identity,Disk([NaN,0.],1.))

    @testset "Gaussian mass, σ=$σ" for σ in (.003,1e-5)
        V = σ^2*Matrix{Float64}(I,2,2)
        r = .008
        hit,g,W = ct._mass(ct._rule(Disk((0.,0.),r)),zeros(2),V)
        miss = exp(-r^2/(2σ^2))
        @test hit ≈ 1-miss atol=1e-12
        @test norm(g) < 1e-8
        @test W ≈ -miss*r^2/(4σ^4)*I atol=1e-4
        box = Rectangle((-r,-r),(r,r))
        @test first(ct._mass(ct._rule(box),zeros(2),V)) ≈ (2ct._normal_cdf(r/σ)-1)^2 atol=1e-12
    end

    # A thin, correlated Gaussian centered on the edge has half its
    # probability inside. None of the fixed area nodes need be close to it.
    box = ct._rule(Rectangle((0.,-1.),(1.,1.)))
    V = 1e-8*[1. .99;.99 1.]
    @test first(ct._mass(box,zeros(2),V)) ≈ .5 atol=1e-11

    @testset "Map and covariance derivatives" begin
        p = SOFFCProblem(plant_data(6),f_plant,G_plant,g_plant,H_plant,ell_plant,phi_plant;
                         mass_matrix=M_plant,formulation=:covariance)
        for shape in (Disk((0.,0.),.23),Rectangle([-.23,-.27],[.23,.27]),Interval(-.23,.27))
            f(x,t) = shape isa Interval ? x[1]+.3x[2]^2 : (x[1]+.3sin(x[2]),x[2]*t)
            _,r = ct._terminal_event(p,InRegion(f,shape),.95,1e-12)
            q = [.026,.018]
            C = [.01 .002;.002 .01]
            function margin(x,V)
                r.x .= x
                r.V .= V
                ct._region_margin(r)
            end
            a = margin(q,C)
            for i in 1:2
                d = zeros(2)
                d[i] = 1e-6
                @test a.g[i] ≈ (margin(q+d,C).c-margin(q-d,C).c)/2e-6 rtol=2e-6 atol=1e-7
            end
            for H in ([1 0;0 0],[0 1;1 0],[0 0;0 1])
                fd = (margin(q,C+1e-7H).c-margin(q,C-1e-7H).c)/2e-7
                @test dot(a.W,H) ≈ fd rtol=2e-6 atol=1e-7
            end
        end
    end
end

@testset "Starting outside a bounded interval" begin
    p = ChanceExperiment.integrator(21)
    target = InRegion((x,t,p)->x[1],Interval(.2,1.))
    for solver in (:eliminated,:mumps)
        r = solve_chance(p;ChanceExperiment.solver_options(solver)...,
            chance_terminal=target,terminal_probability=.95,tol=1e-7)
        @test r.status == :SOLVE_SUCCEEDED
        @test first(r.history).hit < .5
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
end

@testset "Terminal probability and cost units" begin
    target = InRegion((x,t,p)->x[1],Interval(.2,1.))
    for opts in ((;),(;gain_policy=:explicit),(;method=:full_kkt))
        run(scale) = solve_chance(ChanceExperiment.integrator(21;scale);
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
    r = solve_chance(ChanceExperiment.integrator(21);chance_terminal=target,terminal_probability=.999)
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
    for solver in (:eliminated,:explicit,:mumps,:sweeps)
        shape = solver in (:eliminated,:mumps) ? Disk((0.,0.),.5) : Rectangle((-.48,-.48),(.48,.48))
        r = solve_chance(p;ChanceExperiment.solver_options(solver)...,
            chance_bounds=.95,chance_path=path,path_probability=.99,
            chance_terminal=InRegion(position,shape),terminal_probability=.95,tol=1e-7)
        @test r.status == :SOLVE_SUCCEEDED
        @test max(r.violation,r.residual,r.price_residual) <= 1e-6
        @test length(r.margins) == 4d.N+1
        if solver in (:eliminated,:explicit)
            rows = r.solution.engine.cache[].a.w.chance.rows
            @test all(row -> length(row.data) == 1+d.nx, rows[1:3d.N])
        end
        @test r.margins[1] ≈ -1+1.959963985*sqrt(.02) atol=1e-8
        @test r.margins[2d.N+1] ≈ -1+ChanceExperiment.κ*sqrt(.02) atol=1e-8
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
        r = solve_chance(p;ChanceExperiment.solver_options(solver)...,
            chance_bounds=.95,chance_path=switched,path_probability=[.95,.99],
            chance_terminal=target,terminal_probability=.95,tol=1e-7)
        @test r.status == :SOLVE_SUCCEEDED
        @test length(r.margins) == 5d.N+1
        @test maximum(abs,r.margins[[4d.N,end]]) <= 1e-6
        @test all(>(0),r.multipliers[[4d.N,end]])
    end
end
