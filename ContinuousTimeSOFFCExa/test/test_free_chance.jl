@testset "Free duration and changing event normals" begin
    ct = ContinuousTimeSOFFCExa
    mp = ct.Midpoint
    p = free_plant(1)
    path(x,t,p) = (t + .2p.tf)*x[1] + x[2]^2 - .25
    event = InRegion((x,t,p)->x[2]*t + x[1]*p.tf^2, Interval(-Inf,0.))
    side,_ = ct._terminal_event(p,event,.9,1e-12)
    opts = (;chance_path=path,chance_terminal=side,path_probability=.95,terminal_probability=.9,
            variance_floor=1e-12,penalty=3.)
    for gain_policy in (:eliminated,:explicit), lagged in (false,true)
        a = mp.problem(p;gain_policy,substeps=fill(2,7))
        b = mp.chance_oracle(a,p;opts...,lagged)
        if lagged
            b.w.chance.anchor .= .2
            b.w.chance.λ .= .1
        end
        check_free_gradient(b)
    end
    nlp = ct.ExaModels.NLPModels
    for (native,lagged) in ((true,false),(false,true),(false,false))
        e = Engine(p)
        s = ct._full_chance(e,native,1e-6;opts...,lagged)
        s.anchor .= .2
        s.λ .= .1
        model = build_model(e;_chance=s)
        v = copy(model.meta.x0)
        rng = MersenneTwister(32)
        d = normalize(randn(rng,length(v)))
        y = randn(rng,model.meta.ncon)
        for i in 1:e.M
            o = (i-1)*e.nnode
            v[o+e.code.oP .+ (1:3)] .= [.2,.02,.1]
            v[o+e.code.oS .+ (1:3)] .= [.1,-.01,.2]
            v[o+e.code.otf+1] += .1randn(rng)
        end
        f(x) = nlp.obj(model,x)+dot(y,nlp.cons(model,x))
        g(x) = nlp.grad(model,x)+nlp.jtprod(model,x,y)
        h = 2e-6
        @test (f(v+h*d)-f(v-h*d))/(2h) ≈ dot(g(v),d) rtol=2e-6 atol=1e-7
        @test (g(v+h*d)-g(v-h*d))/(2h) ≈ nlp.hprod(model,v,y,d) rtol=2e-6 atol=1e-7
    end
    # T is deterministic. Its derivative includes the change in the map's
    # state Jacobian, while the task covariance only sees the random states.
    target = InRegion((x,t,p)->[x[1]*t, x[2]+.01p.tf^2],Disk((0.,0.),.23))
    _,r = ct._terminal_event(p,target,.95,1e-12)
    r.V .= [.01 .002;.002 .01]
    r.x .= [.026,.018,1.8]
    a = ct._region_margin(r)
    r.x[end] += 1e-6
    plus = ct._region_margin(r)
    r.x[end] -= 2e-6
    minus = ct._region_margin(r)
    @test a.g[end] ≈ (plus.c-minus.c)/2e-6 rtol=2e-6
end

@testset "Duration-dependent initial feasibility" begin
    d = ProblemData(nx=1,nu=1,nw=1,ny=1,N=11,T=.8,Tmin=.5,Tmax=2.,
                    x0=[0.],xf=[1.],x_ub=[3.],P0=fill(.001,1,1))
    p = SOFFCProblem(d,(x,u,t)->[u[1]],(x,u,t)->fill(.01,1,1),(x,t)->[x[1]],nothing,
                     (x,u,t)->1+u[1]^2,(x,t)->0*x[1];formulation=:covariance)
    for opts in ((;method=:reduced_kkt), (;method=:reduced_kkt,gain_policy=:explicit),
                 (;method=:full_kkt), (;method=:full_kkt,linear_solver=:sweeps),
                 (;method=:full_kkt,linear_solver=:sweeps,chance_update=:native))
        @test_throws ArgumentError solve_chance(p;opts...,chance_path=(x,t)->x[1]+1-t)
        # The terminal switch is always false at t=0 for positive durations.
        switched(x,t,p) = ifelse(t >= p.tf-p.tf/20, x[1]-p.tf, x[1]+1)
        @test_throws "fixed initial state" solve_chance(p;opts...,chance_path=switched)
        # min T+1/T, subject to T >= 1.2 + κ sqrt(ε) at the initial node.
        path(x,t,p) = 1.2-p.tf-t
        @test_throws "component 2, probability 0.9" solve_chance(p;opts...,
            chance_path=(x,t,p)->[path(x,t,p),x[1]+1], path_probability=[.95,.9])
        r = solve_chance(p;opts...,chance_bounds=.95,chance_path=path,path_probability=.95)
        @test r.status === :SOLVE_SUCCEEDED
        @test r.solution.tf ≈ 1.2 atol=5e-6
        if opts.method === :full_kkt
            e = Engine(p)
            build_solver(p;engine=e,guess=r.solution,linear_solver=:mumps)
            x0 = e.cache[].model.meta.x0
            @test x0[e.oclk+1] ≈ r.solution.tf
            @test all(i -> x0[i*e.nnode+e.code.otf+1] ≈ r.solution.tf, 0:e.M-1)
        end
        @test r.multipliers[d.N+1] > .2
        @test r.margins[d.N+1:end] ≈ 1.2 .- r.solution.tf .- times(r.solution) .+ 1.6448536269514722e-6 atol=2e-7

        # The target moves with physical time and is active at the optimum.
        target = InRegion((x,t,p)->x[1]-t,Interval(-.6,.01))
        moving = solve_chance(p;opts...,chance_terminal=target,terminal_probability=.95)
        @test moving.status === :SOLVE_SUCCEEDED
        @test last(moving.history).hit ≈ .95 atol=1e-6
        @test moving.solution.tf ≈ 1.044645 atol=5e-6
    end
end
