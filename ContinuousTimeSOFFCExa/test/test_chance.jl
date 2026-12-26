@testset "State chance constraints" begin
    ct = ContinuousTimeSOFFCExa
    mid = ct.Midpoint

    @testset "Projected multiplier and penalty" begin
        for T in (Float32, Float64), c in T[-1, -0.5, 0.25]
            μ, cost = ct._chance_penalty(one(T), T(2), c)
            @test μ === max(zero(T), one(T) + 2c)
            @test cost === (μ^2 - one(T)) / 4
        end
    end

    @testset "Actuator saturation" begin
        @test saturation(.4) ≈ .4 atol=3e-5
        @test 0 < saturation(-10.) < 1e-5
        @test 1-1e-5 < saturation(10.) < 1
        @test saturation(0.,-2.,2.) == 0.
        @test ct.ForwardDiff.derivative(saturation,.5) ≈ 1. atol=.001
        @test_throws ArgumentError saturation(0.,1.,0.)
        @test_throws ArgumentError saturation(.2;ϵ=0.)
    end

    @testset "Gradients with $policy, noise order $order, lagged=$lagged" for policy in (:eliminated,:explicit), order in 0:1, lagged in (false,true)
        p = SOFFCProblem(plant_data(11),f_plant,(x,u,t)->reshape([0.,.45+.03*u[1]],2,1),
            g_plant,H_plant,ell_plant,phi_plant;mass_matrix=M_plant,noise_order=order,
            formulation=:covariance)
        a = mid.problem(p;gain_policy=policy,substeps=fill(2,10))
        rng = MersenneTwister(0)
        v = a.meta.x0 + .08randn(rng,length(a.meta.x0))
        ordinary = a.cb.obj(v)
        b = mid.chance_oracle(a,p;chance_path=(x,t)->[x[1]^2+x[1]*x[2]+.1sin(t)-.02,x[2]-.01],
            chance_terminal=(x,t)->x[2]^2-.01,path_probability=[.95,.99],penalty=2.,lagged)
        if lagged
            b.w.chance.anchor .= .2
            b.w.chance.λ .= .3
        end
        @test length(b.w.chance.rows) == 23
        @test length(b.w.chance.rows[1].hrow) == 3
        @test isempty(b.w.chance.rows[12].hrow)
        @test b.cb.obj(v) > ordinary
        grad = b.cb.grad!(similar(v),v)
        for _ in 1:3
            d = normalize(randn(rng,length(v)))
            fd = (b.cb.obj(v+1e-5d)-b.cb.obj(v-1e-5d))/2e-5
            @test dot(grad,d) ≈ fd rtol=2e-6 atol=1e-7
        end
    end
end

@testset "Full KKT chance derivatives" begin
    ct = ContinuousTimeSOFFCExa
    nlp = ct.ExaModels.NLPModels
    p = SOFFCProblem(plant_data(6),f_plant,G_plant,g_plant,H_plant,ell_plant,phi_plant;
                     mass_matrix=M_plant,formulation=:covariance)
    # Both state components and the off-diagonal covariance affect the margin.
    path(x,t) = [sin(x[1])+x[1]*x[2]+t-1.1,x[2]-5.]
    opts = (;chance_path=path,chance_terminal=(x,t)->x[1]^2+x[2]-.1,
            path_probability=[.95,.99],terminal_probability=.9,variance_floor=1e-12,penalty=3.)
    for (native,lagged) in ((true,false),(false,false),(false,true))
        e = Engine(p)
        set_scales!(e;sP=[.25,.5,1.],sS=[1.,.5,.25])
        s = ct._full_chance(e,native,1e-6;opts...,lagged)
        if lagged
            s.λ .= .3
            s.anchor .= .2
        end
        mdl = build_model(e;_chance=s)
        @test mdl.meta.ncon == e.ncon + (native ? 11 : 0)
        x = copy(mdl.meta.x0)
        for t in 1:e.M
            o = (t-1)*e.nnode
            x[o .+ (1:2)] .= [.8,.1]
            x[o+e.code.oP .+ (1:3)] .= [.2,.02,.1]
            x[o+e.code.oS .+ (1:3)] .= [.1,-.01,.2]
        end
        rng = MersenneTwister(724)
        d = normalize(randn(rng,length(x)))
        y = randn(rng,mdl.meta.ncon)
        f(z) = nlp.obj(mdl,z) + dot(y,nlp.cons(mdl,z))
        g(z) = nlp.grad(mdl,z) + nlp.jtprod(mdl,z,y)
        h = 1e-5
        @test (f(x+h*d)-f(x-h*d))/(2h) ≈ dot(g(x),d) rtol=2e-6 atol=1e-7
        @test (g(x+h*d)-g(x-h*d))/(2h) ≈ nlp.hprod(mdl,x,y,d) rtol=2e-6 atol=1e-7
        if native
            a = [cos(.8)+.1,.8]
            V = [.15 .005; .005 .15]
            @test nlp.cons(mdl,x)[e.ncon+1] ≈ path([.8,.1],e.dtau)[1] +
                ChanceProblems.κ*sqrt(dot(a,V,a)+1e-12)
        end
    end
end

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

# The continuous reference is independent of either KKT discretization.
@testset "Terminal chance constraint ($method)" for method in (:full_kkt, :reduced_kkt)
    p = ChanceProblems.integrator(21)
    target = InRegion(ChanceProblems.terminal, Interval(-Inf, 0.))
    r = solve_chance(p; method, chance_terminal=target, terminal_probability=.95)
    @test r.status === :SOLVE_SUCCEEDED
    @test r.violation <= 1e-6
    @test only(r.multipliers) > 0
    @test r.objective ≈ ChanceProblems.reference().J rtol=.02
end
