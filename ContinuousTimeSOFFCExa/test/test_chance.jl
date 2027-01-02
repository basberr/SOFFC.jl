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
            chance_terminal=(xf,T)->xf[2]^2-.01,path_probability=[.95,.99],penalty=2.,lagged)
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
    opts = (;chance_path=path,chance_terminal=(xf,T)->xf[1]^2+xf[2]-.1,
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
            # Check the projection against the untransformed Jacobian. Random
            # slack RHS entries exercise the transpose of the slack change.
            ips = build_solver(p; engine=e, linear_solver=:sweeps, _chance=s)
            MadNLP.initialize!(ips)
            S = ips.kkt.linear_solver
            @test !isempty(S.slack_map) && !S.mode_direct
            rhs = randn(rng, S.L.n, 2)
            steps = hcat((ct._precond!(zeros(S.L.n), S, r) for r in eachcol(rhs))...)
            nv = S.L.nvar
            J = S.csc[nv+1:end,1:nv]
            @test J * steps[1:nv,:] ≈ rhs[nv+1:end,:] rtol=1e-9
            @test rhs' * steps ≈ steps' * rhs rtol=1e-9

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

@testset "Disk Hessian at the rim and at a tangent cut" begin
    ct = ContinuousTimeSOFFCExa
    # The first case rounds a quadrature point onto the rim. The second
    # has an exactly zero discriminant for the conditional mean.
    for (r, x, y, σ) in ((.23, -.229999999999, 0., .05), (.25, 0., -.25, 1/32))
        rule = ct._rule(Disk((0.,0.),r))
        z = [x, y, σ^2, 0., σ^2]
        gradient(v) = ct._margin_gradient(rule, 2, v)
        H = ct.ForwardDiff.jacobian(gradient, z)
        @test all(isfinite, H)
        h = 1e-8
        fd = map(eachcol(Matrix{Float64}(I,5,5))) do d
            (gradient(z+h*d)-gradient(z-h*d))/(2h)
        end
        @test H ≈ stack(fd) rtol=2e-6
    end
end

@testset "Moving quadrature endpoints" begin
    ct = ContinuousTimeSOFFCExa
    disk = ct._rule(Disk((0,0),1))
    rect = ct._rule(Rectangle((-1,-1),(1,1)))
    hit(rule, v) = first(ct._conditional_mass(rule, v[1:2], [v[3] v[4]; v[4] v[5]]))
    vxy = 0.02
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

@testset "Native bounded terminal probability derivatives" begin
    ct = ContinuousTimeSOFFCExa
    nlp = ct.ExaModels.NLPModels
    p = SOFFCProblem(plant_data(6;Tmin=.8,Tmax=3.),f_plant,G_plant,g_plant,H_plant,ell_plant,phi_plant;
                     mass_matrix=M_plant,formulation=:covariance)
    e = Engine(p)
    set_scales!(e;sP=[.25,.5,1.],sS=[1.,.5,.25])
    # Nonlinear maps exercise the third derivatives and the local clock.
    for shape in (Interval(-.23,.27),Disk((0.,0.),.23),Rectangle([-.23,-.27],[.23,.27]))
        f(x,t,p) = shape isa Interval ? x[1]+.3sin(x[2])*t : (x[1]+.3sin(x[2]),x[2]*p.tf)
        region = InRegion(f,shape)
        s = ct._full_chance(e,true,1e-6;region,chance_path=nothing,chance_terminal=nothing,
            path_probability=.95,terminal_probability=.9,variance_floor=1e-12,penalty=3.)
        mdl = build_model(e;_chance=s)
        @test mdl.meta.ncon == e.ncon+1
        x = copy(mdl.meta.x0)
        o = (e.M-1)*e.nnode
        x[o+e.code.otf+1] = 1.3
        y = zeros(mdl.meta.ncon)
        y[end] = 1.7
        d = zeros(length(x))
        d[s.endpoint.cols] = normalize(randn(MersenneTwister(78),length(s.endpoint.cols)))
        # Cover fixed quadrature and the conditional integral for narrow densities.
        for (scale,μ) in ((.1,.026),(.005,.026),(.005,.46))
            x[o+e.code.ox .+ (1:2)] .= [μ,.018]
            x[o+e.code.oP .+ (1:3)] .= scale .* [.8,.2,.6]
            x[o+e.code.oS .+ (1:3)] .= scale .* [.8,-.1,1.6]
            h = 1e-7
            fd = (nlp.cons(mdl,x+h*d)[end]-nlp.cons(mdl,x-h*d)[end])/(2h)
            g(z) = nlp.jtprod(mdl,z,y)
            @test y[end]*fd ≈ dot(g(x),d) rtol=2e-6 atol=1e-7
            @test (g(x+h*d)-g(x-h*d))/(2h) ≈ nlp.hprod(mdl,x,y,d;obj_weight=0.) rtol=2e-6 atol=1e-7
        end
    end
end

# The continuous reference is independent of either KKT discretization.
@testset "Terminal chance constraint ($method)" for method in (:full_kkt, :reduced_kkt)
    p = ChanceProblems.integrator(21)
    target = InRegion(ChanceProblems.terminal, Interval(-Inf, 0.))
    r = solve_chance(p; method, init=0., chance_terminal=target, terminal_probability=.95)
    @test r.solution.engine.cache[].solver.opt.max_iter == 500
    @test r.status === :SOLVE_SUCCEEDED
    @test r.violation <= 1e-6
    @test only(r.multipliers) > 0
    @test r.objective ≈ ChanceProblems.reference().J rtol=.02
end
