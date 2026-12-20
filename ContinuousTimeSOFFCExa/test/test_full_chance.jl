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
                ChanceExperiment.κ*sqrt(dot(a,V,a)+1e-12)
        end
    end
end

@testset "Full KKT state chance constraints" begin
    ex = ChanceExperiment
    opts = (;method=:full_kkt,chance_path=ex.path,path_probability=.95,
            chance_terminal=InRegion(ex.terminal,Interval(-Inf,0.)),terminal_probability=.95,
            tol=1e-8,chance_tol=2e-6,max_iter=200)
    p = ex.integrator(21)
    @test_throws ArgumentError solve_chance(p;opts...,gain_policy=:eliminated)
    @test_throws ArgumentError solve_chance(p;opts...,substeps=2)
    @test_throws ArgumentError solve_chance(p;opts...,chance_path=ex.terminal)
    @test_throws ArgumentError solve_chance(p;opts...,chance_update=:lagged)
    @test_throws ArgumentError solve_chance(p;opts...,chance_update=:anderson)
    @test_throws ArgumentError solve_chance(p;opts...,chance_update=:unknown)
    for order in 0:1
        prob = ex.integrator(21;order)
        native = solve_chance(prob;opts...,linear_solver=:mumps)
        augmented = solve_chance(prob;opts...,linear_solver=:sweeps,chance_update=:coupled)
        for r in (native,augmented)
            @test r.status == :SOLVE_SUCCEEDED
            @test_throws "use solve_chance" resolve!(r.solution.engine)
            @test r.violation <= opts.chance_tol
            @test r.multipliers[1] == 0.
            @test maximum(r.multipliers[2:end-1]) > 0
            @test r.multipliers[end] > 1
            @test length(r.margins) == 22
            s = r.solution
            expected = map(1:21) do i
                x = s.x[:,i]
                ex.path(x,(i-1)/20,s.params) + ex.κ * abs(1+.2x[1]) * sqrt(s.P[i]+s.Σ[i]+1e-12)
            end
            @test r.margins[1:21] ≈ expected atol=1e-8
            @test r.margins[end] ≈ .2-s.x[end]+ex.κ*sqrt(s.P[end]+s.Σ[end]+1e-12) atol=1e-8
            @test psd_report(s).ok
            @test all(h -> h.sec_per_iter >= 0,r.history)
        end
        @test length(native.history) == 1
        @test only(native.history).update === :native
        @test length(augmented.history) > 1
        @test length(native.solution.stats.constraints) == native.solution.engine.ncon + 21
        @test length(augmented.solution.stats.constraints) == augmented.solution.engine.ncon
        @test sweep_stats(augmented.solution.engine).solves > 0
        @test native.objective ≈ augmented.objective atol=5e-6
        @test native.solution.x ≈ augmented.solution.x atol=2e-5
        @test native.multipliers[end] ≈ augmented.multipliers[end] atol=2e-4
        if order == 0
            mixed = solve_chance(prob;opts...,linear_solver=:sweeps,chance_update=:anderson)
            @test mixed.status == :SOLVE_SUCCEEDED
            @test mixed.multipliers[1] == 0.
            @test mixed.margins ≈ native.margins atol=2e-5
            @test mixed.objective ≈ native.objective atol=5e-6
            device = solve_chance(prob;opts...,linear_solver=:mumps,backend=KernelAbstractions.CPU())
            @test device.status == :SOLVE_SUCCEEDED
            @test device.objective ≈ native.objective atol=1e-8
            @test device.margins ≈ native.margins atol=1e-8
        end
    end
end

@testset "Moving disk with full KKT" begin
    native = ChanceExperiment.obstacle_solve(:mumps,21)
    swept = ChanceExperiment.obstacle_solve(:sweeps,21)
    @test native.status == swept.status == :SOLVE_SUCCEEDED
    @test native.objective ≈ swept.objective atol=5e-6
    @test native.solution.x ≈ swept.solution.x atol=5e-5
    @test all(h -> !isnothing(h.linear_stats),swept.history)
end

@testset "Restarting sweeps with many active state bounds" begin
    # A scalar state with an uncertain constant drift coefficient. The second
    # control changes the drift, so both gains affect the state variance.
    N = 101
    d = ProblemData(;nx=2,nu=2,ny=1,nw=1,N,T=.9,x0=[.6,0.],
        P0=[.001 0.;0. .1],x_lb=[0.,-Inf],x_ub=[1.,Inf],
        u_lb=[-5.,0.],u_ub=[5.,2.],params=(;σ=.2))
    p = SOFFCProblem(d,(x,u,t,p)->[u[1]+(2+x[2]-u[2])*x[1],0.],
        (x,u,t,p)->reshape([p.σ,0.],2,1),(x,t,p)->[x[1]],(x,t,p)->fill(.1,1,1),
        (x,u,t,p)->100x[1]^2+sum(abs2,u),(x,t,p)->100x[1]^2;formulation=:covariance)
    # Start on a feasible mean dynamics trajectory with u₂ = 1.
    x = zeros(2,N)
    x[1,:] .= [.2+.4exp(-5t) for t in range(0,1,length=N)]
    u = ones(2,N-1)
    u[1,:] .= diff(x[1,:]).*((N-1)/d.T) .- x[1,2:end]
    opts = (;method=:full_kkt,guess=complete_guess(p,x,u),
            chance_bounds=.9000301889217572, # 2Φ(1.645) − 1
            max_iter=100)
    direct = solve_chance(p;opts...)
    swept = solve_chance(p;opts...,linear_solver=:sweeps)
    @test direct.status == swept.status == :SOLVE_SUCCEEDED
    @test length(direct.history) == 1 < length(swept.history)
    @test swept.violation <= 1e-6
    @test psd_report(swept.solution).ok
    @test swept.objective ≈ direct.objective atol=1e-4
    @test maximum(abs,swept.solution.x-direct.solution.x) < 1e-4

    # Compare on the actual distribution, independent of the lagged spread.
    for policy in (:sweeps,:explicit,:eliminated)
        solver = policy === :sweeps ? (;method=:full_kkt,linear_solver=:sweeps) :
                                     (;method=:reduced_kkt,gain_policy=policy)
        r = solve_chance(p;opts...,solver...,guess=policy === :sweeps ? opts.guess : (;x,u),chance_update=:lagged,
                         tol=1e-7,max_iter=300)
        @test r.status == :SOLVE_SUCCEEDED
        @test max(r.violation,r.residual,r.price_residual) <= 1e-6
        s = r.solution
        @test psd_report(s).ok
        d = 1.645sqrt.(s.P[1,:]+s.Σ[1,:].+1e-12)
        @test r.margins ≈ [d-s.x[1,:];d+s.x[1,:].-1] atol=1e-8
        @test maximum(abs,s.x-direct.solution.x) < .005
        @test r.objective ≈ direct.objective rtol=.01
    end
end

@testset "Generated CPU kernels with augmented chance rows" begin
    # Compile and solve in the same world, including the accepted-point check.
    p = ChanceExperiment.integrator(9)
    r = solve_chance(p;method=:full_kkt,linear_solver=:sweeps,
        backend=KernelAbstractions.CPU(),chance_path=(x,t,p)->x[1]-1-t,
        path_probability=.8,max_outer=4)
    @test r.status === :SOLVE_SUCCEEDED
    @test iszero(r.multipliers[1])
    @test all(isfinite,r.margins)
end
