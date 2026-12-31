using SparseArrays: sparse

# The stencils can repeat a coordinate. Assemble an independent reference
# with Julia's sparse constructor, which adds all contributions at that entry.
function midpoint_jacobian(cb,x,ncon)
    J = cb.J
    sparse(J.I,J.J,cb.jac!(zeros(length(J.I)),x),ncon,length(x))
end

central_difference(f,x,d) = (f(x+1e-5d)-f(x-1e-5d))/2e-5

@testset "Reduced KKT" begin
    ct = ContinuousTimeSOFFCExa
    method = :reduced_kkt
    @testset "Midpoint feedback reconstruction" begin
        lc = ct.Midpoint.LinearControls
        L = reshape(collect(1.:12.),2,3,2)
        c = lc.reconstruct(L,1.)
        @test size(c.U) == (2,3,4)
        @test lc.value(c,0.25) == L[:,:,1]
        @test lc.value(c,0.75) == L[:,:,2]
        @test lc.value(c,0.5) == (L[:,:,1]+L[:,:,2])/2
        @test lc.value(c,0.) == L[:,:,1] .- 3
        @test lc.value(c,1.) == L[:,:,2] .+ 3
        single = lc.reconstruct(L[:,:,1:1],1.)
        @test lc.value(single,0.) == lc.value(single,1.) == L[:,:,1]
        @test lc.rms(c,c) == 0.
        jump = (;t=[0.,0.5,0.5,1.], U=[0. 0. 2. 2.])
        @test lc.value(jump,0.5) == [2.]
        # A simulation at twice the nominal rate must sample the same
        # side of a gain jump as a query at the stored control midpoint.
        times_u = lc.reconstruct(zeros(1,20),1.5).t[2:end-1]
        halfsteps = collect(range(0.,1.5;length=41))[2:2:end]
        @test times_u == halfsteps
        jump_t = times_u[15]
        policy = (;t=[0.,jump_t,jump_t,1.5], U=jump.U)
        @test lc.value(policy,prevfloat(jump_t)) == [0.]
        @test lc.value(policy,halfsteps[15]) == [2.]
        @test lc.rms(jump,lc.reconstruct(zeros(1,1),1.)) ≈ sqrt(2.)
    end
    p = build_soffc(21)
    @testset "Midpoint traces predating SOOC" begin
        mp = ct.Midpoint
        key = merge(ct.compute_cache_key(p),(;midpoint=mp.trace_version,lifted=true,exact=false))
        old = Base.structdiff(mp.coefficient_expr(p,true),(;openloop=nothing))
        mktempdir() do cache_dir
            ct.save_cached_node_ast(p,(old,mp.terminal_expr(p));key,cache_dir)
            delete!(mp.traces, (key, Float64))
            # Independent engines share compiled kernels even on a concurrent miss.
            tasks = [Threads.@spawn mp.problem(p;cache_dir,exact=false) for _ in 1:2]
            disk,session = fetch.(tasks)
            @test disk.e.code === session.e.code && disk.w !== session.w
            @test !disk.k.openloop && !session.k.openloop
            @test disk.k.values! === session.k.values!
            @test isfinite(session.cb.obj(session.meta.x0))
            @test isnothing(session.k.contract)
            @test_throws ArgumentError mp.solver_model(session;hessian=:exact)
            exact = mp.problem(p;cache_dir,exact=true)
            @test !isnothing(exact.k.contract)
            @test isnothing(mp.problem(p;cache_dir,exact=false).k.contract)
            @test mp.problem(build_sooc(21);use_cache=false).k.openloop
        end
    end
    @testset "Clear midpoint kernels by whole problem name" begin
        mp = ct.Midpoint
        named(name) = SOFFCProblem(plant_data(11; problem_name=name), f_plant, G_plant,
            g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant)
        first_problem, other = named("cache_plant"), named("cache_plant_other")
        key(prob) = merge(ct.compute_cache_key(prob), (; midpoint=mp.trace_version, lifted=true, exact=false))
        mktempdir() do cache_dir
            for prob in (first_problem, other)
                mp.problem(prob; cache_dir, exact=false)
                @test haskey(mp.traces, (key(prob), Float64))
            end
            redirect_stdout(devnull) do
                ct.clear_cache!(first_problem.data.problem_name; cache_dir)
            end
            @test !haskey(mp.traces, (key(first_problem), Float64))
            @test haskey(mp.traces, (key(other), Float64))
            @test !isfile(ct.cache_filepath(first_problem, key(first_problem); cache_dir))
            @test isfile(ct.cache_filepath(other, key(other); cache_dir))
        end
    end
    @testset "A matching nominal model can have different diffusion" begin
        engine = Engine(p;method)
        louder = SOFFCProblem(p.data,f_plant,(x,u,t)->5 .* G_plant(x,u,t),
            g_plant,H_plant,ell_plant,phi_plant;mass_matrix=M_plant)
        @test_throws ArgumentError ct.Midpoint.problem(louder;reduced_engine=engine,exact=false)
        @test_throws ArgumentError solve(louder;method,engine)
    end
    @test_throws ArgumentError solve(p;method=:unknown)
    @test_throws ArgumentError solve(p;method,linear_solver=:sweeps)
    @test_throws ArgumentError solve(build_det(21);method,hessian=:approx)
    @test_throws ArgumentError solve(p;method,hessian=:sr1)
    @test_throws ArgumentError solve(p;method,nlp_scaling=true)
    @test_throws ArgumentError solve(p;method,discretization=:euler_implicit)
    @test_throws ArgumentError solve(p;method,gain_policy=:eliminated)
    @test_throws ArgumentError solve(p;gain_policy=:eliminated)
    orig = solve(p;method=:full_kkt,autoscale=true)
    @test orig.engine isa Engine
    @test isnothing(orig.nlp)
    @test_throws ArgumentError nominal_grid(orig)
    @test orig.status == :SOLVE_SUCCEEDED
    eng = Engine(p;method)
    sol = solve(p;method,engine=eng,guess=orig,autoscale=true)
    @test sol.engine === eng
    @test eng.cache[].solver.kkt.linear_solver.base isa ct.BlockTridiagSolver
    @test isnothing(eng.cache[].solver.kkt.linear_solver.newton)
    @test sol.status == :SOLVE_SUCCEEDED
    restart = ct._reduced_model(eng;guess=sol)
    @test norm(restart.cb.res!(zeros(eng.ncon),restart.meta.x0),Inf) < 1e-6
    @testset "Restoration drops the SR1 history" begin
        ips = eng.cache[].solver
        B = ips.kkt.linear_solver
        B.U = view(ones(eng.nvar,1),:,1:1)
        B.active = 1
        MadNLP.eval_lag_hess_wrapper!(ips,ips.kkt,ips.x,ips.y;is_resto=true)
        @test B.active == 0 && isempty(B.U)
        MadNLP.eval_lag_hess_wrapper!(ips,ips.kkt,ips.x,ips.y)
        @test isempty(B.U)
    end
    @testset "Reduced base solver override" begin
        raw = Engine(p;method)
        ips = build_solver(p; method, engine=raw, linear_solver=:mumps, memory=0)
        @test MadNLP.solve!(ips).status == MadNLP.SOLVE_SUCCEEDED
        @test_throws ErrorException warm_state(raw)
        B = ips.kkt.linear_solver
        @test is_mumps(B.base)
        @test isempty(B.U)
        x,y = deepcopy(ips.d),deepcopy(ips.d)
        fill!(MadNLP.full(x),1.)
        MadNLP.mul!(y,ips.kkt,x)
        reference = copy(MadNLP.full(y))
        B.U = view(ones(raw.nvar,1),:,1:1)
        MadNLP.mul!(y,ips.kkt,x)
        @test MadNLP.full(y) ≈ reference
    end
    @testset "Invalid moment trials in $formulation ($gain_policy)" for (formulation,gain_policy) in
            ((:cost_to_go,:explicit),(:covariance,:explicit),(:covariance,:eliminated))
        mp = ct.Midpoint
        data = ProblemData(;nx=1,nu=1,nw=1,ny=1,N=5,T=1.,x0=[0.],P0=fill(0.1,1,1))
        q = SOFFCProblem(data,(x,u,t)->[u[1]],(x,u,t)->fill(0.1,1,1),
            (x,t)->[x[1]],(x,t)->fill(1-x[1],1,1),
            (x,u,t)->x[1]^2+u[1]^2,(x,t)->x[1]^2;
            mass_matrix=(x,t)->fill(1+x[1],1,1),formulation)
        engine = Engine(q;method,gain_policy)
        @test_throws ErrorException update_boundary!(engine;x0=[1.],P0=ones(1,1))
        @test engine.nominal.x0c == data.x0 && engine.P0 == data.P0
        a = ct._reduced_model(engine)
        engine.cache[] = (;a)
        v = zeros(length(a.meta.x0))
        value = a.cb.obj(v)
        gradient = a.cb.grad!(similar(v),v)
        curvature(x) = a.cb.objh!(zeros(length(a.cb.O.I)),x)
        baseline = curvature(v)
        @test isfinite(value)
        @test all(isfinite,baseline)
        for state in (-1.,1.) # singular mass, then zero measurement noise
            trial = copy(v)
            for i in 1:2
                trial[first(mp.ranges(a.e,i))] .= state
            end
            @test a.cb.obj(trial) == Inf
            @test all(isnan,a.cb.grad!(similar(v),trial))
            @test all(isnan,curvature(trial))
            st = (;solution=trial,objective=Inf,status=MadNLP.MAXIMUM_ITERATIONS_EXCEEDED,iter=3)
            failed = ct._finish(engine,st,0.,true,true)
            @test failed.status == :MAXIMUM_ITERATIONS_EXCEEDED && failed.iter == 3
            @test failed.x[1,2] == state
            @test all(isempty,(failed.P,failed.S,failed.Σ,failed.L))
            @test isnothing(nominal_grid(failed).P)
            @test_throws ArgumentError feedback_gain_cov(failed)
            @test_throws ErrorException ct._finish(engine,merge(st,(;status=MadNLP.SOLVE_SUCCEEDED)),0.,false,false)
            @test curvature(v) ≈ baseline
            valid = ct._finish(engine,merge(st,(;solution=v,objective=value)),0.,false,false)
            @test !isempty(valid.P)
            @test a.cb.obj(v) ≈ value
            @test a.cb.grad!(similar(v),v) ≈ gradient
        end
    end
    @test length(sol.stats.solution)==eng.nvar < orig.engine.nvar
    @test psd_report(sol).ok && weights_report(sol).ok
    @test size(states(sol))==(2,21)
    @test size(controls(sol))==(1,20)
    @test psdstates_cov(sol,1) ≈ p.data.P0
    @test psdstates_cost(sol,21) ≈ diagm([20.,2.])
    fb = feedback_gain_cov(sol)
    @test size(fb.L)==(1,2,20)
    @test size(fb.Σ)==(3,21)
    tr = sol.nlp
    grid = nominal_grid(sol)
    @test grid.t == tr.x.t == times(sol)
    @test grid.x == sol.x && grid.P == sol.P && grid.S == sol.S && grid.Σ == fb.Σ
    @test size(grid.u) == (1,21) && size(sol.u) == (1,20)
    @test grid.u[:,2:end-1] ≈ (sol.u[:,1:end-1] + sol.u[:,2:end])/2
    @test grid.u[:,1] == tr.u(0.) && grid.u[:,end] == tr.u(sol.tf)
    @test size(grid.L) == (1,2,21) && grid.L[:,:,end] == tr.L(sol.tf)
    @test tr.x.values == sol.x && tr.u.values == sol.u
    @test tr.u.t ≈ (collect(1:20) .- 0.5).*0.1
    @test tr.P.t[tr.nodes] == tr.x.t
    @test tr.P.values[:,tr.nodes] == sol.P
    @test tr.S.values[:,tr.nodes] == sol.S
    @test tr.Σ.values[:,tr.nodes] == fb.Σ
    @test tr.P(0.) == p.data.P0 && tr.S(sol.tf) == psdstates_cost(sol,21)
    @test tr.u(tr.u.t[2]) ≈ sol.u[:,2]
    @test tr.x(0.05) ≈ (sol.x[:,1]+sol.x[:,2])/2
    @test tr.L(tr.u.t[1]) ≈ fb.L[:,:,1]
    @test_throws DomainError tr.L(-1.)
    @test_throws DomainError tr.P(sol.tf+1.)
    @testset "Barrier filter and SR1 restart" begin
        guard = ct.Midpoint.RoundoffFilter
        tol = 1e-6
        @test guard.eligible(tol, 1.43e-4, 2.19e-13, 1.845e-6)
        @test guard.eligible(tol, sqrt(tol), tol, 2 * tol)
        @test !guard.eligible(tol, sqrt(tol), tol, nextfloat(2 * tol))
        @test !guard.eligible(tol, sqrt(tol), nextfloat(tol), tol)
        @test !guard.eligible(tol, nextfloat(sqrt(tol)), tol, tol)
        @test !guard.eligible(tol, tol, tol, tol)

        resets = Ref(0)
        sr1 = guard.Guard(() -> (resets[] += 1))
        for (k, alpha) in ((0, tol), (1, 0.), (1, nextfloat(sqrt(tol))), (1, 1.))
            guard.restart_if_stalled!(sr1, k, alpha, tol)
        end
        @test resets[] == 0
        guard.restart_if_stalled!(sr1, 1, sqrt(tol), tol)
        @test resets[] == 1
        @test isnothing(guard.restart_if_stalled!(guard.Guard(), 1, tol, tol))

        # These accessors are shared by MadNLP 0.11 and 0.12.
        solver = eng.cache[].solver
        @test isfinite(MadNLP.get_varphi(solver))
        entries = empty(copy(MadNLP.get_filter(solver)))
        push!(entries,(1e5,-Inf),(0.,1.),(1e-10,nextfloat(1.)),(1e-6,1.),(0.,0.9))
        @test guard.prune!(entries,1.,1e-8) == 2
        @test entries == [(1e5,-Inf),(1e-6,1.),(0.,0.9)]
    end
    ws = warm_state(sol)
    again = solve(p;method,warm=ws)
    @test again.status == :SOLVE_SUCCEEDED
    @test again.objective ≈ sol.objective
    @test_throws DimensionMismatch solve(p;method,warm=warm_state(orig))
    update_boundary!(eng;x0=[0.7,0.1],P0=2p.data.P0)
    changed = resolve!(eng)
    @test changed.status == :SOLVE_SUCCEEDED
    @test changed.x[:,1] == [0.7,0.1]
    @test psdstates_cov(changed,1) ≈ 2p.data.P0
    @test feedback_gain_cov(sol).L == fb.L
    @test tr.P(0.) == p.data.P0 && tr.x(0.) == p.data.x0
    @test tr.Σ.values[:,tr.nodes] == fb.Σ

    @testset "Reduced observation updates are atomic" begin
        function sensor(x0,offset)
            d = ProblemData(;nx=1,nu=1,nw=1,ny=1,N=5,T=1.,x0=[x0],P0=ones(1,1),
                            params=(;offset))
            SOFFCProblem(d,(x,u,t,p)->[u[1]],(x,u,t,p)->ones(1,1),
                (x,t,p)->[x[1]],(x,t,p)->fill(x[1]-p.offset,1,1),
                (x,u,t,p)->x[1]^2+u[1]^2,(x,t,p)->x[1]^2)
        end
        e = Engine(sensor(0.,1.);method)
        @test_throws ErrorException update_params!(e;offset=0.)
        @test_throws ErrorException ct._sync_engine!(e,sensor(2.,2.))
        @test params(e).offset == 1. && e.nominal.x0c == [0.]
        # Both separate updates would be singular, the pair is valid.
        ct._sync_engine!(e,sensor(1.,0.))
        @test params(e).offset == 0. && e.nominal.x0c == [1.]
    end

    @testset "Endpoint averaging" begin
        drift(x,u,t) = [x[2],f_plant(x,u,t)[2]/M_plant(x,t)[2,2]]
        q = SOFFCProblem(plant_data(11),drift,G_plant,g_plant,H_plant,ell_plant,phi_plant)
        s = solve(q;method,linear_solver=:blocktridiag)
        ref = solve(q;method,linear_solver=:mumps)
        @test s.status == ref.status == :SOLVE_SUCCEEDED
        base = s.engine.cache[].solver.kkt.linear_solver.base
        @test base isa ct.Midpoint.ChainSolver
        @test base.nfallback == 0
        @test s.objective ≈ ref.objective rtol=1e-8
        @test s.u ≈ ref.u rtol=1e-6
    end

    @testset "Free final time" begin
        mp = ct.Midpoint
        # The optimal constant control reaches x(T)=1 with J=T+1/T.
        d = ProblemData(nx=1,nu=1,nw=1,ny=1,N=11,T=1.5,Tmin=0.4,Tmax=2.,
                        x0=[0.],xf=[1.],P0=ones(1,1))
        maps = ((x,u,t)->[u[1]],(x,u,t)->fill(0.1,1,1),(x,t)->[x[1]],nothing,
                (x,u,t)->1+u[1]^2,(x,t)->0*x[1])
        q = SOFFCProblem(d,maps...)
        for noise_order in 0:1, gain_policy in (:eliminated,:explicit)
            cov = SOFFCProblem(d,maps...;formulation=:covariance,noise_order)
            result = solve(cov;method,gain_policy)
            @test result.status === :SOLVE_SUCCEEDED
            @test result.tf ≈ 1 atol=2e-6
            @test result.objective ≈ 2 atol=2e-6
        end
        s = solve(q;method)
        @test s.status == :SOLVE_SUCCEEDED
        @test s.engine.cache[].solver.kkt.linear_solver.base isa mp.ChainSolver
        @test s.engine.cache[].solver.kkt.linear_solver.base.nfallback == 0
        # Different plants, grids and clock layouts share solver types.
        @test typeof(s.engine.nominal) !== typeof(eng.nominal)
        @test typeof(s.engine.cache[].model) === typeof(eng.cache[].model)
        @test typeof(s.engine.cache[].solver) === typeof(eng.cache[].solver)
        @test final_time(s) ≈ 1 atol=2e-6
        bad = copy(s.stats.solution)
        bad[s.engine.nominal.oclk+1] = NaN
        st = (;solution=bad,objective=Inf,status=MadNLP.MAXIMUM_ITERATIONS_EXCEEDED,iter=3)
        failed = ct._finish(s.engine,st,0.,true,true)
        @test isnothing(failed.nlp) && isempty(failed.P) && failed.x == s.x
        @test last(times(s)) == final_time(s)
        @test s.nlp.L.t[end] == s.nlp.P.t[end] == s.tf
        @test s.nlp.u.t[end] ≈ 0.95s.tf
        @test s.nlp.u(s.tf) ≈ [1.] atol=1e-5
        @test s.objective ≈ 2 atol=2e-6
        @test mp.Replay.simulate(q,s.u;tf=s.tf).X ≈ s.x atol=1e-6
        @test maximum(abs,s.u .- 1) < 1e-5
        @test solve(q;method,warm=warm_state(s)).tf ≈ s.tf atol=2e-6

        # Different clocks at infeasible trial points exercise each column,
        # including the terminal clock. Check physical time and p.tf together.
        f(x,u,t,p) = [x[2],u[1]-3x[1]-0.5x[2]+t*p.k]
        G(x,u,t,p) = reshape([0*x[1],0.1+0.03p.tf+t/5],2,1)
        l(x,u,t,p) = ell_plant(x,u,t)+p.tf*x[1]^2+0.1*x[1]*u[1]
        phi(x,t,p) = (1+t*p.tf)*phi_plant(x,t)
        d = plant_data(11;Tmin=0.8,Tmax=3.,params=(;k=0.1))
        q = SOFFCProblem(d,f,G,(x,t,p)->g_plant(x,t),(x,t,p)->H_plant(x,t),l,phi;
                         mass_matrix=(x,t,p)->M_plant(x,t),cross_terms=true)
        # The first midpoint uses the live boundary and the clamped right
        # endpoint. Its drift and all clock copies use the same initial tf.
        start = mp.problem(q; x_guess=[12., 0.], tf_guess=4., substeps=fill(2,10))
        ix, iu, id = mp.ranges(start.e, 1)
        v0 = start.meta.x0
        @test v0[ix] == [10., 0.]
        @test all(v0[mp.clock(start.e,i)] == d.Tmax for i in 0:start.e.M)
        xm, tm = (d.x0 + v0[ix]) / 2, d.Tmax / (2 * start.e.M)
        @test v0[id] ≈ M_plant(xm,tm) \ f(xm,v0[iu],tm,d.params)
        a = mp.problem(q;substeps=fill(2,10))
        rng = MersenneTwister(33)
        v = a.meta.x0 + 0.02randn(rng,length(a.meta.x0))
        δ = randn(rng,length(v))
        g = a.cb.grad!(similar(v),v)
        @test dot(g,δ) ≈ central_difference(a.cb.obj,v,δ) rtol=2e-7
        J = midpoint_jacobian(a.cb,v,a.e.ncon)
        res(x) = a.cb.res!(zeros(a.e.ncon),x)
        @test J*δ ≈ central_difference(res,v,δ) rtol=1e-8
        s = solve(q;method)
        @test s.status == :SOLVE_SUCCEEDED
        @test s.engine.cache[].solver.kkt.linear_solver.base isa mp.ChainSolver
        ref = solve(q;method,linear_solver=:mumps)
        @test ref.status == :SOLVE_SUCCEEDED
        @test s.tf ≈ ref.tf atol=2e-6
        @test s.objective ≈ ref.objective rtol=1e-8
        @test d.Tmin < s.tf < d.Tmax
        @test psd_report(s).ok && weights_report(s).ok
        @test psdstates_cost(s,11) ≈ (1+s.tf^2)*diagm([20.,2.]) atol=1e-6
        @test size(feedback_gain_cov(s).L)==(1,2,10)
        restart = ct._reduced_model(s.engine;guess=s)
        @test restart.meta.x0[restart.e.oclk+1] == s.tf
        @test norm(restart.cb.res!(zeros(restart.e.ncon),restart.meta.x0),Inf) < 1e-6
    end

    @testset "Local control curvature" begin
        mp = ct.Midpoint
        @test isnothing(mp.problem(p).k.hess!)
        # No observation and constant drift linearization make the moment
        # objective linear in GG'. The entire u-u block is then local, even
        # for noise order one (there is no estimate covariance).
        f(x,u,t) = [u[1]+u[2]-x[1]]
        G(x,u,t) = fill(0.5+sin(u[1]+2u[2]),1,1)
        g(x,t) = [0*x[1]]
        l(x,u,t) = x[1]^2+u[1]^2+u[2]^2
        phi(x,t) = x[1]^2
        data = ProblemData(problem_name="reduced_mixed_controls",nx=1,nu=2,nw=1,ny=1,
                           N=5,T=1.,x0=[0.],P0=fill(0.1,1,1))
        for (formulation,noise_order) in ((:cost_to_go,0),(:covariance,0),(:covariance,1))
            prob = SOFFCProblem(data,f,G,g,nothing,l,phi;formulation,noise_order)
            a = mp.problem(prob;substeps=fill(2,4),gain_policy=:explicit)
            v = a.meta.x0 .+ 0.18
            u = mp.ranges(a.e,2)[2]
            @test length(a.k.curvature) >= 3
            # Call the Hessian first to exercise its lazy gradient refresh.
            O = a.cb.O
            vals = a.cb.objh!(zeros(length(O.I)),v)
            H = Symmetric(sparse(O.I,O.J,vals,length(v),length(v))[u,u],:L)
            grad(x) = a.cb.grad!(similar(x),x)[u]
            for j in 1:2
                d = zeros(length(v))
                d[u[j]] = 1
                @test H[:,j] ≈ central_difference(grad,v,d) rtol=2e-8
            end
        end
    end

    @testset "Coefficient derivatives, descriptor noise and mixed weights" begin
        G(x,u,t) = reshape([0.1*x[2],1+0.12*sin(u[1])+0.08*x[1]^2+0.03*x[1]*u[1]^2],2,1)
        H(x,t) = reshape([0.3+0.01*x[1]^2],1,1)
        l(x,u,t) = ell_plant(x,u,t)+0.01*x[2]*u[1]
        rng = MersenneTwister(413)
        for (formulation,noise_order) in ((:cost_to_go,0),(:covariance,0),(:covariance,1))
            prob = SOFFCProblem(plant_data(11),f_plant,G,g_plant,H,l,phi_plant;
                mass_matrix=M_plant,formulation,noise_order,cross_terms=true)
            if formulation === :covariance
                @test_throws ArgumentError solve(prob;method,hessian=:exact)
            end
            a = ct.Midpoint.problem(prob;substeps=fill(2,10),gain_policy=:explicit)
            v = a.meta.x0 + 0.02randn(rng,length(a.meta.x0))
            g = a.cb.grad!(similar(v),v)
            if noise_order == 1
                # The last reverse step leaves interval 1's adjoints in
                # scratch. Check all raw maps (including Gx and Gu) against
                # an independent second derivative with those weights fixed.
                k,w = a.k,first(a.w.chunk)
                z = a.w.r.z[1]
                c = a.w.r.nodes[1].c
                @test any(t->t[1]>k.edges[10], k.curvature)
                function frozen(u)
                    x = typeof(u).(z)
                    x[3] = u
                    raw = zeros(typeof(u),k.edges[end])
                    k.values!(view(raw,k.idx),x)
                    dg = M_plant(x) \ reshape(raw[k.edges[4]+1:k.edges[5]],2,1) - c.G
                    dot(w.raw,raw) + dot(w.adj[3],dg*dg')
                end
                fd = ct.ForwardDiff
                expected = fd.derivative(t->fd.derivative(frozen,t),z[3])
                h = zeros(length(a.cb.O.I))
                a.cb.objh!(h,v)
                @test h[length(a.nominal.O.I)+1] ≈ expected rtol=1e-9 atol=1e-11
            end
            for _ in 1:4
                d = randn(rng,length(v))
                @test dot(g,d) ≈ central_difference(a.cb.obj,v,d) rtol=2e-7 atol=2e-8
            end
            s = solve(prob;method,gain_policy=:explicit)
            @test s.status == :SOLVE_SUCCEEDED
            @test psd_report(s).ok && weights_report(s).ok
            if formulation === :covariance
                @test is_mumps(s.engine.cache[].solver.kkt.linear_solver.base)
                @test_throws ArgumentError solve(prob;method,gain_policy=:explicit,linear_solver=:blocktridiag)
                transferred = ct.Midpoint.problem(prob;x_guess=s.x,u_guess=s.u,L_guess=s.L,gain_policy=:explicit)
                @test norm(transferred.cb.res!(zeros(a.e.ncon),transferred.meta.x0),Inf) < 1e-6
                @test transferred.evaluate(transferred.meta.x0).L == s.L
                # Auto subdivision is selected from the starting policy.
                # Compare the same discrete objective on both solves.
                counts = s.engine.cache[].a.counts
                restart = solve(prob;method,gain_policy=:explicit,guess=s,substeps=counts)
                @test restart.status == :SOLVE_SUCCEEDED
                @test restart.objective ≈ s.objective rtol=1e-7
                @test size(s.L)==(1,2,10)
                @test size(s.Σ)==(3,11)
                @test isempty(s.S)
                @test isnothing(s.nlp.S)
                grid = nominal_grid(s)
                @test isnothing(grid.S) && grid.Σ == s.Σ
                @test grid.L[:,:,1:end-1] == s.L && grid.L[:,:,end] == s.L[:,:,end]
                @test s.nlp.Σ.values[:,s.nlp.nodes] == s.Σ
                @test s.nlp.L(s.nlp.x.t[2]) == s.L[:,:,2]
                @test s.nlp.L(s.tf) == s.L[:,:,end]
                @test iszero(s.Σ[:,1])
                @test feedback_gain_cov(s).L == s.L
                @test length(s.stats.solution)==70
                @testset "Eliminated feedback, noise order $noise_order" begin
                    engine = Engine(prob;method)
                    @test engine.gain_policy === :eliminated
                    @test ct.Midpoint.check_gain_policy(prob,:riccati) === :eliminated
                    @test_throws ArgumentError Engine(prob;method,gain_policy=:unknown)
                    @test engine.nvar == engine.nominal.nvar == 50
                    @test_throws ArgumentError solve(prob;method,engine,L_guess=s.L)
                    @test_throws ArgumentError solve(prob;method,engine,gain_policy=:explicit)
                    r = solve(prob;method,engine,guess=s,substeps=counts)
                    @test r.status == :SOLVE_SUCCEEDED
                    @test engine.cache[].solver.kkt.linear_solver.base isa ct.BlockTridiagSolver
                    @test psd_report(r).ok && weights_report(r).ok
                    @test size(r.L) == size(s.L) && all(isfinite,r.L)
                    @test iszero(r.Σ[:,1])
                    tr = r.nlp
                    @test tr.nodes == cumsum([1;counts])
                    @test length(tr.P.t) == sum(counts)+1
                    @test tr.S.t == tr.P.t == tr.Σ.t
                    @test tr.Σ.values[:,tr.nodes] == r.Σ
                    @test tr.P.values[:,tr.nodes] == r.P
                    @test all(tr.L(t) ≈ r.L[:,:,i] for (i,t) in enumerate(tr.u.t))
                    @test tr.L.t[1] == 0. && tr.L.t[end] == r.tf
                    @test issorted(tr.L.t)
                    old = (tr.L(0.04),tr.S(0.04),tr.Σ(0.04))
                    grid = nominal_grid(r)
                    @test grid.S == tr.S.values[:,tr.nodes] && grid.Σ == r.Σ
                    @test all(grid.L[:,:,i] == tr.L(t) for (i,t) in enumerate(grid.t))
                    @test resolve!(engine).objective ≈ r.objective rtol=1e-7
                    @test (tr.L(0.04),tr.S(0.04),tr.Σ(0.04)) == old
                    @test nominal_grid(r).L == grid.L
                    uneven = repeat([2,3],5)
                    mix = solve(prob;method,guess=r,substeps=uneven)
                    @test mix.engine.gain_policy === :eliminated
                    @test mix.status == :SOLVE_SUCCEEDED
                    mt = mix.nlp
                    @test mt.P.t[mt.nodes] == mt.x.t
                    @test length(mt.L.t) == 2sum(uneven)+5
                    @test all(mt.L(t) ≈ mix.L[:,:,i] for (i,t) in enumerate(mt.u.t))
                    @test mt.P(mt.P.t[2]/2) ≈ (mt.P(0.)+mt.P(mt.P.t[2]))/2
                    @test solve(prob;method,gain_policy=:eliminated,warm=warm_state(r),
                        substeps=counts).objective ≈ r.objective rtol=1e-7
                    # Several moment substeps share each nominal input.
                    b = ct.Midpoint.problem(prob;substeps=fill(3,10))
                    @test length(b.meta.x0) == engine.nominal.nvar
                    x = v[1:engine.nvar]
                    gradient = b.cb.grad!(similar(x),x)
                    if noise_order == 1
                        # A non-PD effective R in one worker must trigger the
                        # same cold restart as a serial factorization failure.
                        value = b.cb.obj(x)
                        b.policy.steps[2].delta[4][1,1] = -1e20
                        b.invalidate!()
                        @test b.cb.obj(x) == value
                        @test b.cb.grad!(similar(x),x) == gradient
                        @test !any(b.w.failed)
                    end
                    curv(y) = b.cb.objh!(zeros(length(b.cb.O.I)),y)
                    H0 = curv(x)
                    for _ in 1:3
                        d = randn(rng,length(x))
                        @test dot(gradient,d) ≈ central_difference(b.cb.obj,x,d) rtol=2e-7 atol=2e-8
                    end
                    @test curv(x) ≈ H0
                end
            end
        end
    end

    @testset "Continuation changes both the nominal and stochastic maps" begin
        d = plant_data(11;params=(;k=1.))
        prob = SOFFCProblem(d,(x,u,t,p)->p.k*f_plant(x,u,t),
            (x,u,t,p)->p.k*G_plant(x,u,t),(x,t,p)->g_plant(x,t),
            (x,t,p)->H_plant(x,t),(x,u,t,p)->ell_plant(x,u,t),
            (x,t,p)->p.k*phi_plant(x,t))
        sols = solve_continuation(prob,:k=>[1.,1.02];method,substeps=ones(Int,10))
        @test length(sols)==2 && first(sols).engine === last(sols).engine
        @test all(s->s.status==:SOLVE_SUCCEEDED,sols)
        fresh = solve(ct._with_params(prob,(;k=1.02));method,substeps=ones(Int,10))
        @test last(sols).objective ≈ fresh.objective rtol=1e-8
        @test last(sols).P ≈ fresh.P rtol=1e-7
        @test last(sols).S ≈ fresh.S rtol=1e-7
    end

    @testset "Covariance propagation and explicit feedback" begin
        # A stiff stationary Lyapunov solution should remain stationary even
        # when the substep is much longer than the fastest decay time.
        F = [-1.0 0.0; 0.0 -100.0]
        Y = Matrix{Float64}(I,2,2)
        est = (;U=ct.Midpoint.lu_storage(2), f=ct.Midpoint.flow_storage(2), Y, Ynext=similar(Y))
        ct.Midpoint.estimate_step!(est,F,-F-F',0.2,zero(Y))
        @test est.Ynext ≈ Y atol=1e-13

        buffer = similar(Y)
        @test ct.Midpoint.valid_covariance!(buffer,[1. 0.;0. -eps()])
        @test !ct.Midpoint.valid_covariance!(buffer,[1. 0.;0. -0.01])
        @test !ct.Midpoint.valid_covariance!(buffer,[NaN 0.;0. 1.])
        # A scalar closed loop with fixed gains gives an independent mesh
        # refinement check, including the first-order noise predictor.
        f(x,u,t) = [u[1]-0.3x[1]]
        G(x,u,t) = fill(0.35+0.2x[1]+0.1u[1],1,1)
        g(x,t) = [x[1]]
        H(x,t) = fill(0.4+0.05x[1],1,1)
        l(x,u,t) = x[1]^2+u[1]^2
        phi(x,t) = x[1]^2
        function scalar(M,formulation,noise_order)
            data = ProblemData(nx=1,nu=1,nw=1,ny=1,N=M+1,T=1.,x0=[0.],P0=fill(0.1,1,1))
            SOFFCProblem(data,f,G,g,H,l,phi;formulation,noise_order)
        end
        # A pure control-dependent diffusion adds positive effort curvature
        # without changing the state-gain numerator in the initial policy.
        function gain_initial(noise_order)
            q = SOFFCProblem(scalar(20,:covariance,0).data,f,
                (x,u,t)->fill(0.35+u[1],1,1),g,H,l,phi;formulation=:covariance,noise_order)
            a = ct.Midpoint.problem(q;substeps=ones(Int,20),gain_policy=:explicit)
            a.evaluate(a.meta.x0).L
        end
        @test all(0 .< gain_initial(1) .< gain_initial(0))
        function rollout(M)
            p = scalar(M,:covariance,1)
            a = ct.Midpoint.problem(p;L_guess=fill(0.4,1,1,M),substeps=ones(Int,M),gain_policy=:explicit)
            r = a.evaluate(a.meta.x0)
            [r.cost,r.P[end][1],r.Σ[end][1]]
        end
        x,y,z = rollout.((20,40,80))
        @test all(3.6 .< abs.((x-y)./(y-z)) .< 4.4)
        p = scalar(20,:covariance,0)
        @test_throws "Feedback gains are unbounded" solve(p;method,gain_policy=:explicit,L_ub=zeros(1,1))
        stiff = ct.Midpoint.problem(p;L_guess=fill(60.,1,1,20),gain_policy=:explicit)
        @test all(>=(4),stiff.counts)
        gains = stiff.e.nvar+1:length(stiff.meta.x0)
        @test all(==(60.), stiff.meta.x0[gains])
        @test all(==(-Inf), stiff.meta.lvar[gains])
        @test all(==(Inf), stiff.meta.uvar[gains])
        s = solve(p;method,L_guess=zeros(1,1,20),gain_policy=:explicit)
        @test s.status == :SOLVE_SUCCEEDED
        @test all(>(0), s.L)
        function gap(M)
            a = scalar(M,:cost_to_go,0)
            b = scalar(M,:covariance,0)
            base = ct.Midpoint.problem(a;substeps=ones(Int,M))
            cov = ct.Midpoint.problem(b;substeps=ones(Int,M),gain_policy=:explicit)
            abs(base.cb.obj(base.meta.x0)-cov.cb.obj(cov.meta.x0))
        end
        @test gap(80) < gap(40)/3.5
        # A sampled continuous gain held constant on each interval is a
        # different discretization. Its rollout must agree under refinement.
        function sampled_gap(M,order)
            q = scalar(M,:covariance,order)
            substeps = ones(Int,M)
            a = ct.Midpoint.problem(q;substeps,gain_policy=:eliminated)
            r = a.evaluate(a.meta.x0)
            b = ct.Midpoint.problem(q;substeps,L_guess=r.L,gain_policy=:explicit)
            fixed = b.evaluate(b.meta.x0)
            if order == 0
                base = ct.Midpoint.problem(scalar(M,:cost_to_go,0);substeps)
                @test a.cb.obj(a.meta.x0) ≈ base.cb.obj(base.meta.x0)
            else
                @test a.policy.stats[][2] < 1e-10
            end
            abs.([r.cost-fixed.cost,r.Σ[end][1]-fixed.Σ[end][1]])
        end
        for order in (0,1)
            @test all(sampled_gap(80,order) .< sampled_gap(40,order)/3.5)
        end
    end
end

@testset "Independent Riccati chains" begin
    mp = ContinuousTimeSOFFCExa.Midpoint
    n,N = 16,12
    mats(m) = [zeros(n,n) for _ in 1:m]
    flow = mp.flow_storage(n)
    A,D,Q = (-0.2Matrix{Float64}(I,n,n),diagm(fill(0.1,n)),diagm(fill(0.5,n)))
    mp.refresh_flow!(flow,0.01,A,D,Q)
    C = Matrix{Float64}(I,n,n)
    nodes = [(;fp=flow,fs=flow,c=(;D,Q,C,WC=D)) for _ in 1:N]
    r = (;nodes,dt=fill(0.01,N),allP=mats(N+1),allS=mats(N+1),
         U=[mp.lu_storage(n) for _ in 1:N],V=[mp.lu_storage(n) for _ in 1:N])
    w = (;r,seq=mats(6),lp=mats(N),ls=mats(N),chunk=[(;x=zeros(n,n),tmp=zeros(n,n),y=zeros(n,n))])
    mp.filter_steps!(w)
    mp.regulator_steps!(w)
    mp.filter_adjoint!(w)
    mp.regulator_adjoint!(w)
    arrays = [r.allP; r.allS; w.lp; w.ls]
    reference = copy.(arrays)
    foreach(M->fill!(M,NaN),[r.allP[2:end]; r.allS[1:end-1]; w.lp; w.ls])
    @test isfinite(mp.propagate!(w))
    mp.adjoints!(w)
    @test arrays == reference
    @test_throws SingularException mp.riccati_pair!(identity,_ -> throw(SingularException(1)),w)
end

@testset "Reduced deterministic and open-loop problems" begin
    ct = ContinuousTimeSOFFCExa
    mp = ct.Midpoint
    method = :reduced_kkt
    for p in (build_det(21),build_sooc(21))
        det = p isa DetProblem
        s = solve(p;method,hessian=det ? :exact : :approx)
        ref = solve(p;method,linear_solver=:mumps)
        @test s.status == ref.status == :SOLVE_SUCCEEDED
        @test s.objective ≈ ref.objective rtol=1e-8
        @test s.engine.nvar == s.engine.nominal.nvar
        @test s.engine.ncon == s.engine.nominal.ncon
        @test s.engine.cache[].solver.kkt.linear_solver.base isa ct.BlockTridiagSolver
        @test isempty(s.S) && isempty(s.L) && isempty(s.Σ)
        @test isempty(s.P) == det
        grid = nominal_grid(s)
        @test isnothing(grid.S) && isnothing(grid.L) && isnothing(grid.Σ)
        @test isnothing(grid.P) == det
        @test_throws ArgumentError feedback_gain_cov(s)
        @test grid.u == stack(s.nlp.u,grid.t)
        @test psd_report(s).ok
        @test resolve!(s.engine).objective ≈ s.objective rtol=1e-8
        @test solve(p;method,warm=warm_state(s)).objective ≈ s.objective rtol=1e-8
    end

    # Check the entire deterministic Lagrangian, including nonlinear mass and clocks.
    data = plant_data(11;Tmin=0.8,Tmax=3.)
    det = DetProblem(data,f_plant,ell_plant,phi_plant;mass_matrix=M_plant)
    a = mp.problem(det)
    cb = a.cb
    rng = MersenneTwister(44)
    v = a.meta.x0 + 0.02randn(rng,a.e.nvar)
    d,y = randn(rng,length(v)),randn(rng,a.e.ncon)
    laggrad(cb,x) = cb.grad!(similar(x),x) + midpoint_jacobian(cb,x,length(y))' * y
    function sparse_product(cb)
        n = length(v)
        H = sparse(cb.H.I,cb.H.J,cb.hess!(zeros(length(cb.H.I)),v,y),n,n)
        O = sparse(cb.O.I,cb.O.J,cb.objh!(zeros(length(cb.O.I)),v),n,n)
        Symmetric(H+O,:L) * d
    end
    @test sparse_product(cb) ≈ central_difference(x->laggrad(cb,x),v,d) rtol=1e-8

    # Variable terminal weight, multiplicative control dependence and a free clock.
    G(x,u,t) = reshape([0.,0.2+0.03u[1]^2+t/10],2,1)
    phi(x,t) = (1+t)*phi_plant(x,t)+x[1]^4
    p = SOOCProblem(data,f_plant,G,ell_plant,phi;mass_matrix=M_plant)
    b = mp.problem(p;substeps=fill(2,10))
    g = b.cb.grad!(similar(v),v)
    @test dot(g,d) ≈ central_difference(b.cb.obj,v,d) rtol=2e-7

    @testset "Exact stochastic Hessian products" begin
        # Mix time, mass, state and control dependence in both Riccati flows.
        drift(x,u,t) = f_plant(x,u,t)+[0.,x[1]*u[1]/4+0.2*u[1]^2]
        cost(x,u,t) = ell_plant(x,u,t)+0.01*x[2]*u[1]+0.02*x[1]^2*u[1]^2+0.002*x[1]^4
        obs(x,t) = [x[1]+0.1*x[2]^2]
        sensor(x,t) = reshape([0.3+0.01*x[1]^2],1,1)
        fb = SOFFCProblem(data,drift,G,obs,sensor,cost,phi;mass_matrix=M_plant,cross_terms=true)
        for model in (SOOCProblem(data,drift,G,cost,phi;mass_matrix=M_plant),fb)
            problem = mp.problem(model;substeps=[1+isodd(i) for i in 1:10])
            exact,_,nk = mp.newton_callbacks(problem)
            # Hold the weights fixed and differentiate the scalar contraction
            # independently, including mixed state, control and clock entries.
            k = problem.k
            z = problem.w.r.z[1] .+ 0.02randn(rng,length(problem.w.r.z[1]))
            Γ = randn(rng,k.edges[end])
            frozen = function (x)
                raw = zeros(eltype(x),length(Γ))
                k.values!(view(raw,k.idx),x)
                dot(Γ,raw)
            end
            H = zeros(length(nk.cols),length(nk.cols))
            mp.add_contracted!(H,k.contract,z,Γ,zeros(length(k.contract.rows)))
            @test H ≈ ct.ForwardDiff.hessian(frozen,z)[nk.cols,nk.cols] rtol=1e-11
            @test issymmetric(H)
            local_product = sparse_product(exact)
            @test nk.ready
            hv = mp.coupling!(local_product,nk,d)
            @test hv ≈ central_difference(x->laggrad(exact,x),v,d) rtol=1e-7
        end
        for model in (build_sooc(21),build_soffc(21))
            ref = solve(model;method,hessian=:approx)
            @test isnothing(ref.engine.cache[].solver.kkt.linear_solver.newton)
            for linear_solver in (:blocktridiag,:mumps)
                options = model isa SOOCProblem && linear_solver === :blocktridiag ? (;) : (;hessian=:exact)
                sol = solve(model;method,linear_solver,options...)
                @test sol.status == :SOLVE_SUCCEEDED
                @test sol.objective ≈ ref.objective rtol=1e-8
                ips = sol.engine.cache[].solver
                nk = ips.kkt.linear_solver.newton
                @test nk.iterations > 0
                MadNLP.eval_lag_hess_wrapper!(ips,ips.kkt,ips.x,ips.y;is_resto=true)
                @test !nk.ready && !nk.active
                update_boundary!(sol.engine;x0=[0.8,0.1])
                @test resolve!(sol.engine).status == :SOLVE_SUCCEEDED
            end
        end
    end

    # With no drift the analytic covariance is P0 + t G² and trapezoidal
    # quadrature is exact. Open-loop control needs no invertible R.
    data1 = ProblemData(;nx=1,nu=1,nw=1,N=12,T=2.,x0=[0.],P0=fill(0.1,1,1))
    q = SOOCProblem(data1,(x,u,t)->[u[1]],(x,u,t)->fill(0.5,1,1),
        (x,u,t)->x[1]^2,(x,t)->2x[1]^2;l_mean=(x,u,t)->u[1]^2)
    s = solve(q;method,substeps=fill(3,11))
    @test s.status == :SOLVE_SUCCEEDED
    @test vec(s.nlp.P.values) ≈ 0.1 .+ 0.25 .* s.nlp.P.t
    @test s.objective ≈ 1.9 atol=1e-8
    update_boundary!(s.engine;P0=fill(0.2,1,1))
    @test resolve!(s.engine).objective ≈ 2.3 atol=1e-8
    @test s.nlp.P(0.) == fill(0.1,1,1)
end
