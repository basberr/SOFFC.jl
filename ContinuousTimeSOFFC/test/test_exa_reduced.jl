# From the repository root, julia --project=. ContinuousTimeSOFFC/test/test_exa_reduced.jl
module ExaReducedTests
using Test, LinearAlgebra, ContinuousTimeSOFFC
import ContinuousTimeSOFFCExa
import ContinuousTimeSOFFCExa: InRegion, Interval, Disk, nominal_grid
import ContinuousTimeSOFFC: Dimensions, ProblemData, build_funcs
import Serialization
const CT = ContinuousTimeSOFFC
const CTE = ContinuousTimeSOFFCExa
const ext = Base.get_extension(CT, :ContinuousTimeSOFFCExaExt)

drift(s,u,t, p) = ([u[1]-0.2s[1]], fill(0.1+0.02u[1],1,1))
cost(s,u,t, p) = (5*(s[1]-t/p.T)^2 + 0.5u[1]^2 + 1, 50*(s[1]-1)^2)
sensor(s,t, p) = ([s[1]], fill(p.η + 0.01s[1],1,1))
function setup(;free=false, r=1.0, costs=cost)
    d = Dimensions(N=21,nx=1,nu=1,nw=1,ny=1,nn=1)
    bounds = free ? (;T_min=0.5,T_max=4.0) : (;)
    settings = (; u_min=[-10.], u_max=[10.], x0=[0.], P0=fill(0.01,1,1),
        T=1.5, cost_scale=r, bounds...)
    o = ProblemData(d, (η=0.2,); settings...)
    o,build_funcs(drift,costs,sensor,o)
end

function check_cost(prob)
    expected = prob.cost
    prob.cost = NaN
    @test compute_cost!(prob) === nothing
    @test prob.cost ≈ expected rtol=1e-10
end

function check_reduced()
    o,f = setup()
    b = ExaBackend(method=:reduced_kkt)
    @test ExaBackend(b;eval_on=:host).eval_on === :host
    @test_throws "eval_on=:host or :auto" ExaBackend(b;eval_on=:device)
    @test_throws "eval_on=:host or :auto" ExaBackend(eval_on=:device,kwargs=(;method=:reduced_kkt))
    @test ExaBackend(eval_on=:device).method === :full_kkt
    legacy = ExaBackend(formulation=:covariance,
        kwargs=(; method=:reduced_kkt, gain_policy=:explicit, substeps=:auto))
    @test legacy.method === :reduced_kkt && legacy.gain_policy === :explicit
    @test legacy.kwargs == (; substeps=:auto)
    @test ExaBackend(legacy; method=:full_kkt).method === :full_kkt
    opts = (;print_iter=false,tol=1e-8)
    @test ExaBackend().method == :full_kkt
    @test ExaBackend(b;cross_terms=true).method == :reduced_kkt
    det = build_det(o,f,b;problem_name="midpoint_det")
    @test isnothing(det.exa_stats)
    sooc = build_sooc(o,f,b;problem_name="midpoint_sooc")
    @test det.discretization == sooc.discretization == :implicit_midpoint
    solve!(det; init=0.,save_inifile=true,opts...)
    @test is_solved(det)
    @test nominal_grid(det.sol).P === nothing
    solve!(sooc;init=det.sol,save_inifile=true,opts...)
    @test is_solved(sooc) && isnothing(sooc.ini.p)
    @test sooc.ini.u_mid == det.sol.nlp.u.values
    @test sooc.cost > det.cost
    @test nominal_grid(sooc.sol).P == sooc.sol.nlp.P.values[:,sooc.sol.nlp.nodes]
    for prob in (det,sooc)
        check_cost(prob)
        grid = nominal_grid(prob.sol)
        @test grid.u == stack(prob.sol.nlp.u,grid.t)
        @test isnothing(grid.S) && isnothing(grid.L) && isnothing(grid.Σ)
        path = ext._warm_path(prob)
        @test isfile(path)
        if prob === sooc
            # Old files stored the previous grid. It must not pin :auto.
            saved = Serialization.deserialize(path)
            Serialization.serialize(path,merge(saved,(;substeps=fill(7,20))))
        end
        grid_nodes = prob.sol.nlp.nodes
        value = prob.cost
        solve!(prob;init=:file,opts...)
        @test is_solved(prob) && prob.cost ≈ value
        @test prob.sol.nlp.nodes == grid_nodes
        @test CTE.solver_stats(prob).iter == 0
        @test prob.exa_stats.status === :SOLVE_SUCCEEDED
        engine = prob.engine.engine
        solve!(prob;iterative=true,opts...)
        @test is_solved(prob) && prob.engine.engine === engine
        @test prob.exa_stats.iter == engine.cache[].solver.cnt.k
        @test isfinite(prob.exa_stats.primal_feas) && isfinite(prob.exa_stats.dual_feas)
    end
    cold = build_det(o,f,ExaBackend(b;kwargs=(;warm_state=false));problem_name="no_restart")
    solve!(cold;init=det.sol,save_inifile=true,opts...)
    @test is_solved(cold)
    @test !isfile(ext._warm_path(cold))
    solve!(cold,JuMPBackend();save_inifile=false,opts...)
    @test is_solved(cold) && isnothing(cold.sol.nlp)
    @test ext._midpoint_controls(cold.sol) == ext._midpoint_controls(cold.sol.u)
    solve!(cold,b;iterative=true,save_inifile=false,opts...)
    @test is_solved(cold) && !isnothing(cold.sol.nlp)
    tr_det = Traj(det)
    @test isfinite(first(simulate!(tr_det,det;dt=det.sol.T/40)))
    @test tr_det.ū[:,2:2:end] ≈ det.sol.nlp.u.values
    tr = Traj(sooc;n=2)
    @test isfinite(first(simulate!(tr,sooc;dt=sooc.sol.T/40)))
    @test tr.ū[:,2:2:end] ≈ sooc.sol.nlp.u.values
    s = build_soffc(o,f,b;problem_name="reduced_wrapper")
    @test s.discretization == :implicit_midpoint
    solve!(s; init=det.sol,autoscale=true,nlp_scaling=true,save_inifile=true,opts...)
    @test is_solved(s)
    @test isnothing(s.ini.p) && isnothing(s.ini.s)
    nlp = s.sol.nlp
    grid = nominal_grid(s.sol)
    @test grid.t == nlp.x.t == nlp.P.t[nlp.nodes]
    @test grid.P == nlp.P.values[:,nlp.nodes]
    @test grid.S == nlp.S.values[:,nlp.nodes]
    @test grid.Σ == nlp.Σ.values[:,nlp.nodes]
    @test grid.u == stack(nlp.u,grid.t) && size(nlp.u.values)==(1,20)
    @test s.lqg.L == map(nlp.L,grid.t)
    @test s.lqg.Σ == map(nlp.Σ,grid.t)
    @test any(!iszero,s.lqg.Σ)
    @test_throws ArgumentError CT.solve_discrete_Σ!(s.lqg)
    build_iniguess(s,sooc.sol)
    @test s.ini.u_mid == sooc.sol.nlp.u.values
    @test grid.L == stack(s.lqg.L)
    @test isfile(ext._warm_path(s))
    from_file = build_soffc(o,f,b;problem_name=s.problem_name)
    solve!(from_file;init=:file,opts...)
    @test is_solved(from_file)
    @test from_file.exa_stats.iter == 0
    @test from_file.cost ≈ s.cost rtol=1e-7
    @test from_file.sol.nlp.u.values ≈ nlp.u.values rtol=1e-6
    @test from_file.sol.nlp.nodes == nlp.nodes
    e = from_file.engine.engine
    bad = copy(e.cache[].last)
    bad[1] = NaN
    st = (;solution=bad,objective=Inf,status=CTE.MadNLP.MAXIMUM_ITERATIONS_EXCEEDED,iter=3)
    failed = CTE._finish(e,st,0.,true,true)
    ext._store_exa_soffc!(from_file,failed,false)
    @test !is_solved(from_file) && isnothing(from_file.lqg)
    @test isempty(from_file.sol.p) && isnothing(nominal_grid(from_file.sol).L)
    traj = Traj(s;n=2)
    @test isfinite(first(simulate!(traj,s;force_discretization=true,ff_control=true,dt=s.sol.T/40)))
    @test traj.us[:,2:2:end,1] ≈ nlp.u.values
    old = nlp.L(0.3)
    engine = s.engine.engine
    set_par!(s;η=0.21)
    solve!(s;iterative=true,opts...)
    @test is_solved(s) && s.engine.engine === engine
    @test nlp.L(0.3) == old
    reduced_cov = ExaBackend(b;noise_order=1)
    @test reduced_cov.gain_policy === :auto
    @test ExaBackend(method=:reduced_kkt,formulation=:covariance).gain_policy === :eliminated
    @test ExaBackend(reduced_cov;method=:full_kkt).gain_policy === :explicit
    @test ExaBackend(reduced_cov;noise_order=0).gain_policy === :auto
    @test ExaBackend(ExaBackend(noise_order=1);method=:reduced_kkt).gain_policy === :auto
    held = ExaBackend(reduced_cov;gain_policy=:explicit)
    @test ExaBackend(held;linear_solver=:mumps).gain_policy === :explicit
    for (policy,bc) in ((:explicit,held),(:eliminated,reduced_cov))
        c = build_soffc(o,f,bc;problem_name=s.problem_name)
        @test c.formulation === :covariance
        set_par!(c;η=0.21)
        solve!(c;init=s.sol,opts...)
        @test is_solved(c)
        @test c.ini.u_mid == s.sol.nlp.u.values
        @test c.engine.engine.gain_policy == policy
        @test isnothing(c.sol.nlp.S) == (policy == :explicit)
        @test isnothing(c.sol.s) == (policy == :explicit)
        @test c.sol.σ == c.sol.nlp.Σ.values[:,c.sol.nlp.nodes]
        @test c.lqg.L == map(c.sol.nlp.L,c.sol.t)
        replay = Traj(c;n=2)
        @test isfinite(first(simulate!(replay,c;force_discretization=true,dt=c.sol.T/40)))
        @test replay.t[2:2:end] == c.sol.nlp.u.t
        for (i,t) in enumerate(c.sol.nlp.u.t)
            xhat = replay.x̂s[:,2i,1]
            command = c.sol.nlp.u(t) - c.sol.nlp.L(t)*(xhat-c.sol.nlp.x(t))
            @test replay.us[:,2i,1] ≈ command
        end
    end
    solve!(s,ExaBackend();opts...)
    @test is_solved(s) && isnothing(s.sol.nlp)
    @test s.engine.engine.cache[].solver.kkt.linear_solver isa CTE.SweepSolver
    @test !all(isone,CTE.scales_P(s.engine.engine))
    @test_throws ArgumentError nominal_grid(s.sol)
    solve!(s,b;iterative=true,opts...)
    @test is_solved(s) && s.discretization == :implicit_midpoint
    @test_throws ArgumentError solve!(s,ExaBackend(b;gain_policy=:eliminated);opts...)
    @test_throws ArgumentError solve!(s,ExaBackend(method=:bad);opts...)
    of,ff = setup(free=true)
    for build in (build_det,build_sooc)
        prob = build(of,ff,b)
        solve!(prob;init=0.5,opts...)
        @test is_solved(prob)
        @test 0.5 <= prob.sol.T <= 4.0 && prob.sol.T == prob.sol.nlp.x.t[end]
        check_cost(prob)
        # A failed free-time iterate can have no usable midpoint grid.
        engine = prob.engine.engine
        invalid = copy(engine.cache[].last)
        invalid[engine.nominal.oclk+1] = prob isa CT.Sooc ? NaN : -1.0
        stats = (; solution=invalid, objective=Inf, status=CTE.MadNLP.MAXIMUM_ITERATIONS_EXCEEDED, iter=3)
        failed = CTE._finish(engine, stats, 0., true, true)
        @test isnothing(failed.nlp)
        if prob isa CT.Sooc
            result = (; solution=failed, status=:INNER_FAILED, violation=Inf, objective=Inf)
            @test_logs (:warn, r"chance solve returned INNER_FAILED") begin
                ext._store_exa_openloop!(prob, result; chance=true, save_inifile=false)
            end
            @test first(prob.sol.t) == 0 && all(isnan, prob.sol.t[2:end])
        else
            ext._store_exa_openloop!(prob, failed; chance=false, save_inifile=false)
        end
        @test !is_solved(prob) && prob.cost == Inf
    end
    @testset "Cost on unequal moment grids" begin
        # Mean-only penalties contribute to the value but leave Q unchanged.
        extra(s,u,t, p) = (cost(s,u,t, p)..., s[1]^2, 2s[1]^2)
        om,fm = setup(r=2.0, costs=extra)
        substeps = repeat([2,1,3,4],5)
        prob = build_sooc(om,fm,ExaBackend(b;kwargs=(;substeps)))
        solve!(prob;init=0.,save_inifile=false,opts...)
        @test is_solved(prob)
        check_cost(prob)
        # The first interior sample contributes half of each adjacent step.
        before = prob.cost
        prob.sol.nlp.P.values[1,2] += 0.1
        compute_cost!(prob)
        @test prob.cost - before ≈ 0.1 * (2 * 5) * (prob.sol.T / 20) / substeps[1]
    end
    ft = build_soffc(of,ff,b)
    solve!(ft;init=0.5,opts...)
    @test is_solved(ft)
    @test 0.5 <= ft.sol.T <= 4.0 && ft.sol.nlp.P.t[end] == ft.sol.T
    for order in 0:1
        cov = ExaBackend(b;formulation=:covariance,noise_order=order)
        solve!(ft,cov;init=ft.sol,opts...)
        @test is_solved(ft) && 0.5 <= ft.sol.T <= 4.
        @test ft.sol.nlp.Σ.t[end] == ft.sol.T
    end
    # The reference and the moving target both use the optimized duration.
    goal = InRegion((x,t,p)->x[1]-t/p.tf, Interval(-1.,1.))
    timed = ExaBackend(b;noise_order=1,chance_terminal=goal,
                       chance_path=(x,t,p)->x[1]-t/p.tf-1.)
    solve!(ft,timed;init=ft.sol,opts...)
    @test is_solved(ft) && last(ft.chance.history).hit >= timed.terminal_probability
    @test ft.sol.T == ft.sol.t[end] == ft.sol.nlp.Σ.t[end]
    @test length(ft.chance.margins) == of.dim.N+1
end

function check_restarts()
    opts = (; save_inifile=false, print_iter=false, tol=1e-8)
    for method in (:full_kkt, :reduced_kkt)
        o, f = setup()
        det = build_det(o, f, ExaBackend(; method))
        solve!(det; init=0., opts...)
        @test is_solved(det) && maximum(det.sol.u) > 0.1
        old = det.engine.engine
        @test old.cache[].solver.opt.max_iter == 500
        p = ext._exa_problem(:det, o, f, "")
        @test CTE.is_solved(CTE.solve(p; method, init=det.sol))
        nodes = reshape(collect(range(-1.,1.;length=o.dim.N)),1,:)
        build_iniguess(det, (-1.,1.))
        start = CTE.build_iniguess(p, nodes; method)
        @test start.x ≈ det.ini.x atol=1e-8
        @test start.u ≈ (method === :full_kkt ? det.ini.u[:,2:end] : ext._midpoint_controls(det.ini))
        det.data.bounds.u_max[1] = 0.1
        solve!(det; iterative=true, opts...)
        @test is_solved(det) && det.engine.engine !== old
        # Node interpolation clips endpoints. Check the actual NLP variables.
        u = method === :full_kkt ? det.sol.u[:,2:end] : det.sol.nlp.u.values
        @test maximum(u) <= 0.1 + 1e-7
    end

    o, f = setup()
    substeps = ones(Int, o.dim.N - 1)
    b = ExaBackend(method=:reduced_kkt, formulation=:covariance, gain_policy=:explicit,
        kwargs=(; substeps, warm_state=false))
    cfg = build_soffc(o, f, b)
    solve!(cfg; init=0., opts...)
    @test is_solved(cfg)
    old = cfg.engine.engine
    L = stack(cfg.sol.nlp.L, cfg.sol.nlp.u.t)
    @test !iszero(L)
    start = CTE.build_iniguess(old.prob, cfg.sol; method=:reduced_kkt)
    @test start.L == L && start.u == cfg.sol.nlp.u.values
    copy_cfg = build_soffc(o, f, b)
    build_iniguess(copy_cfg, cfg.sol)
    @test copy_cfg.ini.L_mid == L
    # A mutated grid option rebuilds the model while preserving the held gains.
    substeps[1] = 2
    solve!(cfg; iterative=true, opts...)
    @test is_solved(cfg) && cfg.engine.engine !== old
    e = cfg.engine.engine
    @test e.cache[].a.counts == substeps
    @test e.cache[].a.meta.x0[e.nominal.nvar+1:end] ≈ vec(L)
    solve!(cfg; iterative=true, opts...)
    @test is_solved(cfg) && cfg.engine.engine === e
end

@testset "ExaBackend reduced KKT" begin
    original = CT.DIR_REF[]
    try
        set_directories(mktempdir())
        @testset "Iterative updates and held gains" check_restarts()
        check_reduced()
    finally
        set_directories(original)
    end
end
end
