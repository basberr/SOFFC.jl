module ExaChanceTests

using Test, ContinuousTimeSOFFC, ContinuousTimeSOFFCExa
import ContinuousTimeSOFFCExa: InRegion, Interval, Disk
import ContinuousTimeSOFFC: Dimensions, ProblemData, build_funcs
const ext = Base.get_extension(ContinuousTimeSOFFC, :ContinuousTimeSOFFCExaExt)

# Only position is observed. Both process and observation noise depend on the plan.
dynamics(s,u,t, p) = ([s[2], u[1] - 0.2s[2]], reshape([0., 0.05 + 0.01u[1]],2,1))
costs(s,u,t, p) = (0.1s[1]^2 + 0.1s[2]^2 + 0.5u[1]^2, 20(s[1]-1)^2 + s[2]^2)
sensor(s,t, p) = ([s[1]], fill(p.η + 0.01s[1],1,1))
position(x,t) = x[1]
path(x,t,p) = x[2]^2 - 4 - t*p.η

@testset "ExaBackend state chance constraints" begin
    base = ExaBackend(method=:reduced_kkt)
    b = ExaBackend(; chance_bounds=0.95, chance_path=path, path_probability=0.9)
    @test b.method === :reduced_kkt
    @test ExaBackend(chance_bounds=0.95).method === :reduced_kkt
    @test ExaBackend(chance_path=path).method === :reduced_kkt
    @test ExaBackend(chance_terminal=InRegion(position,Interval(0.,1.))).method === :reduced_kkt
    @test ExaBackend(ExaBackend(); chance_bounds=0.95).method === :full_kkt
    @test b.formulation === :covariance && b.gain_policy === :eliminated
    cleared = ExaBackend(b; chance_bounds=nothing, chance_path=nothing)
    @test cleared.formulation === :cost_to_go && cleared.gain_policy === :explicit
    @test cleared.path_probability == b.path_probability
    @test ExaBackend(b; method=:full_kkt).gain_policy === :explicit
    @test ExaBackend(b; noise_order=1).chance_path === path
    @test_throws ArgumentError ExaBackend(chance_bounds=true)
    @test_throws ArgumentError ExaBackend(chance_path=path,path_probability=(.95,1.))
    @test_throws ArgumentError ExaBackend(chance_path=path,path_probability=NaN)
    @test_throws ArgumentError ExaBackend(terminal_probability=.5)
    @test_throws ArgumentError ExaBackend(chance_bounds=0.95, formulation=:cost_to_go)
    @test ExaBackend(b; eltype=Float32).eltype === Float32
    @test_throws ArgumentError ExaBackend(kwargs=(;chance_bounds=0.9))
    @test JuMPBackend(chance_bounds=true).chance_bounds

    d = Dimensions(N=11,nx=2,nu=1,nw=1,ny=1,nn=1)
    settings = (; T=1.5, x0=zeros(2), P0=[.001 0.; 0. .001],
                        x_max=[.9, Inf], u_min=[-5.], u_max=[5.])
    o = ProblemData(d, (η=0.2,); settings...)
    f = build_funcs(dynamics,costs,sensor,o)
    target = InRegion(position,Interval(0.5,1.1))
    b = ExaBackend(b; noise_order=1, chance_terminal=target, terminal_probability=0.9)
    s = build_soffc(o,f,b)
    @test isnothing(s.chance)
    solve!(s; init=0., print_iter=false)
    @test is_solved(s)
    r = s.chance
    @test r.status === :SOLVE_SUCCEEDED
    @test s.exa_stats.status === r.status
    @test s.exa_stats.iter == sum(h.iter for h in r.history)
    @test s.exa_stats.time == sum(h.time for h in r.history)
    @test r.violation <= 1e-6
    @test length(r.margins) == length(r.multipliers) == 2d.N+1
    @test maximum(r.multipliers) > 0
    @test last(r.history).hit ≈ 0.9 - last(r.margins)
    @test s.cost == r.objective
    @test size(s.lqg.K[end]) == (2,1)
    @test s.lqg.K[1][1] ≈ 0.001/(0.2^2 + 0.01^2*0.001)

    p = ext._exa_problem(:soffc,o,f,""; noise_order=1, formulation=:covariance)
    direct = solve_chance(p; chance_bounds=.95, chance_path=path, path_probability=.9,
        chance_terminal=target, terminal_probability=.9,
        init=(; x=s.ini.x, u=ext._midpoint_controls(s.ini)))
    @test direct.status === :SOLVE_SUCCEEDED
    @test is_solved(direct.solution)
    @test ContinuousTimeSOFFCExa.is_solved(direct)
    @test s.cost ≈ direct.objective
    @test s.sol.x ≈ direct.solution.x
    @test s.sol.p ≈ direct.solution.P
    @test s.sol.σ ≈ direct.solution.Σ
    @test s.lqg.L ≈ map(direct.solution.nlp.L,s.sol.t)
    @test r.margins ≈ direct.margins
    @test r.multipliers ≈ direct.multipliers

    single = build_soffc(o,f,ExaBackend(b; eltype=Float32))
    solve!(single; init=0., print_iter=false)
    @test is_solved(single)
    @test last(single.chance.history).inner_tol ≈ 1f-4
    @test single.chance.violation <= 1e-4
    @test single.cost ≈ s.cost rtol=2e-3

    # The first inner solve succeeds before the constraint multipliers settle.
    limited = ExaBackend(b; kwargs=(; max_outer=1))
    solve!(s,limited; iterative=true, print_iter=false)
    @test !is_solved(s)
    @test s.chance.status === :OUTER_LIMIT
    @test only(s.chance.history).status === :SOLVE_SUCCEEDED
    @test s.exa_stats.status === :OUTER_LIMIT
    @test s.exa_stats.inner_status === :SOLVE_SUCCEEDED
    @test isnothing(s.engine)

    set_par!(s; η=0.25)
    solve!(s,b; iterative=true, print_iter=false)
    @test is_solved(s)
    @test s.lqg.K[1][1] ≈ 0.001/(0.25^2 + 0.01^2*0.001)
    infeasible = ExaBackend(b; chance_path=(x,t)->x[1]+1)
    @test_throws ArgumentError solve!(s,infeasible; iterative=true, print_iter=false)
    @test !is_solved(s) && isnothing(s.chance)

    held = ExaBackend(base; chance_path=path, gain_policy=:explicit)
    solve!(s,held; iterative=true, warm_start=true, print_iter=false)
    @test is_solved(s) && isnothing(s.sol.nlp.S)
    @test length(s.chance.margins) == d.N

    full = ExaBackend(b; method=:full_kkt, chance_terminal=nothing, noise_order=0)
    solve!(s,full; init=0., print_iter=false)
    @test is_solved(s)
    @test only(s.chance.history).update === :native
    @test s.chance.violation <= 1e-6
    @test !isnothing(s.sol.σ)

    # Direct full KKT adds one joint inequality. Sweeps keeps the outer update.
    disk = InRegion((x,t)->x[1:2], Disk((0.75,0.5), 1.0))
    native = ExaBackend(full; chance_terminal=disk)
    solve!(s,native; iterative=true, print_iter=false)
    @test is_solved(s)
    @test only(s.chance.history).update === :native
    @test only(s.chance.history).hit ≈ native.terminal_probability - last(s.chance.margins)
    @test only(s.chance.history).hit >= native.terminal_probability - 1e-6
    swept = ExaBackend(full; linear_solver=:sweeps, chance_terminal=disk)
    solve!(s,swept; iterative=true, autoscale=true, print_iter=false)
    @test is_solved(s)
    @test first(s.chance.history).update !== :native
    @test last(s.chance.history).hit >= swept.terminal_probability - 1e-6

    solve!(s,ExaBackend(); iterative=true, print_iter=false)
    @test is_solved(s) && isnothing(s.chance)
end

# A constant random drift ξ is inferred from noisy position measurements.
drift_ξ(s,u,t, p) = ([u[1]+s[2],0.],reshape([.05+.01u[1],0.],2,1))
cost_ξ(s,u,t, p) = (1+.5u[1]^2,20(s[1]-1)^2)

@testset "Free duration and partial observations with uncertain drift" begin
    d = Dimensions(N=11,nx=2, nξ=1,nu=1,nw=1,ny=1,nn=1)
    settings = (;T=1.5,T_min=.4,T_max=2.,x0=zeros(2),P0=[.001 0.; 0. .01],
                        x_max=[Inf,.5],u_min=[-5.],u_max=[5.])
    o = ProblemData(d, (η=.2,); settings...)
    f = build_funcs(drift_ξ,cost_ξ,sensor,o)
    b = ExaBackend(method=:full_kkt,noise_order=1,chance_bounds=.95)
    s = build_soffc(o,f,b)
    solve!(s;init=0.,print_iter=false)
    @test is_solved(s)
    prev = s.sol
    @test abs(prev.T-o.T) > .1
    @test length(s.chance.margins) == d.N
    @test s.chance.margins[1] ≈ -.5+1.6448536269514722sqrt(.01+1e-12)
    @test size(s.lqg.K[end]) == (2,1)
    @test abs(s.lqg.K[end][2,1]) > 1e-5
    @test prev.L == stack(s.lqg.L)
    @test isfinite(first(simulate!(Traj(s;n=2),s;force_discretization=true,dt=prev.T/40)))

    p = ext._exa_problem(:soffc,o,f,"";noise_order=1,formulation=:covariance)
    for method in (:full_kkt, :reduced_kkt)
        @test_throws ArgumentError ContinuousTimeSOFFCExa.build_iniguess(p,prev;method,tf_guess=-Inf)
    end
    build_iniguess(s,prev)
    for ini in (prev,s.ini)
        start = ext._exa_guess(p,ini,ext._to_exa_u(ini.u),false)
        @test start.init.tf ≈ prev.T
        @test start.init.P ≈ prev.p
        @test start.init.Σ ≈ prev.σ
        @test start.L_guess ≈ prev.L[:,:,2:end]
    end
    # An explicit backend trajectory replaces the wrapper's gains too.
    # An incompatible stale gain would otherwise fail the model shape check.
    explicit = ContinuousTimeSOFFCExa.build_iniguess(p,prev)
    override = ExaBackend(noise_order=1,kwargs=(;init=explicit))
    opts = ContinuousTimeSOFFC.SolveOptions(print_iter=false)
    result = ext._exa_solve(p,override,opts;init=explicit,L_guess=zeros(1,1,1))
    @test ContinuousTimeSOFFCExa.is_solved(result)
    for init in ((;iterative=true),(;init=prev))
        solve!(s;init...,print_iter=false,warm_start=true)
        @test is_solved(s)
        @test s.sol.T ≈ prev.T atol=1e-4
    end
end
end
