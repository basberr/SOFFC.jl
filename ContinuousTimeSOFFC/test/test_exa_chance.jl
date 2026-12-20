module ExaChanceTests

using Test, ContinuousTimeSOFFC, ContinuousTimeSOFFCExa
const ext = Base.get_extension(ContinuousTimeSOFFC, :ContinuousTimeSOFFCExaExt)

# Only position is observed. Both process and observation noise depend on the plan.
dynamics(s,u,t,ξ,xr;ocp) = ([s[2], u[1] - 0.2s[2]], reshape([0., 0.05 + 0.01u[1]],2,1))
costs(s,u,t,ξ,xr;ocp) = (0.1s[1]^2 + 0.1s[2]^2 + 0.5u[1]^2, 20(s[1]-1)^2 + s[2]^2)
sensor(s,t,ξ;ocp) = ([s[1]], fill(ocp.par.η + 0.01s[1],1,1))
position(x,t) = x[1]
path(x,t,p) = x[2]^2 - 4 - t*p.η

@testset "ExaBackend state chance constraints" begin
    base = ExaBackend(method=:reduced_kkt)
    b = ExaBackend(base; chance_bounds=0.95, chance_path=path, path_probability=0.9)
    @test b.formulation === :covariance && b.gain_policy === :eliminated
    cleared = ExaBackend(b; chance_bounds=nothing, chance_path=nothing)
    @test cleared.formulation === :cost_to_go && cleared.gain_policy === :explicit
    @test cleared.path_probability == b.path_probability
    @test ExaBackend(b; method=:full_kkt).gain_policy === :explicit
    @test ExaBackend(b; noise_order=1).chance_path === path
    @test_throws ArgumentError ExaBackend(chance_bounds=true)
    @test_throws ArgumentError ExaBackend(chance_bounds=0.95, formulation=:cost_to_go)
    @test_throws ArgumentError ExaBackend(b; eltype=Float32)
    @test_throws ArgumentError ExaBackend(kwargs=(;chance_bounds=0.9))
    @test JuMPBackend(chance_bounds=:state).chance_bounds === :state

    d = Dimensions(N=11,ns=2,nu=1,nw=1,ny=1,nn=1)
    settings = Settings(d; T=1.5, s0=zeros(2), P0=[.001 0.; 0. .001],
                        smax=[.9, Inf], umin=[-5.], umax=[5.])
    o = Ocp(d,(η=0.2,),settings)
    f = build_funcs(dynamics,costs,sensor,o)
    target = InRegion(position,Interval(0.5,1.1))
    b = ExaBackend(b; noise_order=1, chance_terminal=target, terminal_probability=0.9)
    s = build_soffc(o,f,b)
    @test isnothing(s.chance)
    solve!(s; init=0., print_iter=false)
    @test is_solved(s)
    r = s.chance
    @test r.status === :SOLVE_SUCCEEDED
    @test r.violation <= 1e-6
    @test length(r.margins) == length(r.multipliers) == 2d.N+1
    @test maximum(r.multipliers) > 0
    @test last(r.history).hit ≈ 0.9 - last(r.margins)
    @test s.cost == r.objective
    @test size(s.lqg.K[end]) == (2,1)
    @test s.lqg.K[1][1] ≈ 0.001/(0.2^2 + 0.01^2*0.001)

    p = ext._exa_problem(:soffc,o,f,""; noise_order=1, formulation=:covariance)
    direct = solve_chance(p; chance_bounds=.95, chance_path=path, path_probability=.9,
        chance_terminal=InRegion((x,t,p)->x[1],target.region), terminal_probability=.9,
        guess=(; x=s.ini.x, u=ext._midpoint_controls(s.ini)))
    @test direct.status === :SOLVE_SUCCEEDED
    @test s.cost ≈ direct.objective
    @test s.sol.x ≈ direct.solution.x
    @test s.sol.p ≈ direct.solution.P
    @test s.sol.σ ≈ direct.solution.Σ
    @test s.lqg.L ≈ map(direct.solution.nlp.L,s.sol.t)
    @test r.margins ≈ direct.margins
    @test r.multipliers ≈ direct.multipliers

    # The first inner solve succeeds before the constraint multipliers settle.
    limited = ExaBackend(b; kwargs=(; max_outer=1))
    solve!(s,limited; iterative=true, print_iter=false)
    @test !is_solved(s)
    @test s.chance.status === :OUTER_LIMIT
    @test only(s.chance.history).status === :SOLVE_SUCCEEDED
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

    # A bounded region uses the outer iteration even with full KKT.
    disk = InRegion((x,t)->x[1:2], Disk((0.75,0.5), 1.0))
    swept = ExaBackend(full; linear_solver=:sweeps, chance_terminal=disk)
    solve!(s,swept; iterative=true, autoscale=true, print_iter=false)
    @test is_solved(s)
    @test last(s.chance.history).hit >= swept.terminal_probability - 1e-6

    solve!(s,ExaBackend(); iterative=true, print_iter=false)
    @test is_solved(s) && isnothing(s.chance)
end
end
