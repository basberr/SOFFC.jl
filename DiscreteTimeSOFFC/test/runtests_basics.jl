using Test
using Logging
global_logger(ConsoleLogger(stderr, Warn))

using LinearAlgebra
using Random, Statistics
using DiscreteTimeSOFFC

@testset "Fixed endpoints and deferred SOFFC setup" begin
    dim = Dimensions(N=5, ns=1, nu=1, nw=1, ny=1)
    dyn(s, u, t, ξ, xr; ocp) = ([u[1]], [0.2;;], [s[1] - 1e-6;;])
    cost(s, u, t, ξ, xr; ocp) = (s[1]^2 + u[1]^2, s[1]^2)
    out(s, t, ξ; ocp) = (copy(s), [1.0;;])
    set = Settings(dim; T=1.0, s0=[2.0], smin=[1.0], smax=[3.0], sf=[4.0])
    ocp = Ocp(dim, (;), set)
    fun = build_funcs(dyn, cost, out, ocp)
    @test build_soffc(ocp, fun).lqg === nothing
    @test_throws ArgumentError solve!(build_det(ocp, fun); init=0.0, print_iter=false)
end

@testset "Bi-level search from an endpoint" begin
    dim = Dimensions(N=5, ns=1, nu=1, nw=1, ny=1)
    dyn(s, u, t, ξ, xr; ocp) = ([u[1]], [0.2;;])
    cost(s, u, t, ξ, xr; ocp) = (s[1]^2 + u[1]^2, s[1]^2)
    out(s, t, ξ; ocp) = (copy(s), [1.0;;])
    ocp = Ocp(dim, (;), Settings(dim; T=1.0, s0=[0.0]))
    sf = build_soffc(ocp, build_funcs(dyn, cost, out, ocp))
    @test_throws ArgumentError solve!(sf; λ=-0.1)
    solve!(sf; λ=0.0, print_iter=false)
    @test is_solved(sf) && sf.λ == 0.0
    @test isfinite(solve!(sf; bilevel_approx=true, print_iter=false))
    @test is_solved(sf) && 0.0 <= sf.λ <= 1.0
end

# ============================================================
#  1. Settings – s0/sf boundary condition fields
# ============================================================

@testset "Settings – s0/sf boundary fields" begin
    dim = Dimensions(N=5, ns=2, nξ=1, nu=1, ny=2, nw=1, nn=2)

    # Defaults: free (±Inf)
    set = Settings(dim)
    @test all(set.s0min .== -Inf) && all(set.s0max .== Inf)
    @test all(set.sfmin .== -Inf) && all(set.sfmax .== Inf)
    @test length(set.s0min) == 2 && length(set.s0max) == 2   # ns
    @test length(set.sfmin) == 2 && length(set.sfmax) == 2

    # s0 shortcut → equality bounds
    set = Settings(dim; s0=[0.5, 1.0, 0.0])
    @test set.s0min == [0.5, 1.0, 0.0]
    @test set.s0max == [0.5, 1.0, 0.0]

    # sf shortcut → equality bounds
    set = Settings(dim; sf=[0.1, 0.2, 0.3])
    @test set.sfmin == [0.1, 0.2, 0.3]
    @test set.sfmax == [0.1, 0.2, 0.3]

    # s0min/s0max stored correctly
    set = Settings(dim; s0min=[0.3, -1.0, 0.0], s0max=[0.7, 1.0, 0.5])
    @test set.s0min == [0.3, -1.0, 0.0]
    @test set.s0max == [0.7,  1.0, 0.5]

    # sfmin/sfmax stored correctly
    set = Settings(dim; sfmin=[-0.1, -0.2, -0.3], sfmax=[0.1, 0.2, 0.3])
    @test set.sfmin == [-0.1, -0.2, -0.3]
    @test set.sfmax == [ 0.1,  0.2,  0.3]

    # NaN in s0 → free in that dimension (backward compat)
    set = Settings(dim; s0=[NaN, 1.0, NaN])
    @test isnan(set.s0min[1]) && isnan(set.s0max[1])
    @test set.s0min[2] == 1.0 && set.s0max[2] == 1.0

    # Mixing s0 with s0min/s0max raises an error
    @test_throws ErrorException Settings(dim; s0=[0.5, 0.5, 0.5], s0min=[0.3, 0.3, 0.3])
    @test_throws ErrorException Settings(dim; s0=[0.5, 0.5, 0.5], s0max=[0.7, 0.7, 0.7])
    @test_throws ErrorException Settings(dim; sf=[0.0, 0.0, 0.0], sfmin=[-0.1, -0.1, -0.1])
    @test_throws ErrorException Settings(dim; sf=[0.0, 0.0, 0.0], sfmax=[ 0.1,  0.1,  0.1])
end


# ============================================================
#  2. BoundaryConditions – NLP constraints enforced
# ============================================================

function _bc_dynamics(s, u, t, ::Any, ::Any; ocp)
    (; σ) = ocp.par
    (; nx, nw) = ocp.dim
    f = zeros(typeof(t), nx);  f[1] = u[1] - u[2] * s[1] + s[1]
    G = zeros(typeof(t), nx, nw);  G[1, 1] = σ
    return f, G
end

function _bc_costs(s, u, ::Any, ξ, ::Any; ocp)
    (; Q, Qf, R) = ocp.set
    x = vcat(s, ξ)
    return x'*Q*x + u'*R*u, x'*Qf*x
end

function _bc_outputs(s, ::Any, ::Any; ocp)
    (; η) = ocp.par;  (; ny, nn) = ocp.dim
    g = zeros(eltype(s), ny);  g[1] = s[1]
    H = zeros(eltype(s), ny, nn);  H[1, 1] = η
    return g, H
end

@testset "BoundaryConditions – NLP" begin
    par  = (σ=1.0, T=1.0, η=1.0)
    dim  = Dimensions(N=51, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    base = (umin=[-10, 0], umax=[10, 10], smin=[-10.0], smax=[10.0],
            Q=diagm(ones(dim.nx)), Qf=diagm(ones(dim.nx)), symb=(:T,))

    function make_soffc(; kw...)
        set   = Settings(dim; base..., kw...)
        ocp   = Ocp(dim, par, set)
        fun   = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, ocp)
        sooc = build_sooc(ocp, fun; problem_name="bc_test_dt")
        solve!(sooc; print_iter=false)
        return sooc
    end

    # s0 equality: initial state pinned
    soffc = make_soffc(s0=[0.5])
    @test soffc.sol.x[1, 1] ≈ 0.5 atol=1e-6

    # s0min==s0max gives same result as s0
    soffc2 = make_soffc(s0min=[0.5], s0max=[0.5])
    @test soffc2.sol.x[1, 1] ≈ soffc.sol.x[1, 1] atol=1e-6

    # s0min/s0max box: initial state within bounds
    soffc = make_soffc(s0min=[0.3], s0max=[0.7])
    @test 0.3 - 1e-6 ≤ soffc.sol.x[1, 1] ≤ 0.7 + 1e-6

    # sf equality: terminal state pinned
    soffc = make_soffc(s0=[0.5], sf=[0.0])
    @test soffc.sol.x[1, end] ≈ 0.0 atol=1e-4

    # sfmin/sfmax box: terminal state within bounds
    soffc = make_soffc(s0=[0.5], sfmin=[-0.1], sfmax=[0.1])
    @test -0.1 - 1e-6 ≤ soffc.sol.x[1, end] ≤ 0.1 + 1e-6
end

@testset "simulate! – fix_bounds projects the recorded state" begin
    # The cost pulls s to 0, so the mean sits on smin = 0.4 and the noise pushes about
    # half of the samples below it. The state used by the dynamics was already clamped;
    # the record (and so the costs) must be too, including the last node.
    par = (σ=1.0, T=1.0, η=1.0)
    dim = Dimensions(N=51, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    set = Settings(dim; s0=[0.5], smin=[0.4], smax=[10.0], umin=[-10, 0], umax=[10, 10],
                   Q=diagm(ones(dim.nx)), Qf=diagm(ones(dim.nx)))
    ocp = Ocp(dim, par, set)
    fun = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, ocp)
    us  = build_sooc(ocp, fun; problem_name="fixb_test_dt");  solve!(us; print_iter=false)
    so  = build_soffc(ocp, fun; problem_name="fixb_test_dt");  solve!(so; init=us.sol, print_iter=false)
    for prob in (us, so)
        free = Traj(prob; n=40);  simulate!(free, prob)
        @test any(<(0.4 - 1e-3), free.xs[1, :, :])            # the bound is crossed without it
        traj = Traj(prob; n=40);  simulate!(traj, prob; fix_bounds=true)
        @test all(≥(0.4 - 1e-12), traj.xs[1, :, :])
        @test all(isfinite, traj.costs)
    end
end

@testset "Integer parameters are stored as Float64" begin
    dim = Dimensions(N=5, ns=1, nξ=0, nu=1, ny=1, nw=1, nn=1)
    ocp = Ocp(dim, (k=15, flag=true, T=1), Settings(dim))
    @test ocp.par.k === 15.0 && ocp.par.T === 1.0 && ocp.par.flag === true   # Bool flags kept
    ocp.par = DiscreteTimeSOFFC.update_par(ocp.par; k=15.5)                  # was an InexactError
    @test ocp.par.k == 15.5
end


# ============================================================
#  3. Settings – r stored correctly
# ============================================================

@testset "Settings – r default and custom" begin
    dim = Dimensions(N=5, ns=2, nξ=1, nu=1, ny=2, nw=1, nn=2)
    @test Settings(dim).r == 1.0
    @test Settings(dim; r=5.0).r == 5.0
end


# ============================================================
#  4. Global cost rescaling (r)
# ============================================================

@testset "Global cost rescaling r" begin
    par  = (σ=1.0, T=1.0, η=1.0)
    dim  = Dimensions(N=51, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    base = (s0=[0.5], umin=[-10, 0], umax=[10, 10], smin=[-10.0], smax=[10.0],
            Q=diagm(ones(dim.nx)), Qf=diagm(ones(dim.nx)), symb=(:T,))

    function make_r(r_val)
        set   = Settings(dim; base..., r=r_val)
        ocp   = Ocp(dim, par, set)
        fun   = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, ocp)
        sooc = build_sooc(ocp, fun; problem_name="r_test_dt")
        solve!(sooc; print_iter=false)
        return sooc
    end

    α = 3.0
    s1 = make_r(1.0)
    sα = make_r(α)

    # Optimal trajectory must be identical (uniform scaling leaves the argmin unchanged)
    @test vcat(s1.sol.x, s1.sol.p) ≈ vcat(sα.sol.x, sα.sol.p)  atol=1e-4

    # Optimal cost must scale proportionally with r
    @test sα.cost ≈ α * s1.cost  rtol=1e-4
end


# ============================================================
#  5. Dimensions and solution containers
# ============================================================

@testset "Dimensions and solutions" begin
    nx, nc = DiscreteTimeSOFFC.get_dims(3, 2)
    @test nx == 5 && nc == 15
    dim = Dimensions(N=7, ns=2, nξ=1, nu=1, ny=2, nw=1, nn=2)
    @test !hasproperty(dim, :nz)
    d = DetSolution(dim; T=2.0)
    @test size(d.x) == (3, 7) && size(d.u) == (1, 7) && d.T == 2.0 && d.t[end] == 2.0
    u = SoocSolution(dim)
    @test size(u.p) == (6, 7)
    s = SoffcSolution(dim)
    @test size(s.p) == (6, 7) && size(s.s) == (6, 7) && s.σ === nothing
    @test d isa AbstractSolution && u isa AbstractSolution && s isa AbstractSolution
end


# ============================================================
#  6. Unknown keywords are rejected
# ============================================================

@testset "Keyword errors" begin
    par  = (σ=1.0, T=1.0, η=1.0)
    dim  = Dimensions(N=11, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    set  = Settings(dim; s0=[0.5], umin=[-10, 0], umax=[10, 10], Q=diagm(ones(1)), Qf=diagm(ones(1)))
    ocp  = Ocp(dim, par, set)
    fun  = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, ocp)
    s = build_soffc(ocp, fun)
    # unknown keywords are rejected (backend fields are not solve! keywords, λ is a Soffc one)
    @test_throws MethodError solve!(s; chance_bounds=true, print_iter=false)
    @test_throws MethodError solve!(build_det(ocp, fun); λ=0.5, print_iter=false)
    @test_throws MethodError build_soffc(ocp, fun; init=0.0)
    # the bi-level approximation does not enforce chance constraints: rejected
    cb = JuMPBackend(; chance_bounds=true)
    @test_throws ArgumentError solve!(s, cb; λ=0.5, print_iter=false)
    @test_throws ArgumentError solve!(s, cb; bilevel_approx=true, print_iter=false)
    @test s.chance_bounds == false   # rejected before touching the problem
end

@testset "is_solved and uncomputed Σ" begin
    par = (σ=1.0, T=1.0, η=1.0)
    dim = Dimensions(N=21, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    set = Settings(dim; s0=[0.5], umin=[-10, 0], umax=[10, 10], Q=diagm(ones(1)), Qf=diagm(ones(1)))
    ocp = Ocp(dim, par, set)
    fun = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, ocp)
    det = build_det(ocp, fun);  soffc = build_soffc(ocp, fun)
    @test !is_solved(det) && !is_solved(soffc)            # before the first solve!
    solve!(det; init=0.0, print_iter=false)
    @test is_solved(det)
    @test_logs (:warn, r"ITERATION_LIMIT") match_mode=:any solve!(det; init=0.0, max_iter=1, print_iter=false)
    @test !is_solved(det)                                  # last iterate only
    solve!(soffc; init=det.sol, print_iter=false)
    @test is_solved(soffc)
    @test all(M -> all(isnan, M), soffc.lqg.Σ)            # no chance_bounds: Σ not computed
    solve!(soffc; λ=0.5, print_iter=false)                 # bi-level: status of the inner SOOC
    @test is_solved(soffc) && is_solved(soffc.sooc)
    lqg = soffc.lqg;  solve!(lqg; chance_bounds=true)
    @test iszero(lqg.Σ[1]) && all(M -> all(isfinite, M), lqg.Σ)
    solve!(lqg)                                            # a later solve without it clears Σ
    @test all(M -> all(isnan, M), lqg.Σ)
end

@testset "simulate! – default cost uses the NLP's nominal curvature" begin
    # ϕ = s² + s⁴ around a mean at 0: the NLP sees Qf(0) = 1 (the s⁴ curvature vanishes
    # there). The default estimate must match the NLP cost; the original cost adds
    # exactly E[s_N⁴] on the same sampled paths (the running cost u² is quadratic, ū = 0).
    par = (σ=0.5, η=0.1, T=1.0)
    dim = Dimensions(N=51, ns=1, nξ=0, nu=1, ny=1, nw=1, nn=1)
    set = Settings(dim; s0=[0.0], P0=fill(0.04, 1, 1), Q=zeros(1, 1), Qf=ones(1, 1), R=ones(1, 1))
    ocp = Ocp(dim, par, set)
    q_dyn(s, u, t, ::Any, ::Any; ocp) = ([u[1]], (G = zeros(typeof(t), 1, 1); G[1, 1] = ocp.par.σ; G))
    q_costs(s, u, ::Any, ξ, ::Any; ocp) = (u[1]^2, s[1]^2 + s[1]^4)
    q_outs(s, ::Any, ::Any; ocp) = ([s[1]], (H = zeros(eltype(s), 1, 1); H[1, 1] = ocp.par.η; H))
    fun = build_funcs(q_dyn, q_costs, q_outs, ocp)
    det = build_det(ocp, fun);  solve!(det; init=0.0, print_iter=false)
    so  = build_soffc(ocp, fun); solve!(so; init=det.sol, print_iter=false)
    @test is_solved(so)
    Random.seed!(7); t1 = Traj(so; n=4000); c_def, cost_std = simulate!(t1, so)
    Random.seed!(7); t2 = Traj(so; n=4000); c_true, _ = simulate!(t2, so; cost_approx=false)
    @test cost_std ≈ std(t1.costs)
    @test abs(c_def - so.cost) < 5cost_std / sqrt(t1.n)
    @test c_true - c_def ≈ mean(t2.xs[1, end, :] .^ 4) rtol=1e-8
end

@testset "P⁻ ⪰ P⁺ and empirical Traj covariances" begin
    # 2-state linear double integrator with position-only observation (ny = 1 < nx = 2)
    par = (σ = 0.2, T = 1.0, η = 0.1)
    di_dyn(s, u, t, ::Any, ::Any; ocp) = (
        [s[1] + 0.05 * s[2], s[2] + 0.05 * u[1]],
        (G = zeros(typeof(t), 2, 1); G[2, 1] = ocp.par.σ; G)
    )
    di_cost(s, u, ::Any, ::Any, ::Any; ocp) = (
        s[1]^2 + 0.1 * s[2]^2 + 0.1 * u[1]^2,
        10.0 * s[1]^2 + s[2]^2
    )
    di_out(s, ::Any, ::Any; ocp) = ([s[1]], (H = zeros(eltype(s), 1, 1); H[1, 1] = ocp.par.η; H))

    dim = Dimensions(N=21, ns=2, nξ=0, nu=1, ny=1, nw=1, nn=1)
    set = Settings(dim; umin=[-10.0], umax=[10.0], s0=[1.0, 0.0],
                   P0=diagm([0.05, 0.05]), Q=diagm([1.0, 0.1]), Qf=diagm([10.0, 1.0]), R=[0.1;;])
    ocp = Ocp(dim, par, set)
    fun = build_funcs(di_dyn, di_cost, di_out, ocp)

    sf = build_soffc(ocp, fun; problem_name="pm_pp_test_dt")
    solve!(sf; init=0.0, print_iter=false)
    @test is_solved(sf)

    # Exact model: P⁻[k] ⪰ P⁺[k] in Loewner order at every node (and equal at k = 1)
    @test sf.lqg.P⁻[1] ≈ sf.lqg.P⁺[1] atol=1e-12
    @test all(k -> eigmin(Symmetric(sf.lqg.P⁻[k] - sf.lqg.P⁺[k])) ≥ -1e-10, 1:dim.N)
    @test all(k -> tr(sf.lqg.P⁻[k]) > tr(sf.lqg.P⁺[k]), 2:dim.N)

    # Empirical Monte Carlo covariances match the exact LQG matrices
    Random.seed!(42)
    tr_sf = Traj(sf; n=2000)
    simulate!(tr_sf, sf)
    @test size(tr_sf.P⁻) == (2, 2, dim.N) && size(tr_sf.P⁺) == (2, 2, dim.N) && size(tr_sf.Σ) == (2, 2, dim.N)
    @test tr_sf.P⁻[:, :, 1] ≈ tr_sf.P⁺[:, :, 1] atol=1e-14
    @test iszero(tr_sf.Σ[:, :, 1])
    @test isapprox(tr_sf.P⁻[:, :, end], sf.lqg.P⁻[end]; rtol=0.15)
    @test isapprox(tr_sf.P⁺[:, :, end], sf.lqg.P⁺[end]; rtol=0.15)

    # SOOC: no measurement update ⇒ P⁻ == P⁺ == Cov(x), Σ is NaN
    sc = build_sooc(ocp, fun; problem_name="pm_pp_sooc_dt")
    solve!(sc; init=0.0, print_iter=false)
    tr_sc = Traj(sc; n=100)
    simulate!(tr_sc, sc)
    @test tr_sc.P⁻ == tr_sc.P⁺ && all(isfinite, tr_sc.P⁻) && all(isnan, tr_sc.Σ)
end

@testset "Initial uncertainty and Monte Carlo cost standard deviation" begin
    mod = DiscreteTimeSOFFC
    for P in (diagm([1e-14, 1e-10]), diagm([0.0, 1e-14]), [1.0 1.0; 1.0 1.0])
        F = mod._initial_factor(P)
        @test F * F' ≈ P
    end
    μ, cost_std = mod._cost_stats([1., 3., NaN], [true, true, false])
    @test μ == 2.0 && cost_std ≈ sqrt(2.0)
    @test mod._cost_stats([3.0], [true]) == (3.0, 0.0)
    @test all(isnan, mod._cost_stats([NaN], [false]))
end

@testset "Reused SOFFC trajectory and failed inner SOOC solve" begin
    dim = Dimensions(N=5, ns=1, nu=1, nw=1, ny=1)
    dyn(s, u, t, ξ, xr; ocp) = ([u[1]], [0.2;;])
    cost(s, u, t, ξ, xr; ocp) = (u[1]^2, s[1]^2)
    out(s, t, ξ; ocp) = (copy(s), [1.0;;])
    ocp = Ocp(dim, (T=1.0,), Settings(dim; s0=[1.0], P0=zeros(1, 1)))
    sf = build_soffc(ocp, build_funcs(dyn, cost, out, ocp))
    traj = Traj(sf; n=4)
    for T in (1.0, 2.0)
        set_par!(sf; T)
        solve!(sf; init=0.0, print_iter=false)
        @test is_solved(sf)
        simulate!(traj, sf)
        @test traj.t == sf.sol.t && traj.t[end] == T
        @test all(==(sf.sol.x[1, 1]), traj.xs[1, 1, :])
    end
    @test_throws "Bi-level SOOC solve failed" solve!(sf; bilevel_approx=true,
        init=0.0, max_iter=0, print_iter=false)
    @test !is_solved(sf)
end
