using Test
using Logging
global_logger(ConsoleLogger(stderr, Warn))

using LinearAlgebra
using Random, Statistics
using DiscreteTimeSOFFC
import DiscreteTimeSOFFC: Dimensions, ProblemData, build_funcs

@testset "Fixed endpoints and deferred SOFFC setup" begin
    dim = Dimensions(N=5, nx=1, nu=1, nw=1, ny=1)
    dyn(s, u, t, p) = ([u[1]], [0.2;;], [s[1] - 1e-6;;])
    cost(s, u, t, p) = (s[1]^2 + u[1]^2, s[1]^2)
    out(s, t, p) = (copy(s), [1.0;;])
    set = (; T=1.0, x0=[2.0], x_min=[1.0], x_max=[3.0], xf=[4.0])
    data = ProblemData(dim, (;); set...)
    fun = build_funcs(dyn, cost, out, data)
    @test build_soffc(data, fun).lqg === nothing
    @test_throws ArgumentError solve!(build_det(data, fun); init=0.0, print_iter=false)
end

@testset "Bi-level search from an endpoint" begin
    dim = Dimensions(N=5, nx=1, nu=1, nw=1, ny=1)
    dyn(s, u, t, p) = ([u[1]], [0.2;;])
    cost(s, u, t, p) = (s[1]^2 + u[1]^2, s[1]^2)
    out(s, t, p) = (copy(s), [1.0;;])
    data = ProblemData(dim, (;); T=1.0, x0=[0.0])
    sf = build_soffc(data, build_funcs(dyn, cost, out, data))
    @test_throws ArgumentError solve!(sf; λ=-0.1)
    solve!(sf; λ=0.0, print_iter=false)
    @test is_solved(sf) && sf.λ == 0.0
    @test isfinite(solve!(sf; bilevel_approx=true, print_iter=false))
    @test is_solved(sf) && 0.0 <= sf.λ <= 1.0
end

# ============================================================
#  1. Problem – x0/xf boundary condition fields
# ============================================================

@testset "Problem – x0/xf boundary fields" begin
    dim = Dimensions(N=5, nx=3, nξ=1, nu=1, ny=2, nw=1, nn=2)

    # Defaults: free (±Inf)
    set = ProblemData(dim, (;); T=1.0).bounds
    @test all(set.x0_min .== -Inf) && all(set.x0_max .== Inf)
    @test all(set.xf_min .== -Inf) && all(set.xf_max .== Inf)
    @test length(set.x0_min) == 3 && length(set.x0_max) == 3   # nx
    @test length(set.xf_min) == 3 && length(set.xf_max) == 3

    # x0 shortcut → equality bounds
    set = ProblemData(dim, (;); T=1.0, x0=[0.5, 1.0, 0.0]).bounds
    @test set.x0_min == [0.5, 1.0, 0.0]
    @test set.x0_max == [0.5, 1.0, 0.0]

    # xf shortcut → equality bounds
    set = ProblemData(dim, (;); T=1.0, xf=[0.1, 0.2, 0.3]).bounds
    @test set.xf_min == [0.1, 0.2, 0.3]
    @test set.xf_max == [0.1, 0.2, 0.3]

    # x0_min/x0_max stored correctly
    set = ProblemData(dim, (;); T=1.0, x0_min=[0.3, -1.0, 0.0], x0_max=[0.7, 1.0, 0.5]).bounds
    @test set.x0_min == [0.3, -1.0, 0.0]
    @test set.x0_max == [0.7,  1.0, 0.5]

    # xf_min/xf_max stored correctly
    set = ProblemData(dim, (;); T=1.0, xf_min=[-0.1, -0.2, -0.3], xf_max=[0.1, 0.2, 0.3]).bounds
    @test set.xf_min == [-0.1, -0.2, -0.3]
    @test set.xf_max == [ 0.1,  0.2,  0.3]

    # NaN in x0 → free in that dimension (backward compat)
    set = ProblemData(dim, (;); T=1.0, x0=[NaN, 1.0, NaN]).bounds
    @test isnan(set.x0_min[1]) && isnan(set.x0_max[1])
    @test set.x0_min[2] == 1.0 && set.x0_max[2] == 1.0

    # Mixing x0 with x0_min/x0_max raises an error
    @test_throws ArgumentError ProblemData(dim, (;); T=1.0, x0=[0.5, 0.5, 0.5], x0_min=[0.3, 0.3, 0.3])
    @test_throws ArgumentError ProblemData(dim, (;); T=1.0, x0=[0.5, 0.5, 0.5], x0_max=[0.7, 0.7, 0.7])
    @test_throws ArgumentError ProblemData(dim, (;); T=1.0, xf=[0.0, 0.0, 0.0], xf_min=[-0.1, -0.1, -0.1])
    @test_throws ArgumentError ProblemData(dim, (;); T=1.0, xf=[0.0, 0.0, 0.0], xf_max=[ 0.1,  0.1,  0.1])
end


# ============================================================
#  2. BoundaryConditions – NLP constraints enforced
# ============================================================

function _bc_dynamics(s, u, t, p)
    (; σ) = p
    nx, nw = length(s), 1
    f = zeros(typeof(t), nx);  f[1] = u[1] - u[2] * s[1] + s[1]
    G = zeros(typeof(t), nx, nw);  G[1, 1] = σ
    return f, G
end

function _bc_costs(x, u, t, p)
    return sum(abs2, x) + sum(abs2, u), sum(abs2, x)
end

function _bc_outputs(s, t, p)
    (; η) = p;  ny = nn = 1
    g = zeros(eltype(s), ny);  g[1] = s[1]
    H = zeros(eltype(s), ny, nn);  H[1, 1] = η
    return g, H
end

@testset "BoundaryConditions – NLP" begin
    par  = (; σ=1.0, T=1.0, η=1.0)
    dim  = Dimensions(N=51, nx=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    base = (u_min=[-10, 0], u_max=[10, 10], x_min=[-10.0], x_max=[10.0],
            symb=(:T,))

    function make_soffc(; kw...)
        set   = (; base..., kw...)
        data   = ProblemData(dim, par; set...)
        fun   = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, data)
        sooc = build_sooc(data, fun; problem_name="bc_test_dt")
        solve!(sooc; print_iter=false)
        return sooc
    end

    # s0 equality: initial state pinned
    soffc = make_soffc(x0=[0.5])
    @test soffc.sol.x[1, 1] ≈ 0.5 atol=1e-6

    # x0_min==x0_max gives same result as s0
    soffc2 = make_soffc(x0_min=[0.5], x0_max=[0.5])
    @test soffc2.sol.x[1, 1] ≈ soffc.sol.x[1, 1] atol=1e-6

    # x0_min/x0_max box: initial state within bounds
    soffc = make_soffc(x0_min=[0.3], x0_max=[0.7])
    @test 0.3 - 1e-6 ≤ soffc.sol.x[1, 1] ≤ 0.7 + 1e-6

    # sf equality: terminal state pinned
    soffc = make_soffc(x0=[0.5], xf=[0.0])
    @test soffc.sol.x[1, end] ≈ 0.0 atol=1e-4

    # xf_min/xf_max box: terminal state within bounds
    soffc = make_soffc(x0=[0.5], xf_min=[-0.1], xf_max=[0.1])
    @test -0.1 - 1e-6 ≤ soffc.sol.x[1, end] ≤ 0.1 + 1e-6
end

@testset "simulate! – fix_bounds projects the recorded state" begin
    # The cost pulls s to 0, so the mean sits on x_min = 0.4 and the noise pushes about
    # half of the samples below it. The state used by the dynamics was already clamped;
    # the record (and so the costs) must be too, including the last node.
    par = (; σ=1.0, T=1.0, η=1.0)
    dim = Dimensions(N=51, nx=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    set = (; x0=[0.5], x_min=[0.4], x_max=[10.0], u_min=[-10, 0], u_max=[10, 10],
                   )
    data = ProblemData(dim, par; set...)
    fun = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, data)
    us  = build_sooc(data, fun; problem_name="fixb_test_dt");  solve!(us; print_iter=false)
    so  = build_soffc(data, fun; problem_name="fixb_test_dt");  solve!(so; init=us.sol, print_iter=false)
    for prob in (us, so)
        free = Traj(prob; n=40);  simulate!(free, prob)
        @test any(<(0.4 - 1e-3), free.xs[1, :, :])            # the bound is crossed without it
        traj = Traj(prob; n=40);  simulate!(traj, prob; fix_bounds=true)
        @test all(≥(0.4 - 1e-12), traj.xs[1, :, :])
        @test all(isfinite, traj.costs)
    end
end

@testset "Integer parameters are stored as Float64" begin
    dim = Dimensions(N=5, nx=1, nξ=0, nu=1, ny=1, nw=1, nn=1)
    data = ProblemData(dim, (k=15, flag=true, T=1))
    @test data.par.k === 15.0 && data.par.T === 1.0 && data.par.flag === true
    data.par = DiscreteTimeSOFFC.update_par(data.par; k=15.5)
    @test data.par.k == 15.5
end

@testset "Global cost rescaling" begin
    par  = (; σ=1.0, T=1.0, η=1.0)
    dim  = Dimensions(N=51, nx=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    base = (x0=[0.5], u_min=[-10, 0], u_max=[10, 10], x_min=[-10.0], x_max=[10.0],
            symb=(:T,))

    function make_r(r_val)
        set   = (; base..., cost_scale=r_val)
        data   = ProblemData(dim, par; set...)
        fun   = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, data)
        sooc = build_sooc(data, fun; problem_name="r_test_dt")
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
    (; nx, nc) = Dimensions(N=7, nx=5, nξ=2, nu=1)
    @test nx == 5 && nc == 15
    dim = Dimensions(N=7, nx=3, nξ=1, nu=1, ny=2, nw=1, nn=2)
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
    par  = (; σ=1.0, T=1.0, η=1.0)
    dim  = Dimensions(N=11, nx=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    set  = (; x0=[0.5], u_min=[-10, 0], u_max=[10, 10], )
    data  = ProblemData(dim, par; set...)
    fun  = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, data)
    s = build_soffc(data, fun)
    # unknown keywords are rejected (backend fields are not solve! keywords, λ is a Soffc one)
    @test_throws MethodError solve!(s; chance_bounds=true, print_iter=false)
    @test_throws MethodError solve!(build_det(data, fun); λ=0.5, print_iter=false)
    @test_throws MethodError build_soffc(data, fun; init=0.0)
    # the bi-level approximation does not enforce chance constraints: rejected
    cb = JuMPBackend(; chance_bounds=true)
    @test_throws ArgumentError solve!(s, cb; λ=0.5, print_iter=false)
    @test_throws ArgumentError solve!(s, cb; bilevel_approx=true, print_iter=false)
    @test s.chance_bounds == false   # rejected before touching the problem
end

@testset "is_solved and uncomputed Σ" begin
    par = (; σ=1.0, T=1.0, η=1.0)
    dim = Dimensions(N=21, nx=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    set = (; x0=[0.5], u_min=[-10, 0], u_max=[10, 10], )
    data = ProblemData(dim, par; set...)
    fun = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, data)
    det = build_det(data, fun);  soffc = build_soffc(data, fun)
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
    par = (; σ=0.5, η=0.1, T=1.0)
    dim = Dimensions(N=51, nx=1, nξ=0, nu=1, ny=1, nw=1, nn=1)
    set = (; x0=[0.0], P0=fill(0.04, 1, 1), )
    data = ProblemData(dim, par; set...)
    q_dyn(s, u, t, p) = ([u[1]], (G = zeros(typeof(t), 1, 1); G[1, 1] = p.σ; G))
    q_costs(s, u, ::Any, p) = (u[1]^2, s[1]^2 + s[1]^4)
    q_outs(s, t, p) = ([s[1]], (H = zeros(eltype(s), 1, 1); H[1, 1] = p.η; H))
    fun = build_funcs(q_dyn, q_costs, q_outs, data)
    det = build_det(data, fun);  solve!(det; init=0.0, print_iter=false)
    so  = build_soffc(data, fun); solve!(so; init=det.sol, print_iter=false)
    @test is_solved(so)
    Random.seed!(7); t1 = Traj(so; n=4000); c_def, cost_std = simulate!(t1, so)
    Random.seed!(7); t2 = Traj(so; n=4000); c_true, _ = simulate!(t2, so; cost_approx=false)
    @test cost_std ≈ std(t1.costs)
    @test abs(c_def - so.cost) < 5cost_std / sqrt(t1.n)
    @test c_true - c_def ≈ mean(t2.xs[1, end, :] .^ 4) rtol=1e-8
end

@testset "P⁻ ⪰ P⁺ and empirical Traj covariances" begin
    # 2-state linear double integrator with position-only observation (ny = 1 < nx = 2)
    par = (; σ = 0.2, T = 1.0, η = 0.1)
    di_dyn(s, u, t, p) = (
        [s[1] + 0.05 * s[2], s[2] + 0.05 * u[1]],
        (G = zeros(typeof(t), 2, 1); G[2, 1] = p.σ; G)
    )
    di_cost(s, u, ::Any, p) = (
        s[1]^2 + 0.1 * s[2]^2 + 0.1 * u[1]^2,
        10.0 * s[1]^2 + s[2]^2
    )
    di_out(s, t, p) = ([s[1]], (H = zeros(eltype(s), 1, 1); H[1, 1] = p.η; H))

    dim = Dimensions(N=21, nx=2, nξ=0, nu=1, ny=1, nw=1, nn=1)
    set = (; u_min=[-10.0], u_max=[10.0], x0=[1.0, 0.0],
                   P0=diagm([0.05, 0.05]), )
    data = ProblemData(dim, par; set...)
    fun = build_funcs(di_dyn, di_cost, di_out, data)

    sf = build_soffc(data, fun; problem_name="pm_pp_test_dt")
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
    sc = build_sooc(data, fun; problem_name="pm_pp_sooc_dt")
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
    dim = Dimensions(N=5, nx=1, nu=1, nw=1, ny=1)
    dyn(s, u, t, p) = ([u[1]], [0.2;;])
    cost(s, u, t, p) = (u[1]^2, s[1]^2)
    out(s, t, p) = (copy(s), [1.0;;])
    data = ProblemData(dim, (T=1.0,); x0=[1.0], P0=zeros(1, 1))
    sf = build_soffc(data, build_funcs(dyn, cost, out, data))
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
