# ExaBackend vs JuMPBackend on the toy problem of runtests.jl.
# Needs ContinuousTimeSOFFCExa and JuMP in the active environment, e.g. from the root of
# the SOFFC.jl repository:
#   julia --project=papers ContinuousTimeSOFFC/test/test_exa_backend.jl
using Test
using ContinuousTimeSOFFC
using ContinuousTimeSOFFCExa
using LinearAlgebra
using Random
import JuMP

function dynamics(s, u, t, ξ, xᵣ; ocp)
    (; σ) = ocp.par
    (; nx, nw) = ocp.dim
    f = zeros(typeof(t), nx)
    f[1] = u[1] - u[2] * s[1] + s[1]
    G = zeros(typeof(t), nx, nw)
    G[1, 1] = σ
    return f, G
end

function costs(s, u, t, ξ, xᵣ; ocp)
    (; Q, Qf, R) = ocp.set
    x = vcat(s, ξ)
    ℓ = x' * Q * x + u' * R * u
    ϕ = x' * Qf * x
    return ℓ, ϕ
end

function outputs(s, t, ξ; ocp)
    (; η) = ocp.par
    (; ny, nn) = ocp.dim
    g = zeros(typeof(t), ny)
    g[1] = s[1]
    H = zeros(typeof(t), ny, nn)
    H[1, 1] = 1.0
    H *= η
    return g, H
end

const problem_name = "toy_problem_exa"
par = (σ = 1.0, T = 1.0, η = 1.0)
dim = Dimensions(N=201, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
set = Settings(dim; umin=[-10, 0], umax=[10, 10], s0=[1.0],
    Q=diagm(ones(dim.nx)), Qf=diagm(ones(dim.nx)), symb=(:T,))
ocp = Ocp(dim, par, set)

backend = ExaBackend()
fun = build_funcs(dynamics, costs, outputs, ocp)   # backend-agnostic: serves JuMP and Exa

relerr(a, b) = norm(a - b) / max(norm(b), 1e-12)

@testset "ExaBackend_Funcs" begin
    # one Funcs for every backend: the JuMP-only extras (constant R⁻¹, (HHᵀ)⁻¹) are
    # always built, and ignored by the ExaModels path, which traces the user maps
    @test fun.invR_fun !== nothing && fun.invHH_fun !== nothing
    @test fun.user_fun.dynamics === dynamics
    @test !haskey(fun.user_fun, :backend)
end

const SO = (print_iter=false, tol=1e-9)   # solve! options shared by all solves below
mk(b) = build_soffc(ocp, fun, b; problem_name)

@testset "ExaBackend_SOOC" begin
    mku(b) = build_sooc(ocp, fun, b; problem_name)
    ref = mku(JuMPBackend());  solve!(ref; SO...)
    exa = mku(backend);   solve!(exa, backend; SO...)
    @show ref.cost exa.cost
    @test exa.cost ≈ ref.cost rtol = 1e-5
    @test relerr(exa.sol.x, ref.sol.x) < 1e-4
    @test relerr(exa.sol.p, ref.sol.p) < 1e-4
    @test relerr(exa.sol.u, ref.sol.u) < 1e-3
    @test exa.sol.t ≈ ref.sol.t

    # the backend given to build_sooc is solve!'s default
    exa_def = mku(backend);  solve!(exa_def; SO...)
    @test exa_def.cost ≈ exa.cost rtol = 1e-10

    # iterative = true: resolve! of the cached engine after a parameter change
    e1 = exa.engine.engine
    set_par!(exa; σ=0.5);  solve!(exa; iterative=true, SO...)
    @test exa.engine.engine === e1
    exa2 = mku(backend);  set_par!(exa2; σ=0.5);  solve!(exa2; SO...)
    @test exa.cost ≈ exa2.cost rtol = 1e-7

    # deterministic problem
    mkd(b) = build_det(ocp, fun, b; problem_name)
    ref_d = mkd(JuMPBackend());  solve!(ref_d; SO...)
    exa_d = mkd(backend);   solve!(exa_d; SO...)
    @test exa_d.cost ≈ ref_d.cost rtol = 1e-5
    @test relerr(exa_d.sol.x, ref_d.sol.x) < 1e-4
end

# The two backends discretise the backward Riccati differently under
# :euler_implicit: JuMP evaluates the S flow at node k (implicit in backward
# time), Exa at node k+1. Both are first order, so SOFFC results agree to O(dt)
# only (the cost gap halves when N doubles: 3.6e-4, 1.8e-4, 9.2e-5, 4.6e-5 for
# N = 101…801 on this problem); the tolerances below are set for N = 201.
@testset "ExaBackend_SOFFC" begin
    ref = mk(JuMPBackend());  solve!(ref; SO...)
    exa = mk(backend);   solve!(exa, backend; SO...)
    @show ref.cost exa.cost
    @test exa.cost ≈ ref.cost rtol = 1e-4

    # default backend = the one given to build_soffc
    exa_def = mk(backend);  solve!(exa_def; SO...)
    @test exa_def.cost ≈ exa.cost rtol = 1e-10
    # explicit override: JuMP on an Exa-built problem; the shared Funcs carries the
    # symbolic inverses, so nothing is lifted (same model as the JuMP-built `ref`)
    jmp_ov = mk(backend);  solve!(jmp_ov, JuMPBackend(); SO...)
    @test !haskey(jmp_ov.mod, :Ri) && !haskey(jmp_ov.mod, :HHi)
    @test jmp_ov.backend isa JuMPBackend
    @test jmp_ov.cost ≈ ref.cost rtol = 1e-6
    @test relerr(exa.sol.x, ref.sol.x) < 1e-3
    @test exa.sol.p ≈ reduce(hcat, vech.(exa.lqg.P)) && exa.sol.s ≈ reduce(hcat, vech.(exa.lqg.S))
    n = length(ref.lqg.tspan)
    for (fld, tol) in ((:S, 5e-3), (:P, 5e-3), (:L, 5e-3), (:K, 5e-3))
        a = reduce(hcat, vec.(getfield(exa.lqg, fld)))
        b = reduce(hcat, vec.(getfield(ref.lqg, fld)))
        @test relerr(a, b) < tol
    end

    # iterative = true after a parameter change: resolve! on the cached engine
    e1 = exa.engine.engine
    set_par!(exa; η=0.5)
    solve!(exa, backend; iterative=true, SO...)
    @test exa.engine.engine === e1                     # nothing rebuilt
    exa2 = mk(backend);   set_par!(exa2; η=0.5);  solve!(exa2, backend; SO...)   # cold, same backend
    @test exa.cost ≈ exa2.cost rtol = 1e-7
    # a new horizon changes the built model: iterative = true rebuilds
    set_par!(exa; T=1.1)
    solve!(exa, backend; iterative=true, SO...)
    @test exa.engine.engine !== e1
    exa3 = mk(backend);   set_par!(exa3; η=0.5, T=1.1);  solve!(exa3, backend; SO...)
    @test exa.cost ≈ exa3.cost rtol = 1e-7
    # a non-iterative solve always rebuilds; reset_model! drops the cache
    e2 = exa.engine.engine
    solve!(exa, backend; SO...)
    @test exa.engine.engine !== e2
    reset_model!(exa);  @test exa.engine === nothing

    # unsupported options fail loudly
    @test_throws ErrorException solve!(exa, backend; chol=true)

    # Exa started from a Det solution leaves no Σ guess (ini.σ === nothing): a later
    # JuMP solve of the same problem must start without it, not crash
    det = build_det(ocp, fun, JuMPBackend(; discretization=:euler_implicit); problem_name)
    solve!(det; SO...)
    e2j = mk(backend);  solve!(e2j; init=det.sol, SO...)
    @test e2j.ini.σ === nothing
    solve!(e2j, JuMPBackend(); SO...)
    @test isfinite(e2j.cost)
    @test JuMP.is_solved_and_feasible(e2j.mod)

    # s0: free (NaN) components are pinned to the guess; a box on the others still errors
    Ext = Base.get_extension(ContinuousTimeSOFFC, :ContinuousTimeSOFFCExaExt)
    dim2 = Dimensions(N=11, ns=2, nξ=0, nu=1, ny=1, nw=1, nn=1)
    mk_ocp2(lo, hi) = Ocp(dim2, par, Settings(dim2; s0min=lo, s0max=hi))
    @test Ext._exa_data(mk_ocp2([NaN, 0.4], [NaN, 0.4]), "s0mix"; x0_fill=[0.1, 0.5]).x0 ≈ [0.1, 0.4]
    @test_throws ErrorException Ext._exa_data(mk_ocp2([NaN, 0.3], [NaN, 0.7]), "s0mix"; x0_fill=[0.1, 0.5])
end

# ---------------- Mass-matrix dynamics (cartpole of runtests.jl) ----------------

const par_cp = (mp=0.01, mc=1.0, l=0.5, g=9.81, σ=0.05, η=1e-2)

# Explicit cartpole dynamics — no mass matrix (M⁻¹ already applied)
function dyn_cp_explicit(s, u, t, ξ, xᵣ; ocp)
    (; mp, mc, l, g, σ) = ocp.par
    _, θ, ẋ, θ̇ = s[1], s[2], s[3], s[4]
    D = mc + mp * sin(θ)^2
    f = [ẋ;
         θ̇;
         (mp * sin(θ) * (l * θ̇^2 + g * cos(θ)) + u[1]) / D;
         (-mp * l * θ̇^2 * cos(θ) * sin(θ) - (mc + mp) * g * sin(θ) - u[1] * cos(θ)) / (l * D)]
    G = [0    0    0            0           ;
         0    0    0            0           ;
         1    0    σ*u[1]/D     0           ;
         0    1    0           -σ*u[1]*cos(θ)/(l*D)]
    return f, G
end

# Mass-matrix cartpole dynamics — M(x)ẋ = f_rhs + G_rhs·w
function dyn_cp_mm(s, u, t, ξ, xᵣ; ocp)
    (; mp, mc, l, g, σ) = ocp.par
    _, θ, ẋ, θ̇ = s[1], s[2], s[3], s[4]
    D = mc + mp * sin(θ)^2
    f = [ẋ;
         θ̇;
         mp * sin(θ) * (l * θ̇^2 + g * cos(θ)) + u[1];
         -mp * l * θ̇^2 * cos(θ) * sin(θ) - (mc + mp) * g * sin(θ) - u[1] * cos(θ)]
    G = [0    0      0          0       ;
         0    0      0          0       ;
         D    0      σ*u[1]     0       ;
         0    l*D    0         -σ*u[1]*cos(θ)]
    M = [1    0    0      0   ;
         0    1    0      0   ;
         0    0    D      0   ;
         0    0    0      l*D ]
    return f, G, M
end

function costs_cp(s, u, t, ξ, xᵣ; ocp)
    (; Q, Qf, R) = ocp.set
    x = vcat(s, ξ)
    ℓ = u' * R * u + (x - xᵣ)' * Q * (x - xᵣ)
    ϕ = (x - xᵣ)' * Qf * (x - xᵣ)
    return ℓ, ϕ
end

function outputs_cp(s, t, ξ; ocp)
    (; η) = ocp.par
    return s[1:2], η * [1.0 0.0; 0.0 1.0]
end

@testset "ExaBackend_MassMatrix" begin
    # One Ocp per Funcs: build_funcs writes the nnz counts into `dim`.
    new_ocp() = begin
        dim_cp = Dimensions(N=51, ns=4, nξ=0, nu=1, ny=2, nw=4, nn=2)
        set_cp = Settings(dim_cp;
            umin=[-50.0], umax=[50.0],
            smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
            Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
            s0=zeros(4), P0=1e-4 * diagm(ones(4)),
            T=3.0, Tmin=3.0, Tmax=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
        Ocp(dim_cp, par_cp, set_cp)
    end
    mk_cp(dyn, b=JuMPBackend()) = begin
        o = new_ocp()
        fun = build_funcs(dyn, costs_cp, outputs_cp, o)
        build_soffc(o, fun, b; problem_name="cartpole_exa_test")
    end

    # SOOC: identical scheme, so JuMP (:oracle) and Exa agree to solver tolerance
    ref = mk_cp(dyn_cp_mm)
    exa = mk_cp(dyn_cp_mm, backend)
    exa_ex = mk_cp(dyn_cp_explicit, backend)
    mku_cp(s) = build_sooc(s.ocp, s.fun, s.backend; problem_name="cartpole_exa_test")
    ru, eu, eeu = mku_cp(ref), mku_cp(exa), mku_cp(exa_ex)
    solve!(ru; init=0.0, SO...); solve!(eu, backend; init=0.0, SO...); solve!(eeu, backend; init=0.0, SO...)
    @test exa.fun.has_massmatrix
    # only the JuMP :oracle path uses the residual maps: no helper_path switch for Exa
    @test exa.helper_path == :tracing && eu.helper_path == :tracing
    @test ref.helper_path == :oracle
    @show ru.cost eu.cost eeu.cost
    @test eu.cost ≈ ru.cost rtol = 1e-5
    @test eeu.cost ≈ eu.cost rtol = 1e-6
    # mass-matrix Det: JuMP (:oracle, with A/G helper blocks) vs Exa
    rd = build_det(ref.ocp, ref.fun, ref.backend); solve!(rd; init=0.0, SO...)
    ed = build_det(exa.ocp, exa.fun, exa.backend); solve!(ed; init=0.0, SO...)
    @test ed.cost ≈ rd.cost rtol = 1e-5

    # SOFFC: O(dt) Riccati-scheme gap (see above), coarse grid here (N = 51)
    solve!(ref; init=0.0, SO...)
    solve!(exa; init=0.0, SO...)                 # default backend = ExaBackend (from build_soffc)
    @show ref.cost exa.cost
    @test exa.cost ≈ ref.cost rtol = 5e-3
end

# ---------------- Free horizon: reference depending on T ----------------
# Exa passes its horizon variable to the maps as `p.tf`, so xᵣ = ref(t, T) is
# traced on the optimized T (as JuMP's ref(t, T_var)), not on the guess.

dyn_ft(s, u, t, ξ, xᵣ; ocp) = ([u[1] - 0.2 * s[1]], fill(0.1 + zero(t), 1, 1))
function costs_ft(s, u, t, ξ, xᵣ; ocp)
    ℓ = 5 * (s[1] - xᵣ[1])^2 + 0.5 * u[1]^2 + 1.0   # + 1: time cost, T strictly inside the box
    ϕ = 50 * (s[1] - 1.0)^2
    return ℓ, ϕ
end

@testset "ExaBackend_FreeTime_Ref" begin
    function solve_ft(ref, b)
        d = Dimensions(N=101, ns=1, nξ=0, nu=1, nw=1)
        o = Ocp(d, (σ=0.0,), Settings(d; umin=[-10.0], umax=[10.0], s0=[0.0],
            T=1.5, Tmin=0.5, Tmax=4.0, ref=ref))
        det = build_det(o, build_funcs(dyn_ft, costs_ft, o), b)
        solve!(det; init=0.5, SO...)
        return det
    end
    ramp = (t, T) -> [t / T]
    jmp = solve_ft(ramp, JuMPBackend())
    exa = @test_logs min_level = Base.CoreLogging.Warn solve_ft(ramp, ExaBackend())   # no warning
    frz = solve_ft((t, T) -> [t / 1.5], ExaBackend())    # reference frozen at the guess T
    @test exa.cost ≈ jmp.cost rtol = 1e-6
    @test exa.sol.T ≈ jmp.sol.T rtol = 1e-5
    @test 0.5 < exa.sol.T < 4.0
    @test abs(frz.sol.T - exa.sol.T) > 0.1                 # the horizon in ref matters here
end

@testset "ExaBackend_FixedTime_TfParameter" begin
    dyn(s, u, t, ξ, xᵣ; ocp) = ([ocp.par.tf * u[1] + ocp.par.bias], [zero(t);;])
    dim = Dimensions(N=11, ns=1, nξ=0, nu=1, nw=1)
    set = Settings(dim; s0=[0.0], umin=[-4.0], umax=[4.0],
        T=1.0, Tmin=1.0, Tmax=1.0, ref=(t, T) -> [t / T])
    ocp = Ocp(dim, (tf=2.0, bias=0.1), set)
    fun = build_funcs(dyn, costs_ft, ocp)

    jump = build_det(ocp, fun, JuMPBackend(); problem_name="fixed_time_tf")
    exa = build_det(ocp, fun, ExaBackend(); problem_name="fixed_time_tf")
    solve!(jump; init=0.0, SO...)
    solve!(exa; init=0.0, SO...)

    @test is_solved(jump) && is_solved(exa)
    @test exa.sol.T == 1.0
    @test exa.cost ≈ jump.cost rtol=1e-6
end

# ---------------- Mean-only costs: 4-tuple (ℓ, ϕ, ℓ_mean, ϕ_mean) ----------------
# ℓ_mean/ϕ_mean are costed along the mean only (not in Q, R, Qf), with both backends.

function costs_mean(s, u, t, ξ, xᵣ; ocp)
    ℓ, ϕ = costs(s, u, t, ξ, xᵣ; ocp)
    return ℓ, ϕ, 2.0 * s[1]^4, 3.0 * s[1]^4      # non-quadratic, mean-only
end

@testset "ExaBackend_MeanCosts" begin
    fun4 = build_funcs(dynamics, costs_mean, outputs, ocp)
    @test fun4.user_fun.has_cost_mean && !fun.user_fun.has_cost_mean
    # SOFFC: Exa's S-flow is evaluated one node later than JuMP's, an O(dt) gap
    # (≈2e-4 relative here, at the η, T left by the ExaBackend_SOFFC testset)
    for (build, rtol) in ((build_det, 1e-5), (build_sooc, 1e-5), (build_soffc, 1e-3))
        jmp = build(ocp, fun4; problem_name);             solve!(jmp; SO...)
        exa = build(ocp, fun4, backend; problem_name);    solve!(exa; SO...)
        ref = build(ocp, fun; problem_name);              solve!(ref; SO...)   # 2-tuple costs
        @test exa.cost ≈ jmp.cost rtol = rtol
        @test relerr(exa.sol.u, jmp.sol.u) < 1e-2
        @test abs(jmp.cost - ref.cost) > 1e-3 * abs(ref.cost)             # the mean terms act
    end
    # Q, R come from ℓ alone: identical with and without the mean terms
    p = ContinuousTimeSOFFC.get_par_array(ocp.par)
    x, u, t, xr = [0.7], [0.3, 0.2], 0.1, [0.0]
    @test fun4.Q_fun(x, u, t, xr, p) ≈ fun.Q_fun(x, u, t, xr, p)
    @test fun4.R_fun(x, u, t, xr, p) ≈ fun.R_fun(x, u, t, xr, p)
end

@testset "ExaBackend mixed cost is opt-in and is scored in rollouts" begin
    ds = Dimensions(N=5, ns=1, nu=1, nw=1, ny=1)
    dyn(s, u, t, ξ, xr; ocp) = ([u[1]], [0.2;;])
    cst(s, u, t, ξ, xr; ocp) = ((s[1] + u[1])^2 + u[1]^2, s[1]^2)
    out(s, t, ξ; ocp) = (copy(s), [1.0;;])
    cfg = Ocp(ds, (;), Settings(ds; T=1.0, s0=[0.0], P0=[0.1;;]))
    sf = build_soffc(cfg, build_funcs(dyn, cst, out, cfg), ExaBackend())
    solve!(sf; init=0.0, SO...)
    @test is_solved(sf)
    for (backend, cross) in ((sf.backend, 0), (ExaBackend(sf.backend; cross_terms=true), 1))
        if backend.cross_terms
            solve!(sf, backend; SO..., iterative=true)
            @test is_solved(sf)
        end
        for j in eachindex(sf.lqg.L)
            @test only(sf.lqg.L[j]) ≈ (sf.sol.s[1, max(j - 1, 1)] + cross)/2 rtol=1e-9
        end
    end
    Random.seed!(32)
    approx = Traj(sf; n=60)
    simulate!(approx, sf; force_discretization=true)
    Random.seed!(32)
    exact = Traj(sf; n=60)
    simulate!(exact, sf; force_discretization=true, cost_approx=false)
    @test all(isfinite, approx.costs)
    @test approx.costs ≈ exact.costs atol=1e-10
end

@testset "ExaBackend updates sensor parameters and the initial state together" begin
    ds = Dimensions(N=9, ns=1, nu=1, nw=1, ny=1)
    dyn(s, u, t, ξ, xr; ocp) = ([1 + u[1]], [0.01;;])
    function cst(s, u, t, ξ, xr; ocp)
        err = s[1] - ocp.par.initial - t
        return err^2 + u[1]^2, err^2
    end
    out(s, t, ξ; ocp) = (copy(s), [s[1] + ocp.par.offset;;])
    cfg = Ocp(ds, (initial=1.0, offset=-0.98),
        Settings(ds; T=1.0, s0=p -> [p.initial], P0=[0.001;;]))
    sf = build_soffc(cfg, build_funcs(dyn, cst, out, cfg), ExaBackend())
    solve!(sf; init=0.0, SO...)
    @test is_solved(sf)
    engine = sf.engine.engine
    # The new offset cancels H at the old x0, but H is valid at the new x0.
    set_par!(sf; initial=1.05, offset=-1.0)
    solve!(sf; iterative=true, SO...)
    @test is_solved(sf)
    @test sf.engine.engine === engine
    @test sf.sol.x[1, 1] ≈ 1.05
end

# ---------------- SOFFC formulations: :covariance, noise_order = 1 ----------------
@testset "ExaBackend_Formulations" begin
    P = (σ=1.0, η=1.0, T=1.0)                      # the testsets above change them
    init = [0.0, 1.0]  # The nominal drift is zero at this control.
    function run(b; f=fun)
        s = build_soffc(ocp, f, b; problem_name)
        set_par!(s; P...)
        solve!(s; init, SO...)
        return s
    end
    gains(s, f) = reduce(hcat, vec.(getfield(s.lqg, f)))
    ctg = run(backend)
    cov = run(ExaBackend(formulation=:covariance))
    cov_sw = run(ExaBackend(formulation=:covariance, linear_solver=:sweeps))
    @test is_solved(cov) && is_solved(cov_sw)
    # the same optimum: the covariance formulation's gains are free, optimal at the Riccati gains
    @test cov.cost ≈ ctg.cost rtol = 1e-7
    @test cov_sw.cost ≈ cov.cost rtol = 1e-7
    @test relerr(cov.sol.x, ctg.sol.x) < 1e-6 && relerr(cov.sol.u, ctg.sol.u) < 1e-5
    @test iszero(cov.sol.s) && all(iszero, cov.lqg.S)   # no cost-to-go in this formulation
    @test cov.sol.σ ≈ reduce(hcat, vech.(cov.lqg.Σ))
    @test iszero(cov.sol.σ[:, 1]) && any(>(0), cov.sol.σ[:, 2:end])
    # Both solutions now store Exa's stage gains on the right endpoint nodes.
    @test relerr(gains(cov, :K), gains(ctg, :K)) < 1e-5
    @test relerr(gains(cov, :L), gains(ctg, :L)) < 2e-2
    # the stored policy is simulated like any other
    traj = Traj(cov; n=200)
    @test isfinite(first(simulate!(traj, cov; cost_approx=false)))
    # iterative = true: resolve! of the cached engine, as for :cost_to_go
    e1 = cov.engine.engine
    set_par!(cov; η=0.5);  solve!(cov; iterative=true, SO...)
    @test cov.engine.engine === e1
    cold = build_soffc(ocp, fun, ExaBackend(formulation=:covariance); problem_name)
    set_par!(cold; P..., η=0.5);  solve!(cold; init, SO...)
    @test cov.cost ≈ cold.cost rtol = 1e-7

    # noise_order = 1 with additive noise and a constant H: the first-order terms vanish
    first_order = ExaBackend(noise_order=1)
    @test backend.formulation === :cost_to_go
    @test first_order.formulation === :covariance
    @test ExaBackend(first_order; noise_order=0) == backend
    cov0 = ExaBackend(first_order; noise_order=0, formulation=:covariance)
    @test cov0 == ExaBackend(formulation=:covariance)
    @test ExaBackend(cov0; cross_terms=true).formulation === :covariance
    n1 = run(first_order)
    @test is_solved(n1)
    @test n1.cost ≈ ctg.cost rtol = 1e-6
    @test relerr(gains(n1, :K), gains(ctg, :K)) < 1e-5
    # a state-dependent H: K = P C' E[HHᵀ]⁻¹ with E[HHᵀ] ≥ HHᵀ (here C = 1)
    Hx(s, η) = η * (1 + s^2)
    outputs_x(s, t, ξ; ocp) = ([s[1]], fill(Hx(s[1], ocp.par.η), 1, 1))
    fun_x = build_funcs(dynamics, costs, outputs_x, ocp)
    n0x = run(ExaBackend(formulation=:covariance); f=fun_x)
    n1x = run(ExaBackend(formulation=:covariance, noise_order=1); f=fun_x)
    @test is_solved(n0x) && is_solved(n1x)
    @test abs(n1x.cost - n0x.cost) > 1e-6 * abs(n0x.cost)      # the expansion of H acts
    ratio(s) = [s.lqg.K[j][1] * Hx(s.sol.x[1, j], P.η)^2 / s.lqg.P[j][1] for j in eachindex(s.lqg.K)]
    @test all(r -> isapprox(r, 1; rtol=1e-8), ratio(n0x))    # K = P / H² under noise_order = 0
    @test all(<=(1 + 1e-12), ratio(n1x)) && minimum(ratio(n1x)) < 1 - 1e-6
    @test_throws ArgumentError ExaBackend(noise_order=1, formulation=:cost_to_go)
    @test_throws ArgumentError ExaBackend(backend; noise_order=1, formulation=:cost_to_go)
end
