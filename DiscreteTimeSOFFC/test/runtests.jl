using Test
using Random  # Autoscale_Invariance: fixed-seed perturbation

#using Logging
#global_logger(ConsoleLogger(stderr, Logging.Warn))

using LinearAlgebra
using DiscreteTimeSOFFC
using JuMP

# Keep any saved warm-start files (save_inifile=true) out of test/
set_directories(mktempdir())

const problem_name = "toy_problem_discrete"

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

par = (σ=1.0,
    T=1.0,
    η=1.0)


println("------------- first series of tests -----------------")
@testset "ToyProblem" begin

    dim = Dimensions(N=501, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    set = Settings(dim; umin=[-10, 0], umax=[10, 10], Q=diagm(ones(dim.nx)), Qf=diagm(ones(dim.nx)), symb=(:T,)) # Q = diagm(ones(dim.nx))
    ocp = Ocp(dim, par, set)
    fun = build_funcs(dynamics, costs, outputs, ocp)
    sooc = build_sooc(ocp, fun; problem_name=problem_name)
    @time solve!(sooc; print_iter=false, save_inifile=true)
    last_cost = sooc.cost

    # Test with hessian approx
    sooc = build_sooc(ocp, fun; problem_name=problem_name)
    solve!(sooc; print_iter=false, hessian_approx=true)
    @test sooc.cost ≈ last_cost atol = 1e-2

    # Test with uno
    sooc = build_sooc(ocp, fun; problem_name=problem_name)
    solve!(sooc, JuMPBackend(optim=:uno); print_iter=false)
    @test sooc.cost ≈ last_cost atol = 1e-2

    # Test lqg around the SOOC solution
    lqg = build_lqg(sooc)
    @time solve!(lqg)
    @test isfinite(lqg.cost)

    # Test soffc - with bi-level approx
    soffc = build_soffc(ocp, fun; problem_name=problem_name)
    @time solve!(soffc; bilevel_approx=true, print_iter=false, save_inifile=true)
    last_cost = soffc.cost
    @test 0 <= soffc.λ <= 1
    @test soffc.sol.p ≈ reduce(hcat, vech.(soffc.lqg.P⁻))

    # Test soffc
    @time solve!(soffc; chol=false, print_iter=false)
    @test soffc.cost ≈ last_cost atol = 1e-2
    @test isnan(soffc.λ)
    @test soffc.sol.p ≈ reduce(hcat, vech.(soffc.lqg.P⁻)) && soffc.sol.s ≈ reduce(hcat, vech.(soffc.lqg.S))

    # Solve with hessian approx
    @time solve!(soffc; chol=false, hessian_approx=true, print_iter=false)
    @test soffc.cost ≈ last_cost atol = 1e-2

    # Test soffc with chol=true
    @time solve!(soffc; chol=true, print_iter=false)
    @test soffc.cost ≈ last_cost atol = 1e-2

    # Rebuild and re-test (verify results are stable across builds)
    soffc = build_soffc(ocp, fun; problem_name=problem_name)
    @time solve!(soffc, JuMPBackend(optim=:madnlp); chol=true, print_iter=false)
    @test soffc.cost ≈ last_cost atol = 1e-2

    @time solve!(soffc; chol=false, print_iter=false)
    @test soffc.cost ≈ last_cost atol = 1e-2

    # Recommended guess: LQG completion of the deterministic solution
    det = build_det(ocp, fun; problem_name=problem_name)
    @time solve!(det; print_iter=false)
    @test det.cost < soffc.cost          # no covariance terms in the deterministic cost
    # noise-free replay of the deterministic plan: the NLP's own step
    traj_det = Traj(det)
    cost_sim, cost_std = simulate!(traj_det, det)
    @test cost_std == 0.0 && traj_det.n == 1
    @test cost_sim ≈ det.cost rtol = 1e-6
    @test traj_det.x̄ ≈ det.sol.x atol = 1e-8
    soffc = build_soffc(ocp, fun; problem_name=problem_name)
    build_iniguess(soffc, det.sol)
    @time solve!(soffc; print_iter=false)
    @test soffc.cost ≈ last_cost atol = 1e-2
    # init = a SOFFC solution: x, u and its P⁻, S reloaded (gains from the LQG solve)
    soffc2 = build_soffc(ocp, fun; problem_name=problem_name)
    build_iniguess(soffc2, soffc.sol)
    @test soffc2.ini.p ≈ soffc.sol.p && soffc2.ini.s ≈ soffc.sol.s
    solve!(soffc2; init=soffc.sol, warm_start=true, print_iter=false)
    @test soffc2.cost ≈ soffc.cost rtol = 1e-6   # solver tolerance

end

println("------------- Cartpole: oracle vs tracing, with/without mass matrix -----------------")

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
    G = [0 0 0 0;
        0 0 0 0;
        1 0 σ*u[1]/D 0;
        0 1 0 -σ*u[1]*cos(θ)/(l*D)]
    return f, G
end

# Mass-matrix cartpole dynamics — M(x)(x_{k+1}−x_k) = f_rhs·dt + G_rhs·√dt·w
function dyn_cp_mm(s, u, t, ξ, xᵣ; ocp)
    (; mp, mc, l, g, σ) = ocp.par
    _, θ, ẋ, θ̇ = s[1], s[2], s[3], s[4]
    D = mc + mp * sin(θ)^2
    f = [ẋ;
        θ̇;
        mp * sin(θ) * (l * θ̇^2 + g * cos(θ)) + u[1];
        -mp * l * θ̇^2 * cos(θ) * sin(θ) - (mc + mp) * g * sin(θ) - u[1] * cos(θ)]
    G = [0 0 0 0;
        0 0 0 0;
        D 0 σ*u[1] 0;
        0 l*D 0 -σ*u[1]*cos(θ)]
    M = [1 0 0 0;
        0 1 0 0;
        0 0 D 0;
        0 0 0 l*D]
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

@testset "Cartpole_OraclePath" begin
    dim_cp = Dimensions(N=101, ns=4, nξ=0, nu=1, ny=2, nw=4, nn=2)
    set_cp = Settings(dim_cp;
        umin=[-50.0], umax=[50.0],
        smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
        Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
        s0=zeros(4), P0=1e-4 * diagm(ones(4)),
        T=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
    ocp_cp = Ocp(dim_cp, par_cp, set_cp)

    # ── With mass matrix first: auto-override to :oracle ─────────────────
    fun_mm = build_funcs(dyn_cp_mm, costs_cp, outputs_cp, ocp_cp)
    @test fun_mm.has_massmatrix

    sooc_mm = build_sooc(ocp_cp, fun_mm;
        problem_name="cartpole_dt_mm_test")
    @test sooc_mm.helper_path == :oracle
    solve!(sooc_mm; init=0.0, chol=false, print_iter=false)
    cost_mm = sooc_mm.cost

    # Det on the oracle path (mass matrix) vs tracing (explicit dynamics)
    det_mm = build_det(ocp_cp, fun_mm; problem_name="cartpole_dt_mm_test")
    solve!(det_mm; init=0.0, print_iter=false)

    # ── Without mass matrix: :tracing vs :oracle ──────────────────────────
    fun_ex = build_funcs(dyn_cp_explicit, costs_cp, outputs_cp, ocp_cp)
    @test !fun_ex.has_massmatrix

    sooc_tr = build_sooc(ocp_cp, fun_ex; problem_name="cartpole_dt_test")
    @test sooc_tr.helper_path == :tracing
    solve!(sooc_tr; init=0.0, chol=false, print_iter=false)
    cost_explicit_tracing = sooc_tr.cost

    sooc_or = build_sooc(ocp_cp, fun_ex; problem_name="cartpole_dt_test")
    solve!(sooc_or, JuMPBackend(helper_path=:oracle); init=0.0, chol=false, print_iter=false)
    @test sooc_or.helper_path == :oracle
    cost_explicit_oracle = sooc_or.cost
    @test cost_explicit_oracle ≈ cost_explicit_tracing atol = 1e-3

    det_tr = build_det(ocp_cp, fun_ex; problem_name="cartpole_dt_test")
    solve!(det_tr; init=0.0, print_iter=false)
    # from u = 0 the swing-up direction is arbitrary: compare from the same point
    solve!(det_mm; init=det_tr.sol, print_iter=false)
    @test det_tr.cost ≈ det_mm.cost rtol = 1e-4

    # Det :oracle carries no A/G helpers; warm-started from the :tracing
    # solution (from u = 0 the swing-up direction is arbitrary)
    det_or = build_det(ocp_cp, fun_ex, JuMPBackend(helper_path=:oracle); problem_name="cartpole_dt_test")
    solve!(det_or; init=det_tr.sol, print_iter=false)
    @test !haskey(det_or.mod, :a) && !haskey(det_or.mod, :g)
    @test det_or.cost ≈ det_tr.cost rtol = 1e-6
    solve!(det_or; init=det_tr.sol, print_iter=false)   # re-solve: model update path
    @test det_or.cost ≈ det_tr.cost rtol = 1e-6

    # Both oracle paths should find the same optimum (same problem, different NLP encoding)
    @test cost_mm ≈ cost_explicit_oracle atol = 1e-2

    # A later Funcs on the same Ocp (semi-implicit: denser A) must not change the NLP of the
    # earlier one: the helper sizes come from each Funcs, nothing is stored on the shared Ocp
    fun_si = build_funcs(dyn_cp_explicit, costs_cp, outputs_cp, ocp_cp; semi_implicit=true)
    @test length(fun_si.i_nnzA) != length(fun_ex.i_nnzA)
    solve!(sooc_or, JuMPBackend(helper_path=:oracle); init=0.0, chol=false, print_iter=false)
    @test size(sooc_or.mod[:a], 1) == length(fun_ex.i_nnzA)
    @test sooc_or.cost ≈ cost_explicit_oracle rtol = 1e-6
end

println("------------- Second series of tests -----------------")
@testset "ToyProblem2" begin

    dim = Dimensions(N=101, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    set = Settings(dim; umin=[-10, 0], umax=[10, 10], smin=[-10], smax=[10], Q=diagm(ones(dim.nx)), Qf=diagm(ones(dim.nx)), symb=(:T,)) # Q = diagm(ones(dim.nx))
    ocp = Ocp(dim, par, set)
    fun = build_funcs(dynamics, costs, outputs, ocp)
    soffc = build_soffc(ocp, fun, JuMPBackend(; chance_bounds=true); problem_name=problem_name)
    traj = Traj(soffc; n=10)

    reset_model!(soffc)
    opts = (print_iter=false, save_inifile=true, nlp_scaling=true)
    @time solve!(soffc, JuMPBackend(soffc.backend; optim=:madnlp); chol=true, opts...)
    last_cost = soffc.cost
    @test soffc.sol.σ !== nothing

    @time solve!(soffc; chol=true, warm_start=true, opts...)
    @test soffc.cost ≈ last_cost atol = 1e-2


end

println("------------- Sensory delays: augmented initial covariance -----------------")

# Guards the delay-augmented initial covariance P̃0 and its pairing with simulate!.
#
# The history is a CONSTANT x₀: simulate! takes one draw and repeats it across all
# δ+1 slots (the plant sat at x₀ for every past time, and ξ is a single per-trial
# constant). Every slot is therefore the SAME random vector, so Cov(x̃₀) is fully
# correlated — 1_{(δ+1)×(δ+1)} ⊗ P0lqg, every block equal to P0lqg including the
# cross-blocks. build_lqg builds exactly this; it is a derivation, not a choice.
#
# The cross-blocks are load-bearing: C̃ observes only the most-delayed slot, so the
# last block-column of P̃0 is the only path from the t = 0 measurement to the current
# state. Zeroing them costs +0.01% at P0 = 1e-3 / δ = 10 and +37.9% at P0 = 1 / δ = 40.
# NOTE: the simulate! side of the pairing (one draw repeated) is not machine-checked
# here — it is held only by the comments in build_lqg and simulate!. Change both.
#
# Distinct helper names: `dynamics`/`costs`/`outputs` above belong to the toy
# problem and must not be redefined here.

const par_delay = (σ=0.1, η=0.1, T=0.1, α=0.1)

function dyn_delay(s, u, t, ξ, xᵣ; ocp)
    (; σ) = ocp.par
    (; nx, nw) = ocp.dim
    f = zeros(typeof(t), nx)
    f[1] = u[1] - u[2] * s[1] + s[1] + (1.0 + ξ[1]) * s[1]
    f[2] = 0.0
    G = zeros(typeof(t), nx, nw)
    G[1, 1] = σ
    return f, G
end

function costs_delay(s, u, t, ξ, xᵣ; ocp)
    (; Q, Qf, R) = ocp.set
    x = vcat(s, ξ)
    return x' * Q * x + u' * R * u, x' * Qf * x
end

function outputs_delay(s, t, ξ; ocp)
    (; η) = ocp.par
    (; ny, nn) = ocp.dim
    g = zeros(typeof(t), ny)
    g[1] = s[1]
    H = zeros(typeof(t), ny, nn)
    H[1, 1] = 1.0
    H *= η
    return g, H
end

# Delays are only representable in the bilevel approximation (the complete
# SOFFC model requires par.δ = 0).
function build_delay_soffc(δval)
    par = merge(par_delay, (δ=δval,))
    dim = Dimensions(N=51, ns=1, nξ=1, nu=2, ny=1, nw=1)
    set = Settings(dim; umin=[-5, 0], umax=[5, 3.0], smin=[0.0], smax=[1.0], s0=[0.5],
        Q=1e2 * diagm([1.0]), Qf=1e2 * diagm([1.0]), r=1.0,
        R=diagm(ones(dim.nu)), symb=(:T,),
        μ=(p) -> [0.0], Σ=(p) -> [p.α;;], P0=1e-3 * diagm([1.0]))
    ocp = Ocp(dim, par, set)
    fun = build_funcs(dyn_delay, costs_delay, outputs_delay, ocp)
    return build_soffc(ocp, fun, JuMPBackend(optim=:madnlp, helper_path=:oracle); problem_name="delay_regression")
end

@testset "DelayAugmentedCovariance" begin
    nx = 2   # ns + nξ

    @testset "δ = 0 leaves P̃0 untouched" begin
        s = build_delay_soffc(0.0)
        u = build_sooc(s.ocp, s.fun, s.backend; problem_name="delay_regression")
        solve!(u; print_iter=false)
        lqg = build_lqg(u)
        @test size(lqg.P0) == (nx, nx)
        @test lqg.P0 ≈ cat(1e-3 * diagm([1.0]), [0.1;;], dims=(1, 2))
    end

    @testset "δ > 0: P̃0 is fully correlated, every block equal to P0lqg" begin
        s = build_delay_soffc(0.02)          # dt = 0.1/50 = 0.002 → δ = 10 steps
        u = build_sooc(s.ocp, s.fun, s.backend; problem_name="delay_regression")
        solve!(u; print_iter=false)
        lqg = build_lqg(u)

        nslots = size(lqg.P0, 1) ÷ nx
        @test nslots == 11                    # δ + 1

        blk(j, k) = lqg.P0[(1+nx*j):(nx*(j+1)), (1+nx*k):(nx*(k+1))]
        P0lqg = cat(1e-3 * diagm([1.0]), [0.1;;], dims=(1, 2))
        # Every block — diagonal AND cross — equals P0lqg, because all δ+1 slots
        # are the same random vector. The cross-blocks are the point: a
        # block-diagonal P̃0 fails here.
        @test all(blk(j, k) ≈ P0lqg for j in 0:nslots-1, k in 0:nslots-1)

        @test issymmetric(lqg.P0)
        @test minimum(eigvals(Symmetric(lqg.P0))) > -1e-10        # PSD
        # Singular by construction: δ redundant copies of one random vector.
        @test rank(lqg.P0; atol=1e-10) == rank(P0lqg; atol=1e-10)

        # The estimation recursion must run on the augmented system.
        solve!(lqg)
        @test all(K -> all(isfinite, K), lqg.K)
        @test all(P -> all(isfinite, P), lqg.P⁺)
        @test isfinite(lqg.cost)
    end

    @testset "δ > 0: C, H linearised at the delayed state x_{i-δ}" begin
        # Nonlinear g and state-dependent H: C̃ multiplies the most-delayed slot, so
        # its Jacobian must be taken there (as simulate! evaluates g, H), not at x_i.
        function outputs_nl(s, t, ξ; ocp)
            (; η) = ocp.par
            g = [s[1]^2]
            H = fill(η * (1 + s[1]), 1, 1)
            return g, H
        end
        s0 = build_delay_soffc(0.02)
        fun = build_funcs(dyn_delay, costs_delay, outputs_nl, s0.ocp)
        N, η = s0.ocp.dim.N, par_delay.η
        t = collect(range(0.0, par_delay.T, length=N))
        x = vcat(collect(range(0.1, 1.0, length=N))', zeros(1, N))
        u = zeros(2, N)
        lqg = build_lqg(s0.ocp, fun, x, u, t; δ=0.02)    # 10 steps
        lqg0 = build_lqg(s0.ocp, fun, x, u, t; δ=0.0)    # no delay: at the current state
        δs = 10
        iδ(i) = max(1, i - δs)
        # (C, H carry the discrete-time dt, √dt scalings: compare shapes, not raw values)
        @test all(lqg0.C[i][1, 1] / lqg0.C[1][1, 1] ≈ x[1, i] / x[1, 1] for i in 1:N)
        @test all(lqg0.H[i][1, 1] / lqg0.H[1][1, 1] ≈ (1 + x[1, i]) / (1 + x[1, 1]) for i in 1:N)
        # δ > 0 (g, H time-invariant here): slot x_{i-δ} carries the undelayed C, H of node i-δ
        @test all(lqg.C[i][:, end-nx+1:end] ≈ lqg0.C[iδ(i)] for i in 1:N)
        @test all(lqg.H[i] ≈ lqg0.H[iδ(i)] for i in 1:N)
        @test !(lqg.C[N][:, end-nx+1:end] ≈ lqg0.C[N])  # i.e. not linearised at x_N
        @test all(iszero, lqg.C[N][:, 1:end-nx])        # only the delayed slot is observed
    end

    @testset "δ > 0: closed-loop simulate! runs end to end" begin
        s = build_delay_soffc(0.02)
        solve!(s; bilevel_approx=true, print_iter=false)
        @test size(s.lqg.K[1], 1) == 11 * nx    # delay-augmented gains
        @test size(s.sol.p) == (nx * (nx + 1) ÷ 2, 51)
        traj = Traj(s; n=50)
        cost, _ = simulate!(traj, s)
        @test isfinite(cost)
        @test all(isfinite, traj.xs)
        # the complete SOFFC NLP has no explicit delays
        @test_throws ErrorException solve!(s; print_iter=false)
    end
end

println("------------- Autoscale: rescaling P/S to O(1) -----------------")

@testset "Autoscale_ScaleBuilders" begin
    # Pure unit tests on the scale-building helpers — no JuMP model involved.
    DT = DiscreteTimeSOFFC

    # Normal case: nearest power of two to sqrt(diag value).
    d = DT._scale_from_diag([1e-4, 4.0], 2)
    @test d[1] == 2.0^round(log2(sqrt(1e-4)))
    @test d[2] == 2.0^round(log2(sqrt(4.0)))
    @test all(x -> x == 2.0^round(log2(x)), d)

    # Degenerate entries: zero, all-zero, and non-finite all map to 1.0.
    @test DT._scale_from_diag([0.0, 1.0], 2)[1] == 1.0
    @test all(==(1.0), DT._scale_from_diag([0.0, 0.0], 2))
    @test DT._scale_from_diag([NaN, 1.0], 2)[1] == 1.0
    @test DT._scale_from_diag([Inf, 1.0], 2)[1] == 1.0
    # Negligible entries (≤ rtol·max, e.g. numerical noise) are left unscaled;
    # small but real ones are still scaled.
    @test DT._scale_from_diag([1e-60, 1.0], 2)[1] == 1.0
    @test DT._scale_from_diag([1e-5, 1.0], 2)[1] == 2.0^round(log2(sqrt(1e-5)))

    # Exponent clamp guards against a pathological input manufacturing overflow.
    @test DT._scale_from_diag([1e-300], 1)[1] == 2.0^(-60)
    @test DT._scale_from_diag([1e300], 1)[1] == 2.0^60

    # vech row/col mapping agrees with idiag on the diagonal positions.
    n = 3
    rc = DT._vech_rowcol(n)
    @test length(rc) == n * (n + 1) ÷ 2
    @test all(rc[k][1] == rc[k][2] for k in idiag(n))          # diag ⇒ r == c
    @test all(rc[k][1] != rc[k][2] for k in setdiff(1:length(rc), idiag(n)))

    # Outer product / row-only scale, checked against the explicit (r,c) map.
    e = [2.0, 4.0, 8.0]
    outer = DT._vech_outer(e, n)
    row = DT._vech_row(e, n)
    @test all(outer[k] == e[r] * e[c] for (k, (r, c)) in enumerate(rc))
    @test all(row[k] == e[r] for (k, (r, c)) in enumerate(rc))
    @test outer[idiag(n)] == e .^ 2                             # diag: e_r*e_r
    @test row[idiag(n)] == e                                    # diag: e_r

    # `_autoscale_targets`: every accepted value, plus the error path.
    @test DT._autoscale_targets(false) == (false, false)
    @test DT._autoscale_targets(true) == (true, true)
    @test DT._autoscale_targets(:P) == (true, false)
    @test DT._autoscale_targets(:S) == (false, true)
    @test_throws ErrorException DT._autoscale_targets(:bogus)

    # `_envelope_diag`: componentwise max of the boundary reference and the
    # guess trajectory's envelope — only ever makes the scale reference
    # LARGER (a growing P must pull the reference up, never down). `guess`
    # is nc×N (vech format, nx=3 ⇒ nc=6); idiag(3) == [1,4,6] picks out the
    # diagonal rows, so those are the only ones that matter below (the other
    # three, off-diagonal, are irrelevant filler).
    boundary = [1.0, 1e-6, 5.0]
    guess = [0.5 2.0 10.0 0.1;   # (1,1): envelope (10.0)  > boundary (1.0)
        0.0 0.0 0.0 0.0;   # (2,1): off-diagonal, ignored
        0.0 0.0 0.0 0.0;   # (3,1): off-diagonal, ignored
        0.0 0.0 0.0 1e-9;  # (2,2): boundary (1e-6)  > envelope (1e-9)
        0.0 0.0 0.0 0.0;   # (3,2): off-diagonal, ignored
        5.0 5.0 5.0 5.0]   # (3,3): equal throughout
    @test idiag(3) == [1, 4, 6]
    @test DT._envelope_diag(boundary, guess, 3) == [10.0, 1e-6, 5.0]
    # No guess available: falls back to the boundary value alone.
    @test DT._envelope_diag(boundary, nothing, 3) == boundary
end

@testset "Autoscale_ModelStructure" begin
    # Reuses the cartpole fixtures (par_cp, dyn_cp_explicit, costs_cp, outputs_cp)
    # from the Cartpole_OraclePath testset above. P0 = 1e-4·I and
    # Qf = diagm([0.0, 6.0, 0.3, 0.3]) exercise both a non-trivial scale and the
    # degenerate (zero-diagonal) rule on a real problem.
    dim_as = Dimensions(N=101, ns=4, nξ=0, nu=1, ny=2, nw=4, nn=2)
    set_as = Settings(dim_as;
        umin=[-50.0], umax=[50.0],
        smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
        Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
        s0=zeros(4), P0=1e-4 * diagm(ones(4)),
        T=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
    ocp_as = Ocp(dim_as, par_cp, set_as)
    fun_as = build_funcs(dyn_cp_explicit, costs_cp, outputs_cp, ocp_as)

    # ---- Identity at autoscale=false: bit-identical to no scaling at all ----
    soffc_off = build_soffc(ocp_as, fun_as; problem_name="autoscale_off")
    build_iniguess(soffc_off, 0.0)
    DiscreteTimeSOFFC.build_jump_model(soffc_off; opts=DiscreteTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=false,
        helper_path=soffc_off.helper_path, autoscale=false)
    @test all(==(1.0), soffc_off.scale_p)
    @test all(==(1.0), soffc_off.scale_s)
    n_vars_off = JuMP.num_variables(soffc_off.mod)
    n_cons_off = JuMP.num_constraints(soffc_off.mod; count_variable_in_set_constraints=false)

    # ---- Structure unchanged by autoscale (same variables/constraints) ----
    # Structural only (no solve): `true` scales BOTH blocks, so this is where
    # the exactness / "feature fired" claims are checked for both at once.
    soffc_true = build_soffc(ocp_as, fun_as; problem_name="autoscale_true")
    build_iniguess(soffc_true, 0.0)
    DiscreteTimeSOFFC.build_jump_model(soffc_true; opts=DiscreteTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=false,
        helper_path=soffc_true.helper_path, autoscale=true)
    @test JuMP.num_variables(soffc_true.mod) == n_vars_off
    @test JuMP.num_constraints(soffc_true.mod; count_variable_in_set_constraints=false) == n_cons_off

    # ---- Exactness: every installed factor is a power of two ----
    @test all(x -> x == 2.0^round(log2(x)), soffc_true.scale_p)
    @test all(x -> x == 2.0^round(log2(x)), soffc_true.scale_s)

    # ---- The feature actually fired: variables genuinely rescaled to O(1) ----
    @test any(x -> x != 1.0, soffc_true.scale_p)
    @test any(x -> x != 1.0, soffc_true.scale_s)

    # ---- Round-trip + pins, on a real (converged) solve ----
    # `true` (both P and S): on this problem/grid this used to need far more
    # iterations than `false` (or outright fail to converge within a normal
    # budget) when the scale was anchored on `P0`/`Qf` alone — `P0` is tiny
    # here, badly under-representing how large `P` gets away from `t=0`. With
    # the scale reference now the max of the boundary value and the envelope
    # of the LQG-derived guess (`ini.p`/`ini.s`, see `_envelope_diag`), `true`
    # converges cleanly at a normal iteration budget, same as `false`.
    soffc_rt = build_soffc(ocp_as, fun_as; problem_name="autoscale_roundtrip")
    solve!(soffc_rt, JuMPBackend(optim=:madnlp); init=0.0, chol=false, autoscale=true,
        print_iter=false, max_iter=2000)
    @test JuMP.is_solved_and_feasible(soffc_rt.mod)

    # `model[:s]`/`model[:p]` are the raw NLP variables. Their PINNED boundary
    # columns (p[:,1] == Σ0/sP, s[:,end] == Qf/sS — the pins hold exactly, see
    # below) are GUARANTEED O(1) by construction: the scale is the nearest
    # power of two to sqrt(diag), so the ratio diag/scale² is provably in
    # [0.5, 2] there.
    @test 0.1 < maximum(abs, JuMP.value.(soffc_rt.mod[:p][:, 1])) < 10
    @test 0.1 < maximum(abs, JuMP.value.(soffc_rt.mod[:s][:, end])) < 10

    # The WHOLE trajectory, not just the boundary, is now covered: the scale
    # is the max of the boundary value (`P0`/`Qf`) and the envelope of the
    # LQG-derived guess — see `_envelope_diag`. `P0` alone would badly
    # under-represent how large `P` gets away from `t=0` (it can grow by
    # several orders of magnitude from a small initial covariance), which is
    # exactly what this loose bound guards against regressing to.
    @test maximum(abs, JuMP.value.(soffc_rt.mod[:p])) < 100
    @test maximum(abs, JuMP.value.(soffc_rt.mod[:s])) < 100

    # `model[:S]`/`model[:P]` are the PHYSICAL expressions; extraction must
    # reproduce them exactly (this is the single test that catches a missing
    # or doubled multiply anywhere in `_extract_soffc_solution!`).
    N_rt = size(soffc_rt.sol.x, 2)
    for j in 1:N_rt
        @test JuMP.value.(soffc_rt.mod[:S][j]) ≈ soffc_rt.lqg.S[j] rtol = 1e-9
        @test JuMP.value.(soffc_rt.mod[:P][j]) ≈ soffc_rt.lqg.P⁻[j] rtol = 1e-9
    end

    # The pins hold in PHYSICAL units: P[1] == Σ0, S[N] == Qf (unweighted).
    Σ0_num = cat(1e-4 * diagm(ones(4)), zeros(0, 0), dims=(1, 2))  # nξ = 0 here
    Qf_num = diagm([0.0, 6.0, 0.3, 0.3])
    @test soffc_rt.lqg.P⁻[1] ≈ Σ0_num atol = 1e-8
    @test soffc_rt.lqg.S[end] ≈ Qf_num atol = 1e-6
end

@testset "Autoscale_SelectiveTargets" begin
    # :P and :S in isolation — structural only (no solve, so no dependence on
    # this particular problem's interior-point convergence path).
    dim_as = Dimensions(N=101, ns=4, nξ=0, nu=1, ny=2, nw=4, nn=2)
    set_as = Settings(dim_as;
        umin=[-50.0], umax=[50.0],
        smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
        Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
        s0=zeros(4), P0=1e-4 * diagm(ones(4)),
        T=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
    ocp_as = Ocp(dim_as, par_cp, set_as)
    fun_as = build_funcs(dyn_cp_explicit, costs_cp, outputs_cp, ocp_as)

    for (asc, p_scaled, s_scaled) in ((:P, true, false), (:S, false, true))
        soffc = build_soffc(ocp_as, fun_as; problem_name="autoscale_$(asc)")
        build_iniguess(soffc, 0.0)
        DiscreteTimeSOFFC.build_jump_model(soffc; opts=DiscreteTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=false,
            helper_path=soffc.helper_path, autoscale=asc)
        @test (any(x -> x != 1.0, soffc.scale_p)) == p_scaled
        @test all(==(1.0), soffc.scale_p) == !p_scaled
        @test (any(x -> x != 1.0, soffc.scale_s)) == s_scaled
        @test all(==(1.0), soffc.scale_s) == !s_scaled
        @test soffc.autoscale == asc
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Helpers for Autoscale_Invariance (algebraic, solver-free).
#
# `autoscale` is a per-state-component congruence P = D_P P̃ D_P (S = D_S S̃ D_S)
# whose factors are rounded to powers of two, so the substitution is claimed to
# be EXACT in floating point. Every model expression — objective, Riccati
# recursions, pins — is written in PHYSICAL units either way, and the covariance
# rows (recursions and pins) are divided by the same power-of-two scales, so at one
# and the same physical point the two encodings must produce bit-identical numbers,
# up to an exact power-of-two factor on each scaled row.
# That is checked directly here, with no NLP solve: a solve-based comparison
# cannot test it, because the problem is nonconvex and two cold starts
# legitimately land in different basins (they do: 128.620 vs 210.165 on this
# very fixture, both LOCALLY_SOLVED, and each is a genuine local optimum of the
# UNSCALED problem).
# ─────────────────────────────────────────────────────────────────────────────

# Raw variables that carry an autoscale factor, mapped to that factor.
function _as_scale_of(sf)
    m = sf.mod
    sc = Dict{JuMP.VariableRef,Float64}()
    scales = hasproperty(sf, :scale_s) ? ((:p, sf.scale_p), (:s, sf.scale_s), (:σ, sf.scale_p)) :
             ((:p, sf.scale_p),)   # Sooc: P only
    for (sym, vec) in scales
        haskey(m.obj_dict, sym) || continue
        A = m[sym]
        for j in axes(A, 2), i in axes(A, 1)
            sc[A[i, j]] = vec[i]
        end
    end
    return sc
end

# One physical point, expressed in whichever units this model uses. The start
# values already encode a common physical point (the builder stores ini.p ./ sP),
# and `δ` is a common PHYSICAL offset, divided by the scale where one applies.
function _as_point(sf, δ)
    m, sc = sf.mod, _as_scale_of(sf)
    d = Dict{JuMP.VariableRef,Float64}()
    k = 0
    for v in JuMP.all_variables(m)
        if JuMP.is_parameter(v)
            d[v] = JuMP.parameter_value(v)
            continue
        end
        sv = JuMP.start_value(v)
        k += 1
        d[v] = (sv === nothing ? 0.0 : sv) + δ[k] / get(sc, v, 1.0)
    end
    return d
end

# Residuals of one row, scaled vs unscaled at the same physical point: identical, or
# divided by an exact power of two (a row written in the units of the scaled variables).
_as_pow2_rescaled(r_on, r_off) = r_on == r_off ||
                                 (r_on != 0 && (q = r_off / r_on; q > 0 && q == 2.0^round(log2(q))))

# Every constraint's residual, in the model's own declaration order.
function _as_residuals(m, d)
    r = Float64[]
    for (F, S) in JuMP.list_of_constraint_types(m)
        F == JuMP.VariableRef && continue   # variable bounds ARE scaled, by design
        for con in JuMP.all_constraints(m, F, S)
            co = JuMP.constraint_object(con)
            val = JuMP.value(x -> d[x], co.func)
            append!(r, val .- (co.set isa JuMP.MOI.EqualTo ? co.set.value : 0.0))
        end
    end
    return r
end

@testset "Autoscale_Invariance" begin
    # THE correctness test: autoscale is a pure change of variables, exact in
    # floating point (power-of-two factors). Evaluated at the SAME physical
    # point, the scaled and unscaled models must agree BITWISE on the objective,
    # and on every constraint residual up to an exact power-of-two row factor. No
    # solve — see the note above the `_as_*` helpers for why a solve cannot decide this.
    dim_as = Dimensions(N=101, ns=4, nξ=0, nu=1, ny=2, nw=4, nn=2)
    set_as = Settings(dim_as;
        umin=[-50.0], umax=[50.0],
        smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
        Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
        s0=zeros(4), P0=1e-4 * diagm(ones(4)),
        T=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
    ocp_as = Ocp(dim_as, par_cp, set_as)
    fun_as = build_funcs(dyn_cp_explicit, costs_cp, outputs_cp, ocp_as)

    for chol in (false, true), amp in (0.0, 0.3)
        off = build_soffc(ocp_as, fun_as; problem_name="autoscale_inv_off")
        build_iniguess(off, 0.0)
        DiscreteTimeSOFFC.build_jump_model(off; opts=DiscreteTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=chol,
            helper_path=off.helper_path, autoscale=false)
        on = build_soffc(ocp_as, fun_as; problem_name="autoscale_inv_on")
        build_iniguess(on, 0.0)
        DiscreteTimeSOFFC.build_jump_model(on; opts=DiscreteTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=chol,
            helper_path=on.helper_path, autoscale=true)

        # The feature must actually have fired, or the comparison is vacuous.
        @test any(!=(1.0), on.scale_p)
        @test any(!=(1.0), on.scale_s)
        @test all(==(1.0), off.scale_p)

        v_off, v_on = JuMP.all_variables(off.mod), JuMP.all_variables(on.mod)
        @test JuMP.name.(v_off) == JuMP.name.(v_on)   # same declaration order

        nvar = count(!JuMP.is_parameter, v_off)
        δ = amp .* randn(MersenneTwister(2718), nvar)
        d_off, d_on = _as_point(off, δ), _as_point(on, δ)

        # Sanity: the two dicts really do describe one physical point.
        Pon, Poff = on.mod[:p], off.mod[:p]
        @test maximum(abs, [d_on[Pon[i, j]] * on.scale_p[i] - d_off[Poff[i, j]]
                            for i in axes(Pon, 1), j in axes(Pon, 2)]) == 0.0

        # ---- The invariant ----
        @test JuMP.value(x -> d_on[x], JuMP.objective_function(on.mod)) ==
              JuMP.value(x -> d_off[x], JuMP.objective_function(off.mod))

        r_off = _as_residuals(off.mod, d_off)
        r_on = _as_residuals(on.mod, d_on)
        @test length(r_on) == length(r_off)
        @test all(_as_pow2_rescaled.(r_on, r_off))

        # Non-vacuity: at the perturbed point the residuals are far from zero,
        # so bitwise agreement is a real statement about the algebra, and the
        # covariance rows really are rescaled.
        amp > 0 && @test maximum(abs, r_off) > 1.0
        amp > 0 && @test any(r_on .!= r_off)
    end
end

@testset "Autoscale_Sooc" begin
    # SOOC: the same change of variables on P as the SOFFC, plus the P flow rows and
    # the P₀ pin divided by the same (outer) scale, so that each residual is relative to
    # the size of its entry. At one physical point: the objective is bitwise identical,
    # and every constraint residual is identical or divided by an exact power of two.
    dim_as = Dimensions(N=101, ns=4, nξ=0, nu=1, ny=2, nw=4, nn=2)
    set_as = Settings(dim_as;
        umin=[-50.0], umax=[50.0],
        smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
        Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
        s0=zeros(4), P0=1e-4 * diagm(ones(4)),
        T=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
    ocp_as = Ocp(dim_as, par_cp, set_as)
    fun_as = build_funcs(dyn_cp_explicit, costs_cp, outputs_cp, ocp_as)

    for chol in (false, true), amp in (0.0, 0.3)
        off = build_sooc(ocp_as, fun_as; problem_name="autoscale_sooc_off")
        build_iniguess(off, 0.0)
        DiscreteTimeSOFFC.build_jump_model(off; opts=DiscreteTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=chol,
            helper_path=off.helper_path, autoscale=false)
        on = build_sooc(ocp_as, fun_as; problem_name="autoscale_sooc_on")
        build_iniguess(on, 0.0)
        DiscreteTimeSOFFC.build_jump_model(on; opts=DiscreteTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=chol,
            helper_path=on.helper_path, autoscale=true)

        # The feature fired, with exact (power-of-two) factors
        @test on.autoscale && !off.autoscale
        @test any(!=(1.0), on.scale_p)
        @test all(==(1.0), off.scale_p)
        @test all(x -> x == 2.0^round(log2(x)), on.scale_p)

        v_off, v_on = JuMP.all_variables(off.mod), JuMP.all_variables(on.mod)
        @test JuMP.name.(v_off) == JuMP.name.(v_on)   # same declaration order

        nvar = count(!JuMP.is_parameter, v_off)
        δ = amp .* randn(MersenneTwister(2718), nvar)
        d_off, d_on = _as_point(off, δ), _as_point(on, δ)

        # Sanity: the two dicts really do describe one physical point.
        Pon, Poff = on.mod[:p], off.mod[:p]
        @test maximum(abs, [d_on[Pon[i, j]] * on.scale_p[i] - d_off[Poff[i, j]]
                            for i in axes(Pon, 1), j in axes(Pon, 2)]) == 0.0

        # ---- The invariant ----
        @test JuMP.value(x -> d_on[x], JuMP.objective_function(on.mod)) ==
              JuMP.value(x -> d_off[x], JuMP.objective_function(off.mod))

        r_off = _as_residuals(off.mod, d_off)
        r_on = _as_residuals(on.mod, d_on)
        @test length(r_on) == length(r_off)
        @test all(_as_pow2_rescaled.(r_on, r_off))

        # Non-vacuity: far from zero at the perturbed point, and the P rows really are rescaled
        amp > 0 && @test maximum(abs, r_off) > 1.0
        amp > 0 && @test any(r_on .!= r_off)
    end

    # Round trip on a solve: the extracted solution is the PHYSICAL P, and the pin holds, to
    # the solver tolerance (default 1e-6) in the scaled units of its rows (non-chol: scale_p)
    us = build_sooc(ocp_as, fun_as; problem_name="autoscale_sooc_rt")
    solve!(us, JuMPBackend(optim=:madnlp); init=0.0, autoscale=true, print_iter=false, max_iter=2000)
    @test JuMP.is_solved_and_feasible(us.mod)
    for j in axes(us.sol.p, 2)
        @test DiscreteTimeSOFFC.vech(Matrix(JuMP.value.(us.mod[:P][j]))) ≈ us.sol.p[:, j] rtol = 1e-9
    end
    @test maximum(abs.(us.sol.p[:, 1] .- DiscreteTimeSOFFC.vech(1e-4 * diagm(ones(4)))) ./ us.scale_p) ≤ 1e-6

    # Same optimum without autoscale (model rebuilt), started from the scaled one
    cost_on = us.cost
    solve!(us, JuMPBackend(optim=:madnlp); init=us.sol, autoscale=false, print_iter=false, max_iter=2000)
    @test JuMP.is_solved_and_feasible(us.mod)
    @test !us.autoscale && all(==(1.0), us.scale_p)
    @test us.cost ≈ cost_on rtol = 1e-5
end

println("------------- Semi-implicit (symplectic) Euler step for position states -----------------")

@testset "SemiImplicit" begin
    # Damped oscillator m q̈ = -k q - b q̇ (+ u): the step map is linear, so its matrix A follows
    # from f_fun exactly. Explicit Euler: det A = 1 - b dt/m + k dt²/m (the stiffness acts as a
    # damping -k dt); semi-implicit: det A = 1 - b dt/m, as the exact flow e^{-b dt/m} to first order.
    par_os = (m=2.0, k=50.0, b=0.4)
    function dyn_os(s, u, t, ξ, xᵣ; ocp)
        (; m, k, b) = ocp.par
        q, v = s[1], s[2]
        return [v; (-k * q - b * v + u[1]) / m], [0.0; 1.0;;]
    end
    costs_os(s, u, t, ξ, xᵣ; ocp) = (s' * s + u' * u, 0.0)
    dim_os = Dimensions(N=11, ns=2, nξ=0, nu=1, ny=1, nw=1, nn=1)
    set_os = Settings(dim_os; umin=[-1.0], umax=[1.0], smin=[-1.0, -1.0], smax=[1.0, 1.0],
        Q=zeros(2, 2), Qf=zeros(2, 2), R=[1.0;;], s0=zeros(2), P0=1e-4 * diagm(ones(2)),
        T=1.0, ref=(t, T) -> zeros(2))
    ocp_os = Ocp(dim_os, par_os, set_os)
    pa_os = DiscreteTimeSOFFC.get_par_array(ocp_os.par)
    (; m, k, b) = par_os
    dt = 0.1
    for (semi, detA) in ((false, 1 - b * dt / m + k * dt^2 / m), (true, 1 - b * dt / m))
        fun = build_funcs(dyn_os, costs_os, ocp_os; semi_implicit=semi)
        f(xx) = fun.f_fun(xx, [0.0], 0.0, zeros(2), dt, pa_os)
        A = hcat(f([1.0, 0.0]) - f([0.0, 0.0]), f([0.0, 1.0]) - f([0.0, 0.0]))
        @test det(A) ≈ detA rtol = 1e-12
        @test fun.user_fun.semi_implicit == semi
    end

    # Cartpole (s = [x, θ, ẋ, θ̇]): positions 1, 2 take the stepped velocities 3, 4; the velocity
    # rows are unchanged
    dim_si = Dimensions(N=101, ns=4, nξ=0, nu=1, ny=2, nw=4, nn=2)
    set_si = Settings(dim_si;
        umin=[-50.0], umax=[50.0],
        smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
        Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
        s0=zeros(4), P0=1e-4 * diagm(ones(4)),
        T=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
    ocp_si = Ocp(dim_si, par_cp, set_si)
    pa_si = DiscreteTimeSOFFC.get_par_array(ocp_si.par)
    fun_ex = build_funcs(dyn_cp_explicit, costs_cp, outputs_cp, ocp_si)
    fun_si = build_funcs(dyn_cp_explicit, costs_cp, outputs_cp, ocp_si; semi_implicit=true)
    xx, uu, dt_si = [0.1, 0.2, 0.3, 0.4], [0.5], 3.0 / 100
    f_ex = fun_ex.f_fun(xx, uu, 0.0, [0.0, π, 0.0, 0.0], dt_si, pa_si)
    f_si = fun_si.f_fun(xx, uu, 0.0, [0.0, π, 0.0, 0.0], dt_si, pa_si)
    @test f_si[3:4] == f_ex[3:4]
    @test f_si[1:2] ≈ xx[1:2] .+ dt_si .* f_ex[3:4] rtol = 1e-14
end

println("------------- filter_exact: exact noise gain of the filter rows -----------------")

@testset "FilterExactNoise" begin
    # Ornstein-Uhlenbeck filter ẋ = (u - x)/γ + g ẇ. With filter_exact the step decay is
    # Φ = e^{-dt/γ} and the noise gain G = g√((1 - e^{-2dt/γ})γ/2), so the stationary variance of
    # P⁺ = Φ²P + G² is g²γ/2 exactly, for any dt. Euler: Φ = 1 - dt/γ, G = g√dt, so that
    # G²/(1 - Φ²) = (g²γ/2)/(1 - dt/(2γ)).
    par_ou = (γ=0.075, g=0.3)
    dyn_ou(s, u, t, ξ, xᵣ; ocp) = ([(u[1] - s[1]) / ocp.par.γ], [ocp.par.g;;])
    costs_ou(s, u, t, ξ, xᵣ; ocp) = (s' * s + u' * u, 0.0)
    dim_ou = Dimensions(N=11, ns=1, nξ=0, nu=1, ny=1, nw=1, nn=1)
    set_ou = Settings(dim_ou; umin=[-1.0], umax=[1.0], smin=[-1.0], smax=[1.0],
        Q=zeros(1, 1), Qf=zeros(1, 1), R=[1.0;;], s0=zeros(1), P0=1e-4 * ones(1, 1),
        T=0.5, ref=(t, T) -> zeros(1))
    ocp_ou = Ocp(dim_ou, par_ou, set_ou)
    pa_ou = DiscreteTimeSOFFC.get_par_array(ocp_ou.par)
    (; γ, g) = par_ou
    fun_fe = build_funcs(dyn_ou, costs_ou, ocp_ou; filter_exact=true)
    fun_eu = build_funcs(dyn_ou, costs_ou, ocp_ou)
    step(fun, x, dt) = fun.f_fun([x], [0.0], 0.0, zeros(1), dt, pa_ou)[1]
    gain(fun, dt) = fun.G_fun([0.0], [0.0], 0.0, zeros(1), dt, pa_ou)[1]
    for dt in (0.005, 0.05)
        Φ, G = step(fun_fe, 1.0, dt) - step(fun_fe, 0.0, dt), gain(fun_fe, dt)
        @test Φ ≈ exp(-dt / γ) rtol = 1e-14
        @test G^2 ≈ g^2 * γ * (1 - exp(-2dt / γ)) / 2 rtol = 1e-14
        @test G^2 / (1 - Φ^2) ≈ g^2 * γ / 2 rtol = 1e-12
        Φe, Ge = step(fun_eu, 1.0, dt) - step(fun_eu, 0.0, dt), gain(fun_eu, dt)
        @test Ge ≈ g * sqrt(dt) rtol = 1e-14
        @test Ge^2 / (1 - Φe^2) ≈ (g^2 * γ / 2) / (1 - dt / (2γ)) rtol = 1e-12
    end
end

@testset "FilterExactLiveRate" begin
    dim = Dimensions(N=5, ns=1, nu=1, nw=1)
    dyn(s, u, t, ξ, xr; ocp) = ([ocp.par.rate*s[1] + u[1]], [0.2;;])
    cost(s, u, t, ξ, xr; ocp) = (u[1]^2, s[1]^2)
    ocp = Ocp(dim, (T=1.0, rate=0.0), Settings(dim; s0=[1.0]))
    fun = build_funcs(dyn, cost, ocp; filter_exact=true)
    det = build_det(ocp, fun)
    dt = 0.25
    for rate in (-1.0, -1e-12, 0.0, 1e-12)
        set_par!(det; rate)
        p = DiscreteTimeSOFFC.get_par_array(ocp.par)
        exprel(z) = iszero(z) ? 1.0 : expm1(z)/z
        @test only(fun.f_fun([1.0], [2.0], 0.0, [0.0], dt, p)) ≈ 1 + (rate + 2)*dt*exprel(rate*dt)
        @test only(fun.G_fun([1.0], [2.0], 0.0, [0.0], dt, p)) ≈ 0.2sqrt(dt*exprel(2rate*dt))
    end
    set_par!(det; rate=0.0)
    solve!(det; init=0.0, print_iter=false)
    @test is_solved(det)
end

@testset "SimulationHorizonGuard" begin
    dim = Dimensions(N=5, ns=1, nu=1, nw=1)
    dyn(s, u, t, ξ, xr; ocp) = ([u[1]], [0.2;;])
    cost(s, u, t, ξ, xr; ocp) = (u[1]^2, s[1]^2)
    ocp = Ocp(dim, (T=1.0,), Settings(dim; s0=[1.0]))
    det = build_det(ocp, build_funcs(dyn, cost, ocp))
    solve!(det; init=0.0, print_iter=false)
    @test is_solved(det)
    set_par!(det; T=2.0)
    @test_throws ArgumentError simulate!(Traj(det), det)
    solve!(det; init=0.0, print_iter=false)
    traj = Traj(det)
    simulate!(traj, det)
    @test traj.t[end] == 2.0
    @test traj.xs[:, :, 1] ≈ det.sol.x atol=1e-6
end

@testset "FilterExactSkipsVelocities" begin
    # s = [q, v, e]: a damped velocity v̇ = (e - kq - bv)/m (linear in v with a parameter-only
    # rate, but the drift of the position row q̇ = v) and a filter ė = (u - e)/γ. Only the
    # filter row gets the exponential step and noise gain; the velocity keeps the Euler step.
    par_fv = (m=2.0, k=50.0, b=0.4, γ=0.075, σv=0.2, σe=0.3)
    function dyn_fv(s, u, t, ξ, xᵣ; ocp)
        (; m, k, b, γ, σv, σe) = ocp.par
        q, v, e = s[1], s[2], s[3]
        f = [v; (e - k * q - b * v) / m; (u[1] - e) / γ]
        G = [0.0 0.0; σv 0.0; 0.0 σe]
        return f, G
    end
    costs_fv(s, u, t, ξ, xᵣ; ocp) = (s' * s + u' * u, 0.0)
    dim_fv = Dimensions(N=11, ns=3, nξ=0, nu=1, nw=2)
    ocp_fv = Ocp(dim_fv, par_fv, Settings(dim_fv; s0=zeros(3), T=1.0))
    pa_fv = DiscreteTimeSOFFC.get_par_array(ocp_fv.par)
    fun_fe = build_funcs(dyn_fv, costs_fv, ocp_fv; filter_exact=true)
    fun_eu = build_funcs(dyn_fv, costs_fv, ocp_fv)
    (; γ, σv, σe) = par_fv
    xx, uu, dt = [0.1, 0.2, 0.3], [0.5], 0.05
    f_fe = fun_fe.f_fun(xx, uu, 0.0, zeros(3), dt, pa_fv)
    f_eu = fun_eu.f_fun(xx, uu, 0.0, zeros(3), dt, pa_fv)
    G(fun) = DiscreteTimeSOFFC.vec2mat(fun.G_fun(xx, uu, 0.0, zeros(3), dt, pa_fv), 3, 2, fun.i_nnzG)
    @test f_fe[1:2] == f_eu[1:2]                                    # position and velocity: Euler
    @test f_fe[3] ≈ xx[3] + (uu[1] - xx[3]) * (1 - exp(-dt / γ)) rtol = 1e-14
    @test G(fun_fe)[2, 1] ≈ σv * sqrt(dt) rtol = 1e-14              # velocity noise: Euler gain
    @test G(fun_fe)[3, 2] ≈ σe * sqrt(γ * (1 - exp(-2dt / γ)) / 2) rtol = 1e-14
end

# Unit tests (utilities, structs, saveload, boundary conditions): own module so their
# top-level names cannot clash with the problems defined above.
module BasicsTests
include("runtests_basics.jl")
end

# README examples: each in its own module so top-level names do not clash.
@testset "ReadmeExamples" begin
    @testset "test_readme.jl" begin
        m = Module(:ReadmeExample)
        Base.include(m, joinpath(@__DIR__, "test_readme.jl"))
        @test is_solved(m.det)
    end
    @testset "test_readme_sooc.jl" begin
        m = Module(:ReadmeSooc)
        Base.include(m, joinpath(@__DIR__, "test_readme_sooc.jl"))
        @test is_solved(m.sooc)
    end
    @testset "test_readme_soffc.jl" begin
        m = Module(:ReadmeSoffc)
        Base.include(m, joinpath(@__DIR__, "test_readme_soffc.jl"))
        @test is_solved(m.det)
        @test is_solved(m.soffc)
    end
    @testset "test_readme_massmatrix.jl" begin
        m = Module(:ReadmeMassMatrix)
        Base.include(m, joinpath(@__DIR__, "test_readme_massmatrix.jl"))
        @test is_solved(m.det)
        @test is_solved(m.soffc)
    end
end
