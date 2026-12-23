using Test
using Random  # Autoscale_Invariance: fixed-seed perturbation

using ContinuousTimeSOFFC
using LinearAlgebra
using Statistics
using JuMP  

# Keep any saved warm-start files out of test/
set_directories(mktempdir())

const problem_name = "toy_problem_continuous"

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

par = ( σ = 1.0,
        T = 1.0,  
        η = 1.0)

println("------------- first series of tests -----------------")
@testset "ToyProblem" begin
    
    #-------------------------
    # Test SOOC solving
    #-------------------------

    dim = Dimensions(N=501, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1, Nmeshes = 50, Nnodes = 10) 
    set = Settings(dim; umin=[-10, 0], umax=[10, 10], Q = diagm(ones(dim.nx)), Qf = diagm(ones(dim.nx)), symb=(:T,) ) 
    ocp = Ocp(dim, par, set)
    fun = build_funcs(dynamics, costs, outputs, ocp)
    
    sooc = build_sooc(ocp, fun, JuMPBackend(; discretization=:gausslegendre); problem_name=problem_name) 
    @time solve!(sooc; print_iter=false)
    last_cost = sooc.cost

    # Using standard :trapz method with a fine grid
    sooc = build_sooc(ocp, fun, JuMPBackend(; discretization=:trapz); problem_name=problem_name) 
    @time solve!(sooc; print_iter=false)
    @test sooc.cost ≈ last_cost atol=1e-2

    sooc = build_sooc(ocp, fun, JuMPBackend(; discretization=:euler); problem_name=problem_name) 
    @time solve!(sooc; print_iter=false)
    @test sooc.cost ≈ last_cost atol=1e-2

    sooc = build_sooc(ocp, fun; problem_name=problem_name) 
    @time solve!(sooc; print_iter=false)
    @test sooc.cost ≈ last_cost atol=1e-2

    sooc = build_sooc(ocp, fun; problem_name=problem_name)
    @time solve!(sooc, JuMPBackend(optim=:uno); print_iter=false)
    @test sooc.cost ≈ last_cost atol=1e-2

    sooc = build_sooc(ocp, fun; problem_name=problem_name) 
    @time solve!(sooc, JuMPBackend(optim=:madnlp); print_iter=false)
    @test sooc.cost ≈ last_cost atol=1e-2

    #-------------------------
    # Test SOFFC solving
    #-------------------------

    soffc = build_soffc(ocp, fun, JuMPBackend(; discretization=:gausslegendre); problem_name=problem_name) 
    @time solve!(soffc; print_iter=false)
    last_cost = soffc.cost

    soffc = build_soffc(ocp, fun, JuMPBackend(; discretization=:gaussradau); problem_name=problem_name)
    @time solve!(soffc; print_iter=false)
    # The two collocation families must agree far more tightly than the other
    # schemes: they are both spectrally accurate on the same horizon.
    @test soffc.cost ≈ last_cost atol=1e-4

    # The collocation cost must not depend on the number of nodes per mesh.
    # Nnodes-dependence is the signature of control ringing, which is what a
    # mismatch between the S collocation nodes and those of x / P / the
    # objective quadrature produces (it is invisible under mesh refinement).
    for Nn in (3, 5)
        dim_n = Dimensions(N=501, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1,
                           Nmeshes = 50, Nnodes = Nn)
        set_n = Settings(dim_n; umin=[-10, 0], umax=[10, 10],
                         Q = diagm(ones(dim_n.nx)), Qf = diagm(ones(dim_n.nx)), symb=(:T,))
        ocp_n = Ocp(dim_n, par, set_n)
        fun_n = build_funcs(dynamics, costs, outputs, ocp_n)
        for disc in (:gaussradau, :gausslegendre)
            s_n = build_soffc(ocp_n, fun_n, JuMPBackend(; discretization=disc); problem_name=problem_name)
            solve!(s_n; print_iter=false)
            @test s_n.cost ≈ last_cost atol=1e-4
        end
        # Backward (left-inclusive) Gauss-Radau mirrors the grid to make the
        # scheme L-stable for the terminal S layer; it must solve the same
        # problem, so the converged cost has to agree.
        s_b = build_soffc(ocp_n, fun_n, JuMPBackend(; discretization=:gaussradau_backward);
                          problem_name=problem_name)
        solve!(s_b; print_iter=false)
        @test s_b.cost ≈ last_cost atol=1e-4
    end

    soffc = build_soffc(ocp, fun, JuMPBackend(; discretization=:trapz); problem_name=problem_name)
    @time solve!(soffc; print_iter=false)
    @test soffc.cost ≈ last_cost atol=1e-2

    soffc = build_soffc(ocp, fun, JuMPBackend(; discretization=:euler); problem_name=problem_name) 
    @time solve!(soffc; print_iter=false)
    @test soffc.cost ≈ last_cost atol=1e-2

    soffc = build_soffc(ocp, fun; problem_name=problem_name)
    @time solve!(soffc; print_iter=false)
    @test soffc.cost ≈ last_cost atol=1e-2

    # Recommended guess: LQG completion of the deterministic solution
    det = build_det(ocp, fun; problem_name=problem_name)
    @time solve!(det; print_iter=false)
    @test det.cost < soffc.cost          # no covariance terms in the deterministic cost
    # noise-free simulation of the deterministic plan (drift only)
    traj_det = Traj(det)
    cost_sim, cost_std = simulate!(traj_det, det)
    @show det.cost cost_sim
    @test cost_std == 0.0 && traj_det.n == 1
    @test cost_sim ≈ det.cost rtol=2e-2
    @test traj_det.xs[:, 1, 1] ≈ det.sol.x[:, 1]
    @test size(traj_det.x̄) == size(det.sol.x)
    soffc = build_soffc(ocp, fun; problem_name=problem_name)
    build_iniguess(soffc, det.sol)
    @time solve!(soffc; chol=true, print_iter=false)
    @test soffc.cost ≈ last_cost atol=1e-2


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

@testset "Cartpole_OraclePath" begin
    dim_cp = Dimensions(N=51, ns=4, nξ=0, nu=1, ny=2, nw=4, nn=2)
    set_cp = Settings(dim_cp;
        umin=[-50.0], umax=[50.0],
        smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
        Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
        s0=zeros(4), P0=1e-4 * diagm(ones(4)),
        T=3.0, Tmin=3.0, Tmax=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
    ocp_cp = Ocp(dim_cp, par_cp, set_cp)

    # ── Without mass matrix: :tracing vs :oracle ──────────────────────────
    fun_ex = build_funcs(dyn_cp_explicit, costs_cp, outputs_cp, ocp_cp)
    @test !fun_ex.has_massmatrix

    sooc_tr = build_sooc(ocp_cp, fun_ex, JuMPBackend(; discretization=:trapz);
                           problem_name="cartpole_ct_test")
    solve!(sooc_tr, JuMPBackend(sooc_tr.backend; helper_path=:tracing); init=0.0, chol=false, print_iter=false)
    cost_explicit_tracing = sooc_tr.cost

    sooc_or = build_sooc(ocp_cp, fun_ex, JuMPBackend(; discretization=:trapz);
                           problem_name="cartpole_ct_test")
    solve!(sooc_or, JuMPBackend(sooc_or.backend; helper_path=:oracle); init=0.0, chol=false, print_iter=false)
    cost_explicit_oracle = sooc_or.cost
    @test cost_explicit_oracle ≈ cost_explicit_tracing atol=1e-3

    # ── With mass matrix: auto-override to :oracle ────────────────────────
    fun_mm = build_funcs(dyn_cp_mm, costs_cp, outputs_cp, ocp_cp)
    @test fun_mm.has_massmatrix

    # build_sooc/build_soffc auto-override :tracing → :oracle when has_massmatrix
    sooc_mm = build_sooc(ocp_cp, fun_mm, JuMPBackend(; discretization=:trapz);
                           problem_name="cartpole_ct_mm_test")
    @test sooc_mm.helper_path == :oracle
    @test build_soffc(ocp_cp, fun_mm, JuMPBackend(; discretization=:trapz)).helper_path == :oracle

    solve!(sooc_mm; init=0.0, chol=false, print_iter=false)
    cost_mm = sooc_mm.cost

    # Both oracle paths should find the same optimum (same problem, different NLP encoding)
    @test cost_mm ≈ cost_explicit_oracle atol=1e-2

    # ── Det: :oracle carries no A/G helpers, same optimum as :tracing ──────
    # (warm-started from the :tracing solution: from u = 0 the pendulum sits at
    # the symmetric down equilibrium and the swing-up direction is arbitrary)
    det_tr = build_det(ocp_cp, fun_ex, JuMPBackend(; discretization=:trapz))
    solve!(det_tr; init=0.0, print_iter=false)
    det_or = build_det(ocp_cp, fun_ex, JuMPBackend(; discretization=:trapz, helper_path=:oracle))
    solve!(det_or; init=det_tr.sol, print_iter=false)
    det_mm = build_det(ocp_cp, fun_mm, JuMPBackend(; discretization=:trapz))
    solve!(det_mm; init=det_tr.sol, print_iter=false)
    @test det_mm.helper_path == :oracle
    @test !haskey(det_or.mod, :a) && !haskey(det_or.mod, :g)
    @test det_or.cost ≈ det_tr.cost rtol=1e-6
    @test det_mm.cost ≈ det_tr.cost rtol=1e-4
end
println("------------- Autoscale: rescaling P/S to O(1) -----------------")

@testset "Autoscale_ScaleBuilders" begin
    # Pure unit tests on the scale-building helpers — no JuMP model involved.
    CT = ContinuousTimeSOFFC

    # Normal case: nearest power of two to sqrt(diag value).
    d = CT._scale_from_diag([1e-4, 4.0], 2)
    @test d[1] == 2.0^round(log2(sqrt(1e-4)))
    @test d[2] == 2.0^round(log2(sqrt(4.0)))
    @test all(x -> x == 2.0^round(log2(x)), d)

    # Degenerate entries: zero, all-zero, and non-finite all map to 1.0.
    @test CT._scale_from_diag([0.0, 1.0], 2)[1] == 1.0
    @test all(==(1.0), CT._scale_from_diag([0.0, 0.0], 2))
    @test CT._scale_from_diag([NaN, 1.0], 2)[1] == 1.0
    @test CT._scale_from_diag([Inf, 1.0], 2)[1] == 1.0
    # Negligible entries (≤ rtol·max, e.g. numerical noise) are left unscaled;
    # small but real ones are still scaled.
    @test CT._scale_from_diag([1e-60, 1.0], 2)[1] == 1.0
    @test CT._scale_from_diag([1e-5, 1.0], 2)[1] == 2.0^round(log2(sqrt(1e-5)))

    # Exponent clamp guards against a pathological input manufacturing overflow.
    @test CT._scale_from_diag([1e-300], 1)[1] == 2.0^(-60)
    @test CT._scale_from_diag([1e300], 1)[1] == 2.0^60

    # vech row/col mapping agrees with idiag on the diagonal positions.
    n = 3
    rc = CT._vech_rowcol(n)
    @test length(rc) == n * (n + 1) ÷ 2
    @test all(rc[k][1] == rc[k][2] for k in idiag(n))          # diag ⇒ r == c
    @test all(rc[k][1] != rc[k][2] for k in setdiff(1:length(rc), idiag(n)))

    # Outer product / row-only scale, checked against the explicit (r,c) map.
    e = [2.0, 4.0, 8.0]
    outer = CT._vech_outer(e, n)
    row = CT._vech_row(e, n)
    @test all(outer[k] == e[r] * e[c] for (k, (r, c)) in enumerate(rc))
    @test all(row[k] == e[r] for (k, (r, c)) in enumerate(rc))
    @test outer[idiag(n)] == e .^ 2                             # diag: e_r*e_r
    @test row[idiag(n)] == e                                    # diag: e_r

    # `_autoscale_targets`: every accepted value, plus the error path.
    @test CT._autoscale_targets(false) == (false, false)
    @test CT._autoscale_targets(true) == (true, true)
    @test CT._autoscale_targets(:P) == (true, false)
    @test CT._autoscale_targets(:S) == (false, true)
    @test_throws ErrorException CT._autoscale_targets(:bogus)

    # `_envelope_diag`: componentwise max of the boundary reference and the
    # guess trajectory's envelope — only ever makes the scale reference
    # LARGER (a growing P must pull the reference up, never down). `guess`
    # is nc×N (vech format, nx=3 ⇒ nc=6); idiag(3) == [1,4,6] picks out the
    # diagonal rows, so those are the only ones that matter below (the other
    # three, off-diagonal, are irrelevant filler).
    boundary = [1.0, 1e-6, 5.0]
    guess = [0.5 2.0 10.0 0.1;   # (1,1): envelope (10.0)  > boundary (1.0)
             0.0 0.0 0.0  0.0;   # (2,1): off-diagonal, ignored
             0.0 0.0 0.0  0.0;   # (3,1): off-diagonal, ignored
             0.0 0.0 0.0  1e-9;  # (2,2): boundary (1e-6)  > envelope (1e-9)
             0.0 0.0 0.0  0.0;   # (3,2): off-diagonal, ignored
             5.0 5.0 5.0  5.0]   # (3,3): equal throughout
    @test idiag(3) == [1, 4, 6]
    @test CT._envelope_diag(boundary, guess, 3) == [10.0, 1e-6, 5.0]
    # No guess available: falls back to the boundary value alone.
    @test CT._envelope_diag(boundary, nothing, 3) == boundary
end

@testset "Autoscale_ModelStructure" begin
    # Reuses the cartpole fixtures (par_cp, dyn_cp_explicit, costs_cp, outputs_cp,
    # dim_cp/set_cp shape) from the Cartpole_OraclePath testset above. P0 = 1e-4·I
    # and Qf = diagm([0.0, 6.0, 0.3, 0.3]) exercise both a non-trivial scale and
    # the degenerate (zero-diagonal) rule on a real problem.
    dim_as = Dimensions(N=51, ns=4, nξ=0, nu=1, ny=2, nw=4, nn=2)
    set_as = Settings(dim_as;
        umin=[-50.0], umax=[50.0],
        smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
        Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
        s0=zeros(4), P0=1e-4 * diagm(ones(4)),
        T=3.0, Tmin=3.0, Tmax=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
    ocp_as = Ocp(dim_as, par_cp, set_as)
    fun_as = build_funcs(dyn_cp_explicit, costs_cp, outputs_cp, ocp_as)

    # ---- Identity at autoscale=false: bit-identical to no scaling at all ----
    soffc_off = build_soffc(ocp_as, fun_as; problem_name="autoscale_off")
    build_iniguess(soffc_off, 0.0)
    ContinuousTimeSOFFC.build_jump_model(soffc_off; opts=ContinuousTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=false,
        helper_path=soffc_off.helper_path, autoscale=false)
    @test all(==(1.0), soffc_off.scale_p)
    @test all(==(1.0), soffc_off.scale_s)
    n_vars_off = JuMP.num_variables(soffc_off.mod)
    n_cons_off = JuMP.num_constraints(soffc_off.mod; count_variable_in_set_constraints=false)

    # ---- Structure unchanged by autoscale (same variables/constraints) ----
    soffc_both = build_soffc(ocp_as, fun_as; problem_name="autoscale_both")
    build_iniguess(soffc_both, 0.0)
    ContinuousTimeSOFFC.build_jump_model(soffc_both; opts=ContinuousTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=false,
        helper_path=soffc_both.helper_path, autoscale=true)
    @test JuMP.num_variables(soffc_both.mod) == n_vars_off
    @test JuMP.num_constraints(soffc_both.mod; count_variable_in_set_constraints=false) == n_cons_off

    # ---- Exactness: every installed factor is a power of two ----
    @test all(x -> x == 2.0^round(log2(x)), soffc_both.scale_p)
    @test all(x -> x == 2.0^round(log2(x)), soffc_both.scale_s)

    # ---- The feature actually fired: variables genuinely rescaled to O(1) ----
    @test any(x -> x != 1.0, soffc_both.scale_p)
    @test any(x -> x != 1.0, soffc_both.scale_s)

    # ---- Round-trip + pins, on a real (converged) solve ----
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
    # LQG-derived guess (`ini.p`/`ini.s`) — see `_envelope_diag`. `P0` alone
    # would badly under-represent how large `P` gets away from `t=0` (it can
    # grow by several orders of magnitude from a small initial covariance),
    # which is exactly what this loose bound guards against regressing to.
    @test maximum(abs, JuMP.value.(soffc_rt.mod[:p])) < 100
    @test maximum(abs, JuMP.value.(soffc_rt.mod[:s])) < 100

    # `model[:S]`/`model[:P]` are the PHYSICAL expressions; extraction must
    # reproduce them exactly (this is the single test that catches a missing
    # or doubled multiply anywhere in `_extract_soffc_solution!`).
    N_rt = size(soffc_rt.sol.x, 2)
    for j in 1:N_rt
        @test JuMP.value.(soffc_rt.mod[:S][j]) ≈ soffc_rt.lqg.S[j] rtol=1e-9
        @test JuMP.value.(soffc_rt.mod[:P][j]) ≈ soffc_rt.lqg.P[j] rtol=1e-9
    end

    # The pins hold in PHYSICAL units: P[1] == Σ0, S[N] == Qf (unweighted).
    Σ0_num = cat(1e-4 * diagm(ones(4)), zeros(0, 0), dims=(1, 2))  # nξ = 0 here
    Qf_num = diagm([0.0, 6.0, 0.3, 0.3])
    @test soffc_rt.lqg.P[1] ≈ Σ0_num atol=1e-8
    @test soffc_rt.lqg.S[end] ≈ Qf_num atol=1e-6
end

@testset "Autoscale_SelectiveTargets" begin
    # :P and :S in isolation — structural only (no solve, so no dependence on
    # this particular problem's interior-point convergence path).
    dim_as = Dimensions(N=51, ns=4, nξ=0, nu=1, ny=2, nw=4, nn=2)
    set_as = Settings(dim_as;
        umin=[-50.0], umax=[50.0],
        smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
        Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
        s0=zeros(4), P0=1e-4 * diagm(ones(4)),
        T=3.0, Tmin=3.0, Tmax=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
    ocp_as = Ocp(dim_as, par_cp, set_as)
    fun_as = build_funcs(dyn_cp_explicit, costs_cp, outputs_cp, ocp_as)

    for (asc, p_scaled, s_scaled) in ((:P, true, false), (:S, false, true))
        soffc = build_soffc(ocp_as, fun_as; problem_name="autoscale_$(asc)")
        build_iniguess(soffc, 0.0)
        ContinuousTimeSOFFC.build_jump_model(soffc; opts=ContinuousTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=false,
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
    dim_as = Dimensions(N=51, ns=4, nξ=0, nu=1, ny=2, nw=4, nn=2)
    set_as = Settings(dim_as;
        umin=[-50.0], umax=[50.0],
        smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
        Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
        s0=zeros(4), P0=1e-4 * diagm(ones(4)),
        T=3.0, Tmin=3.0, Tmax=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
    ocp_as = Ocp(dim_as, par_cp, set_as)
    fun_as = build_funcs(dyn_cp_explicit, costs_cp, outputs_cp, ocp_as)

    for chol in (false, true), amp in (0.0, 0.3)
        off = build_soffc(ocp_as, fun_as; problem_name="autoscale_inv_off")
        build_iniguess(off, 0.0)
        ContinuousTimeSOFFC.build_jump_model(off; opts=ContinuousTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=chol,
            helper_path=off.helper_path, autoscale=false)
        on = build_soffc(ocp_as, fun_as; problem_name="autoscale_inv_on")
        build_iniguess(on, 0.0)
        ContinuousTimeSOFFC.build_jump_model(on; opts=ContinuousTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=chol,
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
    dim_as = Dimensions(N=51, ns=4, nξ=0, nu=1, ny=2, nw=4, nn=2)
    set_as = Settings(dim_as;
        umin=[-50.0], umax=[50.0],
        smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
        Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
        s0=zeros(4), P0=1e-4 * diagm(ones(4)),
        T=3.0, Tmin=3.0, Tmax=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
    ocp_as = Ocp(dim_as, par_cp, set_as)
    fun_as = build_funcs(dyn_cp_explicit, costs_cp, outputs_cp, ocp_as)

    for chol in (false, true), amp in (0.0, 0.3)
        off = build_sooc(ocp_as, fun_as; problem_name="autoscale_sooc_off")
        build_iniguess(off, 0.0)
        ContinuousTimeSOFFC.build_jump_model(off; opts=ContinuousTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=chol,
            helper_path=off.helper_path, autoscale=false)
        on = build_sooc(ocp_as, fun_as; problem_name="autoscale_sooc_on")
        build_iniguess(on, 0.0)
        ContinuousTimeSOFFC.build_jump_model(on; opts=ContinuousTimeSOFFC.SolveOptions(), backend=JuMPBackend(), chol=chol,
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
        @test ContinuousTimeSOFFC.vech(Matrix(JuMP.value.(us.mod[:P][j]))) ≈ us.sol.p[:, j] rtol=1e-9
    end
    @test maximum(abs.(us.sol.p[:, 1] .- ContinuousTimeSOFFC.vech(1e-4 * diagm(ones(4)))) ./ us.scale_p) ≤ 1e-6

    # Same optimum without autoscale (model rebuilt), started from the scaled one
    cost_on = us.cost
    solve!(us, JuMPBackend(optim=:madnlp); init=us.sol, autoscale=false, print_iter=false, max_iter=2000)
    @test JuMP.is_solved_and_feasible(us.mod)
    @test !us.autoscale && all(==(1.0), us.scale_p)
    @test us.cost ≈ cost_on rtol=1e-5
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
        @test is_solved(m.sooc)
        @test is_solved(m.soffc)
        @test isfinite(m.expected_cost)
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
    if Base.find_package("ContinuousTimeSOFFCExa") !== nothing
        Base.include(Module(:ExaBackendTests), joinpath(@__DIR__, "test_exa_backend.jl"))
        include("test_exa_reduced.jl")
        include("test_exa_chance.jl")
        @testset "test_readme_soffc_exa.jl" begin
            m = Module(:ReadmeSoffcExa)
            Base.include(m, joinpath(@__DIR__, "test_readme_soffc_exa.jl"))
            @test is_solved(m.det)
            @test is_solved(m.soffc)
        end
    end
end
