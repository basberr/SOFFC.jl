#---------------------------------------------------------------
# Metrics of a solved SOFFC (evolution figure) and the two limits
# of the δ sweep (dashed reference lines of the evolution figure)
#---------------------------------------------------------------

# Covariance of the filter around the open-loop path, Σ(t) = Cov(x̂ − mᵒˡ), from
#   dΣ/dt = (A − BL)Σ + Σ(A − BL)ᵀ + P Cᵀ(HHᵀ)⁻¹ C P,   Σ(0) = 0
function estimate_cov(soffc)
    lqg = deepcopy(soffc.lqg)   # leave the stored solution untouched
    (; nx) = soffc.data.dim
    lqg.Σ = [zeros(nx, nx) for _ in lqg.tspan]
    disc = lqg.discretization
    colloc = ContinuousTimeSOFFC.is_colloc(disc) ?
             ContinuousTimeSOFFC.OrthogonalCollocation(soffc.data.dim.Nnodes, soffc.data.dim.Nmeshes; type=disc) :
             nothing
    err = ContinuousTimeSOFFC.solve_discrete_Σ!(lqg, colloc)
    err > 1e-8 && @warn "Σ solve residual $err"
    return lqg.Σ
end

# Scalar metrics from a solved soffc (time averages on sol.t).
# Control law (see simulate!): u = uᵒˡ(t) − L(t) (x̂ − mᵒˡ)
#   unorm_ol : ‖uᵒˡ(t)‖                                     (open-loop part)
#   unorm_cl : √E‖L(t)(x̂ − mᵒˡ)‖² = √tr(L Σ Lᵀ)             (closed-loop part, RMS, theory)
#   Lnorm    : ‖L(t)‖_F                                      (full gain matrix)
#   Lpos     : ‖L(t)[:, 1]‖                                   (position gain only)
function compute_metrics(soffc)
    L = soffc.lqg.L
    uol = soffc.sol.u
    N = length(L)
    Σ = estimate_cov(soffc)

    unorm_ol = mean(norm(uol[:, k]) for k in 1:N)
    unorm_cl = mean(sqrt(max(tr(L[k] * Σ[k] * L[k]'), 0.0)) for k in 1:N)
    Lnorm = mean(norm(L[k]) for k in 1:N)
    Lpos = mean(norm(L[k][:, 1]) for k in 1:N)

    return (; unorm_ol, unorm_cl, Lnorm, Lpos, cost=soffc.cost)
end

#----- Limits of the δ sweep -----#
#   δ → 0 : sensing is useless, J*_δ → J₀ = the SOOC solution
#   δ → ∞ : full information, approximated by observing the whole state, undelayed,
#           with a small noise: C = I, H = ηf I (Proposition 7). Its closed-loop part
#           is u = L(x − m), of spread tr(L(Σ + P)Lᵀ) → tr(LΣLᵀ) as ηf → 0.

# Full information (limit δ → ∞): y = x + ηf·n
function outputs_fullinfo(s, t, par)
    ns = ny = nn = length(s)
    (; ηf) = par
    g = zeros(typeof(t), ny)
    g .= 1.0s[1:ns]
    H = zeros(typeof(t), ny, nn)
    for i in 1:ny
        H[i, i] = ηf
    end
    return g, H
end

# Full observation (light grey sweep): the delayed position channels of `outputs` with
# the same noise η1/√δ, η2/√δ, plus the undelayed position and velocity with ηp/√δ, ηv/√δ
#   y = (θ, θ̇, z_prop, z_vis) + diag(ηp, ηv, η1, η2)/√δ · n
function outputs_fullobs(s, t, par)
    ny = nn = length(s)
    (; ηp, ηv, η1, η2, δ) = par
    g = zeros(typeof(t), ny)
    g .= 1.0s[1:4]
    H = zeros(typeof(t), ny, nn)
    H[1, 1] = ηp / sqrt(δ) # pos.
    H[2, 2] = ηv / sqrt(δ) # vel.
    H[3, 3] = η1 / sqrt(δ) # pos. proprioception
    H[4, 4] = η2 / sqrt(δ) # pos. vision
    return g, H
end

# SOFFC on the same plant and cost as `prob`, observing the whole state (ny = ns) through
# `outputs_fun`, with the extra parameters `extra` (tunable with set_par!)
function build_soffc_fullstate(prob::Problem, backend, outputs_fun, problem_name; extra...)
    (; N, ns, nu, nw) = prob.dim
    dim_f = Dimensions(; N, nx=ns, nu, ny=ns, nw)
    par_f = merge(build_params(), NamedTuple(extra))
    full_prob = build_problem(; problem_name, dim=dim_f, par=par_f, dynamics, costs,
        outputs=outputs_fun, build_settings(dim_f, par_f)...)
    return build_soffc(full_prob, backend)
end

"""
    sweep_fullobs(prob, sooc, backend, options, list_δ; ηp=deg2rad(5), ηv=deg2rad(5), filename=nothing)

The δ sweep of the evolution figure with full observation (`outputs_fullobs`): the
delayed position channels with the same noise as the main model (η1/√δ, η2/√δ), plus
the undelayed position and velocity with noise ηp/√δ [rad] and ηv/√δ [rad/s]. Same
metrics as the main sweep, saved to `filename` (`list_*` names) if given.
Failed solves are recorded in `list_solved` and leave gaps in the metrics.
"""
function sweep_fullobs(prob::Problem, sooc, backend, options, list_δ;
    ηp=deg2rad(5.0), ηv=deg2rad(5.0), filename=nothing)
    soffc_f = build_soffc_fullstate(prob, backend, outputs_fullobs, "inverted_forearm_fullobs"; ηp, ηv)
    n = length(list_δ)
    r = (; list_δ=collect(list_δ), ηp, ηv, list_unorm_ol=fill(NaN, n), list_unorm_cl=fill(NaN, n),
        list_Lnorm=fill(NaN, n), list_Lpos=fill(NaN, n), list_costs=fill(NaN, n), list_solved=falses(n))
    for (i, δ) in enumerate(list_δ)
        @show i δ
        set_par!(soffc_f, δ=δ)
        use_previous = is_solved(soffc_f)
        @time solve!(soffc_f; options..., iterative=use_previous, warm_start=use_previous, init=sooc.sol)
        r.list_solved[i] = is_solved(soffc_f)
        if r.list_solved[i]
            m = compute_metrics(soffc_f)
            r.list_unorm_ol[i], r.list_unorm_cl[i], r.list_Lnorm[i], r.list_Lpos[i], r.list_costs[i] =
                m.unorm_ol, m.unorm_cl, m.Lnorm, m.Lpos, m.cost
        else
            @warn "Inverted forearm: full-observation SOFFC did not converge at δ = $δ. The next point starts from the SOOC solution."
        end
        filename === nothing || jldsave(filename; r...)
    end
    count(r.list_solved) == n || @warn "full observation: $(n - count(r.list_solved)) of $n solves did not converge"
    return r
end

"""
    compute_limits(prob, sooc, backend, options; ηf=1e-6, filename=nothing)

Reference values of the evolution figure: the SOOC limit (δ → 0) from the solved
`sooc`, and the full-information limit (δ → ∞) from a SOFFC run on the same plant
and cost observing the whole state with noise `ηf`. Saved to `filename` if given
and the full-information solve converged. The limits are `nothing` if it failed.
"""
function compute_limits(prob::Problem, sooc, backend, options; ηf=1e-6, filename=nothing)
    # δ → 0: open-loop SOOC
    uol = sooc.sol.u
    unorm_ol_sooc = mean(norm(uol[:, k]) for k in axes(uol, 2))
    cost_sooc = sooc.cost

    # δ → ∞: full information
    soffc_f = build_soffc_fullstate(prob, backend, outputs_fullinfo, "inverted_forearm_fullinfo"; ηf)
    # no NLP scaling here: with H = ηf I (HHᵀ ~ 1e-12) the gradient-based scaling makes
    # MadNLP stop at a locally infeasible point (cost 2.46 > SOOC cost)
    solve!(soffc_f; merge(options, (; nlp_scaling=false))..., init=sooc.sol)
    if !is_solved(soffc_f)
        @warn "Inverted forearm: full-information SOFFC did not converge at ηf = $ηf. Omitting the limits."
        return nothing, soffc_f
    end
    m = compute_metrics(soffc_f)

    # P must be negligible next to Σ for tr(LΣLᵀ) to be the full-information spread
    L, P, Σ = soffc_f.lqg.L, soffc_f.lqg.P, estimate_cov(soffc_f)
    K = eachindex(L)
    unorm_cl_full_P = mean(sqrt(max(tr(L[k] * (Σ[k] + P[k]) * L[k]'), 0.0)) for k in K)
    ratio_PΣ = sum(tr(L[k] * P[k] * L[k]') for k in K) / sum(tr(L[k] * Σ[k] * L[k]') for k in K)

    lim = (; ηf, unorm_ol_sooc, cost_sooc,
        unorm_ol_full=m.unorm_ol, unorm_cl_full=m.unorm_cl, unorm_cl_full_P,
        Lnorm_full=m.Lnorm, Lpos_full=m.Lpos, cost_full=m.cost, ratio_PΣ)
    filename === nothing || jldsave(filename; lim...)
    return lim, soffc_f
end
