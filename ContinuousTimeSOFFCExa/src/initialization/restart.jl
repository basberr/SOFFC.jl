# Save and restore primal-dual warm starts, including gain scaling and covariance
# multiplier initialization.

"""
    WarmState

The state a solve ended in, for a primal-dual warm start of another one: MadNLP's
primal point, its multipliers (constraints and bounds), its final barrier, and the
moment scales they are expressed in. Saved feedback gains and their bound
multipliers use physical gain coordinates.  [`warm_state`](@ref) takes it from an engine or a
solution; it is plain data (`Serialization.serialize` saves it), and
`solve(prob; warm = ws)` starts from it.
"""
struct WarmState
    x::Vector{Float64}
    y::Vector{Float64}
    zl::Vector{Float64}
    zu::Vector{Float64}
    mu::Float64
    sP::Vector{Float64}
    sS::Vector{Float64}
end
Base.show(io::IO, w::WarmState) = print(io, "WarmState(", length(w.x), " variables, ",
    length(w.y), " constraints, mu = ", w.mu, ")")

function _can_seed_covariance_duals(e, guess, kw)
    _covariance(e.prob) && guess isa Solution && get(kw, :warm_start, false) === true ||
        return false
    src = guess.engine
    src isa Engine || return false  # only full KKT has transferable moment multipliers
    src.prob isa SOFFCProblem && !_covariance(src.prob) && !_free_time(e.prob) &&
        e.backend === nothing && src.backend === nothing &&
        guess.status === :SOLVE_SUCCEEDED || return false
    e.nrow - e.code.njg == src.nrow - src.code.nr2 || return false
    get(kw, :nlp_scaling, false) && return false
    get(kw, :fixed_variable_treatment, MadNLP.RelaxBound) === MadNLP.RelaxBound || return false
    any(k -> get(kw, k, nothing) !== nothing,
        (:x_guess, :u_guess, :P_guess, :Σ_guess, :L_guess, :L_lb, :L_ub, :dual_initialized)) &&
        return false
    ca = src.cache[]
    (ca !== nothing && ca.last == guess.stats.solution && !ca.solver.opt.nlp_scaling &&
     ca.solver.status in (MadNLP.SOLVE_SUCCEEDED, MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL)) ||
        return false
    prob = e.prob
    ref = SOFFCProblem(prob.data, prob.f_rhs, prob.G_rhs, prob.g, prob.H, prob.l, prob.phi;
        mass_matrix=prob.mass_matrix, l_mean=prob.l_mean, phi_mean=prob.phi_mean,
        cross_terms=prob.cross_terms)
    _engine_fits(ref, src) && isequal(guess.params, params(e)) &&
        guess.x[:, 1] == e.x0c && guess.P[:, 1] ≈ e.p0c .* scales_P(e)
end

function _covariance_dual_seed(e, ips, guess)
    ips.nlp.meta.x0 isa Vector || return nothing
    source = warm_state(guess)
    src = guess.engine
    length(source.zl) == src.nvar || return nothing
    x = Vector{Float64}(ips.nlp.meta.x0)
    restorer = ips.intermediate_callback
    gm = restorer isa _Restorer ? _restorer_gmap(restorer) : nothing
    gm === nothing && (gm = _gain_map(e))
    y = _moment_adjoint(gm, e, x)
    y === nothing && return nothing
    nx, np, nu = e.nx, e.npx, e.nu
    zl, zu = zeros(e.nvar), zeros(e.nvar)
    source_zl, source_zu = source.zl, source.zu
    ratio = scales_P(e) ./ source.sP
    prefix = e.ndiff + e.code.ojg - e.code.oxd
    for b in 1:e.M
        r, sr = (b-1) * e.nrow, (b-1) * src.nrow
        v, s = (b-1) * e.nnode, (b-1) * src.nnode
        # The common rows surround the target's noise-derivative definitions.
        # The source ends with the regulator inverse rows, when lifted.
        moment_y = y[gm.srows[b]]
        y[r+1:r+prefix] .= view(source.y, sr+1:sr+prefix)
        y[r+prefix+e.code.njg+1:r+e.nrow] .= view(source.y, sr+prefix+1:sr+src.nrow-src.code.nr2)
        y[gm.srows[b]] .= moment_y
        if !_noise1(e.prob)
            y[r+nx+1:r+nx+np] .*= ratio
        end
        for (z, zsrc) in ((zl, source_zl), (zu, source_zu))
            z[v+1:v+nx] .= view(zsrc, s+1:s+nx)
            z[v+nx+1:v+nx+np] .= ratio .* view(zsrc, s+nx+1:s+nx+np)
            z[v+e.code.ou+1:v+e.code.ou+nu] .= view(zsrc, s+src.code.ou+1:s+src.code.ou+nu)
        end
    end
    (; x, y, zl, zu, mu=source.mu)
end

"""
    warm_state(engine) -> WarmState
    warm_state(sol) = warm_state(sol.engine)

The state of the engine's LAST solve (call it before solving again on that engine),
which must have converged.  See [`WarmState`](@ref).
"""
function warm_state(e::Engine)
    ca = e.cache[]
    (ca === nothing || ca.last === nothing) && error("nothing has been solved on this engine yet")
    ips = ca.solver
    ips.status in (MadNLP.SOLVE_SUCCEEDED, MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL) || error(
        "the last solve on this engine did not converge ($(ips.status)): no warm state")
    ws = WarmState(Vector{Float64}(Array(ca.last)), Vector{Float64}(Array(ips.y)),
        Vector{Float64}(Array(MadNLP.full(ips.zl))),
        Vector{Float64}(Array(MadNLP.full(ips.zu))), Float64(ips.mu), scales_P(e), scales_S(e))
    _covariance(e.prob) && _rescale_warm_gains!(ws.x, ws.zl, ws.zu, e,
        inv.(_gain_column_scales(ws.sS, e.nx)))
    ws
end

# A WarmState holds the gains in physical coordinates; the engine's are scaled by the
# columns of S's scale.  Bound multipliers transform reciprocally.
function _rescale_warm_gains!(x, zl, zu, e, factors)
    for stage in 1:e.M
        o = (stage-1)*e.nnode
        idx = o+e.code.ou+e.nu+1:o+e.code.oxd
        reshape(view(x, idx), e.nu, e.nx) .*= factors
        reshape(view(zl, idx), e.nu, e.nx) ./= factors
        reshape(view(zu, idx), e.nu, e.nx) ./= factors
    end
end
warm_state(s::Solution) = warm_state(s.engine)

# `solve(prob; warm = ws)`: the model and solver are built in ws's scales, MadNLP is
# initialised by a zero-iteration pass, ws's point and multipliers are put in its place,
# and the solve is a warm `resolve!`, which picks the barrier from the KKT error of that
# point on `prob` (so a state from a far problem falls back to MadNLP's own restart).
function _solve_warm(prob, e::Engine, ws::WarmState, guess, check_psd, check_weights; kwargs...)
    engine_given = e.cache[] !== nothing
    e.hasP && !isempty(ws.sP) && set_scales!(e; sP=ws.sP)
    e.hasW && !isempty(ws.sS) && set_scales!(e; sS=ws.sS)
    kw = (k => v for (k, v) in pairs(kwargs) if k ∉ (:autoscale, :scale_P, :scale_S))
    ips = build_solver(prob; engine=e, guess=guess, autoscale=false, dual_initialized=true, kw...)
    ca = e.cache[]
    n = length(ca.model.meta.x0)
    (length(ws.x) == n && length(ws.y) == length(ips.y) &&
     length(ws.zl) == length(MadNLP.full(ips.zl))) || error(
        "this WarmState has $(length(ws.x)) variables and $(length(ws.y)) constraints; the " *
        "problem has $n and $(length(ips.y)) (another horizon N, or another problem)")
    x, zl, zu = ws.x, ws.zl, ws.zu
    if _covariance(prob)
        x, zl, zu = copy(x), copy(zl), copy(zu)
        _rescale_warm_gains!(x, zl, zu, e, _gain_column_scales(scales_S(e), e.nx))
    end
    _restart_with_duals!(e, ips, x, ws.y, zl, zu, ws.mu; check_psd, check_weights)
end

function _restart_with_duals!(e, ips, x, y, zl, zu, mu; check_psd, check_weights)
    T = _eltype(e)
    model = e.cache[].model
    copyto!(model.meta.x0, eltype(x) === T ? x : T.(x))
    ips.opt.dual_initialized = true
    keep = ips.opt.max_iter
    ips.opt.max_iter = 0
    try
        Base.invokelatest(MadNLP.solve!, ips)             # MadNLP's initialisation
    finally
        ips.opt.max_iter = keep
    end
    copyto!(ips.y, eltype(y) === T ? y : T.(y))
    copyto!(MadNLP.full(ips.zl), eltype(zl) === T ? zl : T.(zl))
    copyto!(MadNLP.full(ips.zu), eltype(zu) === T ? zu : T.(zu))
    ips.mu = T(mu)
    ips.status = MadNLP.SOLVE_SUCCEEDED
    e.cache[] = merge(e.cache[], (last=copy(model.meta.x0),))
    resolve!(e; warm=true, check_psd=check_psd, check_weights=check_weights)
end
