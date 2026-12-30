# Match saved primal-dual states and decide when an in-memory engine can be reused.

# Store the primal-dual restart beside the saved solution unless
# ExaBackend(kwargs = (; warm_state = false)) disables it.
_warm_path(cfg) = get_filename(cfg) * ".warm"
_use_warm(cfg) = isnothing(cfg.fun.constraints) && get(cfg.backend.kwargs, :warm_state, true) !== false &&
    (!(cfg isa Det) || cfg.discretization === :implicit_midpoint)

# The SOFFC model a warm state belongs to (a :covariance noise-0 and noise-1 NLP have the
# same size, but not the same optimum)
_form(prob) = prob isa CTE.SOFFCProblem ? (prob.formulation, prob.noise_order, prob.cross_terms) : (:cost_to_go, 0, false)
_form(b::ExaBackend) = (b.formulation, b.noise_order, b.cross_terms)

function _save_warm(cfg, sol)
    _use_warm(cfg) || return nothing
    try
        Serialization.serialize(_warm_path(cfg),
            (version=2, ws=CTE.warm_state(sol), x=Matrix(sol.x), u=Matrix(sol.u),
                node_u=isnothing(sol.nlp) ? nothing : cfg.sol.u,
                form=_form(sol.engine.prob), disc=cfg.discretization,
                policy=cfg isa Soffc ? ContinuousTimeSOFFC._feedback_backend(cfg.data, cfg.backend, cfg.formulation).gain_policy : :explicit))
    catch err
        err isa InterruptException && rethrow()
        @debug "ExaBackend: warm state not saved" exception = err
    end
    return nothing
end

# The saved warm state, if the guess about to be used is the solution it belongs to.
function _load_warm(cfg, b::ExaBackend, xg, ug)
    _use_warm(cfg) || return nothing
    f = _warm_path(cfg)
    isfile(f) || return nothing
    d = try
        Serialization.deserialize(f)
    catch err
        err isa InterruptException && rethrow()
        return nothing
    end
    (d isa NamedTuple && haskey(d, :ws) && d.ws isa CTE.WarmState && haskey(d, :x) && haskey(d, :u)) ||
        return nothing
    get(d, :disc, :euler_implicit) === cfg.discretization || return nothing
    if cfg isa Soffc
        get(d, :policy, :explicit) === b.gain_policy || return nothing
        form = get(d, :form, (:cost_to_go, 0))
        # Older solves always included any mixed curvature present in the cost.
        legacy_match = form == (b.formulation, b.noise_order) &&
            (b.cross_terms || cfg.fun.N_fun === nothing)
        (form == _form(b) || legacy_match) || return nothing
    end
    same(a, c) = size(a) == size(c) && isapprox(a, c; rtol=1e-8, atol=1e-10)
    same(xg, d.x) || return nothing
    # A reduced solution carries the optimized midpoints in memory. A
    # generic JLD2 trajectory carries the corresponding node controls.
    nodes = get(d, :node_u, nothing)
    (same(ug, d.u) || (!isnothing(nodes) && same(ug, _midpoint_controls(nodes)))) ||
        return nothing
    return d.ws
end

# Snapshot array options such as L_ub and substeps, leaving solver and
# device objects alone. The backend itself may still refer to the live arrays.
_snapshot(x) = x
_snapshot(x::AbstractArray) = copy(x)
_snapshot(x::Union{Tuple,NamedTuple}) = map(_snapshot, x)

# Exa checks the data. The wrapper tracks its callback identity and options.
function _exa_key(fun, b::ExaBackend, opts::SolveOptions, autoscale)
    # Both scaling flags are inactive for reduced KKT. A shared set of
    # solve! options must not force a rebuild when only those flags change.
    reduced = b.method === :reduced_kkt
    scaling = reduced ? nothing : (autoscale, opts.nlp_scaling)
    sopts = (opts.tol, opts.max_iter, opts.print_iter, opts.mu_adaptive, opts.warm_start, scaling)
    return (objectid(fun), b, _snapshot(b.kwargs), sopts)
end
