# Select solver options and route ordinary, iterative and chance-constrained solves.

"""
    _check_common(cfg, opts; chol)

Reject the options ExaBackend cannot honour and warn (once) about the ones it
ignores.
"""
function _check_common(cfg, opts::SolveOptions; chol)
    b = cfg.backend
    b.method in (:full_kkt, :reduced_kkt) ||
        throw(ArgumentError("method must be :full_kkt or :reduced_kkt"))
    if cfg isa Soffc && b.method === :full_kkt && b.gain_policy !== :explicit
        throw(ArgumentError("eliminating gains requires method=:reduced_kkt and formulation=:covariance"))
    end
    chol && error("ExaBackend does not support chol = true.")
    opts.hessian_approx &&
        @warn "ExaBackend selects the Hessian from the KKT method. Ignoring hessian_approx=true." maxlog = 1
    return nothing
end

# Keep user bounds in physical units. The same compiled scalar maps work
# on JuMP expressions and on the symbolic Exa stage variables.
function _state_rows(cfg, kind)
    rows = cfg.fun.constraints
    isnothing(rows) && return nothing
    b = cfg.data.bounds
    result = NamedTuple[]
    for (name, block, lower, upper) in ((:path, rows.path, b.path_min, b.path_max),
                                       (:terminal, rows.terminal, b.term_min, b.term_max))
        kind !== :det && ContinuousTimeSOFFC._tighten(cfg.data, name) && continue
        for (i, row) in enumerate(block)
            push!(result, (; name, i, value=row.value, lo=lower[i], hi=upper[i]))
        end
    end
    if kind === :det && !isnothing(rows.target)
        (;rows, lo, hi) = rows.target.nominal
        for (i, row) in enumerate(rows)
            push!(result, (; name=:target, i, value=row.value, lo=lo[i], hi=hi[i]))
        end
    end
    return isempty(result) ? nothing : result
end

# Translate the free horizon to the same p.T used by the compiled JuMP maps.
function _coordinates(cfg, block)
    free = free_time(cfg.data)
    keys = propertynames(cfg.data.par)
    function coordinates(x,t,p)
        params = [free && key === :T ? p.tf : getproperty(p,key) for key in keys]
        [row.value(x,t,params) for row in block]
    end
end

# Exa uses g ≤ 0. Give each finite side its own directional derivative.
function _chance_sides(cfg, block, lower, upper)
    coordinates = _coordinates(cfg, block)
    function sides(x,t,p)
        h = coordinates(x,t,p)
        [ [lower[i]-h[i] for i in eachindex(h) if isfinite(lower[i])];
          [h[i]-upper[i] for i in eachindex(h) if isfinite(upper[i])] ]
    end
end

_region(r::ContinuousTimeSOFFC.Interval) = CTE.Interval(r.lower, r.upper)
_region(r::ContinuousTimeSOFFC.Rectangle) = CTE.Rectangle(r.lower, r.upper)
_region(r::ContinuousTimeSOFFC.Disk) = CTE.Disk(r.center, r.radius)

function _target_options(cfg)
    target = cfg.data.target
    coords = _coordinates(cfg, cfg.fun.constraints.target.coordinates)
    event = CTE.InRegion(coords, _region(target.region))
    (; chance_terminal=event, terminal_probability=target.probability)
end

function _chance_options(cfg,b)
    # Direct ExaBackend events remain SOFFC-specific. Portable problem
    # options use the same maps and margins for open and closed loop.
    if cfg isa Soffc
        (; chance_bounds, chance_path, path_probability, chance_terminal, terminal_probability) = b
    else
        chance_bounds = chance_path = chance_terminal = nothing
        path_probability = terminal_probability = nothing
    end
    data, rows, bounds = cfg.data, cfg.fun.constraints, cfg.data.bounds
    margin = CTE._SigmaMargin(data.par.κ)
    ContinuousTimeSOFFC._chance_boxes(data) && (chance_bounds = margin)
    if ContinuousTimeSOFFC._tighten(data, :path)
        chance_path = _chance_sides(cfg, rows.path, bounds.path_min, bounds.path_max)
        path_probability = margin
    end
    if !isnothing(data.target)
        (;chance_terminal, terminal_probability) = _target_options(cfg)
    end
    # A joint hit probability can coexist with separate terminal inequalities.
    sides = if ContinuousTimeSOFFC._tighten(data, :terminal)
        f = _chance_sides(cfg, rows.terminal, bounds.term_min, bounds.term_max)
        (; f, margin)
    end
    (;chance_bounds, chance_path, path_probability, chance_terminal, terminal_probability,
      _terminal_sides=sides)
end

function _exa_solve(prob, b::ExaBackend, opts::SolveOptions; _state_constraints=nothing, events=nothing, autoscale=false, warm=nothing, guess...)
    # mu_adaptive: same MadNLP barrier as the JuMP MadNLP path; monotone (the
    # default) is left to Exa, which then applies its own warm-start barrier.
    barrier = opts.mu_adaptive ?
              (barrier=MadNLP.QualityFunctionUpdate(mu_init=opts.warm_start ? 1e-8 : 1e-2),) : (;)
    method = b.method
    reduced = method === :reduced_kkt
    extra = Base.structdiff(b.kwargs, (;warm_state=nothing, fast_completion=nothing))
    chance = !isnothing(events)
    if !chance
        # A deterministic or open-loop solve may share the SOFFC backend.
        extra = Base.structdiff(extra, (;chance_update=nothing, chance_tol=nothing,
            max_outer=nothing, penalty=nothing, variance_floor=nothing))
    end
    if reduced
        if get(extra, :nlp_scaling, opts.nlp_scaling)
            @warn "Reduced KKT requires nlp_scaling=false. Disabling NLP scaling." maxlog=1
        end
        if !(prob isa CTE.SOFFCProblem)
            extra = Base.structdiff(extra, (;L_guess=nothing, L_lb=nothing, L_ub=nothing))
        end
        policy = prob isa CTE.SOFFCProblem ? b.gain_policy : :explicit
        extra = merge(extra, (;gain_policy=policy, nlp_scaling=false))
    end
    # An explicit backend trajectory takes precedence over the wrapper's guess.
    if haskey(extra, :guess) || haskey(extra, :init)
        guess = Base.structdiff((; guess...), (; init=nothing, L_guess=nothing))
    end
    options = (; method, _state_constraints, backend=b.device, b.eval_on, b.linear_solver, b.eltype, autoscale,
        opts.max_iter, opts.nlp_scaling, opts.print_iter, opts.tol,
        warm_start=opts.warm_start ? true : nothing, barrier..., guess..., extra...)
    if chance
        return CTE.solve_chance(prob; events..., options...)
    end
    sol = CTE.solve(prob; warm, options...)
    CTE.is_solved(sol) || @warn "ExaBackend: MadNLP returned status $(sol.status)."
    @info "ExaBackend: $(sol.status) in $(sol.iter) iterations, $(round(sol.time, digits=3)) s, " *
          "objective $(sol.objective)"
    return sol
end

# Iterative solves can update the cached engine without rebuilding a guess.
function _exa_run!(cfg, kind::Symbol, b::ExaBackend, opts::SolveOptions; autoscale=false)
    rows = _state_rows(cfg,kind)
    prev = opts.iterative && !isnan(cfg.cost) && size(cfg.sol.x,2) == cfg.data.dim.N
    ini = prev ? cfg.sol : cfg.ini
    prob = _exa_problem(kind, cfg.data, cfg.fun, cfg.problem_name;
        x0_fill=ini.x[:,1],
        (kind === :soffc ? (; b.formulation, b.noise_order, b.cross_terms) : (;))...)
    chance = kind === :soffc ? _exa_chance(b,cfg.data) : kind === :sooc && _exa_chance(cfg.data)
    chance && (cfg.engine = nothing)
    key = chance ? nothing : _exa_key(cfg.fun, b, opts, autoscale)
    c = cfg.engine
    if opts.iterative && c !== nothing && isequal(c.key, key) && CTE.can_resolve(c.engine, prob.data)
        sol = CTE.resolve!(c.engine, prob.data; check_psd=get(b.kwargs, :check_psd, true),
            check_weights=get(b.kwargs, :check_weights, true))
        CTE.is_solved(sol) || @warn "ExaBackend: MadNLP returned status $(sol.status)."
        @info "ExaBackend (resolve!): $(sol.status) in $(sol.iter) iterations, " *
              "$(round(sol.time, digits=3)) s, objective $(sol.objective)"
    else
        opts.iterative && c !== nothing &&
            @info "ExaBackend: structure or solver options changed since the last solve; rebuilding."
        reduced = cfg.discretization === :implicit_midpoint
        u = reduced ? _midpoint_controls(ini) : _to_exa_u(ini.u)
        guess = _exa_guess(prob, ini, u, reduced; b.gain_policy)
        # Rebuild events and check the new initial distribution. The last
        # inner solver and its duals belong to the previous chance problem.
        if chance
            events = _chance_options(cfg,b)
            result = _exa_solve(prob, b, opts; _state_constraints=rows, events, autoscale, guess...)
            cfg.exa_stats = CTE.solver_stats(result)
            return result
        end
        ws = _load_warm(cfg, b, ini.x, u)
        sol = nothing
        if ws !== nothing
            sol = try
                # A reduced warm state already supplies the nominal primal.
                # Let the current backend choose subdivisions on that primal.
                start = reduced ? (;) : guess
                _exa_solve(prob, b, opts; _state_constraints=rows, autoscale, warm=ws, start...)
            catch err
                err isa InterruptException && rethrow()
                @info "ExaBackend: the saved warm state does not fit this problem; starting from the solution alone."
                nothing
            end
            sol !== nothing && !CTE.is_solved(sol) && (sol = nothing)
        end
        sol === nothing && (sol = _exa_solve(prob, b, opts; _state_constraints=rows, autoscale, guess...))
        cfg.engine = (engine=sol.engine, key=key)
    end
    cfg.exa_stats = CTE.solver_stats(sol)
    return sol
end
