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

function _exa_solve(prob, b::ExaBackend, opts::SolveOptions; autoscale=false, warm=nothing, guess...)
    # mu_adaptive: same MadNLP barrier as the JuMP MadNLP path; monotone (the
    # default) is left to Exa, which then applies its own warm-start barrier.
    barrier = opts.mu_adaptive ?
              (barrier=MadNLP.QualityFunctionUpdate(mu_init=opts.warm_start ? 1e-8 : 1e-2),) : (;)
    method = b.method
    reduced = method === :reduced_kkt
    extra = Base.structdiff(b.kwargs, (;warm_state=nothing, fast_completion=nothing))
    chance = prob isa CTE.SOFFCProblem && _exa_chance(b)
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
    options = (; method, backend=b.device, b.eval_on, b.linear_solver, b.eltype, autoscale,
        opts.max_iter, opts.nlp_scaling, opts.print_iter, opts.tol,
        warm_start=opts.warm_start ? true : nothing, barrier..., guess..., extra...)
    if chance
        return CTE.solve_chance(prob; b.chance_bounds, b.chance_path, b.path_probability,
            b.chance_terminal, b.terminal_probability, options...)
    end
    sol = CTE.solve(prob; warm, options...)
    CTE.is_solved(sol) || @warn "ExaBackend: MadNLP returned status $(sol.status)."
    @info "ExaBackend: $(sol.status) in $(sol.iter) iterations, $(round(sol.time, digits=3)) s, " *
          "objective $(sol.objective)"
    return sol
end

# Iterative solves can update the cached engine without rebuilding a guess.
function _exa_run!(cfg, kind::Symbol, b::ExaBackend, opts::SolveOptions; autoscale=false)
    prev = opts.iterative && !isnan(cfg.cost) && size(cfg.sol.x,2) == cfg.data.dim.N
    ini = prev ? cfg.sol : cfg.ini
    prob = _exa_problem(kind, cfg.data, cfg.fun, cfg.problem_name;
        x0_fill=ini.x[:,1],
        (kind === :soffc ? (; b.formulation, b.noise_order, b.cross_terms) : (;))...)
    chance = kind === :soffc && _exa_chance(b)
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
            result = _exa_solve(prob, b, opts; autoscale, guess...)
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
                _exa_solve(prob, b, opts; autoscale, warm=ws, start...)
            catch err
                err isa InterruptException && rethrow()
                @info "ExaBackend: the saved warm state does not fit this problem; starting from the solution alone."
                nothing
            end
            sol !== nothing && !CTE.is_solved(sol) && (sol = nothing)
        end
        sol === nothing && (sol = _exa_solve(prob, b, opts; autoscale, guess...))
        cfg.engine = (engine=sol.engine, key=key)
    end
    cfg.exa_stats = CTE.solver_stats(sol)
    return sol
end
