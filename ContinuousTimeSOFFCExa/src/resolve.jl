# Restart a full or reduced KKT solve and follow a sequence of related problems
# with the same model and solver whenever the engine remains compatible.

"Remember the solution of a solve on `e`'s built model, for a warm `resolve!`."
function _remember!(e::Engine, st)
    ca = e.cache[]
    if st.status in (MadNLP.SOLVE_SUCCEEDED, MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL)
        try
            _check_observation_trajectory(e, st.solution)
        catch
            ca === nothing || (e.cache[] = merge(ca, (last=nothing,)))
            rethrow()
        end
    end
    ca === nothing || (e.cache[] = merge(ca, (last=copy(st.solution),)))
    e
end

function _remember!(e::ReducedEngine,st)
    e.cache[] = merge(e.cache[],(;last=copy(st.solution)))
end

"""
    can_resolve(engine, data::ProblemData)

Can the built solver reuse its maps and options with these data? Only
`x0`, `P0` and the values of declared parameters may change. Chance
constraints require a fresh `solve_chance`.
"""
function can_resolve(e::Union{Engine,ReducedEngine}, data::ProblemData)
    c = e.cache[]
    !isnothing(c) && hasproperty(c, :structure) && !hasproperty(c, :chance) && !hasproperty(c, :state_constraints) &&
        _same_structure(c.structure, _structure(data)) &&
        (data === e.prob.data || _same_structure(c.structure, _structure(e.prob.data)))
end

"""
    resolve!(engine, data::ProblemData; kwargs...) -> Solution
    resolve!(engine; warm = true, warm_barrier = true, x0 = nothing, check_psd = true,
             check_weights = true) -> Solution

Solve again with the same ExaModel and MadNLP solver after `update_params!`
or `update_boundary!`. Alternatively, pass new `ProblemData` to update the initial
distribution and parameters together, keeping the engine's original maps.
Use `can_resolve(engine, data)` to check structural compatibility.
Reduced KKT rechecks automatic moment subdivisions
when the data change and resizes moment storage if needed. A change of
scales requires rebuilding the solver with `solve(prob; engine=e, autoscale=false)`.
`warm = true` restarts at the previous solution; `x0` is a full primal start of
length `nvar` (not the initial state -- that is `update_boundary!`).

MadNLP keeps its multipliers across solves and restarts only its barrier, at
`mu_init`.  With `warm_barrier = true`, a warm restart after a converged solve
(monotone barrier) sets the barrier from the larger of the primal and dual errors
`E` on the new problem, measured by MadNLP in a zero-iteration pass. For automatic
`:sweeps` with `E < mu_init`, complementarity caps this estimate. In all cases
the initial barrier stays within MadNLP's `[mu_min, mu_init]`.

MadNLP's counters are reset first, so every call gets the full `max_iter` and
`sol.iter` (like `sol.time` and `sol.stats.counters`) is the work of this call.

Engines returned by `solve_chance` reject `resolve!`. Repeat the
`solve_chance` call with `guess=result.solution` to restart.
"""
function resolve!(e::Union{Engine,ReducedEngine}, data::ProblemData; kwargs...)
    can_resolve(e, data) || throw(ArgumentError(
        "resolve! needs a built ordinary solver with matching data. Rebuild with solve or solve_chance."))
    _sync_engine!(e, e.prob, data)
    resolve!(e; kwargs...)
end

function resolve!(e::Engine; warm::Bool=true, warm_barrier::Bool=true, x0=nothing,
    check_psd::Bool=true, check_weights::Bool=true)
    _resolve!(e; warm, warm_barrier, x0, check_psd, check_weights)
end

function resolve!(e::ReducedEngine;warm=true,warm_barrier=true,x0=nothing,
                  check_psd=true,check_weights=true)
    _resolve!(e;warm,warm_barrier,x0,check_psd,check_weights)
end

_prepare_restart!(e::Engine, v) = nothing

function _resolve!(e; warm, warm_barrier, x0, check_psd, check_weights)
    # A raw restart skips initial feasibility and the chance multiplier updates.
    hasproperty(e.cache[],:chance) && throw(ArgumentError(
        "use solve_chance with guess=result.solution to restart a chance-constrained solve"))
    hasproperty(e.cache[], :structure) && !can_resolve(e, e.prob.data) &&
        throw(ArgumentError("fixed problem data changed since construction. Rebuild with solve."))
    st,t = _resolve_stats!(e;warm,warm_barrier,x0)
    _finish(e,st,t,check_psd,check_weights)
end

# Chance updates need the accepted point after each inner solve. Construct
# the trajectory and run solution diagnostics only when returning to the user.
function _resolve_stats!(e; warm, warm_barrier, x0)
    ca = e.cache[]
    ca === nothing && error(
        "nothing has been built for this engine yet; call `solve(prob; engine = e)` " *
        "once before `resolve!`.")
    if x0 !== nothing
        length(x0) == length(ca.model.meta.x0) || error(
            "resolve!(e; x0 = ...) expects the FULL primal start vector, " *
            "length $(length(ca.model.meta.x0)) for this model -- got length " *
            "$(length(x0)).  This is not the initial STATE (length $(e.nx)); " *
            "for that, call `update_boundary!(e; x0 = ...)` before `resolve!`.")
        copyto!(ca.model.meta.x0, x0)
    elseif warm && ca.last !== nothing
        copyto!(ca.model.meta.x0, ca.last)
    end
    _check_observation_trajectory(e, ca.model.meta.x0)
    _prepare_restart!(e, ca.model.meta.x0)
    warmb = warm_barrier && warm && x0 === nothing && ca.last !== nothing
    # A second `solve!` broadcasts the model's full x0 into MadNLP's primal
    # vector, which fails if `MakeParameter` removed the fixed variables (hence
    # `RelaxBound` in `build_solver`).
    nred = length(MadNLP.variable(ca.solver.x))
    length(ca.model.meta.x0) == nred || error(
        "`resolve!` cannot restart this solver: MadNLP's primal vector has " *
        "$nred entries against the model's $(length(ca.model.meta.x0)), because " *
        "`fixed_variable_treatment = MakeParameter` removed fixed variables.  " *
        "Re-run the first `solve` without overriding `fixed_variable_treatment`.")
    _reset_counters!(ca.solver.cnt)
    mu0 = warmb ? _warm_barrier(ca.solver) : nothing
    r = ca.solver.intermediate_callback
    if r isa _Restorer
        r.tried = r.accepted = 0
        r.last_k = -3  # outside the two-iteration cooldown
        r.gain_start = nothing
    end
    S = _unwrap_ls(ca.solver.kkt.linear_solver)
    if S isa SweepSolver
        S.cnt = _SweepCounts()
        S.dM_last = 0.0
        S.inner isa AbstractBlockTridiagSolver && (S.inner.nfallback = 0)
    end
    t = @elapsed st = if mu0 === nothing
        Base.invokelatest(MadNLP.solve!, ca.solver)
    else
        b = ca.solver.opt.barrier
        keep = b.mu_init
        b.mu_init = mu0
        try
            Base.invokelatest(MadNLP.solve!, ca.solver)
        finally
            b.mu_init = keep
        end
    end
    _remember!(e, st)
    st,t
end

"""
    _warm_barrier(solver) -> mu_init or nothing

The barrier a warm `resolve!` should start at, or `nothing` for MadNLP's own: only
after a converged solve under a monotone barrier.  The restart point's KKT error on the
current problem comes from a zero-iteration `solve!` (one evaluation of the model, no
factorisation), which leaves the multipliers as they are.  That pass is silenced (its log
would otherwise end in "Maximum Number of Iterations Exceeded" before every warm resolve).
"""
function _warm_barrier(ips)
    b = ips.opt.barrier
    b isa MadNLP.MonotoneUpdate || return nothing
    ips.status in (MadNLP.SOLVE_SUCCEEDED, MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL) || return nothing
    keep = ips.opt.max_iter
    logger = MadNLP.get_logger(ips)
    keep_pl, keep_fpl = logger.print_level, logger.file_print_level
    ips.opt.max_iter = 0
    logger.print_level = MadNLP.ERROR
    logger.file_print_level = MadNLP.ERROR
    try
        Base.invokelatest(MadNLP.solve!, ips)
    finally
        ips.opt.max_iter = keep
        logger.print_level, logger.file_print_level = keep_pl, keep_fpl
    end
    _reset_counters!(ips.cnt)
    E = max(ips.inf_pr, ips.inf_du)
    isfinite(E) || return nothing
    # A parameter change can disturb the moment equations while leaving
    # the bound slacks and their multipliers on the central path. Raising
    # μ to the stationarity error then pushes interior controls away from
    # the warm point. Preserve complementarity on nearby sweep restarts.
    S = _unwrap_ls(ips.kkt.linear_solver)
    if S isa SweepSolver && S.opt.sweep_mreg === :auto && E < b.mu_init
        compl = MadNLP.get_inf_compl(ips)
        isfinite(compl) && (E = min(E, compl))
    end
    clamp(E, b.mu_min, b.mu_init)
end

# MadNLP's restart (`reinitialize!`) keeps its counters, and `max_iter` is checked
# against the cumulative iteration count: without this, a `resolve!` would only
# get the iterations the earlier solves left over.  Reset in place, since the
# counter object is shared with MadNLP's refinement iterator.
function _reset_counters!(cnt::MadNLP.MadNLPCounters)
    for f in fieldnames(MadNLP.MadNLPCounters)
        T = fieldtype(MadNLP.MadNLPCounters, f)
        T === Bool && setfield!(cnt, f, false)
        T <: Integer && T !== Bool && setfield!(cnt, f, zero(T))
        T <: AbstractFloat && setfield!(cnt, f, zero(T))
    end
    hasfield(MadNLP.MadNLPCounters, :phases) && empty!(cnt.phases)
    cnt.start_time = isdefined(MadNLP, :_now) ? MadNLP._now() : time()
    cnt
end

# Parameter continuation

"""
    solve_continuation(prob, :name => values; init, guess, engine, on_failure, kwargs...) -> Vector{Solution}
    solve_continuation(prob, steps::Vector{<:NamedTuple}; ...)
    solve_continuation(make_problem, values; ...)

Solve a sequence of problems that differ only in their parameter values (or initial
condition), each from the solution of the previous one, on one engine: nothing is
traced again. The first solve accepts the same `init` or `guess` as [`solve`](@ref).
The remaining keywords go to every `solve`.

    sols = solve_continuation(prob, :eta => deg2rad.([5.0, 0.05]);
        guess = complete_guess(prob, states(det), controls(det)), linear_solver = :sweeps)
    sol = last(sols)

The steps are `name => values` for one declared parameter, a vector of NamedTuples
of parameter values, or `make_problem(v)` for each `v` of `values`.  A step that
does not fit the previous step's engine -- typically `make_problem` returning maps
that capture `v`, which makes each value another plant -- gets an engine of its own
(traced once per distinct plant, then cached); declare `v` in `params` to keep one
engine for the whole chain.  On hard problems the interior-point path, not the
linear solver, sets the time, and it depends on the start: approaching the problem
through an easier neighbour is often the fastest way to solve it.

With `reuse = true` (the default) a step on the previous step's engine is a warm
[`resolve!`](@ref): model and solver are kept, MadNLP restarts from the previous
solution with its multipliers.  `reuse = false` builds a solver per step, from the
previous primal solution only (and re-applies `autoscale`).

`on_failure = :stop` (the default) returns the solutions so far, with a warning, after
a solve that did not converge; `:continue` goes on from it.
"""
function solve_continuation(make_problem, values; init=nothing, guess=nothing, engine=nothing,
    on_failure::Symbol=:stop, reuse::Bool=true, kwargs...)
    on_failure in (:stop, :continue) || error("on_failure is :stop or :continue, got :$on_failure")
    sols = Solution[]
    e, g = engine, guess
    for v in values
        prob = make_problem(v)
        # the caller's engine is checked by `solve`; a later step keeps the previous
        # step's engine only if it fits (a captured value is another plant)
        isempty(sols) || e === nothing || _engine_fits(prob, e) || (e = nothing)
        # a later step on the same engine, after a converged one: only numbers changed,
        # so nothing is rebuilt and MadNLP restarts warm (multipliers kept, barrier
        # chosen by `resolve!`)
        ok = !isempty(sols) && last(sols).status in (:SOLVE_SUCCEEDED, :SOLVED_TO_ACCEPTABLE_LEVEL)
        sol = if reuse && ok && e !== nothing && e.cache[] !== nothing
            _sync_engine!(e, prob)
            resolve!(e; warm=true, (k => v for (k, v) in pairs(kwargs) if k in (:check_psd, :check_weights))...)
        else
            solve(prob; engine=e, init=isempty(sols) ? init : nothing, guess=g, kwargs...)
        end
        push!(sols, sol)
        e, g = sol.engine, sol
        if on_failure === :stop && !(sol.status in (:SOLVE_SUCCEEDED, :SOLVED_TO_ACCEPTABLE_LEVEL))
            @warn "solve_continuation: no convergence at step $(length(sols)) ($(sol.status)); stopping"
            break
        end
    end
    sols
end
solve_continuation(prob::AbstractOptimalControlProblem, steps::AbstractVector{<:NamedTuple}; kw...) =
    solve_continuation(nt -> _with_params(prob, nt), steps; kw...)
solve_continuation(prob::AbstractOptimalControlProblem, steps::Pair{Symbol}; kw...) =
    solve_continuation(prob, [NamedTuple{(first(steps),)}((v,)) for v in last(steps)]; kw...)

"`prob` with some declared parameter values replaced (everything else shared)."
function _with_params(prob::AbstractOptimalControlProblem, nt::NamedTuple)
    d = prob.data
    d.params === nothing && error("this problem declares no parameters; use solve_continuation(make_problem, values)")
    for k in keys(nt)
        haskey(d.params, k) || error("unknown parameter :$k; declared: $(keys(d.params))")
    end
    p = merge(d.params, map(float, nt))
    dn = ProblemData((f === :params ? p : getfield(d, f) for f in fieldnames(ProblemData))...)
    T = typeof(prob)
    T((f === :data ? dn : getfield(prob, f) for f in fieldnames(T))...)
end
