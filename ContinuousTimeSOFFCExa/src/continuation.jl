# Solve a sequence of related problems, using each solution to initialize the next
# solve.

"""
    solve_continuation(prob, :name => values; guess, engine, on_failure, kwargs...) -> Vector{Solution}
    solve_continuation(prob, steps::Vector{<:NamedTuple}; ...)
    solve_continuation(make_problem, values; ...)

Solve a sequence of problems that differ only in their parameter values (or initial
condition), each from the solution of the previous one, on one engine: nothing is
traced again.  The first solve starts from `guess`; `kwargs` go to every `solve`.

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
function solve_continuation(make_problem, values; guess=nothing, engine=nothing,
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
            solve(prob; engine=e, guess=g, kwargs...)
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
