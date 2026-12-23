# =============================================================================
# api.jl --- solve: the one entry point
# =============================================================================
#
# `codegen = :eval` makes functions that code compiled before them cannot call
# safely (no world-age check on that path).  One `invokelatest` at the outermost
# call fixes the whole call tree, so `solve` carries it; a caller assembling
# `Engine` + `build_model` + `MadNLP.solve!` by hand needs their own.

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

"""
    solve(prob; method=:full_kkt, kwargs...) -> Solution

Define a problem, solve it, get a trajectory.

    prob = SOFFCProblem(data, f_rhs, G_rhs, g, H, l, phi)
    sol  = solve(prob)
    x, u = states(sol), controls(sol)

The default `method=:full_kkt` uses implicit Euler. The reduced method
`method=:reduced_kkt` uses implicit midpoint. Both accept `eltype=Float32`
or `Float64` (default except on Metal). Float32 defaults to `tol=1e-4`.
With a GPU backend, `eval_on=:auto` evaluates full KKT on the device.
For reduced KKT, `:auto` and `:host` use the GPU only for sparse linear
solves. With a `DetProblem`, `eval_on=:device` also runs the midpoint
oracle and MadNLP on the GPU. Reusing an engine preserves its mode by default.

Reduced Det uses the exact Lagrangian Hessian. Reduced SOOC propagates
the open-loop covariance and reverses it for the gradient.
Det, SOOC and SOFFC `:cost_to_go` support fixed and
free final time. Reduced `:covariance` supports
noise orders zero and one with fixed or free final time. Its default `gain_policy=:eliminated`
recovers unconstrained feedback via Riccati sweeps. It returns midpoint samples
of a varying gain. Holding those samples constant can change the cost significantly.
Choose `gain_policy=:explicit` to optimize one held gain per interval or to
supply `L_guess`, `L_lb` or `L_ub`.
For reduced KKT on CPU, `linear_solver=:auto` uses `:mumps` for explicit feedback
gains and `:blocktridiag` otherwise, including free-time cost-to-go problems.
Reduced Det and SOOC default to `hessian=:exact`. SOOC uses exact
Hessian–vector products in a preconditioned Newton–Krylov solve.
SOFFC defaults to `hessian=:approx`, combining local curvature with
positive SR1 updates. SOOC also accepts `:approx` and cost-to-go SOFFC
accepts `:exact` experimentally. Reduced covariance requires `:approx`.

For reduced SOOC and SOFFC, `substeps=:auto` chooses a moment grid at
the start of the solve. Pass one positive integer per nominal interval
as a vector to fix it. Changing these counts leaves the nominal state
and control grids unchanged. Reduced KKT requires `nlp_scaling=false`
and ignores `autoscale`.

The keyword arguments are all optional:

  * MODEL     `code`, `engine`, `verbose`, `check_psd`, `check_weights`,
              `backend`, `eval_on`, `eltype`, `codegen`, `use_cache`, `cache_dir`
  * INITIAL   `guess` -- a `Solution` of the same horizon, or `complete_guess` of
              one (prefer the latter when the source is deterministic: a det
              `Solution` has no `P`/`S`).  `x_guess`, `u_guess`, `P_guess`,
              `S_guess`, `Σ_guess`, `L_guess` override `guess`; `L_lb`, `L_ub`
              bound `L` under `formulation = :covariance`.
  * SOLVER    `linear_solver`, `max_iter`, `tol`, `print_level`, `autoscale`,
              `warm_start`, `mu_init` and additional MadNLP options.

For `:full_kkt`, the default `linear_solver=:auto` selects `:sweeps` with
moment scaling on standard Float64 CPU SOOC and SOFFC models. Deterministic
problems, alternate KKT layouts and `nlp_scaling=true` use MUMPS on CPU.
Explicit solver selection preserves the engine's scales unless requested otherwise.
`engine` must be built for `prob` (up to `update_boundary!`/`update_params!`).
`warm_start = true` claims the guess is essentially optimal; see `_warm_opts`.
For full KKT covariance on the same fixed grid, a converged cost-to-go guess can
also supply the mean and bound multipliers. The covariance multipliers come from
the target's moment adjoint. This works with either noise order.
`warm = ws` (a [`WarmState`](@ref), from `warm_state(sol)`, possibly saved to disk)
starts from a previous solve's point WITH its multipliers and barrier, as a warm
[`resolve!`](@ref) does: the fast start from a saved or neighbouring solution of the
same problem structure (same `N`).  Its P/S scales are used (`autoscale` is ignored).
`autoscale` divides `P` and `S` to O(1) (`true`, `:P` or `:S`). The default
`:auto` scales a fresh engine when `:auto` selects sweeps. Use `false` to skip scaling.

After a converged full KKT CPU first-order covariance solve, a gain jump with
`norm(L₁ - L₂) > norm(L₂)` is eligible for replacement with the second stage's gain.
The returned policy uses the recomputed moments and cost if the candidate is
feasible, has positive semidefinite covariances, and changes the objective by at
most `tol * max(1, abs(objective))`. `sol.stats` and warm restarts use the raw result.

See docs/src/guide.md for all of this at length.
"""
function solve(prob::AbstractOptimalControlProblem; method::Symbol=:full_kkt, code=nothing, engine=nothing,
    check_psd::Bool=true, check_weights::Bool=true,
    guess::Union{Nothing,Solution,NamedTuple}=nothing, warm::Union{Nothing,WarmState}=nothing,
    backend=nothing, eval_on::Symbol=:auto,
    codegen::Symbol=:auto, eltype::Union{Nothing,Type{<:AbstractFloat}}=nothing,
    verbose::Bool=false,
    use_cache::Bool=true, cache_dir::String=DEFAULT_CACHE_DIR, kwargs...)
    if method === :reduced_kkt
        return _solve_reduced(prob; engine, code, guess, warm, backend, eval_on, codegen,
            eltype, use_cache, cache_dir, verbose, check_psd, check_weights, kwargs...)
    end
    method === :full_kkt || throw(ArgumentError("method must be :full_kkt or :reduced_kkt"))
    engine isa ReducedEngine && throw(ArgumentError("a reduced engine needs method=:reduced_kkt"))
    if engine === nothing
        e = Engine(prob; code=code,
            verbose=verbose, backend=backend, eval_on=eval_on, codegen=codegen,
            eltype=eltype, use_cache=use_cache, cache_dir=cache_dir)
    else
        eltype === nothing || eltype === _eltype(engine) || throw(ArgumentError(
            "supplied engine has eltype $(_eltype(engine)), but eltype = $eltype was requested. " *
            "Build a new Engine(prob; eltype = $eltype) or omit `eltype`."))
        e = engine
    end
    warm === nothing ||
        return _solve_warm(prob, e, warm, guess, check_psd, check_weights; kwargs...)
    ips = build_solver(prob; engine=e, guess=guess, kwargs...)
    if _can_seed_covariance_duals(e, guess, kwargs)
        w = Base.invokelatest(_covariance_dual_seed, e, ips, guess)
        w === nothing || return _restart_with_duals!(e, ips, w...;
            check_psd, check_weights)
    end
    t = @elapsed st = Base.invokelatest(MadNLP.solve!, ips)
    _remember!(e, st)
    _finish(e, st, t, check_psd, check_weights)
end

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

# The estimate starts with zero covariance. At the end of the first step,
# weakly excited directions can leave the gain poorly determined by the NLP.
function _stabilize_initial_gain(sol::Solution{E}) where E
    e = sol.engine
    sol.status === :SOLVE_SUCCEEDED && _noise1(e.prob) && e.M >= 2 || return sol
    v = sol.stats.solution
    v isa Vector || return sol

    L1, L2 = view(sol.L, :, :, 1), view(sol.L, :, :, 2)
    norm(L1 - L2) > norm(L2) || return sol
    cache = e.cache[]
    tol = cache.solver.opt.tol
    gm = _gain_map(e)
    w = Vector{Float64}(v)
    w[gm.idx[1]] .= view(v, gm.idx[2])
    valid = try
        _moments_valid!(gm, e, w, _closed_loop_domain(e))
    catch err
        err isa InterruptException && rethrow()
        @debug "Initial gain correction failed" exception=(err, catch_backtrace())
        false
    end
    valid || return sol

    lb, ub = cache.model.meta.lvar, cache.model.meta.uvar
    all(i -> lb[i] - tol <= w[i] <= ub[i] + tol, eachindex(w)) || return sol
    maximum(abs, _host_residual(w, e)) <= tol || return sol
    objective = obj_val(w, e)
    abs(objective - sol.objective) <= tol * max(1.0, abs(sol.objective)) || return sol

    X, U, P, S, tf = _unflatten(e, w)
    candidate = Solution{E}(e, X, U, P, S, tf, objective, sol.status, sol.iter, sol.time,
        sol.stats, sol.params; primal=w)
    return psd_report(candidate).ok ? candidate : sol
end

"""
    _finish(engine, stats, time, check_psd, check_weights) -> Solution

MadNLP's result as a `Solution`, with a warning when `P` or `S` lost positive
semidefiniteness, and one when the cost weights break the theory's hypotheses
(`weights_report`).  Shared by `solve` and `resolve!`.
"""
function _finish(e::Engine, st, t, check_psd::Bool, check_weights::Bool=true)
    X, U, P, S, tf = _unflatten(e, st.solution)
    sol = Solution{typeof(e)}(e, X, U, P, S, tf, st.objective, Symbol(st.status),
        st.iter, t, st)
    # An unconstrained gain correction can move active chance margins.
    if _noise1(e.prob) && !hasproperty(e.cache[], :chance)
        # Generated oracles may have been compiled during this solve (`codegen=:eval`).
        sol = Base.invokelatest(_stabilize_initial_gain, sol)::typeof(sol)
    end
    _check_solution(sol, check_psd, check_weights)
end

function _check_solution(sol, check_psd, check_weights)
    if check_psd
        r = psd_report(sol)
        r.ok || @warn(
            "not positive semidefinite where the theory says it must be.  Usual " *
            "causes, in order: too few time points for the covariance dynamics; " *
            "a solve that stopped before convergence; a P0 or Qpsi that is not " *
            "itself PSD.  See `psd_report`.",
            status=sol.status, nodes=size(sol.x, 2),
            moments=r)
    end
    if check_weights
        w = weights_report(sol)
        w.ok || @warn(
            "the cost weights break the hypotheses of the stochastic expansion " *
            "(R = 1/2 d2l/du2 must be positive definite, Q and Qpsi positive " *
            "semidefinite, and for SOFFC Q - N R^-1 N' too, N = 1/2 d2l/dxdu).  " *
            "Move non-quadratic or non-convex terms to `l_mean`/`phi_mean`.  " *
            "See `weights_report`.",
            R_min_eigenvalue=w.R.worst, R_at_node=w.R.at,
            Q_min_eigenvalue=w.Q.worst, Q_at_node=w.Q.at,
            Qpsi_min_eigenvalue=w.Qf.worst, joint_min_eigenvalue=w.cross.worst,
            joint_at_node=w.cross.at)
    end
    sol
end
