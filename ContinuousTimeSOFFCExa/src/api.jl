# =============================================================================
# api.jl --- solve: the one entry point
# =============================================================================
#
# `codegen = :eval` makes functions that code compiled before them cannot call
# safely (no world-age check on that path).  One `invokelatest` at the outermost
# call fixes the whole call tree, so `solve` carries it; a caller assembling
# `Engine` + `build_model` + `MadNLP.solve!` by hand needs their own.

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
Reduced KKT accepts `:auto` and `:host`. Both keep model evaluation on
the CPU and use the GPU for the sparse factorization and linear solves.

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
