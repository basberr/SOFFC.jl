#--------------------------------------------
#---------------- Solve! --------------------
#--------------------------------------------

"""
    solve!(deter::Det, backend=deter.backend; kwargs...)
    solve!(sooc::Sooc, backend=sooc.backend; kwargs...)
    solve!(soffc::Soffc, backend=soffc.backend; kwargs...)

Solve the NLP and store the result in `x.sol` (and, for a `Soffc`, in
`soffc.lqg`) and `x.cost`:

| Problem | Solution | Cost |
|---------|----------|------|
| `Det`   | `deter.sol.x`, `deter.sol.u` | `Σℓ + ϕ` |
| `Sooc` | `sooc.sol.x`, `sooc.sol.u`, `sooc.sol.p` (open-loop covariance, vech) | `Σ(ℓ + tr(QP)) + ϕ + tr(Qf P_N)` |
| `Soffc` | `soffc.sol.x`, `u`, `p`, `L`, and `s` or `σ` depending on the formulation. See `soffc.lqg` for the matrices and gains. | expected cost of the SOFFC solution |

All solutions also hold the node times `t` and the horizon `T`. The first call
builds the NLP model; later calls reuse it (warm-start update) unless a
structural option changed.

Every keyword has a fixed default: nothing is remembered from a previous call.
Reuse options by splatting a NamedTuple, `solve!(soffc; opts...)`.

# Where each option lives

| Home | Options |
|------|---------|
| `build_det`/`build_sooc`/`build_soffc` (the problem) | `problem_name` |
| backend (how it is modelled/solved) | `JuMPBackend(; optim, linear_solver, helper_path, formulation, noise_order, cross_terms, chance_bounds, kwargs)` |
| `solve!` keywords (this call) | everything below |

The `solve!` options are generic: each backend translates them for its solver
(e.g. `mu_adaptive = true` is Ipopt's `mu_strategy = "adaptive"` and MadNLP's
`QualityFunctionUpdate` barrier). Solver-specific settings that have no generic
option go, verbatim, in the backend's `kwargs` (applied last, so they win).

# Backend

The optional positional `backend` defaults to `x.backend`, i.e. the backend given
to `build_*(prob, backend)` (default `JuMPBackend()`); passing one replaces
`x.backend`, e.g. `solve!(soffc, JuMPBackend(soffc.backend; optim=:madnlp))`. A change of
`optim`/`linear_solver`/`kwargs` (or of the options below) re-attaches the
optimizer without rebuilding the model. Changes to `helper_path`,
`chance_bounds` or the SOFFC feedback equations rebuild the model.
Use `formulation` to choose between Riccati and covariance feedback,
`noise_order=1` for noise derivatives and `cross_terms=true` to include
mixed state–control curvature.

# Keyword arguments (all problems)

| Keyword | Default | Description |
|---------|---------|-------------|
| `init` | `nothing` | Starting point of this solve: `nothing` = the current guess `x.ini` as it is, or on a first solve the default control guess (random within `u_min`/`u_max` when both are finite, else `0`; for a `Soffc`, completed by an LQG solve); `:file` = the saved solution of this problem (`iniguess/*.jld2`, see `save_inifile`; for a `Soffc`, else its SOOC/Det file completed by an LQG solve); a previous solution (`deter.sol`, `sooc.sol`, `soffc.sol`) or a control guess (scalar, `(u0, uf)`, vector, matrix), as `build_iniguess(x, init)` (for a `Soffc`, completed by an LQG solve). Ignored by `iterative = true` once `x` has a solution |
| `tol` | `nothing` | JuMP uses `1e-6` unless a tolerance is supplied. |
| `max_iter` | `500` | Maximum number of solver iterations |
| `print_iter` | `true` | Print solver iterations |
| `warm_start` | `true` for direct SOFFC covariances with MadNLP, otherwise `false` | Start with a small barrier and bound push. |
| `mu_adaptive` | `true` for direct SOFFC covariances with Ipopt, otherwise `false` | Adaptive barrier-parameter strategy |
| `nlp_scaling` | `false` | Gradient-based NLP scaling in the solver |
| `hessian_approx` | `false` | L-BFGS instead of the exact Hessian |
| `iterative` | `false` | Start from the previous solution of this object (when it has one; otherwise from `init`) |
| `save_inifile` | `false` | Save the solution as a warm-start file (not done by the bi-level approximation, whose λ-weighted solutions are no SOOC or SOFFC solutions) |

For `Sooc` and `Soffc` also `chol = false` (parameterise covariances via their
Cholesky factor), for `Sooc` `autoscale = false` (`true`: as for `Soffc` below, on
`P`), and for `Soffc`:

| Keyword | Default | Description |
|---------|---------|-------------|
| `autoscale` | `:auto` | Scale `P` and `Σ` in covariance feedback. Use `true` or `false` to override, `:P` for the covariance block or `:S` for the Riccati cost block. Applies to complete SOFFC only. |
| `λ` | `nothing` | Bi-level approximation at a fixed `λ ∈ [0, 1]`: SOOC with covariance weight `βsooc = 1 - λ`, completed by an LQG layer; `nothing` solves the complete SOFFC problem |
| `fix_λ` | `true` | Bi-level (`λ` or `bilevel_approx`): keep `βlqg = 1` in the LQG control Riccati for `L` (`false` scales `Q`/`Qf` by `βlqg = λ`); the closed-loop cost `lqg.cost` is always evaluated with the true unscaled `Q`/`Qf` |
| `bilevel_approx` | `false` | Bi-level approximation: search `λ ∈ [0, 1]` (BOBYQA) over the family of `(1 - λ)`-weighted SOOC + LQG policies to minimise the closed-loop LQG expected cost; ignored when `λ` is given |

The bi-level approximation supports explicit sensory delays (`par.δ > 0`, handled
by a delay-augmented LQG); the complete SOFFC problem requires `par.δ = 0`.
SOOC and complete SOFFC support chance constraints and targets. Using them
with `λ` or `bilevel_approx` throws an `ArgumentError`.
A failed inner SOOC solve stops the bi-level solve with an error identifying `λ`.
"""
function solve!(det::Det, backend::AbstractBackend=det.backend; init=nothing, kwargs...)
    opts = SolveOptions(; kwargs...)
    _prepare!(det, backend, init, opts)
    @info "Solving Discrete Time Det Problem ($(nameof(typeof(backend))))"
    _solve_det!(det, backend, opts)
end

function solve!(sooc::Sooc, backend::AbstractBackend=sooc.backend;
    init=nothing, chol::Bool=false, autoscale::Bool=false, kwargs...)
    opts = SolveOptions(; kwargs...)
    _prepare!(sooc, backend, init, opts)
    @info "Solving Discrete Time Sooc Problem ($(nameof(typeof(backend))))"
    _solve_sooc!(sooc, backend, opts; chol, autoscale)
end

function solve!(soffc::Soffc, backend::AbstractBackend=soffc.backend;
    init=nothing, chol::Bool=false, autoscale::Union{Bool,Symbol}=:auto,
    λ::Union{Nothing,Real}=nothing, fix_λ::Bool=true, bilevel_approx::Bool=false,
    kwargs...)
    isnothing(λ) || 0 <= λ <= 1 || throw(ArgumentError("λ must be in [0, 1], got $λ."))
    bilevel = !isnothing(λ) || bilevel_approx
    bilevel && !isempty(soffc.matrix_bounds) && throw(ArgumentError(
        "Matrix bounds require the complete SOFFC formulation. Remove λ and bilevel_approx or omit the bounds."))
    chance_bounds = _chance_bounds(soffc.data, backend)
    form = _feedback_formulation(soffc.data, backend, soffc.matrix_bounds)
    bilevel && (form === :covariance || backend.cross_terms) && throw(ArgumentError(
        "Covariance feedback and mixed costs require complete SOFFC. Omit λ and bilevel_approx."))
    direct = backend isa JuMPBackend && form === :covariance && !chol
    direct_ipopt = direct && backend.optim === :ipopt
    opts = SolveOptions(; mu_adaptive=direct_ipopt, warm_start=direct && backend.optim === :madnlp, kwargs...)
    resolved = direct_ipopt ? JuMPBackend(backend; kwargs=(; bound_relax_factor=0.0, backend.kwargs...)) : backend
    autoscale === :auto && (autoscale = form === :covariance)
    soffc.formulation = form
    soffc.chance_bounds = chance_bounds
    _prepare!(soffc, backend, init, opts)
    if !isnothing(λ)   # a given λ takes precedence over the λ search
        @info "Solving Discrete Time Soffc Problem: bi-level approximation, λ = $λ ($(nameof(typeof(backend))))"
        return _solve_soffc_lambda!(soffc, backend, opts, λ; chol, fix_λ)
    elseif bilevel_approx
        @info "Solving Discrete Time Soffc Problem: bi-level approximation, λ search ($(nameof(typeof(backend))))"
        return _solve_soffc_bilevel!(soffc, backend, opts; chol, fix_λ)
    end
    @info "Solving Discrete Time Soffc Problem ($(nameof(typeof(backend))))"
    _solve_soffc!(soffc, resolved, opts; chol, autoscale)
end

# Backend and starting point of a solve: record the backend, then apply `init`
# (unless `iterative` restarts from an existing solution). A problem without a
# guess yet (first solve!, `init = nothing` or no saved file) gets the default one.
function _prepare!(formulation, backend::AbstractBackend, init, opts::SolveOptions)
    if get(formulation.mod.ext, :revision, formulation.data.revision) != formulation.data.revision
        reset_model!(formulation)
    end
    formulation.solved = false   # until this solve! converges (see is_solved)
    formulation.backend = backend
    if opts.iterative && !isnan(formulation.cost)
        init === nothing ||
            @info "iterative = true: starting from the previous solution (init = $(init isa Symbol ? repr(init) : nameof(typeof(init))) ignored)."
    elseif init === :file
        update_iniguess(formulation)
    elseif init isa Symbol
        error("solve!: unknown init = $(repr(init)) (expected nothing, :file, a solution or a control guess).")
    elseif init !== nothing
        build_iniguess(formulation, init)
    end
    _has_iniguess(formulation) || build_iniguess(formulation, _default_uguess(formulation.data))
    return nothing
end

# `iterative = true` restarts from the previous solution. When the model has to be
# rebuilt (a structural option changed), that solution — not
# the older `formulation.ini` — is the guess the new model is built from.
function _guess_from_solution!(formulation, opts::SolveOptions)
    opts.iterative && !isnan(formulation.cost) && build_iniguess(formulation, formulation.sol)
    return nothing
end

# Record whether the solve converged (see `is_solved`). With print_iter = false the
# solver prints nothing: also report an unsuccessful solve.
function _record_status!(formulation, model::JuMP.Model, opts::SolveOptions, name::AbstractString)
    formulation.solved = JuMP.is_solved_and_feasible(model)
    opts.print_iter || formulation.solved ||
        @warn "$name: the solver stopped with $(JuMP.termination_status(model)) " *
              "(primal status $(JuMP.primal_status(model))); the stored solution is its last iterate."
    return nothing
end

"""
    is_solved(deter | sooc | soffc) -> Bool

Whether the last `solve!` of the problem converged to a locally optimal, feasible
point. `false` before the first `solve!` and after a solve that stopped early
(`ITERATION_LIMIT`, `LOCALLY_INFEASIBLE`, an error, …): `sol` and `cost` then hold
the solver's last iterate, which should not be used as a solution.

`JuMPBackend`: `JuMP.is_solved_and_feasible` of the model (`LOCALLY_SOLVED`;
Ipopt's/MadNLP's "acceptable" level counts as not solved).
After a bi-level solve (`λ`, `bilevel_approx`) it is the status of the last
inner SOOC solve (the one at the returned `λ`).
For JuMP SOFFC with direct covariances, `is_solved` also requires the stored
`P` and `Σ` to be positive semidefinite within tolerance.
It refers to the solution stored in `sol`: a later `set_par!` does not change it.

```julia
solve!(soffc; init=deter.sol)
is_solved(soffc) || error("SOFFC did not converge")
```
"""
is_solved(formulation::Union{Det,Sooc,Soffc}) = formulation.solved

# Whether `formulation` has an initial guess (none from build_* until the first solve!)
_has_iniguess(formulation) = formulation.ini !== nothing

# Warm start from the previous solution of the model (all variables but the parameters)
function _start_from_previous!(model)
    @info "Set previous solution as initial guess"
    vars = filter(v -> !startswith(JuMP.name(v), "params"), JuMP.all_variables(model))
    var_values = JuMP.value.(vars)  # read while model is clean, before set_parameter_value dirtifies it
    JuMP.set_start_value.(vars, var_values)
    return nothing
end

# Σℓ + ϕ along a mean trajectory
function _mean_cost(data, fun, sol)
    (; N) = data.dim
    (; x, u, T) = sol
    ts = sol.t
    dt = T / (N - 1)
    par = _trajectory_parameters(data.par, T)
    cost = sum(fun.ℓ_fun(x[:, i], u[:, i], ts[i], x[:, i], dt, par) for i in 1:N-1)
    return cost + fun.ϕ_fun(x[:, end], ts[end], x[:, end], par)
end

#--------------------------------------------
#---------------- DET -----------------------
#--------------------------------------------

function _solve_det!(det::Det, b::JuMPBackend, opts::SolveOptions)
    helper_path = _effective_helper_path(b, det.fun)

    if JuMP.num_variables(det.mod) == 0 || det.helper_path != helper_path
        @info "Create JuMP model for Det"
        _guess_from_solution!(det, opts)
        build_jump_model(det; opts, backend=b, helper_path)
    else
        @info "Update JuMP model for Det"
        _update_det_model!(det, opts)
    end

    model = det.mod
    _check_fixed_constraints(model, det.data)
    _ensure_optimizer!(model, opts, b)
    @info "Optimize JuMP model with $(b.optim) ($(b.linear_solver))"
    JuMP.optimize!(model)
    _record_status!(det, model, opts, "solve!(::Det)")

    xopt = Array(JuMP.value.(model[:x]))
    uopt = Array(JuMP.value.(model[:u]))
    tsopt = Array(JuMP.value.(model[:t]))
    if JuMP.is_solved_and_feasible(model) && opts.save_inifile
        saveload(get_filename(det); xopt, uopt, tsopt)
    end
    det.sol = DetSolution(xopt, uopt, tsopt, det.data.T)
    compute_cost!(det)
    return nothing
end

function _update_det_model!(det::Det, opts::SolveOptions)
    model = det.mod
    if opts.iterative
        _start_from_previous!(model)
    else
        JuMP.set_start_value.(model[:x], det.ini.x)
        JuMP.set_start_value.(model[:u], det.ini.u)
    end
    JuMP.set_parameter_value.(model[:params], get_par_array(det.data.par))
    return nothing
end

"""
    compute_cost!(deter)

`deter.cost = Σℓ + ϕ` along `deter.sol`.
"""
function compute_cost!(det::Det)
    det.cost = _mean_cost(det.data, det.fun, det.sol)
    return nothing
end

#--------------------------------------------
#---------------- SOOC ---------------------
#--------------------------------------------

function _solve_sooc!(sooc::Sooc, b::JuMPBackend, opts::SolveOptions; chol::Bool=false, autoscale::Bool=false)
    helper_path = _effective_helper_path(b, sooc.fun)

    if JuMP.num_variables(sooc.mod) == 0 || sooc.chol != chol || sooc.helper_path != helper_path ||
       get(sooc.mod.ext, :chance_bounds, nothing) != _chance_bounds(sooc.data, b) ||
       sooc.autoscale != autoscale
        @info "Create JuMP model for Sooc"
        _guess_from_solution!(sooc, opts)
        build_jump_model(sooc; opts, backend=b, chol, helper_path, autoscale)
        sooc.mod.ext[:chance_bounds] = _chance_bounds(sooc.data, b)
    else
        @info "Update JuMP model for Sooc"
        _update_sooc_model!(sooc, opts; chol)
    end

    model = sooc.mod
    _check_fixed_constraints(model, sooc.data)
    _ensure_optimizer!(model, opts, b)
    @info "Optimize JuMP model with $(b.optim) ($(b.linear_solver))"
    JuMP.optimize!(model)
    _record_status!(sooc, model, opts, "solve!(::Sooc)")

    xopt = Array(JuMP.value.(model[:x]))
    uopt = Array(JuMP.value.(model[:u]))
    tsopt = Array(JuMP.value.(model[:t]))
    # multiplied by the scale FROZEN at the last build (ones when autoscale is off) before
    # de-Cholesky-ing (`vech(L)` is scaled, then `P = LL'`)
    popt = Array(JuMP.value.(model[:p])) .* sooc.scale_p
    chol && (popt = chol_to_psd(popt)) # the solution stores vech(P), converted from the Cholesky factor

    if JuMP.is_solved_and_feasible(model) && opts.save_inifile
        check_psd(popt) || (popt = fix_psd_cols(popt))
        saveload(get_filename(sooc); xopt, uopt, tsopt, popt)
    end

    sooc.sol = SoocSolution(xopt, uopt, popt, tsopt, sooc.data.T)
    compute_cost!(sooc)
    return nothing
end

function _update_sooc_model!(sooc, opts::SolveOptions; chol)
    model = sooc.mod
    if opts.iterative
        _start_from_previous!(model)
    else
        ini, fun = sooc.ini, sooc.fun
        JuMP.set_start_value.(model[:x], ini.x)
        JuMP.set_start_value.(model[:p],
            (chol ? psd_to_chol(ini.p, sooc.data.par.ϵmin) : ini.p) ./ sooc.scale_p)
        JuMP.set_start_value.(model[:u], ini.u)
        JuMP.set_start_value.(model[:a], sooc.helper_path == :tracing ? ini.a[fun.idxA_var, :] : ini.a)
        JuMP.set_start_value.(model[:g], sooc.helper_path == :tracing ? ini.g[fun.idxG_var, :] : ini.g)
    end
    JuMP.set_parameter_value.(model[:params], get_par_array(sooc.data.par))
    opts.iterative || _set_auxiliary_starts!(sooc.mod, sooc.data.par.ϵmin)
    return nothing
end

"""
    compute_cost!(sooc)

`sooc.cost`: the expected open-loop cost `Σ(ℓ + tr(QP)) + ϕ + tr(Qf P_N)` along
`sooc.sol` (whatever the weight `βsooc` of the optimised objective).
"""
function compute_cost!(sooc::Sooc)
    (; data, sol, fun) = sooc
    (; N, nx) = data.dim
    (; Q_fun, Qf_fun, i_nnzQ, i_nnzQf) = fun
    T = sol.T
    dt = T / (N - 1)
    par = _trajectory_parameters(data.par, T)
    x, u, ts = sol.x, sol.u, sol.t

    cost = _mean_cost(data, fun, sol)
    for i in 1:N-1
        Q = vec2symm(Q_fun(x[:, i], u[:, i], ts[i], x[:, i], dt, par), nx, i_nnzQ)
        cost += tr(Q * vech2symm(sol.p[:, i]))
    end
    Qf = vec2symm(Qf_fun(x[:, end], ts[end], x[:, end], par), nx, i_nnzQf)
    sooc.cost = cost + tr(Qf * vech2symm(sol.p[:, end]))
    return nothing
end

#--------------------------------------------
#---------------- LQG -----------------------
#--------------------------------------------

"""
    solve!(lqg::Lqg; chance_bounds=false)

Solve the discrete-time LQG problem built by `build_lqg`: the backward control
Riccati (`S`, `Sβ`, gain `L`) via `solve_control!`, then the forward Kalman
recursion (`P⁻`, `P⁺`, `K`) via `solve_estimation!`, then the cost.
"""
function solve!(lqg::Lqg; chance_bounds::Bool=false)
    @info "Solving Discrete Time Lqg Problem"
    solve_control!(lqg)
    solve_estimation!(lqg; chance_bounds=chance_bounds)
    compute_cost!(lqg)
    return nothing
end

"""
    solve_control!(lqg) -> nothing

Backward Riccati recursion for the LQ control gains `L` and cost-to-go matrices
`Sβ` (with the `βlqg`-weighted costs, which define `L`) and `S` (cost-to-go of
the true costs under `L`; `S = Sβ` when `βlqg = 1`).
"""
function solve_control!(lqg::Lqg; mixed=nothing)
    N = length(lqg.A)

    @inbounds for t in N-1:-1:1
        At = lqg.A[t]
        Bt = lqg.B[t]
        Rt = lqg.R[t]
        Qtβ = lqg.Qβ[t]
        Qt = lqg.Q[t]
        Lt = lqg.L[t]
        Sβt = lqg.Sβ[t]
        St = lqg.S[t]
        Sβt₊1 = lqg.Sβ[t+1]
        St₊1 = lqg.S[t+1]

        gain = Bt' * Sβt₊1 * At
        isnothing(mixed) || (gain .+= mixed[t]')
        Lt .= (Bt' * Sβt₊1 * Bt + Rt) \ gain
        Vt = At - Bt * Lt

        Sβt .= At' * Sβt₊1 * Vt + Qtβ
        isnothing(mixed) || (Sβt .-= mixed[t] * Lt)
        Sβt .= (Sβt + Sβt') / 2

        St .= Vt' * St₊1 * Vt + Lt' * Rt * Lt + Qt
        isnothing(mixed) || (St .-= 2 .* (mixed[t] * Lt))
        St .= (St + St') / 2
    end

    lqg.L[end] .= lqg.L[end-1]
    return nothing
end

"""
    solve_estimation!(lqg; chance_bounds=false) -> nothing

Forward Kalman recursion for `P⁻`, `P⁺`, and `K`.
Optionally propagates the closed-loop covariance `Σ` of the state estimate when `chance_bounds=true`;
otherwise `Σ` is set to `NaN` (not computed).

Reference: Åström (2006), p. 273.
"""
function solve_estimation!(lqg::Lqg; chance_bounds::Bool=false, maps=nothing, args=nothing)
    N = length(lqg.A)
    chance_bounds && fill!(lqg.Σ[1], 0)

    @inbounds for t in 1:N
        At = lqg.A[t]
        Ct = lqg.C[t]
        Gt = lqg.G[t]
        Ht = lqg.H[t]
        P⁻t = lqg.P⁻[t]
        Kt = lqg.K[t]
        P⁺t = lqg.P⁺[t]

        # The measurement transfers KCP from P to Σ, preserving their sum.
        # Evaluate sensor noise before that transfer and process noise after it.
        Σt = lqg.Σ[t]
        HH = isnothing(maps) ? Ht * Ht' :
            _sensor_covariance(maps, Ht, P⁻t, Σt, args(t)...)
        Kt .= (P⁻t * Ct') / (Ct * P⁻t * Ct' + HH)
        if t == 1
            P⁺t .= P⁻t
        else
            P⁺t .= (I - Kt * Ct) * P⁻t
            P⁺t .= (P⁺t + P⁺t') / 2
            chance_bounds && (Σt .+= Symmetric(Kt * (Ct * P⁻t)))
        end

        if t < N
            P⁻t₊1 = lqg.P⁻[t+1]
            GG = isnothing(maps) ? Gt * Gt' :
                _process_covariance(nothing, maps, Gt, P⁺t, Σt, lqg.L[t], args(t)...)
            P⁻t₊1 .= At * P⁺t * At' + GG
            P⁻t₊1 .= (P⁻t₊1 + P⁻t₊1') / 2
            if chance_bounds
                Vt = At - lqg.B[t] * lqg.L[t]
                lqg.Σ[t+1] .= Symmetric(Vt * Σt * Vt')
            end
        end
    end

    if !chance_bounds
        foreach(M -> fill!(M, NaN), lqg.Σ)   # not computed (also clears a previous solve)
    end

    return nothing
end

"""
    compute_cost!(lqg) -> nothing

`lqg.cost`: the feedback part of the expected cost under the gains `L`, `K`
(evaluated with the true `Q`/`Qf`, using `P⁺` from `solve_estimation!`).
"""
function compute_cost!(lqg::Lqg)
    N = length(lqg.A)
    cost = tr(lqg.Qf * lqg.P⁺[end])
    for t in 1:N-1
        St₊1 = lqg.S[t+1]
        Qt = lqg.Q[t]
        P⁺t = lqg.P⁺[t]
        P⁻t₊1 = lqg.P⁻[t+1]
        Ct₊1 = lqg.C[t+1]
        Ht₊1 = lqg.H[t+1]
        Kt₊1 = lqg.K[t+1]
        cost += tr(Qt * P⁺t) +
                tr(St₊1 * Kt₊1 * (Ct₊1 * P⁻t₊1 * Ct₊1' + Ht₊1 * Ht₊1') * Kt₊1')
    end
    lqg.cost = cost
    return nothing
end

#--------------------------------------------
#---------- SOFFC: bi-level approximation ---
#--------------------------------------------

# Open-loop problem of the bi-level approximation. It has its own ProblemData (same
# dimensions and settings, parameters synchronised with soffc.data at each solve)
# so that the weights βsooc/βlqg never leak into soffc.data. Created on the first
# bi-level solve, with the current SOFFC guess as its (open-loop) guess.
function _bilevel_sooc!(soffc::Soffc)
    if soffc.sooc === nothing
        (; dim) = soffc.data
        TY = eltype(soffc.sol.x)
        soffc.sooc = Sooc{TY}(soffc.problem_name, deepcopy(soffc.data), soffc.fun,
            JuMP.Model(), nothing, SoocSolution(dim; T=soffc.data.T), TY(NaN), false,
            soffc.backend, false, soffc.helper_path, false, ones(TY, dim.nc), (;))
        _sync_bilevel_guess!(soffc)
    end
    # Bi-level solves can leave the outer JuMP model empty. Check the inner
    # model independently and refresh its inputs before constructing a guess.
    inner, outer = soffc.sooc, soffc.data
    inner.data.revision == outer.revision || reset_model!(inner)
    inner.data.bounds = outer.bounds
    inner.data.par = outer.par
    inner.data.T_min, inner.data.T_max = outer.T_min, outer.T_max
    inner.data.revision = outer.revision
    return inner
end

# Open-loop guess of the bi-level SOOC from the current SOFFC guess
_sync_bilevel_guess!(soffc) =
    build_iniguess(soffc.sooc, soffc.ini.x, soffc.ini.u, soffc.ini.t)

_without_save(opts::SolveOptions) = SolveOptions(;
    merge(NamedTuple(f => getfield(opts, f) for f in fieldnames(SolveOptions)), (save_inifile=false,))...)

function _solve_soffc_lambda!(soffc, b, opts, λ; chol, fix_λ, sync_guess::Bool=true)
    sooc = _bilevel_sooc!(soffc)
    sync_guess && !opts.iterative && _sync_bilevel_guess!(soffc)

    βsooc = 1.0 - λ
    βlqg = fix_λ ? 1.0 : λ
    sooc.data.par = update_par(soffc.data.par; βsooc, βlqg)

    # The λ-weighted open-loop solve is not a SOOC solution of the problem: it is
    # never written to the SOOC warm-start file, whatever `save_inifile` says.
    soffc.solved = false
    _solve_sooc!(sooc, b, _without_save(opts); chol)
    is_solved(sooc) || error("Bi-level SOOC solve failed at λ=$λ ($(JuMP.termination_status(sooc.mod))).")
    soffc.lqg = build_lqg(sooc)          # delay-augmented when par.δ > 0
    solve!(soffc.lqg)                     # no chance_bounds on this path (rejected by solve!)

    cost = _mean_cost(sooc.data, sooc.fun, sooc.sol) + soffc.lqg.cost
    isfinite(cost) || error("Non-finite bi-level cost at λ=$λ.")
    _store_bilevel_solution!(soffc, sooc, cost, λ)
    @info "Solved with βsooc=$(βsooc), βlqg=$(βlqg). Total cost for λ=$λ: $cost"
    return cost
end

function _solve_soffc_bilevel!(soffc, b, opts; chol, fix_λ)
    _bilevel_sooc!(soffc)
    opts.iterative || _sync_bilevel_guess!(soffc)
    solve_λ(λ) = _solve_soffc_lambda!(soffc, b, opts, λ; chol, fix_λ, sync_guess=false)

    opt = NLopt.Opt(:LN_BOBYQA, 1)
    opt.lower_bounds = [0.0]
    opt.upper_bounds = [1.0]
    opt.xtol_rel = 1e-6
    opt.xtol_abs = 1e-6
    opt.min_objective = (x, g) -> solve_λ(x[1])

    λ0 = isnan(soffc.λ) ? [0.5] : [soffc.λ]
    (minf, minλ, ret) = NLopt.optimize!(opt, λ0)
    if !isfinite(minf) || !(0 <= minλ[] <= 1) || ret in (:FAILURE, :INVALID_ARGS, :OUT_OF_MEMORY, :FORCED_STOP)
        soffc.solved = false
        error("Bi-level λ search failed with status $ret after $(opt.numevals) evaluations.")
    end
    @info "Best total cost $minf at λ=$minλ after $(opt.numevals) iterations (returned $ret)"

    # Re-solve at the optimal λ so that all solution fields are consistent
    # (NLopt's last evaluation may not coincide with the minimiser).
    @info "Re-solving at optimal bilevel λ=$(minλ[]) to populate solution fields"
    return solve_λ(minλ[])
end

# soffc.sol/cost/λ from the bi-level solution; with delays the LQG is augmented
# and p, s hold its current-state block (σ = nothing: no chance_bounds here).
function _store_bilevel_solution!(soffc, sooc, cost, λ)
    nx = soffc.data.dim.nx
    lqg = soffc.lqg
    blk(M) = M[1:nx, 1:nx]
    popt = mat_to_vech(blk.(lqg.P⁻))
    sopt = mat_to_vech(blk.(lqg.S))
    (; x, u, t, T) = sooc.sol
    soffc.sol = SoffcSolution(copy(x), copy(u), popt, sopt, nothing, copy(t), T)
    soffc.cost = cost
    soffc.solved = sooc.solved && isfinite(cost)
    soffc.λ = λ
    return nothing
end

#--------------------------------------------
#---------------- SOFFC ---------------------
#--------------------------------------------

function _solve_soffc!(soffc, b::JuMPBackend, opts::SolveOptions; chol, autoscale)
    _check_no_delay(soffc.data.par)
    helper_path = _effective_helper_path(b, soffc.fun)

    # chol, chance_bounds, helper_path and autoscale are baked into the model's
    # variables/constraints at build time: changing one demands a rebuild.
    feedback = (soffc.formulation, b.noise_order, b.cross_terms)
    if JuMP.num_variables(soffc.mod) == 0 ||
       get(soffc.mod.ext, :feedback, nothing) != feedback ||
       soffc.chol != chol || get(soffc.mod.ext, :chance_bounds, nothing) != soffc.chance_bounds ||
       soffc.helper_path != helper_path || soffc.autoscale != autoscale
        @info "Create JuMP model for Soffc"
        _guess_from_solution!(soffc, opts)
        build_jump_model(soffc; opts, backend=b, chol, helper_path, autoscale)
        soffc.mod.ext[:feedback] = feedback
        soffc.mod.ext[:chance_bounds] = soffc.chance_bounds
    else
        @info "Update JuMP model for Soffc"
        _update_soffc_model!(soffc, opts; chol)
    end

    model = soffc.mod
    _check_fixed_constraints(model, soffc.data)
    _ensure_optimizer!(model, opts, b)
    @info "Optimize JuMP model with $(b.optim) ($(b.linear_solver))"
    JuMP.optimize!(model)
    _record_status!(soffc, model, opts, "solve!(::Soffc)")

    _extract_soffc_solution!(soffc, model, opts; chol)
    @info "Total cost $(soffc.cost) with direct SOFFC solving"
    return nothing
end

function _update_soffc_model!(soffc, opts::SolveOptions; chol)
    model = soffc.mod
    ϵmin = soffc.data.par.ϵmin
    propagate_Σ = _needs_covariance(soffc)

    if opts.iterative
        _start_from_previous!(model)
    else
        ini, fun = soffc.ini, soffc.fun
        tracing = soffc.helper_path == :tracing
        JuMP.set_start_value.(model[:x], ini.x)
        JuMP.set_start_value.(model[:u], ini.u)
        JuMP.set_start_value.(model[:a], tracing ? ini.a[fun.idxA_var, :] : ini.a)
        JuMP.set_start_value.(model[:b], tracing ? ini.b[fun.idxB_var, :] : ini.b)
        JuMP.set_start_value.(model[:c], tracing ? ini.c[fun.idxC_var, :] : ini.c)
        JuMP.set_start_value.(model[:g], tracing ? ini.g[fun.idxG_var, :] : ini.g)
        JuMP.set_start_value.(model[:h], tracing ? ini.h[fun.idxH_var, :] : ini.h)
        JuMP.set_start_value.(model[:K], ini.K)
        JuMP.set_start_value.(model[:L], ini.L)
        # Divide by the scale frozen at the last build
        propagate_Σ || JuMP.set_start_value.(model[:s], (chol ? psd_to_chol(ini.s, ϵmin) : ini.s) ./ soffc.scale_s)
        JuMP.set_start_value.(model[:p], (chol ? psd_to_chol(ini.p, ϵmin) : ini.p) ./ soffc.scale_p)
        propagate_Σ && !isnothing(ini.σ) && JuMP.set_start_value.(model[:σ],
            (chol ? psd_to_chol(_σ_start(ini.σ), ϵmin) : _σ_start(ini.σ)) ./ soffc.scale_p)
    end

    JuMP.set_parameter_value.(model[:params], get_par_array(soffc.data.par))
    opts.iterative || _set_auxiliary_starts!(soffc.mod, soffc.data.par.ϵmin)
    return nothing
end

function _extract_soffc_solution!(soffc, model, opts::SolveOptions; chol)
    N = soffc.data.dim.N
    propagate_Σ = _needs_covariance(soffc)

    xopt = Array(JuMP.value.(model[:x]))
    uopt = Array(JuMP.value.(model[:u]))
    tsopt = Array(JuMP.value.(model[:t]))
    Lopt = Array(JuMP.value.(model[:L]))
    Kopt = Array(JuMP.value.(model[:K]))

    # Multiply back by the scale frozen at the last build
    function moment(key, scale)
        raw = Array(JuMP.value.(model[key])) .* scale
        return chol ? chol_to_psd(raw) : raw
    end
    popt = moment(:p, soffc.scale_p)
    sopt = propagate_Σ ? nothing : moment(:s, soffc.scale_s)
    σopt = propagate_Σ ? moment(:σ, soffc.scale_p) : nothing
    if soffc.solved && propagate_Σ && !chol && !(check_psd(popt) && check_psd(σopt))
        soffc.solved = false
        @warn "Invalid covariance in the last iterate. Try chol=true."
    end

    if soffc.solved && opts.save_inifile
        isnothing(sopt) || check_psd(sopt) || (sopt = fix_psd_cols(sopt))
        check_psd(popt) || (popt = fix_psd_cols(popt))
        σsave = isnothing(σopt) ? zeros(size(popt)) : (check_psd(σopt) ? σopt : fix_psd_cols(σopt))
        saveload(get_filename(soffc); xopt, uopt, tsopt,
            Kopt, Lopt, sopt, popt, σopt=σsave, isSoffc=true)
    end

    soffc.sol = SoffcSolution(xopt, uopt, popt, sopt, σopt, tsopt, soffc.data.T, Lopt)

    # The complete model's LQG quantities (delay-free, sized nx)
    soffc.lqg = build_lqg(soffc.data, soffc.fun, xopt, uopt, tsopt; δ=0.0)
    for i in 1:N
        soffc.lqg.L[i] .= Array(JuMP.value.(model[:L][:, :, i]))
        soffc.lqg.K[i] .= Array(JuMP.value.(model[:K][:, :, i]))
        soffc.lqg.S[i] .= propagate_Σ ? NaN : JuMP.value.(model[:S][i])
        soffc.lqg.P⁻[i] .= Array(JuMP.value.(model[:P][i]))
        soffc.lqg.P⁺[i] .= Array(JuMP.value.(model[:P⁺][i]))
        propagate_Σ && (soffc.lqg.Σ[i] .= Array(JuMP.value.(model[:Σ⁺][i])))
    end

    soffc.cost = JuMP.objective_value(model)
    soffc.λ = NaN
    return nothing
end
