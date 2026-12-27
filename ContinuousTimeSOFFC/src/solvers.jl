#--------------------------------------------
#---------------- Solve! --------------------
#--------------------------------------------

"""
    solve!(det::Det, backend=det.backend; kwargs...)
    solve!(sooc::Sooc, backend=sooc.backend; kwargs...)
    solve!(soffc::Soffc, backend=soffc.backend; kwargs...)

Solve the NLP and store the result in `x.sol` (and, for a `Soffc`, in
`soffc.lqg`) and `x.cost`:

| Problem | Solution | Cost |
|---------|----------|------|
| `Det`   | `det.sol.x`, `det.sol.u` | `∫ℓ + ϕ` |
| `Sooc` | `sooc.sol.x`, `sooc.sol.u`, `sooc.sol.p` (open-loop covariance, vech) | `∫(ℓ + tr(QP)) + ϕ + tr(Qf P_N)` |
| `Soffc` | `soffc.sol.x`, `u`, `p`, `s` (and `σ` with chance bounds or Exa’s covariance formulation); as matrices, with the gains `K`, `L`, in `soffc.lqg` | expected cost of the SOFFC solution |

All solutions also hold the node times `t` and the horizon `T`. The first call
builds the NLP model; later calls reuse it (warm-start update) unless a
structural option changed. Exa chance solves rebuild the event constraints on each call.

Every keyword has a fixed default: nothing is remembered from a previous call.
Reuse options by splatting a NamedTuple, `solve!(soffc; opts...)`.

# Where each option lives

| Home | Options |
|------|---------|
| `build_det`/`build_sooc`/`build_soffc` (the problem) | `problem_name` |
| backend (how it is modelled/solved) | `JuMPBackend(; optim, linear_solver, helper_path, discretization, chance_bounds, kwargs)`, `ExaBackend(; method, gain_policy, linear_solver, device, eval_on, eltype, formulation, noise_order, cross_terms, chance_bounds, chance_path, path_probability, chance_terminal, terminal_probability, kwargs)` |
| `solve!` keywords (this call) | everything below |

The `solve!` options are generic: each backend translates them for its solver
(e.g. `mu_adaptive = true` is Ipopt's `mu_strategy = "adaptive"` and MadNLP's
`QualityFunctionUpdate` barrier). Solver-specific settings that have no generic
option go, verbatim, in the backend's `kwargs` (applied last, so they win).

# Backend

The optional positional `backend` defaults to `x.backend`, i.e. the backend given
to `build_*(ocp, fun, backend)` (default `JuMPBackend()`); passing one
replaces `x.backend`, e.g. `solve!(soffc, JuMPBackend(soffc.backend; optim=:madnlp))`.
A change of `optim`/`linear_solver`/`kwargs` (or of the options below)
re-attaches the optimizer without rebuilding the model; a change of
`helper_path` or `chance_bounds` rebuilds it; a change of `discretization`
(including a switch to `ExaBackend`, which also supports reduced KKT on `:implicit_midpoint`)
re-grids the problem: the current solution, or else the current guess, is
interpolated onto the new grid.

# Keyword arguments (all problems and backends)

| Keyword | Default | Description |
|---------|---------|-------------|
| `init` | `nothing` | Starting point of this solve: `nothing` = the current guess `x.ini` as it is, or on a first solve the default control guess (random within `umin`/`umax` when both are finite, else `0`; for a `Soffc`, completed by an LQG solve); `:file` = the saved solution of this problem (`iniguess/*.jld2`, see `save_inifile`; for a `Soffc`, else its SOOC/Det file completed by an LQG solve); a previous solution (`det.sol`, `sooc.sol`, `soffc.sol`) or a control guess (scalar, `(u0, uf)`, vector, matrix), as `build_iniguess(x, init)` (for a `Soffc`, completed by an LQG solve). Ignored by `iterative = true` once `x` has a solution |
| `tol` | `nothing` | JuMP uses `1e-6`. Exa uses `1e-4` for Float32. For Float64 it uses `1e-8` for reduced KKT and chance solves, and `1e-6` for other full KKT solves. |
| `max_iter` | `500` | Maximum iterations per solve, or per inner solve with Exa chance constraints. |
| `print_iter` | `true` | Print solver iterations |
| `warm_start` | `false` | Solver warm start (small barrier and bound push): the guess is already close to optimal |
| `mu_adaptive` | `false` | Adaptive (instead of monotone) barrier-parameter strategy |
| `nlp_scaling` | `false` | Gradient-based NLP scaling in the solver |
| `hessian_approx` | `false` | L-BFGS instead of the exact Hessian (JuMP only) |
| `iterative` | `false` | Start from the previous solution of this object (when it has one; otherwise from `init`) |
| `save_inifile` | `false` | Save the solution as a warm-start file |

For `Sooc` and `Soffc` also `chol = false` (parameterise covariances via their
Cholesky factor, JuMP only) and `autoscale = false`: rescale the covariance
decision variables to O(1), and divide their flow rows and boundary pins by the
same scales, so that each residual is relative to the size of its entry (a pure
reparametrisation, exact with power-of-two scales, as in `ExaBackend`); `false`
or `true` for `Sooc`, `false`, `true`, `:P`, `:S` for `Soffc`.

`ExaBackend` defaults to `autoscale=:auto`. New backends select implicit Euler
for ordinary solves and implicit midpoint for chance constraints. For all three models,
`ExaBackend(method=:reduced_kkt)` uses implicit midpoint and computes the
moments inside the oracle. Both methods need a fixed initial state and
exclude `chol`. SOFFC supports state chance constraints with fixed or free final time.
For the same unconstrained cost-to-go problem, the full KKT backward Riccati
equation evaluates the flow one node later than the JuMP scheme. Expect O(dt)
differences in the SOFFC results.
"""
function solve!(det::Det, backend::AbstractBackend=det.backend; init=nothing, kwargs...)
    opts = SolveOptions(; kwargs...)
    _prepare!(det, backend, init, opts)
    @info "Solving Continuous Time Det Problem ($(nameof(typeof(backend))))"
    _solve_det!(det, backend, opts)
end

function solve!(sooc::Sooc, backend::AbstractBackend=sooc.backend;
    init=nothing, chol::Bool=false, autoscale::Union{Bool,Symbol}=_default_autoscale(backend), kwargs...)
    opts = SolveOptions(; kwargs...)
    _prepare!(sooc, backend, init, opts)
    @info "Solving Continuous Time Sooc Problem ($(nameof(typeof(backend))))"
    _solve_sooc!(sooc, backend, opts; chol, autoscale)
end

function solve!(soffc::Soffc, backend::AbstractBackend=soffc.backend;
    init=nothing, chol::Bool=false, autoscale::Union{Bool,Symbol}=_default_autoscale(backend), kwargs...)
    opts = SolveOptions(; kwargs...)
    soffc.chance = nothing
    soffc.chance_bounds = _chance_bounds(backend)
    _prepare!(soffc, backend, init, opts)
    @info "Solving Continuous Time Soffc Problem ($(nameof(typeof(backend))))"
    _solve_soffc!(soffc, backend, opts; chol, autoscale)
end

# Backend, grid and starting point of a solve: record the backend, re-grid the
# problem if the backend solves on another discretization, then apply `init`
# (unless `iterative` restarts from an existing solution). A problem without a
# guess yet (first solve!, `init = nothing` or no saved file) gets the default one.
function _prepare!(prob, backend::AbstractBackend, init, opts::SolveOptions)
    prob.solved = false   # until this solve! converges (see is_solved)
    prob.exa_stats = nothing
    # Even on the same grid, only the last backend holds the current iterate.
    typeof(prob.backend) === typeof(backend) || reset_model!(prob)
    prob.backend = backend
    _regrid!(prob, _discretization(backend))
    if opts.iterative && !isnan(prob.cost)
        init === nothing ||
            @info "iterative = true: starting from the previous solution (init = $(init isa Symbol ? repr(init) : nameof(typeof(init))) ignored)."
    elseif init === :file
        update_iniguess(prob)
    elseif init isa Symbol
        error("solve!: unknown init = $(repr(init)) (expected nothing, :file, a solution or a control guess).")
    elseif init !== nothing
        build_iniguess(prob, init)
    end
    _has_iniguess(prob) || build_iniguess(prob, _default_uguess(prob.ocp))
    return nothing
end

# `iterative = true` restarts from the previous solution. When the model has to be
# rebuilt (a structural option changed), that solution — not
# the older `prob.ini` — is the guess the new model is built from.
function _guess_from_solution!(prob, opts::SolveOptions)
    opts.iterative && !isnan(prob.cost) && build_iniguess(prob, prob.sol)
    return nothing
end

# Record whether the solve converged (see `is_solved`). With print_iter = false the
# solver prints nothing: also report an unsuccessful solve.
function _record_status!(prob, model::JuMP.Model, opts::SolveOptions, name::AbstractString)
    prob.solved = JuMP.is_solved_and_feasible(model)
    opts.print_iter || prob.solved ||
        @warn "$name: the solver stopped with $(JuMP.termination_status(model)) " *
              "(primal status $(JuMP.primal_status(model))); the stored solution is its last iterate."
    return nothing
end

"""
    is_solved(det | sooc | soffc) -> Bool

Whether the last `solve!` of the problem converged to a locally optimal, feasible
point. `false` before the first `solve!` and after a solve that stopped early
(`ITERATION_LIMIT`, `LOCALLY_INFEASIBLE`, an error, …): `sol` and `cost` then hold
the solver's last iterate, which should not be used as a solution.

`JuMPBackend`: `JuMP.is_solved_and_feasible` of the model (`LOCALLY_SOLVED`;
Ipopt's/MadNLP's "acceptable" level counts as not solved); `ExaBackend`: status `SOLVE_SUCCEEDED`.
With Exa chance constraints the overall solve must converge, including any outer iterations.
It refers to the solution stored in `sol`: a later `set_par!` does not change it.

```julia
solve!(soffc_prob; init=det_prob.sol)
is_solved(soffc_prob) || error("SOFFC did not converge")
```
"""
is_solved(prob::Union{Det,Sooc,Soffc}) = prob.solved

# Whether `prob` has an initial guess (none from build_* until the first solve!)
_has_iniguess(prob) = prob.ini !== nothing

# Warm start from the previous solution of the model (all variables but the parameters)
function _start_from_previous!(model)
    @info "Set previous solution as initial guess"
    vars = filter(v -> !startswith(JuMP.name(v), "params"), JuMP.all_variables(model))
    var_values = JuMP.value.(vars)  # read while model is clean, before set_parameter_value dirtifies it
    JuMP.set_start_value.(vars, var_values)
    return nothing
end

"""
    _regrid!(prob, discretization) -> Bool

Move `prob` onto the grid of `discretization` if it was built on another one:
new collocation data and containers, the current solution (or else the current
guess) interpolated onto the new grid as the guess, and the NLP model dropped so
that the next solve rebuilds it. Returns whether it re-gridded.
"""
function _regrid!(prob, disc::Symbol)
    prob.discretization == disc && return false
    old_sol = isnan(prob.cost) ? nothing : prob.sol
    old_ini = prob.ini
    # silent on a first solve (nothing to carry over), e.g. build_soffc + solve!(soffc, backend)
    (old_sol !== nothing || old_ini !== nothing) &&
        @info "Discretization :$(prob.discretization) → :$disc: re-gridding the problem."
    colloc, sol = _grid_containers(prob.ocp, disc, typeof(prob.sol).name.wrapper)
    prob.discretization, prob.colloc, prob.ini, prob.sol = disc, colloc, nothing, sol
    prob.cost = NaN
    JuMP.empty!(prob.mod)
    prob.engine = nothing
    # the solution (with its covariances) if there is one, else the current guess
    # (none yet: left to _prepare!)
    if old_sol !== nothing
        build_iniguess(prob, old_sol)
    elseif prob isa Sooc && old_ini !== nothing
        build_iniguess(prob, old_ini.x, old_ini.u, old_ini.t; popt=old_ini.p)
    elseif old_ini !== nothing
        build_iniguess(prob, old_ini.x, old_ini.u, old_ini.t)
    end
    return true
end

# Fallbacks for a backend whose package extension is not loaded (e.g.
# `ExaBackend` without `using ContinuousTimeSOFFCExa`); see `_backend_not_loaded`.
_solve_det!(::Det, backend::AbstractBackend, opts; kwargs...) = _backend_not_loaded(backend)
_solve_sooc!(::Sooc, backend::AbstractBackend, opts; kwargs...) = _backend_not_loaded(backend)
_solve_soffc!(soffc, backend::AbstractBackend, opts; kwargs...) = _backend_not_loaded(backend)

# Node values of the model's x, u, t on the solver grid. For Gauss-Legendre the mesh
# ends are not collocation points: u there is pinned and unused, so it is replaced by
# the interpolation of u at the collocation points.
function _extract_xut_nodes(prob, model)
    xopt = Array(JuMP.value.(model[:x]))
    uopt = Array(JuMP.value.(model[:u]))
    tsopt = Array(JuMP.value.(model[:t]))
    if prob.discretization == :gausslegendre
        (; Nnodes, Nmeshes) = prob.colloc
        prune(v) = prune_colloc_array(v, k -> (k - 1) * (Nnodes + 1) + 1, Nmeshes)   # drop the mesh ends
        uopt = interp(prune(tsopt), prune(uopt), tsopt)
    end
    return xopt, uopt, tsopt
end

_solved_T(prob, model) = free_time(prob.ocp) ? JuMP.value(model[:T_var]) : prob.ocp.T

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
    _ensure_optimizer!(model, opts, b)
    @info "Optimize JuMP model with $(b.optim) ($(b.linear_solver))"
    JuMP.optimize!(model)
    _record_status!(det, model, opts, "solve!(::Det)")

    xopt, uopt, tsopt = _extract_xut_nodes(det, model)
    if JuMP.is_solved_and_feasible(model) && opts.save_inifile
        saveload(get_filename(det); xopt, uopt, tsopt)
    end
    det.sol = DetSolution(xopt, uopt, tsopt, _solved_T(det, model))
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
        det.helper_path == :oracle && _set_oracle_start!(det)
    end
    JuMP.set_parameter_value.(model[:params], get_par_array(det.ocp.par))
    free_time(det.ocp) && JuMP.set_start_value(model[:T_var], isnan(det.cost) ? det.ocp.T : det.sol.T)
    return nothing
end

# The node table interpolates controls and omits interior moment samples.
# Recompute the objective from the native midpoint trajectory in physical time.
function _midpoint_cost!(cfg::Union{Det,Sooc})
    (; ocp, sol, fun) = cfg
    (; x, T, nlp) = sol
    isnothing(nlp) && throw(ArgumentError("Midpoint cost requires the native trajectory in sol.nlp"))
    (; ref) = ocp.set
    nx = ocp.dim.nx
    par = get_par_array(ocp.par)
    h = T / length(nlp.u.t)
    cost = 0.0
    for (i, t) in enumerate(nlp.u.t)
        xm = (x[:, i] + x[:, i+1]) / 2
        u = nlp.u.values[:, i]
        xr = _xr(fun, ref, xm, t, T)
        cost += h * fun.ℓ_fun(xm, u, t, xr, par)
        if cfg isa Sooc
            # Q is frozen for the interval. Integrate P on its finer grid.
            Q = vec2symm(fun.Q_fun(xm, u, t, xr, par), nx, fun.i_nnzQ)
            lo, hi = nlp.nodes[i], nlp.nodes[i+1]
            dt = h / (hi - lo)
            P = nlp.P.values
            for j in lo:hi-1
                pm = (P[:, j] + P[:, j+1]) / 2
                cost += dt * dot(Q, vech2symm(pm))
            end
        end
    end
    xf = x[:, end]
    xr = _xr(fun, ref, xf, T, T)
    cost += fun.ϕ_fun(xf, T, xr, par)
    if cfg isa Sooc
        Qf = vec2symm(fun.Qf_fun(xf, T, xr, par), nx, fun.i_nnzQf)
        cost += dot(Qf, vech2symm(nlp.P.values[:, end]))
    end
    cfg.cost = cost
    return nothing
end

"""
    compute_cost!(det)

`det.cost = ∫ℓ + ϕ` along `det.sol` (quadrature matching the discretization).
"""
function compute_cost!(det::Det)
    det.discretization === :implicit_midpoint && return _midpoint_cost!(det)
    (; ocp, sol, fun) = det
    (; ref) = ocp.set
    (; ℓ_fun, ϕ_fun) = fun
    x, u, ts, T = sol.x, sol.u, sol.t, sol.T
    xᵣ = _xr_traj(fun, ref, x, ts, T)
    par = get_par_array(ocp.par)
    ℓ_vec = [ℓ_fun(x[:, i], u[:, i], ts[i], xᵣ[:, i], par) for i in eachindex(ts)]
    det.cost = integrate_cost(ℓ_vec, ts, det.discretization, det.colloc) +
               ϕ_fun(x[:, end], ts[end], xᵣ[:, end], par)
    return nothing
end

#--------------------------------------------
#---------------- SOOC ---------------------
#--------------------------------------------

function _solve_sooc!(sooc::Sooc, b::JuMPBackend, opts::SolveOptions; chol::Bool=false, autoscale::Bool=false)
    helper_path = _effective_helper_path(b, sooc.fun)

    if JuMP.num_variables(sooc.mod) == 0 ||
       sooc.chol != chol ||
       sooc.helper_path != helper_path ||
       sooc.autoscale != autoscale
        @info "Create JuMP model for Sooc"
        _guess_from_solution!(sooc, opts)
        build_jump_model(sooc; opts, backend=b, chol, helper_path, autoscale)
        sooc.chol = chol
    else
        @info "Update JuMP model for Sooc"
        _update_sooc_model!(sooc, opts; chol=chol)
    end

    model = sooc.mod
    _ensure_optimizer!(model, opts, b)
    @info "Optimize JuMP model with $(b.optim) ($(b.linear_solver))"
    JuMP.optimize!(model)
    _record_status!(sooc, model, opts, "solve!(::Sooc)")

    xopt, uopt, tsopt = _extract_xut_nodes(sooc, model)
    # multiplied by the scale FROZEN at the last build (ones when autoscale is off) before
    # de-Cholesky-ing (`vech(L)` is scaled, then `P = LL'`)
    popt = Array(JuMP.value.(model[:p])) .* sooc.scale_p
    chol && (popt = chol_to_psd(popt)) # the solution stores vech(P), converted from the Cholesky factor

    if JuMP.is_solved_and_feasible(model) && opts.save_inifile
        check_psd(popt) || (popt = fix_psd_cols(popt))
        saveload(get_filename(sooc); xopt, uopt, tsopt, popt)
    end

    sooc.sol = SoocSolution(xopt, uopt, popt, tsopt, _solved_T(sooc, model))
    compute_cost!(sooc)
    return nothing
end

# --------------- private helpers for Sooc ---------------

function _update_sooc_model!(sooc, opts::SolveOptions; chol)
    (; mod, ini, fun) = sooc
    if opts.iterative
        _start_from_previous!(mod)
    else
        JuMP.set_start_value.(mod[:x], ini.x)
        JuMP.set_start_value.(mod[:p], (chol ? psd_to_chol(ini.p, sooc.ocp.par.ϵmin) : ini.p) ./ sooc.scale_p)
        JuMP.set_start_value.(mod[:u], ini.u)
        _set_helper_start!(mod, fun, ini, sooc.helper_path == :tracing)
        sooc.helper_path == :oracle && _set_oracle_start!(sooc)
    end
    JuMP.set_parameter_value.(mod[:params], get_par_array(sooc.ocp.par))
    if free_time(sooc.ocp)
        T_prev = isnan(sooc.cost) ? sooc.ocp.T : sooc.sol.T
        JuMP.set_start_value(mod[:T_var], T_prev)
    end
    return nothing
end

"""
    compute_cost!(sooc)

`sooc.cost = ∫(ℓ + tr(QP)) + ϕ + tr(Qf P_N)` along `sooc.sol` (quadrature
matching the discretization).
"""
function compute_cost!(sooc::Sooc)
    sooc.discretization === :implicit_midpoint && return _midpoint_cost!(sooc)
    (; ocp, sol, fun) = sooc
    (; ref) = ocp.set
    (; nx) = ocp.dim
    (; ℓ_fun, ϕ_fun, Q_fun, Qf_fun, i_nnzQ, i_nnzQf) = fun

    x, u, pc, ts, T = sol.x, sol.u, sol.p, sol.t, sol.T
    xᵣ = _xr_traj(fun, ref, x, ts, T)
    par = get_par_array(ocp.par)

    integrand = [ℓ_fun(x[:, i], u[:, i], ts[i], xᵣ[:, i], par) +
                 tr(vec2symm(Q_fun(x[:, i], u[:, i], ts[i], xᵣ[:, i], par), nx, i_nnzQ) *
                    vech2symm(pc[:, i])) for i in eachindex(ts)]
    running = integrate_cost(integrand, ts, sooc.discretization, sooc.colloc)

    Pf = vech2symm(pc[:, end])
    Qf = vec2symm(Qf_fun(x[:, end], ts[end], xᵣ[:, end], par), nx, i_nnzQf)
    ϕ = ϕ_fun(x[:, end], ts[end], xᵣ[:, end], par)

    sooc.cost = running + ϕ + tr(Qf * Pf)
    return nothing
end

#--------------------------------------------
#---------------- LQG -----------------------
#--------------------------------------------

"""
    solve!(lqg::Lqg; lqg_method=:ode_exact, chance_bounds=false, colloc=nothing)

Solve the continuous-time LQG problem built by `build_lqg`: the control Riccati
equation for `S` (gain `L = R⁻¹B'S`), the estimation Riccati equation for `P`
(Kalman gain `K = PC'(HHᵀ)⁻¹`) and, with chance bounds, the state-estimate
covariance `Σ`.

# Keyword arguments
- `lqg_method`: LQG sub-problem solver:
  - `:ode_exact` (default): Solves scheme-exact discrete Riccati and Lyapunov equations matching the NLP discretization scheme (`:euler`, `:trapz`, `:euler_implicit`, or orthogonal collocation) using the Newton-Sylvester solver.
  - `:ode`: Solves continuous differential Riccati equations using `Rodas5P` from OrdinaryDiffEqRosenbrock.jl.
- `chance_bounds`: When `true` or `:state`/`:control`, propagates the closed-loop covariance `Σ` of the state estimate; otherwise `Σ` is `NaN` (not computed).
- `colloc`: Optional `OrthogonalCollocation` configuration for collocation discretizations.
"""
function solve!(lqg::Lqg; lqg_method::Symbol=:ode_exact, chance_bounds::Union{Bool,Symbol}=false,
    colloc::Union{Nothing,OrthogonalCollocation}=nothing)
    @info "Solving Continuous Time Lqg Problem"
    if lqg_method == :ode_exact
        solve_estimation_and_control_exact!(lqg, colloc; chance_bounds=chance_bounds)
    elseif lqg_method == :ode
        solve_estimation_and_control_ode!(lqg; chance_bounds=chance_bounds)
    else
        error("lqg_method must be :ode_exact or :ode")
    end
    compute_cost!(lqg; colloc)
end


function _check_lqg_integration(sol, name)
    SciMLBase.successful_retcode(sol) ||
        error("$name integration failed at t=$(last(sol.t)) with status $(sol.retcode).")
end

function solve_estimation_and_control_ode!(lqg::Lqg; chance_bounds::Union{Bool,Symbol}=false)
    cb = chance_bounds
    (; tspan, A, B, G, C, H, Q, R, P0, S, P, Σ, K, L, Qf) = lqg

    nx = size(A[1], 1)
    nu = size(B[1], 2)
    ny = size(C[1], 1)
    nn = size(H[1], 2)
    nw = size(G[1], 2)

    itp = :cubicspline
    mat_itp(mats, rows, cols) =
        let
            data = reduce(hcat, [vec(mats[i]) for i in eachindex(tspan)])
            itps = create_interp(tspan, data; type=itp)
            t -> reshape(get_interp(itps, t), rows, cols)
        end
    sym_itp(mats) =
        let
            data = reduce(hcat, [vech(mats[i]) for i in eachindex(tspan)])
            itps = create_interp(tspan, data; type=itp)
            t -> vech2symm(get_interp(itps, t))
        end

    A_itp = mat_itp(A, nx, nx)
    B_itp = mat_itp(B, nx, nu)
    G_itp = mat_itp(G, nx, nw)
    C_itp = mat_itp(C, ny, nx)
    H_itp = mat_itp(H, ny, nn)
    Q_itp = sym_itp(Q)
    R_itp = sym_itp(R)

    A, B, G, C, H, Q, R = A_itp, B_itp, G_itp, C_itp, H_itp, Q_itp, R_itp

    # Riccati RHS functions
    function control_dre!(ṡ, s_vec, p, t)
        Aₜ, Bₜ, Rₜ, Qₜ = p.A(t), p.B(t), p.R(t), p.Q(t)
        Sₜ = vech2symm(s_vec)
        ṡ .= -vech(Aₜ' * Sₜ + Sₜ * Aₜ - Sₜ * Bₜ * (Rₜ \ (Bₜ' * Sₜ)) + Qₜ)
    end

    function estimate_dre!(ṗ, p_vec, p, t)
        Aₜ, Gₜ, Cₜ, Hₜ = p.A(t), p.G(t), p.C(t), p.H(t)
        Pₜ = vech2symm(p_vec)
        ṗ .= vech(Aₜ * Pₜ + Pₜ * Aₜ' - Pₜ * Cₜ' / (Hₜ * Hₜ') * Cₜ * Pₜ + Gₜ * Gₜ')
    end

    function estimate_dre_Σ!(σ̇, σ_vec, p, t)
        Aₜ, Bₜ, Cₜ, Hₜ, Pₜ, Lₜ = p.A(t), p.B(t), p.C(t), p.H(t), p.P(t), p.L(t)
        Σₜ = vech2symm(σ_vec)
        V = Aₜ - Bₜ * Lₜ
        Σ̃ = Pₜ * Cₜ' / (Hₜ * Hₜ') * Cₜ * Pₜ
        σ̇ .= vech(V * Σₜ + Σₜ * V' + Σ̃)
    end

    alg = ODER.Rodas5P()
    kw = (reltol=1e-6, abstol=1e-8, adaptive=true)
    t0, tf = tspan[1], tspan[end]
    dt = mean(diff(lqg.tspan))
    @info "Using robust scheme for Lqg ODEs"

    s_sol = SciMLBase.solve(SciMLBase.ODEProblem(control_dre!, vech(Qf), (tf, t0), (A=A, B=B, R=R, Q=Q)), alg; dt, kw...)
    _check_lqg_integration(s_sol, "Control Riccati")
    S_sol = t -> vech2symm(t >= tf ? s_sol(tf) : s_sol(t))
    L_fun(t) = R(t) \ (B(t)' * S_sol(t))

    p_sol = SciMLBase.solve(SciMLBase.ODEProblem(estimate_dre!, vech(P0), (t0, tf), (A=A, G=G, C=C, H=H)), alg; dt, kw...)
    _check_lqg_integration(p_sol, "Estimation Riccati")
    P_sol = t -> vech2symm(t >= tf ? p_sol(tf) : p_sol(t))
    K_fun(t) = P_sol(t) * C(t)' / (H(t) * H(t)')

    if _chance_any(cb)
        σ_sol = SciMLBase.solve(SciMLBase.ODEProblem(estimate_dre_Σ!, zeros(size(vech(P0))), (t0, tf),
                (A=A, B=B, C=C, H=H, P=P_sol, L=L_fun)), alg; dt, kw...)
        _check_lqg_integration(σ_sol, "Estimate covariance")
        Σ_sol = t -> vech2symm(t >= tf ? σ_sol(tf) : σ_sol(t))
    end

    for (i, t) in pairs(tspan)
        S[i] .= S_sol(t)
        P[i] .= P_sol(t)
        K[i] .= K_fun(t)
        L[i] .= L_fun(t)
        _chance_any(cb) ? (Σ[i] .= Σ_sol(t)) : fill!(Σ[i], NaN)   # NaN: not computed
    end

    return nothing
end

function compute_cost!(lqg::Lqg; colloc::Union{Nothing,OrthogonalCollocation}=nothing)
    (; tspan, S, P, Q, C, H, Qf) = lqg

    integrand = [tr(Q[i] * P[i]) + tr(P[i] * C[i]' / (H[i] * H[i]') * C[i] * P[i] * S[i]) for i in eachindex(tspan)]

    lqg.cost = tr(Qf * P[end]) + integrate_cost(integrand, tspan, lqg.discretization, colloc)

    return nothing
end

#--------------------------------------------
#---------------- SOFFC ---------------------
#--------------------------------------------

function _solve_soffc!(soffc, b::JuMPBackend, opts::SolveOptions; chol, autoscale)
    helper_path = _effective_helper_path(b, soffc.fun)

    # `chol`, `helper_path`, `autoscale` and the chance bounds are baked into the model's variables,
    # bounds and expressions at build time (see `build_jump_model`), so changing
    # any of them demands a rebuild; otherwise it would silently no-op on a re-solve.
    if JuMP.num_variables(soffc.mod) == 0 ||
       soffc.chol != chol ||
       soffc.helper_path != helper_path ||
       soffc.autoscale != autoscale ||
       get(soffc.mod.ext, :chance_bounds, nothing) != soffc.chance_bounds
        @info "Create JuMP model for Soffc"
        _guess_from_solution!(soffc, opts)
        build_jump_model(soffc; opts, backend=b, chol, helper_path, autoscale)
        soffc.mod.ext[:chance_bounds] = soffc.chance_bounds
    else
        @info "Update JuMP model for Soffc"
        _update_soffc_model!(soffc, opts; chol)
    end

    model = soffc.mod
    _ensure_optimizer!(model, opts, b)
    @info "Optimize JuMP model with $(b.optim) ($(b.linear_solver))"
    JuMP.optimize!(model)
    _record_status!(soffc, model, opts, "solve!(::Soffc)")

    _extract_soffc_solution!(soffc, model, opts; chol)

    @info "Total cost $(soffc.cost) with direct SOFFC solving"
end

function _update_soffc_model!(soffc, opts::SolveOptions; chol)
    (; mod, ini, fun, ocp) = soffc
    ϵmin = ocp.par.ϵmin
    par_array = get_par_array(ocp.par)
    if opts.iterative
        _start_from_previous!(mod)
    else
        JuMP.set_start_value.(mod[:x], ini.x)
        JuMP.set_start_value.(mod[:u], ini.u)
        _set_helper_start!(mod, fun, ini, soffc.helper_path == :tracing)
        # Divide by the scale FROZEN at the last build (`soffc.scale_p`/
        # `scale_s`, ones when autoscale is off) — never recomputed here, or
        # this would drift from what the live model's bounds/expressions
        # actually use the moment the guess changes.
        to_var(v) = chol ? psd_to_chol(v, ϵmin) : v
        JuMP.set_start_value.(mod[:s], to_var(ini.s) ./ soffc.scale_s)
        JuMP.set_start_value.(mod[:p], to_var(ini.p) ./ soffc.scale_p)
        _chance_any(soffc.chance_bounds) && !isnothing(ini.σ) && JuMP.set_start_value.(mod[:σ], to_var(_σ_start(ini.σ)) ./ soffc.scale_p)
        _set_lifted_inverse_start!(mod, fun, ini, ocp.T, ocp.set.ref, par_array, ocp.dim)
        soffc.helper_path == :oracle && _set_oracle_start!(soffc)
    end
    JuMP.set_parameter_value.(mod[:params], par_array)
    if free_time(soffc.ocp)
        T_prev = isnan(soffc.cost) ? soffc.ocp.T : soffc.sol.T
        JuMP.set_start_value(mod[:T_var], T_prev)
    end
    return nothing
end

function _extract_soffc_solution!(soffc, model, opts::SolveOptions; chol)
    chance_bounds = soffc.chance_bounds
    xopt, uopt, tsopt = _extract_xut_nodes(soffc, model)

    # Extract and optionally de-Cholesky the Riccati matrices. Multiply back
    # by the scale FROZEN at the last build (ones when autoscale is off)
    # BEFORE de-Cholesky-ing, matching the order the scale was applied at
    # build time (`vech(L)` is scaled, then `P = LL'` — never the reverse).
    s_raw = Array(JuMP.value.(model[:s])) .* soffc.scale_s
    p_raw = Array(JuMP.value.(model[:p])) .* soffc.scale_p
    sopt = chol ? chol_to_psd(s_raw) : s_raw
    popt = chol ? chol_to_psd(p_raw) : p_raw

    σopt = if _chance_any(chance_bounds)
        σ_raw = Array(JuMP.value.(model[:σ])) .* soffc.scale_p
        chol ? chol_to_psd(σ_raw) : σ_raw
    else
        nothing
    end

    T_val = free_time(soffc.ocp) ? JuMP.value(model[:T_var]) : soffc.ocp.T
    _store_soffc_solution!(soffc, xopt, uopt, tsopt, T_val, sopt, popt, σopt;
        save=JuMP.is_solved_and_feasible(model) && opts.save_inifile)

    soffc.cost = JuMP.objective_value(model)
end

"""
    _store_soffc_solution!(soffc, xopt, uopt, t, T, sopt, popt, σopt; save)

Write a solved SOFFC trajectory into `soffc.sol` and `soffc.lqg` (backend-agnostic):
`xopt`/`uopt` are stored as the solution, the system matrices re-evaluated along them
and the gains `L`, `K` recovered from `sopt`, `popt` (vech-by-node matrices, like
`σopt`) by `_soffc_gains`. With `save`, the solution is also written to the
warm-start file (non-PSD columns of `sopt`, `popt`, `σopt` repaired first).
`gains = (L, K)` stores backend-provided node gains. Pass `nothing` for `σopt`
when the backend has no estimate covariance to store.
"""
function _store_soffc_solution!(soffc, xopt, uopt, tsopt, T_val, sopt, popt, σopt; save::Bool,
    gains=nothing, nlp=nothing)
    (; ocp, fun) = soffc
    Lopt, Kopt = gains !== nothing ? gains :
                 _soffc_gains(fun, xopt, uopt, tsopt, T_val, sopt, popt, get_par_array(ocp.par),
                     ocp.dim, ocp.set.ref)
    if save
        check_psd(sopt) || (sopt = fix_psd_cols(sopt))
        check_psd(popt) || (popt = fix_psd_cols(popt))
        σsave = isnothing(σopt) ? zeros(size(popt)) : (check_psd(σopt) ? σopt : fix_psd_cols(σopt))
        saveload(get_filename(soffc); xopt, uopt, tsopt, Kopt, Lopt, sopt, popt, σopt=σsave, isSoffc=true)
    end

    soffc.sol = SoffcSolution(Matrix(xopt), Matrix(uopt), Matrix(popt), Matrix(sopt),
        isnothing(σopt) ? nothing : Matrix(σopt), collect(tsopt), T_val, nlp)

    # Rebuild the whole LQG along the solution (A, B, G, C, H, Q, R, Qf and P0 at
    # the current parameters: simulate! samples the initial state from lqg.P0),
    # then store the solved Riccati quantities and gains in it.
    n = length(tsopt)
    lqg = build_lqg(soffc.ocp, soffc.fun, xopt, uopt, tsopt, T_val, soffc.discretization)
    lqg.L = [Matrix(Lopt[j]) for j in 1:n]
    lqg.K = [Matrix(Kopt[j]) for j in 1:n]
    lqg.S = [Matrix(vech2symm(sopt[:, j])) for j in 1:n]
    lqg.P = [Matrix(vech2symm(popt[:, j])) for j in 1:n]
    isnothing(σopt) || (lqg.Σ = [Matrix(vech2symm(σopt[:, j])) for j in 1:n])
    soffc.lqg = lqg
    return nothing
end

"""
    _soffc_gains(fun, x, u, t, T, sopt, popt, par_arr, dim, ref) -> (L, K)

Feedback gains recovered numerically from the solved Riccati variables, without
forming any inverse: `L = R \\ (B'S)` and `K = (P C') / (H Hᵀ)` at every node, with
`B`, `R` at the stored control `u`. Used to store every SOFFC solution, whatever the
backend (`_store_soffc_solution!`).
"""
function _soffc_gains(fun, x, u, t, T, sopt, popt, par_arr, dim, ref)
    (; nx, nu) = dim
    n = length(t)
    L = Vector{Matrix{Float64}}(undef, n)
    K = Vector{Matrix{Float64}}(undef, n)
    for j in 1:n
        xr = _xr(fun, ref, x[:, j], t[j], T)
        B = vec2mat(fun.B_fun(x[:, j], u[:, j], t[j], xr, par_arr), nx, nu, fun.i_nnzB)
        R = vec2symm(fun.R_fun(x[:, j], u[:, j], t[j], xr, par_arr), nu, fun.i_nnzR)
        S = vech2symm(sopt[:, j])
        L[j] = Matrix(R) \ (B' * S)
        K[j] = _kalman_gain(fun, x[:, j], t[j], popt[:, j], par_arr, dim)
    end
    return L, K
end

function _kalman_gain(fun, x, t, p, par_arr, dim)
    (; nx, ny, nn) = dim
    C = vec2mat(fun.C_fun(x, t, par_arr), ny, nx, fun.i_nnzC)
    H = vec2mat(fun.H_fun(x, t, par_arr), ny, nn, fun.i_nnzH)
    return (vech2symm(p) * C') / (H * H')
end
