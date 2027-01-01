# =============================================================================
# iniguess.jl --- Initial guess construction for Det, SOOC and SOFFC
# Important for warm starting the NLP solves
# =============================================================================

# Default control guess: one random draw uniformly in [u_min, u_max].
function _default_uguess(data)
    lb, ub = data.bounds.u_min, data.bounds.u_max
    map(1:data.dim.nu) do i
        (isfinite(lb[i]) && isfinite(ub[i])) ? lb[i] + rand() * (ub[i] - lb[i]) : 0.0
    end
end

# Expand a control guess (scalar, vector, (u0, uf) or matrix) to a nu×N matrix.
_expand_u(u::Real, nu, N) = fill(Float64(u), nu, N)
_expand_u(u::AbstractVector, _, N) = repeat(Float64.(u), 1, N)
function _expand_u(u::NTuple{2}, nu, N)
    u0 = _expand_u(u[1], nu, 1)
    uf = _expand_u(u[2], nu, 1)
    return u0 .+ (uf .- u0) .* range(0.0, 1.0; length=N)'
end
_expand_u(u::AbstractMatrix, _, _) = Float64.(u)

# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers: grids, bounds, ODE solves, trajectory evaluations
# ─────────────────────────────────────────────────────────────────────────────

_time_grid(data, disc, colloc, T=data.T) =
    is_colloc(disc) ? collocation_times(colloc, T)[2] : collect(range(0.0, T; length=data.dim.N))

_x_bounds(data) = (data.bounds.x_min, data.bounds.x_max)

function _solve_ode_traj(drift!, v0::AbstractVector, tsolver::AbstractVector)
    sol = SciMLBase.solve(SciMLBase.ODEProblem(drift!, v0, (tsolver[1], tsolver[end])),
        ODER.Rodas5P(); saveat=tsolver, reltol=1e-6, abstol=1e-8)
    mat = zeros(eltype(v0), length(v0), length(tsolver))
    n = min(length(sol.u), length(tsolver))
    for i in 1:n
        mat[:, i] .= sol.u[i]
    end
    if n < length(tsolver)
        last_v = isempty(sol.u) ? v0 : sol.u[end]
        for i in (n+1):length(tsolver)
            mat[:, i] .= last_v
        end
    end
    return mat
end

_eval_traj_xu(fn, xs, us, ts, par, TY) = fn === nothing ? zeros(TY, 0, length(ts)) :
                                           reduce(hcat, [TY.(fn(xs[:, j], us[:, j], ts[j], xs[:, j], par)) for j in eachindex(ts)])

_eval_traj_x(fn, xs, ts, par, TY) = fn === nothing ? zeros(TY, 0, length(ts)) :
                                    reduce(hcat, [TY.(fn(xs[:, j], ts[j], xs[:, j], par)) for j in eachindex(ts)])

_as_mat(x::AbstractMatrix) = copy(x)
_as_mat(x::AbstractVector) = reduce(hcat, x)

function _pack_or_interp(tsrc, tdst, K, L, S, P, Σ)
    if tsrc == tdst
        return stack_to_3d(K), stack_to_3d(L), _as_mat(S), _as_mat(P), _as_mat(Σ)
    else
        return interp(tsrc, K, tdst), interp(tsrc, L, tdst),
        interp(tsrc, S, tdst), interp(tsrc, P, tdst), interp(tsrc, Σ, tdst)
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# 1. Integrate mean state trajectory x from control guess u
# ─────────────────────────────────────────────────────────────────────────────

"""
    _integrate_x_from_u(data, fun, discretization, colloc, u; method::Symbol=:ode_exact)
        -> (x_mat, u_mat, tsolver)

Integrate the mean dynamics ẋ = f(x, u) forward from initial condition x0 for a given
open-loop control guess `u`. If `method` is `:ode_exact` (or `:exact`), uses the
scheme-exact discrete step (`solve_discrete_mean`), falling back to continuous integration
with `Rodas5P` upon failure or if `method == :ode`.
"""
function _integrate_x_from_u(data::ProblemData, fun::Funcs, discretization::Symbol,
    colloc::Union{Nothing,OrthogonalCollocation}, uguess;
    method::Symbol=:ode_exact)
    (; nx, nu) = data.dim
    (; f_fun) = fun
    (; x0_min, x0_max) = data.bounds
    T = data.T
    par_array = get_par_array(data.par)
    par = data.par

    tsolver = _time_grid(data, discretization, colloc, T)
    u_mat = _expand_u(uguess, nu, length(tsolver))
    u_mat .= clamp.(u_mat, data.bounds.u_min, data.bounds.u_max)

    x0 = map((lo, hi) -> isfinite(lo) && isfinite(hi) ? (lo + hi) / 2 :
                             isfinite(lo) ? lo : isfinite(hi) ? hi : 0.0, x0_min, x0_max)
    xmin, xmax = _x_bounds(data)

    if method in (:ode_exact, :exact)
        x_mat, ok_x = solve_discrete_mean(fun, discretization, colloc, x0, u_mat, tsolver, T, par_array, nx)
        if ok_x
            x_mat .= clamp.(x_mat, xmin, xmax)
            return x_mat, u_mat, tsolver
        else
            @warn "Scheme-exact mean integration diverged for $(discretization); falling back to Rodas5P ODE integration."
        end
    end

    u_itps = create_interp(tsolver, u_mat; type=:linear)
    drift_x!(dx, x, _, t) = (dx .= f_fun(x, get_interp(u_itps, t), t, x, par_array))
    x_mat = _solve_ode_traj(drift_x!, x0, tsolver)
    x_mat .= clamp.(x_mat, xmin, xmax)

    return x_mat, u_mat, tsolver
end

# ─────────────────────────────────────────────────────────────────────────────
# Open-loop Lyapunov covariance integration helper
# ─────────────────────────────────────────────────────────────────────────────

"""
    _integrate_P_lyapunov(data, fun, discretization, colloc, x_mat, u_mat, tsolver; method::Symbol=:ode_exact)
        -> P_traj (nc × N matrix of vech(P))

Integrate the open-loop covariance Lyapunov equation Ṗ = A*P + P*A' + G*G' along the trajectory
(x_mat, u_mat). If `method` is `:ode_exact`, uses scheme-exact Newton-Sylvester discrete integration
(`solve_discrete_lyapunov`), falling back to continuous integration with `Rodas5P` upon failure or if `method == :ode`.
"""
function _integrate_P_lyapunov(data::ProblemData, fun::Funcs, discretization::Symbol,
    colloc::Union{Nothing,OrthogonalCollocation},
    x_mat::AbstractMatrix, u_mat::AbstractMatrix, tsolver::AbstractVector;
    method::Symbol=:ode_exact)
    (; nx, nw) = data.dim
    (; A_fun, G_fun, i_nnzA, i_nnzG) = fun
    (; P0) = data.bounds
    T = free_time(data) ? tsolver[end] : data.T
    par_array = _at_time(get_par_array(data.par), T)
    par = data.par

    if method in (:ode_exact, :exact)
        P_traj, ok_P = solve_discrete_lyapunov(fun, discretization, colloc, x_mat, u_mat, tsolver, T, par_array, nx, nw, P0)
        if ok_P
            return P_traj
        else
            @warn "Discrete covariance propagation failed; falling back to Rodas5P ODE integration."
        end
    end

    u_itps = create_interp(tsolver, u_mat; type=:linear)
    x_itps = create_interp(tsolver, x_mat; type=:linear)
    function drift_P!(dp, p_vec, _, t)
        x_t = get_interp(x_itps, t)
        u_t = get_interp(u_itps, t)
        A_t = vec2mat(A_fun(x_t, u_t, t, x_t, par_array), nx, nx, i_nnzA)
        G_t = vec2mat(G_fun(x_t, u_t, t, x_t, par_array), nx, nw, i_nnzG)
        P_m = vech2symm(p_vec)
        dp .= vech(Symmetric(A_t * P_m + P_m * A_t' + G_t * G_t'))
    end

    return _solve_ode_traj(drift_P!, vech(P0), tsolver)
end

# ─────────────────────────────────────────────────────────────────────────────
# 2. Open-loop guess core (Det, SOOC; mean part of SOFFC)
# ─────────────────────────────────────────────────────────────────────────────

"""
    _openloop_iniguess(data, fun, discretization, colloc, xopt, uopt, topt;
                       popt=nothing, method=:ode_exact, with_P=true) -> Iniguess

Initial guess on the solver grid from a trajectory `(xopt, uopt, topt)`: mean
states and controls (interpolated if the grids differ, clamped to the bounds),
the helper values (`ẋ`, `A`, `B`, `G`, `C`, `H` nonzeros) and, when `with_P`,
the open-loop covariance `p = vech(P)` — taken from `popt` when given and
finite, else integrated from the Lyapunov equation. Only the first `nx` rows of
`xopt` are used.
"""
function _openloop_iniguess(data::ProblemData, fun::Funcs, discretization::Symbol,
    colloc::Union{Nothing,OrthogonalCollocation},
    xopt::AbstractMatrix, uopt::AbstractMatrix, topt::AbstractVector;
    popt::Union{Nothing,AbstractMatrix}=nothing, method::Symbol=:ode_exact, with_P::Bool=true,
    u_mid=nothing, L_mid=nothing)

    (; nx) = data.dim
    (; A_fun, B_fun, C_fun, G_fun, H_fun, f_fun) = fun
    _check_guess_dims(data.dim, xopt, uopt, topt)

    T_guess = free_time(data) ? topt[end] : data.T
    par_array = _at_time(get_par_array(data.par), T_guess)

    tguess = _time_grid(data, discretization, colloc, T_guess)
    same_grid = length(topt) == length(tguess) && topt ≈ tguess
    xguess = same_grid ? copy(xopt[1:nx, :]) : interp(topt, xopt[1:nx, :], tguess)
    uguess = same_grid ? copy(uopt) : interp(topt, uopt, tguess)

    # Clamp guess variables to OCP bounds
    xmin, xmax = _x_bounds(data)
    uguess .= clamp.(uguess, data.bounds.u_min, data.bounds.u_max)
    xguess .= clamp.(xguess, xmin, xmax)

    pguess = if with_P && discretization !== :implicit_midpoint
        # Use the given covariance when present and finite
        has_valid_P = popt !== nothing && all(isfinite, popt)
        P_traj = has_valid_P ?
                 (same_grid ? copy(popt) : interp(topt, popt, tguess)) :
                 _integrate_P_lyapunov(data, fun, discretization, colloc, xguess, uguess, tguess; method=method)
        P_traj
    else
        nothing
    end

    # Evaluate Jacobian / diffusion guesses
    TY = eltype(tguess)
    ẋguess = _eval_traj_xu(f_fun, xguess, uguess, tguess, par_array, TY)
    aguess = _eval_traj_xu(A_fun, xguess, uguess, tguess, par_array, TY)
    bguess = _eval_traj_xu(B_fun, xguess, uguess, tguess, par_array, TY)
    gguess = _eval_traj_xu(G_fun, xguess, uguess, tguess, par_array, TY)
    cguess = _eval_traj_x(C_fun, xguess, tguess, par_array, TY)
    hguess = _eval_traj_x(H_fun, xguess, tguess, par_array, TY)

    return Iniguess(xguess, uguess, tguess, aguess, bguess, cguess, gguess, hguess; p=pguess, ẋ=ẋguess,
        u_mid=same_grid && !isnothing(u_mid) ? copy(u_mid) : nothing,
        L_mid=same_grid ? L_mid : nothing)
end

# A guess trajectory must fit the problem: nu control rows, at least nx state rows
# (only the first nx are used), one column per time point.
function _check_guess_dims(dim, xopt, uopt, topt)
    size(uopt, 1) == dim.nu ||
        throw(ArgumentError("initial guess: the control has $(size(uopt, 1)) rows, the problem has nu = $(dim.nu)."))
    size(xopt, 1) >= dim.nx ||
        throw(ArgumentError("initial guess: the state has $(size(xopt, 1)) rows, the problem has nx = $(dim.nx)."))
    size(xopt, 2) == size(uopt, 2) == length(topt) ||
        throw(ArgumentError("initial guess: x, u and t have $(size(xopt, 2)), $(size(uopt, 2)) and " *
                            "$(length(topt)) time points; they must be equal."))
    return nothing
end

# Open-loop covariance carried by a solution (only a SOOC solution has one)
_guess_cov(sol::SoocSolution) = sol.p
_guess_cov(::AbstractSolution) = nothing

const _UGuess = Union{Real,AbstractVecOrMat,NTuple{2}}

# ─────────────────────────────────────────────────────────────────────────────
# 3. build_iniguess for Det and SOOC
# ─────────────────────────────────────────────────────────────────────────────

"""
    build_iniguess(deter | sooc, xopt, uopt, topt; popt=nothing, method=:ode_exact) -> nothing
    build_iniguess(deter | sooc, u; method=:ode_exact) -> nothing
    build_iniguess(deter | sooc, sol::AbstractSolution; method=:ode_exact) -> nothing

Populate `ini` from a trajectory `(xopt, uopt, topt)`, from an open-loop
control guess `u` (scalar, tuple `(u0, uf)`, vector, or matrix; the mean
dynamics are integrated forward from `x0`), or from a previous solution `sol`
(`deter.sol`, `sooc.sol` or `soffc.sol`). For a `Sooc` the open-loop covariance
`ini.p` comes from `popt` (or `sooc.sol.p`) when given, else from the
Lyapunov equation. Reduced SOOC leaves `ini.p` empty and propagates the covariance
inside the solver.
"""
function build_iniguess(sooc::Sooc, xopt::AbstractMatrix, uopt::AbstractMatrix,
    topt::AbstractVector; popt::Union{Nothing,AbstractMatrix}=nothing, method::Symbol=:ode_exact)
    sooc.ini = _openloop_iniguess(sooc.data, sooc.fun, sooc.discretization, sooc.colloc,
        xopt, uopt, topt; popt, method, with_P=true)
    return _clamp_moments!(sooc)
end

function build_iniguess(det::Det, xopt::AbstractMatrix, uopt::AbstractMatrix,
    topt::AbstractVector; method::Symbol=:ode_exact)
    det.ini = _openloop_iniguess(det.data, det.fun, det.discretization, det.colloc,
        xopt, uopt, topt; method, with_P=false)
    return nothing
end

function build_iniguess(formulation::Union{Det,Sooc}, uguess::_UGuess; method::Symbol=:ode_exact)
    x_mat, u_mat, tsolver = _integrate_x_from_u(formulation.data, formulation.fun,
        formulation.discretization, formulation.colloc, uguess; method=method)
    build_iniguess(formulation, x_mat, u_mat, tsolver; method=method)
end

# Explicit covariance stores held gains. Sampling the node table would
# select the next interval at each interior jump.
function _midpoint_gains(sol::AbstractSolution)
    tr = sol.nlp
    (isnothing(tr) || isnothing(tr.L) || !isnothing(tr.S)) && return nothing
    stack(tr.L, tr.u.t)
end
_midpoint_gains(ini::Iniguess) = ini.L_mid

function _midpoint_guess!(formulation,sol,method)
    u_mid = isnothing(sol.nlp) ? nothing : sol.nlp.u.values
    L_mid = formulation isa Soffc && size(sol.x,1) == formulation.data.dim.nx ? _midpoint_gains(sol) : nothing
    formulation.ini = _openloop_iniguess(formulation.data,formulation.fun,formulation.discretization,formulation.colloc,
        sol.x,sol.u,sol.t; method,with_P=false,u_mid,L_mid)
    nothing
end

function build_iniguess(formulation::Union{Det,Sooc}, sol::AbstractSolution; method::Symbol=:ode_exact)
    formulation.discretization === :implicit_midpoint && return _midpoint_guess!(formulation,sol,method)
    formulation isa Det && return build_iniguess(formulation,sol.x,sol.u,sol.t;method)
    build_iniguess(formulation,sol.x,sol.u,sol.t;popt=_guess_cov(sol),method)
end

# ─────────────────────────────────────────────────────────────────────────────
# 4. build_iniguess for SOFFC
# ─────────────────────────────────────────────────────────────────────────────

"""
    build_iniguess(soffc, xopt, uopt, topt; Kopt=nothing, Lopt=nothing, sopt=nothing, popt=nothing, σopt=nothing, chance_bounds=true, method=:ode_exact) -> nothing
    build_iniguess(soffc, u; chance_bounds, method) -> nothing
    build_iniguess(soffc, sol::AbstractSolution; chance_bounds, method) -> nothing

Populate `soffc.ini` from a mean trajectory `(xopt, uopt, topt)`, from an
open-loop control guess `u`, or from a previous solution `sol`. The Riccati
quantities (P, S, K, L, Σ) are completed by an LQG solve around the trajectory
(`build_lqg`, `solve!(lqg)`), unless given (`Kopt`, …, typically from a saved
SOFFC file). The LQG is stored in `soffc.lqg`. Under full KKT `ExaBackend` (with default
`fast_completion = true`), `build_iniguess(soffc, deter.sol / sooc.sol)` uses Exa's
fast Riccati completion instead and `soffc.lqg` is populated when `solve!(soffc)`
runs (pass `ExaBackend(kwargs = (; fast_completion = false))` to run the full LQG
solve during `build_iniguess`).

Reduced KKT takes the mean trajectory and computes the moments internally.
It preserves the optimized midpoint controls when the grids match.
For other methods a SOFFC solution supplies the available moments.
JuMP covariance restarts reuse saved gains and propagate the moments on
the target grid with the requested noise order.

The recommended guess for a SOFFC solve is the LQG completion of the
deterministic solution:

```julia
deter = build_det(prob)
solve!(deter; init=0.0)
soffc = build_soffc(prob)
build_iniguess(soffc, deter.sol)
```
"""
function build_iniguess(soffc::Soffc,
    xopt::AbstractMatrix, uopt::AbstractMatrix, topt::AbstractVector;
    Kopt=nothing, Lopt=nothing, sopt=nothing, popt=nothing,
    σopt=nothing, chance_bounds::Bool=true,
    method::Symbol=:ode_exact)

    ini = _openloop_iniguess(soffc.data, soffc.fun, soffc.discretization, soffc.colloc,
        xopt, uopt, topt; method, with_P=false)
    if soffc.discretization === :implicit_midpoint
        soffc.ini = ini
        return nothing
    end

    covariance = soffc.backend isa JuMPBackend && _needs_covariance(soffc)
    if isnothing(Kopt) || (isnothing(sopt) && !_needs_covariance(soffc)) || covariance
        @info "Completing initial guess with LQG solution."
        soffc.lqg = build_lqg(soffc.data, soffc.fun, ini.x, ini.u, ini.t, ini.t[end], soffc.discretization)
        solve!(soffc.lqg; lqg_method=method, chance_bounds=chance_bounds || covariance, colloc=soffc.colloc)
        covariance && _covariance_start!(soffc, ini, topt, Lopt)
        tsrc, K, L, S, P, Σ = soffc.lqg.tspan, soffc.lqg.K, soffc.lqg.L,
        vech.(soffc.lqg.S), vech.(soffc.lqg.P), vech.(soffc.lqg.Σ)
    else
        @info "Creating initial guess from loaded file."
        tsrc, K, L, S, P, Σ = topt, Kopt, Lopt, something(sopt, zero(popt)), popt, σopt
    end

    Kguess, Lguess, sguess, pguess, σguess = _pack_or_interp(tsrc, ini.t, K, L, S, P, Σ)

    soffc.ini = Iniguess(ini.x, ini.u, ini.t, ini.a, ini.b, ini.c, ini.g, ini.h,
        Kguess, Lguess, sguess, pguess, σguess;
        ẋ=ini.ẋ)
    return _clamp_moments!(soffc)
end

function build_iniguess(soffc::Soffc, uguess::_UGuess;
    chance_bounds::Bool=true,
    method::Symbol=:ode_exact)
    x_mat, u_mat, tsolver = _integrate_x_from_u(soffc.data, soffc.fun,
        soffc.discretization, soffc.colloc, uguess; method=method)
    build_iniguess(soffc, x_mat, u_mat, tsolver; chance_bounds=chance_bounds, method=method)
end

function build_iniguess(soffc::Soffc, sol::AbstractSolution;
    chance_bounds::Bool=true, method::Symbol=:ode_exact)
    soffc.discretization === :implicit_midpoint && return _midpoint_guess!(soffc,sol,method)
    if sol isa SoffcSolution && soffc.backend isa JuMPBackend && _needs_covariance(soffc)
        return build_iniguess(soffc, sol.x, sol.u, sol.t; chance_bounds, method, Lopt=sol.L)
    end
    build_iniguess(soffc, sol.x, sol.u, sol.t; chance_bounds, method)
    sol isa SoffcSolution || return nothing

    # Full KKT stores the feedback at the right endpoints of its intervals.
    ini = soffc.ini
    onto(v) = (size(v, 2) == length(ini.t) && sol.t ≈ ini.t) ? v : interp(sol.t, v, ini.t)
    ini.p .= onto(sol.p)
    if !isnothing(sol.L) && _needs_covariance(soffc)
        ini.L .= sol.t == ini.t ? sol.L : interp(sol.t, sol.L, ini.t)
        fill!(ini.s, 0)
    elseif !isnothing(sol.s) && !all(iszero, sol.s)
        ini.s .= onto(sol.s)
    end
    sol.σ === nothing || (ini.σ .= onto(sol.σ))
    _clamp_moments!(soffc)
    @info "Restored available moments and gains from the SOFFC solution."
    return nothing
end

# A cost-to-go or partial guess can omit the estimate covariance. Complete
# it with the current noise model before building or refreshing JuMP starts.
function _jump_feedback_start!(soffc)
    ini = soffc.ini
    if _needs_covariance(soffc) && (isnothing(ini.L) || isnothing(ini.σ) || !all(isfinite, ini.σ))
        build_iniguess(soffc, ini.x, ini.u, ini.t)
        ini = soffc.ini
        if !all(isfinite, ini.σ)
            @warn "Estimate covariance initialization failed. Starting Σ at zero."
            fill!(ini.σ, 0)
        end
    end
    return ini
end

# Do not interpolate through a pinned zero gain at the first node.
function _gain_start(topt, Lopt, t)
    gains = stack_to_3d(Lopt)
    length(t) == length(topt) && t ≈ topt && return gains
    pinned = size(gains,3) > 2 && iszero(view(gains,:,:,1))
    nodes = (pinned ? 2 : 1):length(topt)
    result = interp(topt[nodes], gains[:,:,nodes], t; type=:linear)
    pinned && fill!(view(result,:,:,1), 0)
    return result
end

# Complete the moments with the gain that JuMP will actually start from.
function _covariance_start!(soffc, ini, topt, Lopt)
    (; lqg, backend, fun, colloc) = soffc
    (; x, u, t) = ini
    (; P, Σ, L, Q, R, Qf) = lqg
    cross = backend.cross_terms && !isnothing(fun.N_fun)
    isnothing(Lopt) && !cross && backend.noise_order == 0 && return
    par = _at_time(get_par_array(soffc.data.par), t[end])
    args(j) = (x[:,j], u[:,j], t[j], x[:,j], par)
    mixed = cross ? [reshape(fun.N_fun(args(j)...), size(x,1), size(u,1)) for j in eachindex(t)] : nothing
    if !isnothing(Lopt) || cross
        # Reject an incomplete Riccati or Lyapunov integration as a unit.
        prevL, prevΣ = copy.(L), copy.(Σ)
        prevS = isnothing(Lopt) ? copy.(lqg.S) : nothing
        continuous = lqg.continuous_riccati
        if isnothing(Lopt)
            err = solve_discrete_S!(lqg, colloc; mixed)
        else
            gains = _gain_start(topt, Lopt, t)
            foreach(copyto!, L, eachslice(gains; dims=3))
            _hold_gain_endpoint!(L, soffc.discretization)
            err = 0.0
        end
        isfinite(err) && (err = solve_discrete_Σ!(lqg, colloc))
        if !isfinite(err) || !all(m -> all(isfinite, m), L) || !all(m -> all(isfinite, m), Σ)
            @warn "Feedback initialization failed. Keeping the original LQG gains and moments."
            L .= prevL
            Σ .= prevΣ
            isnothing(prevS) || (lqg.S .= prevS)
            lqg.continuous_riccati = continuous
        end
    end
    backend.noise_order == 1 && _refine_noise_start!(lqg, colloc, fun.noise_maps(), args)
    cost = [_covariance_cost(Q[j], R[j], cross ? mixed[j] : nothing, L[j], P[j], Σ[j]) for j in eachindex(t)]
    lqg.cost = dot(Qf, P[end] + Σ[end]) + integrate_cost(cost, t, soffc.discretization, colloc)
end

# Freeze the noise corrections during each pass. Keep the last usable
# moments if a forward solve fails or the fixed-point steps start growing.
function _refine_noise_start!(lqg, colloc, maps, args)
    isempty(maps.process) && isempty(maps.sensor) && return
    (; P, Σ, K, L, G, H) = lqg
    previous = Inf
    for _ in 1:6
        GG = [_process_covariance(nothing, maps, G[j], P[j], Σ[j], L[j], args(j)...) for j in eachindex(P)]
        invHH = [inv(_sensor_covariance(maps, H[j], P[j], Σ[j], args(j)...)) for j in eachindex(P)]
        prevP, prevΣ, prevK = copy.(P), copy.(Σ), copy.(K)
        err = solve_discrete_P!(lqg, colloc; GG, invHH)
        err = max(err, solve_discrete_Σ!(lqg, colloc))
        step = maximum(j -> max(norm(P[j] - prevP[j]), norm(Σ[j] - prevΣ[j])), eachindex(P))
        if !isfinite(err) || !isfinite(step) || step > previous
            P .= prevP
            Σ .= prevΣ
            K .= prevK
            break
        end
        P ≈ prevP && Σ ≈ prevΣ && break
        previous = step
    end
end

# Apply entrywise diagnostic bounds to warm starts in physical coordinates.
function _clamp_moments!(formulation)
    ini = formulation.ini
    bounds = formulation.matrix_bounds
    for (M, lo, hi) in ((ini.p, :P_min, :P_max), (ini.s, :S_min, :S_max), (ini.σ, :Σ_min, :Σ_max))
        (isnothing(M) || isempty(M)) && continue
        L, U = get(bounds, lo, nothing), get(bounds, hi, nothing)
        isnothing(L) || (M .= max.(M, vech(L)))
        isnothing(U) || (M .= min.(M, vech(U)))
        for j in idiag(formulation.data.dim.nx)
            @views M[j, :] .= max.(0.0, M[j, :])
        end
    end
    return nothing
end
