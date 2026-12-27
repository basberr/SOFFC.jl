# =============================================================================
# iniguess.jl --- Initial guess construction for Det, SOOC and SOFFC
# Important for warm starting the NLP solves
# =============================================================================

# Default control guess: one random draw uniformly in [umin, umax].
function _default_uguess(ocp)
    lb, ub = ocp.set.umin, ocp.set.umax
    map(1:ocp.dim.nu) do i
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

_time_grid(ocp, disc, colloc, T=ocp.T) =
    is_colloc(disc) ? collocation_times(colloc, T)[2] : collect(range(0.0, T; length=ocp.dim.N))

_x_bounds(ocp) = (vcat(ocp.set.smin, ocp.set.ξmin), vcat(ocp.set.smax, ocp.set.ξmax))

_cov_bounds(ocp) = (_psd_min(ocp.set.cmin, 0.0, ocp.dim.nx), ocp.set.cmax)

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

_eval_traj_xu(fn, xs, us, ts, xrs, par, TY) = fn === nothing ? zeros(TY, 0, length(ts)) :
                                           reduce(hcat, [TY.(fn(xs[:, j], us[:, j], ts[j], xrs[:, j], par)) for j in eachindex(ts)])

_eval_traj_x(fn, xs, ts, par, TY) = fn === nothing ? zeros(TY, 0, length(ts)) :
                                    reduce(hcat, [TY.(fn(xs[:, j], ts[j], par)) for j in eachindex(ts)])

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
    _integrate_x_from_u(ocp, fun, discretization, colloc, u; method::Symbol=:ode_exact)
        -> (x_mat, u_mat, tsolver)

Integrate the mean dynamics ẋ = f(x, u) forward from initial condition x0 for a given
open-loop control guess `u`. If `method` is `:ode_exact` (or `:exact`), uses the
scheme-exact discrete step (`solve_discrete_mean`), falling back to continuous integration
with `Rodas5P` upon failure or if `method == :ode`.
"""
function _integrate_x_from_u(ocp::Ocp, fun::Funcs, discretization::Symbol,
    colloc::Union{Nothing,OrthogonalCollocation}, uguess;
    method::Symbol=:ode_exact)
    (; nx, nu) = ocp.dim
    (; f_fun) = fun
    (; s0min, s0max, ref, μ) = ocp.set
    T = ocp.T
    par_array = get_par_array(ocp.par)
    par = ocp.par

    tsolver = _time_grid(ocp, discretization, colloc, T)
    u_mat = _expand_u(uguess, nu, length(tsolver))
    u_mat .= clamp.(u_mat, ocp.set.umin, ocp.set.umax)

    s0min_c, s0max_c = _resolve(s0min, par), _resolve(s0max, par)
    s0_ini = map((lo, hi) -> isfinite(lo) && isfinite(hi) ? (lo + hi) / 2 :
                             isfinite(lo) ? lo : isfinite(hi) ? hi : 0.0, s0min_c, s0max_c)
    x0 = vcat(s0_ini, _resolve(μ, par))
    xmin, xmax = _x_bounds(ocp)

    if method in (:ode_exact, :exact)
        x_mat, ok_x = solve_discrete_mean(fun, discretization, colloc, x0, u_mat, tsolver, ref, T, par_array, nx)
        if ok_x
            x_mat .= clamp.(x_mat, xmin, xmax)
            return x_mat, u_mat, tsolver
        else
            @warn "Scheme-exact mean integration diverged for $(discretization); falling back to Rodas5P ODE integration."
        end
    end

    u_itps = create_interp(tsolver, u_mat; type=:linear)
    drift_x!(dx, x, _, t) = (dx .= f_fun(x, get_interp(u_itps, t), t, _xr(fun, ref, x, t, T), par_array))
    x_mat = _solve_ode_traj(drift_x!, x0, tsolver)
    x_mat .= clamp.(x_mat, xmin, xmax)

    return x_mat, u_mat, tsolver
end

# ─────────────────────────────────────────────────────────────────────────────
# Open-loop Lyapunov covariance integration helper
# ─────────────────────────────────────────────────────────────────────────────

"""
    _integrate_P_lyapunov(ocp, fun, discretization, colloc, x_mat, u_mat, tsolver; method::Symbol=:ode_exact)
        -> P_traj (nc × N matrix of vech(P))

Integrate the open-loop covariance Lyapunov equation Ṗ = A*P + P*A' + G*G' along the trajectory
(x_mat, u_mat). If `method` is `:ode_exact`, uses scheme-exact Newton-Sylvester discrete integration
(`solve_discrete_lyapunov`), falling back to continuous integration with `Rodas5P` upon failure or if `method == :ode`.
"""
function _integrate_P_lyapunov(ocp::Ocp, fun::Funcs, discretization::Symbol,
    colloc::Union{Nothing,OrthogonalCollocation},
    x_mat::AbstractMatrix, u_mat::AbstractMatrix, tsolver::AbstractVector;
    method::Symbol=:ode_exact)
    (; nx, nw) = ocp.dim
    (; A_fun, G_fun, i_nnzA, i_nnzG) = fun
    (; ref, P0, Σ) = ocp.set
    T = ocp.T
    par_array = get_par_array(ocp.par)
    par = ocp.par

    P0_mat = Matrix(float.(cat(_resolve(P0, par), _resolve(Σ, par), dims=(1, 2))))

    if method in (:ode_exact, :exact)
        P_traj, ok_P = solve_discrete_lyapunov(fun, discretization, colloc, x_mat, u_mat, tsolver, ref, T, par_array, nx, nw, P0_mat)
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
        xr_t = _xr(fun, ref, x_t, t, T)
        A_t = vec2mat(A_fun(x_t, u_t, t, xr_t, par_array), nx, nx, i_nnzA)
        G_t = vec2mat(G_fun(x_t, u_t, t, xr_t, par_array), nx, nw, i_nnzG)
        P_m = vech2symm(p_vec)
        dp .= vech(Symmetric(A_t * P_m + P_m * A_t' + G_t * G_t'))
    end

    return _solve_ode_traj(drift_P!, vech(P0_mat), tsolver)
end

# ─────────────────────────────────────────────────────────────────────────────
# 2. Open-loop guess core (Det, SOOC; mean part of SOFFC)
# ─────────────────────────────────────────────────────────────────────────────

"""
    _openloop_iniguess(ocp, fun, discretization, colloc, xopt, uopt, topt;
                       popt=nothing, method=:ode_exact, with_P=true) -> Iniguess

Initial guess on the solver grid from a trajectory `(xopt, uopt, topt)`: mean
states and controls (interpolated if the grids differ, clamped to the bounds),
the helper values (`ẋ`, `A`, `B`, `G`, `C`, `H` nonzeros) and, when `with_P`,
the open-loop covariance `p = vech(P)` — taken from `popt` when given and
finite, else integrated from the Lyapunov equation. Only the first `nx` rows of
`xopt` are used.
"""
function _openloop_iniguess(ocp::Ocp, fun::Funcs, discretization::Symbol,
    colloc::Union{Nothing,OrthogonalCollocation},
    xopt::AbstractMatrix, uopt::AbstractMatrix, topt::AbstractVector;
    popt::Union{Nothing,AbstractMatrix}=nothing, method::Symbol=:ode_exact, with_P::Bool=true,
    u_mid=nothing, L_mid=nothing)

    (; nx) = ocp.dim
    (; ref) = ocp.set
    (; A_fun, B_fun, C_fun, G_fun, H_fun, f_fun) = fun
    _check_guess_dims(ocp.dim, xopt, uopt, topt)

    T_guess = free_time(ocp) ? topt[end] : ocp.T
    par_array = get_par_array(ocp.par)

    tguess = _time_grid(ocp, discretization, colloc, T_guess)
    same_grid = length(topt) == length(tguess) && topt ≈ tguess
    xguess = same_grid ? copy(xopt[1:nx, :]) : interp(topt, xopt[1:nx, :], tguess)
    uguess = same_grid ? copy(uopt) : interp(topt, uopt, tguess)

    # Clamp guess variables to OCP bounds
    xmin, xmax = _x_bounds(ocp)
    uguess .= clamp.(uguess, ocp.set.umin, ocp.set.umax)
    xguess .= clamp.(xguess, xmin, xmax)

    pguess = if with_P && discretization !== :implicit_midpoint
        cov_min, cov_max = _cov_bounds(ocp)
        # Use the given covariance when present and finite
        has_valid_P = popt !== nothing && all(isfinite, popt)
        P_traj = has_valid_P ?
                 (same_grid ? copy(popt) : interp(topt, popt, tguess)) :
                 _integrate_P_lyapunov(ocp, fun, discretization, colloc, xguess, uguess, tguess; method=method)
        P_traj .= clamp.(P_traj, cov_min, cov_max)
    else
        nothing
    end

    xr = _xr_traj(fun, ref, xguess, tguess, T_guess)

    # Evaluate Jacobian / diffusion guesses
    TY = eltype(tguess)
    ẋguess = _eval_traj_xu(f_fun, xguess, uguess, tguess, xr, par_array, TY)
    aguess = _eval_traj_xu(A_fun, xguess, uguess, tguess, xr, par_array, TY)
    bguess = _eval_traj_xu(B_fun, xguess, uguess, tguess, xr, par_array, TY)
    gguess = _eval_traj_xu(G_fun, xguess, uguess, tguess, xr, par_array, TY)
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
    build_iniguess(det | sooc, xopt, uopt, topt; popt=nothing, method=:ode_exact) -> nothing
    build_iniguess(det | sooc, u; method=:ode_exact) -> nothing
    build_iniguess(det | sooc, sol::AbstractSolution; method=:ode_exact) -> nothing

Populate `ini` from a trajectory `(xopt, uopt, topt)`, from an open-loop
control guess `u` (scalar, tuple `(u0, uf)`, vector, or matrix; the mean
dynamics are integrated forward from `s0`), or from a previous solution `sol`
(`det.sol`, `sooc.sol` or `soffc.sol`). For a `Sooc` the open-loop covariance
`ini.p` comes from `popt` (or `sooc.sol.p`) when given, else from the
Lyapunov equation. Reduced SOOC leaves `ini.p` empty and propagates the covariance
inside the solver.
"""
function build_iniguess(sooc::Sooc, xopt::AbstractMatrix, uopt::AbstractMatrix,
    topt::AbstractVector; popt::Union{Nothing,AbstractMatrix}=nothing, method::Symbol=:ode_exact)
    sooc.ini = _openloop_iniguess(sooc.ocp, sooc.fun, sooc.discretization, sooc.colloc,
        xopt, uopt, topt; popt, method, with_P=true)
    return nothing
end

function build_iniguess(det::Det, xopt::AbstractMatrix, uopt::AbstractMatrix,
    topt::AbstractVector; method::Symbol=:ode_exact)
    det.ini = _openloop_iniguess(det.ocp, det.fun, det.discretization, det.colloc,
        xopt, uopt, topt; method, with_P=false)
    return nothing
end

function build_iniguess(prob::Union{Det,Sooc}, uguess::_UGuess; method::Symbol=:ode_exact)
    x_mat, u_mat, tsolver = _integrate_x_from_u(prob.ocp, prob.fun,
        prob.discretization, prob.colloc, uguess; method=method)
    build_iniguess(prob, x_mat, u_mat, tsolver; method=method)
end

# Explicit covariance stores held gains. Sampling the node table would
# select the next interval at each interior jump.
function _midpoint_gains(sol::AbstractSolution)
    tr = sol.nlp
    (isnothing(tr) || isnothing(tr.L) || !isnothing(tr.S)) && return nothing
    stack(tr.L, tr.u.t)
end
_midpoint_gains(ini::Iniguess) = ini.L_mid

function _midpoint_guess!(prob,sol,method)
    u_mid = isnothing(sol.nlp) ? nothing : sol.nlp.u.values
    L_mid = prob isa Soffc && size(sol.x,1) == prob.ocp.dim.nx ? _midpoint_gains(sol) : nothing
    prob.ini = _openloop_iniguess(prob.ocp,prob.fun,prob.discretization,prob.colloc,
        sol.x,sol.u,sol.t; method,with_P=false,u_mid,L_mid)
    nothing
end

function build_iniguess(prob::Union{Det,Sooc}, sol::AbstractSolution; method::Symbol=:ode_exact)
    prob.discretization === :implicit_midpoint && return _midpoint_guess!(prob,sol,method)
    prob isa Det && return build_iniguess(prob,sol.x,sol.u,sol.t;method)
    build_iniguess(prob,sol.x,sol.u,sol.t;popt=_guess_cov(sol),method)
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
`fast_completion = true`), `build_iniguess(soffc, det.sol / sooc.sol)` uses Exa's
fast Riccati completion instead and `soffc.lqg` is populated when `solve!(soffc)`
runs (pass `ExaBackend(kwargs = (; fast_completion = false))` to run the full LQG
solve during `build_iniguess`).

Reduced KKT takes the mean trajectory and computes the moments internally.
It preserves the optimized midpoint controls when the grids match.
For other methods a SOFFC solution also supplies `P`, `S` and, when present,
`Σ`. Full KKT covariance restarts also reuse the saved feedback gains.

The recommended guess for a SOFFC solve is the LQG completion of the
deterministic solution:

```julia
det_prob = build_det(prob)
solve!(det_prob; init=0.0)
soffc_prob = build_soffc(prob)
build_iniguess(soffc_prob, det_prob.sol)
```
"""
function build_iniguess(soffc::Soffc,
    xopt::AbstractMatrix, uopt::AbstractMatrix, topt::AbstractVector;
    Kopt=nothing, Lopt=nothing, sopt=nothing, popt=nothing,
    σopt=nothing, chance_bounds::Union{Bool,Symbol}=true,
    method::Symbol=:ode_exact)

    ini = _openloop_iniguess(soffc.ocp, soffc.fun, soffc.discretization, soffc.colloc,
        xopt, uopt, topt; method, with_P=false)
    if soffc.discretization === :implicit_midpoint
        soffc.ini = ini
        return nothing
    end

    if isnothing(Kopt)
        @info "Completing initial guess with LQG solution."
        soffc.lqg = build_lqg(soffc.ocp, soffc.fun, ini.x, ini.u, ini.t, ini.t[end], soffc.discretization)
        solve!(soffc.lqg; lqg_method=method, chance_bounds, colloc=soffc.colloc)
        tsrc, K, L, S, P, Σ = soffc.lqg.tspan, soffc.lqg.K, soffc.lqg.L,
        vech.(soffc.lqg.S), vech.(soffc.lqg.P), vech.(soffc.lqg.Σ)
    else
        @info "Creating initial guess from loaded file."
        tsrc, K, L, S, P, Σ = topt, Kopt, Lopt, sopt, popt, σopt
    end

    Kguess, Lguess, sguess, pguess, σguess = _pack_or_interp(tsrc, ini.t, K, L, S, P, Σ)

    cov_min, cov_max = _cov_bounds(soffc.ocp)
    pguess .= clamp.(pguess, cov_min, cov_max)
    sguess .= clamp.(sguess, cov_min, cov_max)
    σguess .= clamp.(σguess, cov_min, cov_max)

    soffc.ini = Iniguess(ini.x, ini.u, ini.t, ini.a, ini.b, ini.c, ini.g, ini.h,
        Kguess, Lguess, sguess, pguess, σguess;
        ẋ=ini.ẋ)
    return nothing
end

function build_iniguess(soffc::Soffc, uguess::_UGuess;
    chance_bounds::Union{Bool,Symbol}=true,
    method::Symbol=:ode_exact)
    x_mat, u_mat, tsolver = _integrate_x_from_u(soffc.ocp, soffc.fun,
        soffc.discretization, soffc.colloc, uguess; method=method)
    build_iniguess(soffc, x_mat, u_mat, tsolver; chance_bounds=chance_bounds, method=method)
end

function build_iniguess(soffc::Soffc, sol::AbstractSolution;
    chance_bounds::Union{Bool,Symbol}=true, method::Symbol=:ode_exact)
    soffc.discretization === :implicit_midpoint && return _midpoint_guess!(soffc,sol,method)
    build_iniguess(soffc, sol.x, sol.u, sol.t; chance_bounds, method)
    sol isa SoffcSolution || return nothing

    # Full KKT stores the feedback at the right endpoints of its intervals.
    ini = soffc.ini
    onto(v) = (size(v, 2) == length(ini.t) && sol.t ≈ ini.t) ? v : interp(sol.t, v, ini.t)
    cov_min, cov_max = _cov_bounds(soffc.ocp)
    ini.p .= clamp.(onto(sol.p), cov_min, cov_max)
    if !isnothing(sol.L) && soffc.backend isa ExaBackend && soffc.backend.formulation === :covariance
        ini.L .= sol.t == ini.t ? sol.L : interp(sol.t, sol.L, ini.t)
        fill!(ini.s, 0)
    elseif !all(iszero, sol.s)
        ini.s .= clamp.(onto(sol.s), cov_min, cov_max)
    end
    sol.σ === nothing || (ini.σ .= clamp.(onto(sol.σ), cov_min, cov_max))
    @info "Restored available moments and gains from the SOFFC solution."
    return nothing
end
