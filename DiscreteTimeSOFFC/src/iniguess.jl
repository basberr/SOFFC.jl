# =============================================================================
# iniguess.jl --- Initial guess construction for Det, SOOC and SOFFC
# Important for warm starting the NLP solves
# =============================================================================

# Default control guess: one random draw uniformly in [u_min, u_max].
# Falls back to 0 for components where either bound is infinite.
function _default_uguess(data)
    lo, hi = data.bounds.u_min, data.bounds.u_max
    map(1:data.dim.nu) do i
        (isfinite(lo[i]) && isfinite(hi[i])) ? lo[i] + rand() * (hi[i] - lo[i]) : 0.0
    end
end

# Expand a uguess specification to a nu×N Float64 matrix on the solver grid.
_expand_u(u::Real, nu, N) = fill(Float64(u), nu, N)
_expand_u(u::AbstractVector, _, N) = repeat(Float64.(u), 1, N)
function _expand_u(u::NTuple{2}, nu, N)
    u0 = _expand_u(u[1], nu, 1)
    uf = _expand_u(u[2], nu, 1)
    return u0 .+ (uf .- u0) .* range(0.0, 1.0; length=N)'
end
_expand_u(u::AbstractMatrix, _, _) = Float64.(u)

const _UGuess = Union{Real,AbstractVecOrMat,NTuple{2}}

# Discrete Lyapunov recursion Pⱼ₊₁ = Aⱼ Pⱼ Aⱼᵀ + Gⱼ Gⱼᵀ along (x, u) on the grid t,
# from P₁ = P0; returns vech(P) per node (nc×N).
function _lyapunov_vech(data, fun, x, u, t)
    (; nx, nw, N) = data.dim
    (; A_fun, G_fun, i_nnzA, i_nnzG) = fun
    T = data.T
    dt = T / (N - 1)
    par_array = get_par_array(data.par)
    pc = zeros(data.dim.nc, N)
    pc[:, 1] = vech(Symmetric(data.bounds.P0))
    for j in 1:N-1
        x̄_j = x[:, j]
        A_j = vec2mat(float(A_fun(x[:, j], u[:, j], t[j], x̄_j, dt, par_array)), nx, nx, i_nnzA)
        G_j = vec2mat(float(G_fun(x[:, j], u[:, j], t[j], x̄_j, dt, par_array)), nx, nw, i_nnzG)
        P_j = vech2symm(pc[:, j])
        pc[:, j+1] = vech(Symmetric(A_j * P_j * A_j' + G_j * G_j'))
    end
    return pc
end

# Roll the discrete mean dynamics out from x0 under the control guess `uguess`:
# returns (x, u, t).
function _rollout(data, fun, uguess)
    (; nx, nu, N) = data.dim
    (; f_fun) = fun
    (; x0_min, x0_max) = data.bounds
    T = data.T
    dt = T / (N - 1)
    par_array = get_par_array(data.par)

    topt = collect(range(0.0, T; length=N))
    uopt = clamp.(_expand_u(uguess, nu, N), data.bounds.u_min, data.bounds.u_max)
    x0 = map((lo, hi) -> isfinite(lo) && isfinite(hi) ? (lo + hi) / 2 :
                             isfinite(lo) ? lo : isfinite(hi) ? hi : 0.0, x0_min, x0_max)
    x = zeros(nx, N)
    x[:, 1] = x0
    for j in 1:N-1
        x[:, j+1] = f_fun(x[:, j], uopt[:, j], topt[j], x[:, j], dt, par_array)
    end
    return x, uopt, topt
end

"""
    _openloop_iniguess(data, fun, xopt, uopt, topt; popt=nothing, with_P=true) -> Iniguess

Open-loop guess on the uniform solver grid from a trajectory `(xopt, uopt)` on
the grid `topt`: interpolated states/controls, the Jacobian/diffusion helper
values and, when `with_P`, the open-loop covariance `p = vech(P)` (from `popt`
when given and finite, else by the Lyapunov recursion). Only the first `nx` rows
of `xopt` are used.
"""
function _openloop_iniguess(data, fun, xopt::AbstractMatrix, uopt::AbstractMatrix, topt::AbstractVector;
    popt::Union{Nothing,AbstractMatrix}=nothing, with_P::Bool=true)
    (; N, nx) = data.dim
    (; A_fun, B_fun, C_fun, G_fun, H_fun) = fun
    _check_guess_dims(data.dim, xopt, uopt, topt)

    T = data.T
    dt = T / (N - 1)
    tguess = collect(range(0.0, T; length=N))
    par_array = get_par_array(data.par)

    xguess = interp(topt, xopt[1:nx, :], tguess)
    uguess = interp(topt, uopt, tguess)
    # clamp to the bounds of the NLP variables
    xguess .= clamp.(xguess, data.bounds.x_min, data.bounds.x_max)
    uguess .= clamp.(uguess, data.bounds.u_min, data.bounds.u_max)
    pguess = !with_P ? nothing :
             (popt !== nothing && all(isfinite, popt)) ? interp(topt, popt, tguess) :
             _lyapunov_vech(data, fun, xguess, uguess, tguess)
    # ---- Evaluate Jacobian / diffusion guesses (nzval vectors) ----
    aguess = reduce(hcat, [float(A_fun(xguess[:, j], uguess[:, j], tguess[j], xguess[:, j], dt, par_array)) for j in eachindex(tguess)])
    bguess = B_fun !== nothing ? reduce(hcat, [float(B_fun(xguess[:, j], uguess[:, j], tguess[j], xguess[:, j], dt, par_array)) for j in eachindex(tguess)]) : zeros(0, N)
    gguess = reduce(hcat, [float(G_fun(xguess[:, j], uguess[:, j], tguess[j], xguess[:, j], dt, par_array)) for j in eachindex(tguess)])
    cguess = C_fun !== nothing ? reduce(hcat, [float(C_fun(xguess[:, j], tguess[j], xguess[:, j], dt, par_array)) for j in eachindex(tguess)]) : zeros(0, N)
    hguess = H_fun !== nothing ? reduce(hcat, [float(H_fun(xguess[:, j], tguess[j], xguess[:, j], dt, par_array)) for j in eachindex(tguess)]) : zeros(0, N)

    return Iniguess(xguess, uguess, tguess, aguess, bguess, cguess, gguess, hguess; p=pguess)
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

# ─────────────────────────────────────────────────────────────────────────────
# build_iniguess for Det and SOOC
# ─────────────────────────────────────────────────────────────────────────────

"""
    build_iniguess(deter | sooc, u) -> nothing
    build_iniguess(deter | sooc, sol::AbstractSolution) -> nothing
    build_iniguess(deter | sooc, xopt, uopt, topt; popt=nothing) -> nothing

Populate `ini` from an open-loop control guess `u` (the discrete mean
dynamics are rolled out from `x0`), from a previous solution `sol` (`deter.sol`,
`sooc.sol` or `soffc.sol`), or from a trajectory `(xopt, uopt, topt)`.
`u` can be:
- a scalar `Real` or vector of length `nu`       → constant control over time
- a 2-tuple `(u0, uf)` of scalars or `nu`-vectors → linearly interpolated from `u0` to `uf`
- a matrix of size `nu × N`                       → time-varying control on the solver's grid

For a `Sooc` the open-loop covariance `ini.p` comes from `popt` (or
`sooc.sol.p`) when given, else from the discrete Lyapunov recursion along the
trajectory.
"""
function build_iniguess(sooc::Sooc, xopt::AbstractMatrix, uopt::AbstractMatrix,
    topt::AbstractVector; popt::Union{Nothing,AbstractMatrix}=nothing)
    sooc.ini = _openloop_iniguess(sooc.data, sooc.fun, xopt, uopt, topt; popt, with_P=true)
    return _clamp_moments!(sooc)
end

function build_iniguess(det::Det, xopt::AbstractMatrix, uopt::AbstractMatrix, topt::AbstractVector)
    det.ini = _openloop_iniguess(det.data, det.fun, xopt, uopt, topt; with_P=false)
    return nothing
end

build_iniguess(formulation::Union{Det,Sooc}, uguess::_UGuess) =
    build_iniguess(formulation, _rollout(formulation.data, formulation.fun, uguess)...)

build_iniguess(det::Det, sol::AbstractSolution) = build_iniguess(det, sol.x, sol.u, sol.t)

build_iniguess(sooc::Sooc, sol::AbstractSolution) =
    build_iniguess(sooc, sol.x, sol.u, sol.t; popt=_guess_cov(sol))

# ─────────────────────────────────────────────────────────────────────────────
# build_iniguess for SOFFC
# ─────────────────────────────────────────────────────────────────────────────

"""
    build_iniguess(soffc, u; chance_bounds=true) -> nothing
    build_iniguess(soffc, sol::AbstractSolution; chance_bounds) -> nothing
    build_iniguess(soffc, xopt, uopt, topt; Kopt, Lopt, sopt, popt, σopt, chance_bounds) -> nothing

Populate `soffc.ini` from an open-loop control guess `u`, from a previous
solution `sol` (`deter.sol`, `sooc.sol` or `soffc.sol`), or from a mean trajectory
`(xopt, uopt, topt)`. The Riccati quantities (`K`, `L`, `S`, `P⁻`, `Σ`) are
completed by a (delay-free) discrete LQG solve around the trajectory, stored in
`soffc.lqg`, unless given (`Kopt`, …, typically from a saved SOFFC file).

From `deter.sol` or `sooc.sol` only `x` and `u` are used. A SOFFC solution
also supplies the available moments and, for covariance feedback, the gains.

The recommended guess for a SOFFC solve is the LQG completion of the
deterministic solution:

```julia
deter = build_det(prob)
solve!(deter; init=0.0)
soffc = build_soffc(prob)
solve!(soffc; init=deter.sol)
```

Covariance starts reuse supplied feedback gains and propagate the moments
on the target grid. For cost-to-go, `chance_bounds=true` also fills `ini.σ`.
"""
function build_iniguess(soffc::Soffc,
    xopt::AbstractMatrix, uopt::AbstractMatrix, topt::AbstractVector;
    Kopt=nothing, Lopt=nothing, sopt=nothing,
    popt=nothing, σopt=nothing, chance_bounds::Bool=true)

    # the open-loop covariance is not needed: the LQG provides P⁻
    ini = _openloop_iniguess(soffc.data, soffc.fun, xopt, uopt, topt; with_P=false)
    tguess = ini.t

    if isnothing(Kopt) || isnothing(sopt) || _needs_covariance(soffc)
        @info "Completing initial guess with LQG solution."
        soffc.lqg = build_lqg(soffc.data, soffc.fun, ini.x, ini.u, tguess; δ=0.0)
        if _needs_covariance(soffc)
            _covariance_start!(soffc, ini, topt, Lopt)
        else
            solve!(soffc.lqg; chance_bounds)
        end

        Kguess = stack_to_3d(soffc.lqg.K)
        Lguess = stack_to_3d(soffc.lqg.L)
        sguess = mat_to_vech(soffc.lqg.S)
        pguess = mat_to_vech(soffc.lqg.P⁻)
        σguess = mat_to_vech(soffc.lqg.Σ)
    else
        @info "Creating initial guess from loaded file."
        Kguess = interp(topt, stack_to_3d(Kopt), tguess)
        Lguess = interp(topt, stack_to_3d(Lopt), tguess)
        sguess = interp(topt, something(sopt, zero(popt)), tguess)
        pguess = interp(topt, popt, tguess)
        σguess = interp(topt, σopt, tguess)
    end

    soffc.ini = Iniguess(ini.x, ini.u, tguess, ini.a, ini.b, ini.c, ini.g, ini.h,
        Kguess, Lguess, sguess, pguess, σguess)
    return _clamp_moments!(soffc)
end

build_iniguess(soffc::Soffc, uguess::_UGuess; chance_bounds::Bool=true) =
    build_iniguess(soffc, _rollout(soffc.data, soffc.fun, uguess)...; chance_bounds)

build_iniguess(soffc::Soffc, sol::AbstractSolution; chance_bounds::Bool=true) =
    build_iniguess(soffc, sol.x, sol.u, sol.t; chance_bounds)

# A cost-to-go start can reuse P⁻ and S directly.
function build_iniguess(soffc::Soffc, sol::SoffcSolution; chance_bounds::Bool=true)
    if _needs_covariance(soffc)
        return build_iniguess(soffc, sol.x, sol.u, sol.t; chance_bounds, Lopt=sol.L)
    end
    build_iniguess(soffc, sol.x, sol.u, sol.t; chance_bounds)
    ini = soffc.ini
    onto(v) = (size(v, 2) == length(ini.t) && sol.t ≈ ini.t) ? v : interp(sol.t, v, ini.t)
    ini.p .= onto(sol.p)
    isnothing(sol.s) || (ini.s .= onto(sol.s))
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
    (; lqg, backend, fun) = soffc
    (; x, u, t) = ini
    dt = t[end] / (length(t) - 1)
    par = _trajectory_parameters(soffc.data.par, t[end])
    args(j) = (x[:,j], u[:,j], t[j], x[:,j], dt, par)
    mixed = backend.cross_terms && !isnothing(fun.N_fun) ?
        [reshape(fun.N_fun(args(j)...), size(x,1), size(u,1)) for j in 1:length(t)-1] : nothing
    if isnothing(Lopt)
        solve_control!(lqg; mixed)
    else
        gains = _gain_start(topt, Lopt, t)
        foreach(copyto!, lqg.L, eachslice(gains; dims=3))
        lqg.L[end] .= lqg.L[end-1]
    end
    maps = backend.noise_order == 1 ? fun.noise_maps() : nothing
    solve_estimation!(lqg; chance_bounds=true, maps, args)
    (; Q, R, Qf, P⁺, Σ, L) = lqg
    lqg.cost = dot(Qf, P⁺[end] + Σ[end]) + sum(
        _covariance_cost(Q[j], R[j], isnothing(mixed) ? nothing : mixed[j], L[j], P⁺[j], Σ[j])
        for j in eachindex(Q))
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
