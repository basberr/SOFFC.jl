# =============================================================================
# iniguess.jl --- Initial guess construction for Det, SOOC and SOFFC
# Important for warm starting the NLP solves
# =============================================================================

# Default control guess: one random draw uniformly in [umin, umax].
# Falls back to 0 for components where either bound is infinite.
function _default_uguess(ocp)
    lo, hi = ocp.set.umin, ocp.set.umax
    map(1:ocp.dim.nu) do i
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

# Initial augmented covariance blkdiag(P0, Σ(α))
_P0_aug(ocp) = cat(ocp.set.P0, _resolve(ocp.set.Σ, ocp.par), dims=(1, 2))

# Discrete Lyapunov recursion Pⱼ₊₁ = Aⱼ Pⱼ Aⱼᵀ + Gⱼ Gⱼᵀ along (x, u) on the grid t,
# from P₁ = blkdiag(P0, Σ(α)); returns vech(P) per node (nc×N).
function _lyapunov_vech(ocp, fun, x, u, t)
    (; nx, nw, N) = ocp.dim
    (; A_fun, G_fun, i_nnzA, i_nnzG) = fun
    (; ref) = ocp.set
    T = ocp.T
    dt = T / (N - 1)
    par_array = get_par_array(ocp.par)
    pc = zeros(ocp.dim.nc, N)
    pc[:, 1] = vech(Symmetric(_P0_aug(ocp)))
    for j in 1:N-1
        xr_j = _xr(fun, ref, x[:, j], t[j], T)
        A_j = vec2mat(float(A_fun(x[:, j], u[:, j], t[j], xr_j, dt, par_array)), nx, nx, i_nnzA)
        G_j = vec2mat(float(G_fun(x[:, j], u[:, j], t[j], xr_j, dt, par_array)), nx, nw, i_nnzG)
        P_j = vech2symm(pc[:, j])
        pc[:, j+1] = vech(Symmetric(A_j * P_j * A_j' + G_j * G_j'))
    end
    return pc
end

# Roll the discrete mean dynamics out from s0 under the control guess `uguess`:
# returns (x, u, t).
function _rollout(ocp, fun, uguess)
    (; nx, nu, N) = ocp.dim
    (; f_fun) = fun
    (; s0min, s0max, ref, μ) = ocp.set
    T = ocp.T
    dt = T / (N - 1)
    par_array = get_par_array(ocp.par)

    topt = collect(range(0.0, T; length=N))
    uopt = clamp.(_expand_u(uguess, nu, N), ocp.set.umin, ocp.set.umax)
    s0_ini = map((lo, hi) -> isfinite(lo) && isfinite(hi) ? (lo + hi) / 2 :
                             isfinite(lo) ? lo : isfinite(hi) ? hi : 0.0, s0min, s0max)
    x = zeros(nx, N)
    x[:, 1] = vcat(s0_ini, _resolve(μ, ocp.par))
    for j in 1:N-1
        x[:, j+1] = f_fun(x[:, j], uopt[:, j], topt[j], _xr(fun, ref, x[:, j], topt[j], T), dt, par_array)
    end
    return x, uopt, topt
end

"""
    _openloop_iniguess(ocp, fun, xopt, uopt, topt; popt=nothing, with_P=true) -> Iniguess

Open-loop guess on the uniform solver grid from a trajectory `(xopt, uopt)` on
the grid `topt`: interpolated states/controls, the Jacobian/diffusion helper
values and, when `with_P`, the open-loop covariance `p = vech(P)` (from `popt`
when given and finite, else by the Lyapunov recursion). Only the first `nx` rows
of `xopt` are used.
"""
function _openloop_iniguess(ocp, fun, xopt::AbstractMatrix, uopt::AbstractMatrix, topt::AbstractVector;
    popt::Union{Nothing,AbstractMatrix}=nothing, with_P::Bool=true)
    (; N, nx) = ocp.dim
    (; ref) = ocp.set
    (; A_fun, B_fun, C_fun, G_fun, H_fun) = fun
    _check_guess_dims(ocp.dim, xopt, uopt, topt)

    T = ocp.T
    dt = T / (N - 1)
    tguess = collect(range(0.0, T; length=N))
    par_array = get_par_array(ocp.par)

    xguess = interp(topt, xopt[1:nx, :], tguess)
    uguess = interp(topt, uopt, tguess)
    # clamp to the bounds of the NLP variables
    xguess .= clamp.(xguess, vcat(ocp.set.smin, ocp.set.ξmin), vcat(ocp.set.smax, ocp.set.ξmax))
    uguess .= clamp.(uguess, ocp.set.umin, ocp.set.umax)
    pguess = !with_P ? nothing :
             (popt !== nothing && all(isfinite, popt)) ? interp(topt, popt, tguess) :
             _lyapunov_vech(ocp, fun, xguess, uguess, tguess)
    xr = _xr_traj(fun, ref, xguess, tguess, T)

    # ---- Evaluate Jacobian / diffusion guesses (nzval vectors) ----
    aguess = reduce(hcat, [float(A_fun(xguess[:, j], uguess[:, j], tguess[j], xr[:, j], dt, par_array)) for j in eachindex(tguess)])
    bguess = B_fun !== nothing ? reduce(hcat, [float(B_fun(xguess[:, j], uguess[:, j], tguess[j], xr[:, j], dt, par_array)) for j in eachindex(tguess)]) : zeros(0, N)
    gguess = reduce(hcat, [float(G_fun(xguess[:, j], uguess[:, j], tguess[j], xr[:, j], dt, par_array)) for j in eachindex(tguess)])
    cguess = C_fun !== nothing ? reduce(hcat, [float(C_fun(xguess[:, j], tguess[j], dt, par_array)) for j in eachindex(tguess)]) : zeros(0, N)
    hguess = H_fun !== nothing ? reduce(hcat, [float(H_fun(xguess[:, j], tguess[j], dt, par_array)) for j in eachindex(tguess)]) : zeros(0, N)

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
    build_iniguess(det | sooc, u) -> nothing
    build_iniguess(det | sooc, sol::AbstractSolution) -> nothing
    build_iniguess(det | sooc, xopt, uopt, topt; popt=nothing) -> nothing

Populate `ini` from an open-loop control guess `u` (the discrete mean
dynamics are rolled out from `s0`), from a previous solution `sol` (`det.sol`,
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
    sooc.ini = _openloop_iniguess(sooc.ocp, sooc.fun, xopt, uopt, topt; popt, with_P=true)
    return nothing
end

function build_iniguess(det::Det, xopt::AbstractMatrix, uopt::AbstractMatrix, topt::AbstractVector)
    det.ini = _openloop_iniguess(det.ocp, det.fun, xopt, uopt, topt; with_P=false)
    return nothing
end

build_iniguess(prob::Union{Det,Sooc}, uguess::_UGuess) =
    build_iniguess(prob, _rollout(prob.ocp, prob.fun, uguess)...)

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
solution `sol` (`det.sol`, `sooc.sol` or `soffc.sol`), or from a mean trajectory
`(xopt, uopt, topt)`. The Riccati quantities (`K`, `L`, `S`, `P⁻`, `Σ`) are
completed by a (delay-free) discrete LQG solve around the trajectory, stored in
`soffc.lqg`, unless given (`Kopt`, …, typically from a saved SOFFC file).

From `det.sol` or `sooc.sol` only `x` and `u` are used. From a SOFFC solution
(`soffc.sol`) its `P⁻`, `S` and, when present, `Σ` are reloaded as well; the gains
still come from the LQG solve.

The recommended guess for a SOFFC solve is the LQG completion of the
deterministic solution:

```julia
det_prob = build_det(prob)
solve!(det_prob; init=0.0)
soffc_prob = build_soffc(prob)
solve!(soffc_prob; init=det_prob.sol)
```

`chance_bounds` (default `true`) is forwarded to the LQG completion, which then
fills `ini.σ`, the guess of the chance-constrained model.
"""
function build_iniguess(soffc::Soffc,
    xopt::AbstractMatrix, uopt::AbstractMatrix, topt::AbstractVector;
    Kopt=nothing, Lopt=nothing, sopt=nothing,
    popt=nothing, σopt=nothing, chance_bounds::Union{Bool,Symbol}=true)

    # the open-loop covariance is not needed: the LQG provides P⁻
    ini = _openloop_iniguess(soffc.ocp, soffc.fun, xopt, uopt, topt; with_P=false)
    tguess = ini.t

    if isnothing(Kopt)
        @info "Completing initial guess with LQG solution."
        soffc.lqg = build_lqg(soffc.ocp, soffc.fun, ini.x, ini.u, tguess; δ=0.0)
        solve!(soffc.lqg; chance_bounds=chance_bounds)

        Kguess = stack_to_3d(soffc.lqg.K)
        Lguess = stack_to_3d(soffc.lqg.L)
        sguess = mat_to_vech(soffc.lqg.S)
        pguess = mat_to_vech(soffc.lqg.P⁻)
        σguess = mat_to_vech(soffc.lqg.Σ)
    else
        @info "Creating initial guess from loaded file."
        Kguess = interp(topt, stack_to_3d(Kopt), tguess)
        Lguess = interp(topt, stack_to_3d(Lopt), tguess)
        sguess = interp(topt, sopt, tguess)
        pguess = interp(topt, popt, tguess)
        σguess = interp(topt, σopt, tguess)
    end

    soffc.ini = Iniguess(ini.x, ini.u, tguess, ini.a, ini.b, ini.c, ini.g, ini.h,
        Kguess, Lguess, sguess, pguess, σguess)
    return nothing
end

build_iniguess(soffc::Soffc, uguess::_UGuess; chance_bounds::Union{Bool,Symbol}=true) =
    build_iniguess(soffc, _rollout(soffc.ocp, soffc.fun, uguess)...; chance_bounds)

build_iniguess(soffc::Soffc, sol::AbstractSolution; chance_bounds::Union{Bool,Symbol}=true) =
    build_iniguess(soffc, sol.x, sol.u, sol.t; chance_bounds)

# From a SOFFC solution: x, u and the gains as above (LQG solve around x, u), then
# the solution's own P⁻, S and (when it has one) Σ, interpolated if the grids differ.
function build_iniguess(soffc::Soffc, sol::SoffcSolution; chance_bounds::Union{Bool,Symbol}=true)
    build_iniguess(soffc, sol.x, sol.u, sol.t; chance_bounds)
    ini = soffc.ini
    onto(v) = (size(v, 2) == length(ini.t) && sol.t ≈ ini.t) ? v : interp(sol.t, v, ini.t)
    ini.p .= onto(sol.p)
    ini.s .= onto(sol.s)
    sol.σ === nothing || (ini.σ .= onto(sol.σ))
    @info "Initial guess from a SOFFC solution: P⁻, S$(sol.σ === nothing ? "" : ", Σ") reloaded, gains from the LQG solve."
    return nothing
end
