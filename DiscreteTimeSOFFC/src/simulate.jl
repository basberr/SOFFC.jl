"""
    simulate!(traj, soffc; ff_control, fix_bounds, cost_approx=true, ξ0, sim_par) -> (expected_cost, cost_std)

Run `traj.n` Monte-Carlo closed-loop trajectories in parallel.

State and control history are written directly into the pre-allocated 3-D arrays
`traj.xs` (nx × N × n) and `traj.us` (nu × N × n).

Handles explicit state-augmentation for sensory delays of `δ` steps: the
augmented state is `x̃ = [xₜ; xₜ₋₁; …; xₜ₋δ]` and observations are taken
from the most-delayed block.

# Keyword arguments
- `ff_control`    : use only the open-loop feedforward control (skip feedback)
- `fix_bounds`    : clip states and controls to their box constraints (`true`,
                    or `:state` / `:control` only). The true state is projected
                    onto its box at t = 1 and after every step, so the sensors,
                    the recorded `traj.xs` and the costs all see the clamped
                    state; the estimate `x̂` is never clamped.
- `cost_approx`   : `true` (default) evaluates `ℓ + ℓ_mean` and
                    `ϕ + ϕ_mean` along the nominal trajectory and adds the
                    sampled quadratic deviations `dx'Q dx + du'R du` and
                    `dx_N'Qf dx_N`. With `cross_terms=true`, this also includes
                    the mixed state–control term. The weights `Q`, `R`, and `Qf` come
                    from the half-Hessians of `ℓ` and `ϕ` alone, evaluated
                    along the nominal trajectory.
                    `false` evaluates the original running and terminal costs,
                    including any optional mean-only terms, along each
                    simulated trajectory.
- `x0` and `x0_idx` override the sampled initial state or selected rows.
  Use a vector for all trials or a matrix with one column per trial.
  Other rows retain their marginal distribution. Use `ξ0` alone as
  shorthand for `x0` with `x0_idx=dim.idx_ξ`.
- `ξ0`            : controls the true `ξ` part of the initial condition.
                    `nothing` → sample from the prior; `Vector{Float64}` of
                    length `nξ` → same value for all trajectories;
                    `Matrix{Float64}` of size `(nξ, n)` → one column per
                    trajectory (use this to pass pre-sampled Bernoulli,
                    Gaussian, etc. draws).
- `sim_par`       : parameter values of the true plant, overriding
                    `soffc.data.par` (a NamedTuple, e.g. `(Apert=300.0,)`). The
                    plant (true dynamics, process noise and observations) uses
                    them, while the controller keeps `soffc.data.par`: policy,
                    Kalman gain and the internal model of the estimator. Use it
                    to apply a policy optimized for one condition in another
                    (e.g. a null-field policy in a force field). The cost terms
                    use `soffc.data.par`. `nothing` (default): plant = model.

# Returns
`cost_std` is the sample standard deviation of costs over successful trials.
It is zero for one successful trial.

A trajectory that diverges (non-finite samples, or a `DomainError` in the model
functions) does not throw: its samples after the failure and its cost are `NaN`, a
warning is issued, and the means and the expected cost are taken over the finite
trajectories only (`NaN` if there are none).
"""
function simulate!(traj::Traj, soffc::Soffc;
                   ff_control::Bool=false, fix_bounds::Union{Bool,Symbol}=false,
                   cost_approx::Bool=true,
                   x0=nothing, x0_idx=nothing, ξ0=nothing,
                   sim_par::Union{Nothing,NamedTuple}=nothing)

    (; n) = traj
    (; lqg, sol, fun, data) = soffc
    lqg === nothing && error("simulate!(traj, soffc): solve! the SOFFC problem first.")
    (; dim, par, bounds) = data
    (; f_fun, g_fun, G_fun, H_fun, ℓ_fun, ϕ_fun, Q_fun, Qf_fun, R_fun,
       i_nnzG, i_nnzH, i_nnzQ, i_nnzQf, i_nnzR) = fun
    (; N, nx, nu, ny, nw, nn) = dim
    (; u_min, u_max, x_min, x_max) = bounds
    (; P0) = lqg

    T = sol.T

    # ---- Delay-augmented helper functions --------------------------------
    function f_fun_aug(x_aug, u, t, x̄, dt, par_array)
        xt₊1       = f_fun(x_aug[1:nx], u, t, x̄, dt, par_array)
        x_aug_next = circshift(x_aug, nx)
        x_aug_next[1:nx] .= xt₊1
        return x_aug_next
    end

    function G_fun_aug(x_aug, u, t, x̄, dt, par_array)
        G_aug          = zeros(length(x_aug), nw)
        G_aug[1:nx, :] .= vec2mat(G_fun(x_aug[1:nx], u, t, x̄, dt, par_array), nx, nw, i_nnzG)
        return G_aug
    end

    function g_fun_aug(x_aug, t, mean, dt, par_array)
        x_δ = x_aug[end-nx+1:end]   # most-delayed block → corresponds to t-δ
        return g_fun(x_δ, t, mean, dt, par_array)
    end

    function H_fun_aug(x_aug, t, mean, dt, par_array)
        x_δ = x_aug[end-nx+1:end]
        return vec2mat(H_fun(x_δ, t, mean, dt, par_array), ny, nn, i_nnzH)
    end
    # ----------------------------------------------------------------------

    ū         = sol.u
    x̄         = sol.x
    par_array = _trajectory_parameters(par, T)
    # true plant (dynamics, process noise, observations): par, or par updated with sim_par;
    # the controller (policy, K, estimator's internal model) always uses par
    par_plant = isnothing(sim_par) ? par_array : _trajectory_parameters(update_par(par; sim_par...), T)

    dt = T / (N - 1)
    # the gains are delay-augmented (bi-level approximation with par.δ > 0) iff
    # the LQG state is larger than nx
    δ  = size(lqg.A[1], 1) ÷ nx - 1

    xmin = x_min
    xmax = x_max

    xₙ₀ = x̄[:, 1]
    Σ0 = Symmetric(P0[1:nx, 1:nx])

    K  = lqg.K
    L  = lqg.L


    # Per-trajectory initial conditions (augmented for delays)
    draw = _initial_sampler(dim, xₙ₀, Σ0, traj.n, x0, x0_idx, ξ0)
    seeds = rand(UInt64, n)

    # Temporary buffer for a priori filter estimates x̂⁻ (used to compute empirical P⁻)
    x̂⁻s = Array{eltype(traj.x̂s)}(undef, nx, N, n)

    # ---- Main Monte-Carlo loop ------------------------------------------
    Threads.@threads for i in 1:n

        rng = Random.Xoshiro(seeds[i])
        χi = repeat(draw(rng, i), δ + 1)
        χ̂i = repeat(xₙ₀, δ + 1)
        χ̄i = copy(χ̂i)

        # Views into the pre-allocated 3-D output arrays
        xi   = view(traj.xs, :, :, i)   # nx × N
        x̂i   = view(traj.x̂s, :, :, i)   # nx × N
        x̂⁻i  = view(x̂⁻s,     :, :, i)   # nx × N
        ui   = view(traj.us, :, :, i)   # nu × N

        # fix_bounds on the state: the true state is projected onto its box at t = 1 and
        # right after every step, so the sensors, the next step and the record all see it
        if _fix_state(fix_bounds)
            for j in 0:δ
                blk = view(χi, j*nx+1:(j+1)*nx)
                blk .= clamp.(blk, xmin, xmax)
            end
        end
        xi[:, 1]  .= χi[1:nx]
        x̂i[:, 1]  .= χ̂i[1:nx]
        x̂⁻i[:, 1] .= χ̂i[1:nx]

        t = 1
        try
        for outer t in 1:N-1

            Lt   = L[t]
            Kt₊1 = K[t+1]
            x̄t  = x̄[:, t]
            ūt   = ū[:, t]

            xt = view(χi, 1:nx)

            δut = -Lt * (χ̂i - χ̄i)
            ut  = ff_control ? copy(ūt) : ūt .+ δut
            _fix_control(fix_bounds) && (ut .= clamp.(ut, u_min, u_max))

            # Real state propagation
            ωt   = randn(rng, nw)
            tval = (t - 1) * dt
            χi   .= f_fun_aug(χi, ut, tval, x̄t, dt, par_plant) .+
                    G_fun_aug(χi, ut, tval, x̄t, dt, par_plant) * ωt
            _fix_state(fix_bounds) && (xt .= clamp.(xt, xmin, xmax))

            # Observation at t+1
            ηt₊1 = randn(rng, nn)
            yt₊1 = g_fun_aug(χi, t * dt, x̄[:, max(1, t + 1 - δ)], dt, par_plant) .+
                   H_fun_aug(χi, t * dt, x̄[:, max(1, t + 1 - δ)], dt, par_plant) * ηt₊1

            # Kalman update
            χ̂i⁻  = f_fun_aug(χ̂i, ut, tval, x̄t, dt, par_array)
            ŷt₊1 = g_fun_aug(χ̂i⁻, t * dt, x̄[:, max(1, t + 1 - δ)], dt, par_array)
            χ̂i   .= χ̂i⁻ .+ Kt₊1 * (yt₊1 .- ŷt₊1)

            # Advance nominal trajectory history
            χ̄i    = circshift(χ̄i, nx)
            χ̄i[1:nx] .= x̄[:, t+1]

            xi[:, t+1]  .= χi[1:nx]
            x̂⁻i[:, t+1] .= χ̂i⁻[1:nx]
            x̂i[:, t+1]  .= χ̂i[1:nx]
            ui[:, t]    .= ut
        end
        catch e
            # a diverged trajectory can hit e.g. sqrt/log of a negative number
            e isa DomainError || rethrow()
            xi[:, t+1:end] .= NaN; x̂⁻i[:, t+1:end] .= NaN; x̂i[:, t+1:end] .= NaN; ui[:, t:end] .= NaN
        end
        ui[:, N] .= ū[:, N]  # terminal slot is unused by dynamics; copy nominal so traj.ū[:,N] is meaningful
    end

    # ---- Diverged trajectories (non-finite samples) ----------------------
    ok = [_finite_traj(traj.xs, i) && _finite_traj(traj.x̂s, i) && _finite_traj(traj.us, i) for i in 1:n]
    _warn_diverged(ok)

    # ---- Sample means and empirical covariances (over finite trajectories) ---
    traj.t = copy(sol.t)
    traj.x̄  .= _mean_ok(traj.xs, ok)
    traj.x̂̄  .= _mean_ok(traj.x̂s, ok)
    traj.ū  .= _mean_ok(traj.us, ok)

    n_ok = count(ok)
    e⁻ = traj.xs[:, :, ok] .- x̂⁻s[:, :, ok]
    e⁺ = traj.xs[:, :, ok] .- traj.x̂s[:, :, ok]
    ē⁻ = n_ok > 0 ? dropdims(mean(e⁻; dims=3); dims=3) : fill(NaN, nx, N)
    ē⁺ = traj.x̄ .- traj.x̂̄
    x̂_ok = traj.x̂s[:, :, ok]
    for k in 1:N
        if n_ok > 1
            ec⁻ = e⁻[:, k, :] .- ē⁻[:, k]
            traj.P⁻[:, :, k] = (ec⁻ * ec⁻') / (n_ok - 1)
            ec⁺ = e⁺[:, k, :] .- ē⁺[:, k]
            traj.P⁺[:, :, k] = (ec⁺ * ec⁺') / (n_ok - 1)
            x̂c = x̂_ok[:, k, :] .- traj.x̂̄[:, k]
            traj.Σ[:, :, k] = (x̂c * x̂c') / (n_ok - 1)
        else
            traj.P⁻[:, :, k] .= NaN
            traj.P⁺[:, :, k] .= NaN
            traj.Σ[:, :, k] .= NaN
        end
    end

    # ---- Cost evaluation ------------------------------------------------
    traj.costs .= 0.0

    # Second-order estimate: Hessians Q, R, Qf (as built by build_funcs from ℓ/ϕ, without
    # the mean-only terms; Q and R carry the dt factor, ℓ_expr = r·dt·ℓ) along the nominal
    # trajectory, as in the NLP objective: shared by all samples
    N_fun = soffc.backend.cross_terms ? fun.N_fun : nothing
    if cost_approx
        mixed = isnothing(N_fun) ? nothing : [reshape(N_fun(x̄[:, j], ū[:, j], (j-1)*dt,
            x̄[:, j], dt, par_array), nx, nu) for j in 1:N-1]
        Q_nom = [vec2symm(Q_fun(x̄[:, t], ū[:, t], (t - 1) * dt, x̄[:, t], dt, par_array), nx, i_nnzQ) for t in 1:N-1]
        R_nom = [vec2symm(R_fun(x̄[:, t], ū[:, t], (t - 1) * dt, x̄[:, t], dt, par_array), nu, i_nnzR) for t in 1:N-1]
        Qf_nom = vec2symm(Qf_fun(x̄[:, N], (N - 1) * dt, x̄[:, N], par_array), nx, i_nnzQf)
    end

    Threads.@threads for i in findall(ok)   # diverged trajectories: cost NaN, never evaluated
        for t in 1:N
            xt  = traj.xs[:, t, i]
            ut  = traj.us[:, t, i]
            x̄t = x̄[:, t]
            tval = (t - 1) * dt

            if cost_approx
                if t < N
                    ūt = ū[:, t]
                    traj.costs[i] += (xt .- x̄t)' * Q_nom[t] * (xt .- x̄t) +
                                     (ut .- ūt)' * R_nom[t] * (ut .- ūt)
                    isnothing(mixed) || (traj.costs[i] += 2 * dot(xt - x̄t, mixed[t], ut - ūt))
                else
                    traj.costs[i] += (xt .- x̄t)' * Qf_nom * (xt .- x̄t)
                end
            elseif t < N
                traj.costs[i] += ℓ_fun(xt, ut, tval, x̄t, dt, par_array)
            else
                traj.costs[i] += ϕ_fun(xt, tval, x̄t, par_array)
            end
        end
    end

    # ---- Add nominal-trajectory cost (second-order estimate only) --------
    if cost_approx
        cost_mean = 0.0
        for t in 1:N
            x̄t = x̄[:, t]
            tval = (t - 1) * dt
            if t < N
                cost_mean += ℓ_fun(x̄t, ū[:, t], tval, x̄t, dt, par_array)
            else
                cost_mean += ϕ_fun(x̄t, tval, x̄t, par_array)
            end
        end
        traj.costs .+= cost_mean
    end
    traj.costs[.!ok] .= NaN

    return _cost_stats(traj.costs, ok)
end

"""
    simulate!(traj, sooc; fix_bounds=false, ξ0=nothing) -> (expected_cost, cost_std)

Open-loop Monte-Carlo simulation: `traj.n` rollouts driven by the nominal
feedforward control `ū*(t)` from a solved `Sooc`, with no filter or feedback.

Only `traj.xs`, `traj.x̄`, `traj.ū`, `traj.P⁻`, `traj.P⁺` (both equal to the
empirical open-loop `Cov(x)`), `traj.costs`, and `traj.t` are populated.
Filter/control-sample fields (`x̂s`, `x̂̄`, `us`, `Σ`) retain the NaN placeholders
set by `Traj(sooc)`. Cost is always evaluated with the true nonlinear `ℓ/ϕ`.

# Keyword arguments
- `fix_bounds` : clip states to `[xmin, xmax]` (projected at t = 1 and after every
                 step, as recorded) and controls to `[u_min, u_max]`.
- `x0` and `x0_idx` override the sampled initial state or selected rows.
  Use a vector for all trials or a matrix with one column per trial.
  Other rows retain their marginal distribution. Use `ξ0` alone as
  shorthand for `x0` with `x0_idx=dim.idx_ξ`.
- `ξ0`         : controls the true `ξ` part of the initial condition
                 (same semantics as `simulate!(traj, soffc)`).

# Returns
`cost_std` is the sample standard deviation over successful trials, as in `simulate!(traj, soffc)`.
Diverged trajectories are handled in the same way.
"""
function simulate!(traj::Traj, sooc::Sooc;
                   fix_bounds::Union{Bool,Symbol}=false,
                   x0=nothing, x0_idx=nothing, ξ0=nothing)

    (; n) = traj
    isnan(sooc.cost) && error("simulate!(traj, sooc): solve! the SOOC problem first.")
    (; dim, par, bounds) = sooc.data
    (; sol, fun) = sooc
    (; f_fun, G_fun, ℓ_fun, ϕ_fun, i_nnzG) = fun
    (; N, nx, nw) = dim
    (; u_min, u_max, x_min, x_max) = bounds

    T = sol.T

    ū         = sol.u
    x̄_nom     = sol.x
    par_array = _trajectory_parameters(par, T)

    dt = T / (N - 1)

    xmin = x_min
    xmax = x_max

    xₙ₀ = x̄_nom[:, 1]
    draw = _initial_sampler(dim, xₙ₀, bounds.P0, n, x0, x0_idx, ξ0)
    seeds = rand(UInt64, n)

    # Open-loop control trajectory (clamped once if requested, so dynamics, traj.ū, and cost agree)
    ū_eff = _fix_control(fix_bounds) ? clamp.(ū, u_min, u_max) : copy(ū)

    # ---- Main Monte-Carlo loop ------------------------------------------
    Threads.@threads for i in 1:n
        xi = view(traj.xs, :, :, i)   # nx × N
        rng = Random.Xoshiro(seeds[i])
        xt = draw(rng, i)
        _fix_state(fix_bounds) && (xt .= clamp.(xt, xmin, xmax))   # projected after every step too
        xi[:, 1] .= xt

        t = 1
        try
        for outer t in 1:N-1
            ut  = ū_eff[:, t]
            x̄t = x̄_nom[:, t]
            tval = (t - 1) * dt

            ωt = randn(rng, nw)
            xt .= f_fun(xt, ut, tval, x̄t, dt, par_array) .+
                  vec2mat(G_fun(xt, ut, tval, x̄t, dt, par_array), nx, nw, i_nnzG) * ωt
            _fix_state(fix_bounds) && (xt .= clamp.(xt, xmin, xmax))
            xi[:, t+1] .= xt
        end
        catch e
            e isa DomainError || rethrow()   # diverged trajectory
            xi[:, t+1:end] .= NaN
        end
    end

    ok = [_finite_traj(traj.xs, i) for i in 1:n]
    _warn_diverged(ok)

    # ---- Summary statistics (over the finite trajectories only) ---------
    traj.t  = copy(sol.t)
    traj.x̄ .= _mean_ok(traj.xs, ok)
    traj.ū  = ū_eff

    n_ok = count(ok)
    x_ok = traj.xs[:, :, ok]
    for k in 1:N
        if n_ok > 1
            xc = x_ok[:, k, :] .- traj.x̄[:, k]
            traj.P⁻[:, :, k] = (xc * xc') / (n_ok - 1)
            traj.P⁺[:, :, k] .= traj.P⁻[:, :, k]
        else
            traj.P⁻[:, :, k] .= NaN
            traj.P⁺[:, :, k] .= NaN
        end
    end

    # ---- Cost evaluation ------------------------------------------------
    traj.costs .= 0.0

    Threads.@threads for i in findall(ok)   # diverged trajectories: cost NaN, never evaluated
        for t in 1:N
            xt   = traj.xs[:, t, i]
            ut   = ū_eff[:, t]
            x̄t  = x̄_nom[:, t]
            tval = (t - 1) * dt
            if t < N
                traj.costs[i] += ℓ_fun(xt, ut, tval, x̄t, dt, par_array)
            else
                traj.costs[i] += ϕ_fun(xt, tval, x̄t, par_array)
            end
        end
    end
    traj.costs[.!ok] .= NaN

    return _cost_stats(traj.costs, ok)
end

"""
    simulate!(traj, deter; fix_bounds=false) -> (cost, 0.0)

Noise-free simulation of the deterministic solution: roll the discrete mean
dynamics `x_{k+1} = f(x_k, u_k)` out from `deter.sol.x[:, 1]` under the open-loop
controls `deter.sol.u`, and evaluate `Σℓ + ϕ` along the result (equal to
`deter.cost` up to the solver's feasibility tolerance, since the NLP uses the same step). There is a single
trajectory (`traj.n == 1`, see `Traj(deter)`); the returned standard deviation is
`0.0`, for the same `(mean, std)` form as the stochastic methods.

Results are written into `traj.xs` (nx × N × 1), `traj.x̄`, `traj.ū`, `traj.t`
and `traj.costs[1]`. `fix_bounds` clamps `x`/`u` to their boxes (`true`,
`:state` or `:control`).
"""
function simulate!(traj::Traj, det::Det; fix_bounds::Union{Bool,Symbol}=false)
    (; sol, fun, data) = det
    (; N, nx) = data.dim
    (; u_min, u_max, x_min, x_max) = data.bounds
    isnan(det.cost) && error("simulate!(traj, det): solve! the Det problem first.")

    T = sol.T
    dt = T / (N - 1)
    par_array = _trajectory_parameters(data.par, T)
    xmin, xmax = x_min, x_max

    xs = zeros(nx, N)
    xs[:, 1] .= sol.x[:, 1]
    _fix_state(fix_bounds) && (xs[:, 1] .= clamp.(xs[:, 1], xmin, xmax))   # solver bound relaxation
    us = _fix_control(fix_bounds) ? clamp.(sol.u, u_min, u_max) : copy(sol.u)
    for t in 1:N-1
        xt = xs[:, t]
        xs[:, t+1] .= fun.f_fun(xt, us[:, t], sol.t[t], xt, dt, par_array)
        _fix_state(fix_bounds) && (xs[:, t+1] .= clamp.(xs[:, t+1], xmin, xmax))
    end
    cost = sum(fun.ℓ_fun(xs[:, t], us[:, t], sol.t[t], xs[:, t], dt, par_array) for t in 1:N-1) +
           fun.ϕ_fun(xs[:, N], sol.t[N], xs[:, N], par_array)

    traj.t = copy(sol.t)
    traj.xs = reshape(xs, nx, N, 1)
    traj.x̄ = xs
    traj.ū = us
    traj.costs .= cost
    return cost, 0.0
end

# ---- Diverged trajectories --------------------------------------------------
_finite_traj(A, i) = all(isfinite, view(A, :, :, i))

function _warn_diverged(ok)
    all(ok) && return nothing
    @warn("Simulation diverged for $(count(!, ok)) of $(length(ok)) trajectories " *
          "(non-finite samples). Their costs are NaN; the means and the expected cost " *
          "use the $(count(ok)) finite trajectories only.")
end

# mean over the trajectories `ok` (3rd dimension); NaN if there are none
_mean_ok(A, ok) = any(ok) ? dropdims(mean(A[:, :, ok]; dims=3); dims=3) : fill(NaN, size(A, 1), size(A, 2))

# (expected cost, standard deviation) over the successful trajectories; NaN if there are none
function _cost_stats(costs, ok)
    c = costs[ok]
    isempty(c) && return NaN, NaN
    return mean(c), length(c) > 1 ? std(c) : 0.0
end

_fix_control(fb) = fb === true || fb === :control
_fix_state(fb) = fb === true || fb === :state

# Factor once per simulation. Singular priors can contain exactly known states,
# so clip negative eigenvalues without imposing the solver's positive floor.
function _initial_factor(Σ)
    S = Symmetric(Σ)
    F = cholesky(S; check=false)
    issuccess(F) && return Matrix(F.L)
    E = eigen(S)
    return E.vectors * Diagonal(sqrt.(max.(E.values, 0)))
end

# Prescribed rows affect the true initial state only. The remaining rows
# follow their marginal law, including exactly known (zero-variance) states.
function _initial_sampler(dim, mean, P, n, values, idx, ξ0)
    noise(rng, k) = isnothing(rng) ? randn(k) : randn(rng, k)
    if ξ0 !== nothing
        isnothing(values) && isnothing(idx) ||
            throw(ArgumentError("Use either ξ0 or x0 with optional x0_idx"))
        values, idx = ξ0, dim.idx_ξ
    end
    if values === nothing
        isnothing(idx) || throw(ArgumentError("x0_idx requires x0"))
        F = _initial_factor(P)
        return (rng, i) -> mean + F * noise(rng, length(mean))
    end
    rows = isnothing(idx) ? eachindex(mean) : collect(idx)
    !isempty(rows) && allunique(rows) && all(j -> j isa Integer && j in eachindex(mean), rows) ||
        throw(ArgumentError("Initial state indices must be distinct and in 1:$(dim.nx)"))
    k = length(rows)
    _shape("initial samples", values, values isa AbstractVector ? (k,) : (k, n))
    remaining = setdiff(eachindex(mean), rows)
    factor = isempty(remaining) ? nothing : _initial_factor(P[remaining, remaining])
    return function (rng, i)
        x = copy(mean)
        x[rows] .= values isa AbstractVector ? values : view(values, :, i)
        if factor !== nothing
            x[remaining] .+= factor * noise(rng, length(remaining))
        end
        return x
    end
end
