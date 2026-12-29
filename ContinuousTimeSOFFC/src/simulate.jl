"""
    simulate!(traj, soffc; cost_approx=true, kwargs...) -> (expected_cost, cost_std)
 
Simulate `traj.n` closed-loop roll-outs of the SOFFC-controlled stochastic
system and store the results in `traj`.

Results are written into `traj.xs` (nx × Nsim × n), `traj.x̂s` (nx × Nsim × n),
`traj.us` (nu × Nsim × n), `traj.costs` (n), `traj.t` (Nsim), `traj.x̄`, `traj.x̂̄`,
`traj.ū` (ensemble means), `traj.ē` (mean estimation error), `traj.P` and `traj.Σe`
(nx × nx × Nsim empirical estimation-error covariance `Cov(x - x̂)`), and `traj.Σ`
(nx × nx × Nsim empirical state-estimate covariance `Cov(x̂)`).

# Keyword arguments
- `cost_approx`          : `true` (default) evaluates `ℓ + ℓ_mean` and
                           `ϕ + ϕ_mean` along the nominal trajectory and adds
                           the sampled quadratic deviations `dx'Q dx + du'R du`
                           and `dx_T'Qf dx_T`. The weights `Q`, `R`, and `Qf`
                           come from the half-Hessians of `ℓ` and `ϕ` alone,
                           evaluated along the nominal trajectory.
                           With `ExaBackend(cross_terms=true)`, it also adds
                           `2 dx'N du` using the mixed half-Hessian of `ℓ`.
                           `false` evaluates the original running and terminal
                           costs, including any optional mean-only terms, along
                           each simulated trajectory.
- `force_discretization` : if `true`, try to match the SDE integrator to
                           `soffc.discretization`, and hold the step inputs
                           (`ū`, `K`, `L`) as that scheme does: `:euler_implicit`
                           uses the node-`k+1` values on (t_k, t_{k+1}] (the
                           node-1 values are never used and are replaced by
                           node 2's, as the NLP pins u₁ = u₂), `:euler` the
                           node-`k` values on [t_k, t_{k+1}), `:trapz` linear
                           interpolation. A spline through gains that jump
                           between nodes (e.g. K right after t = 0 with very
                           precise sensors) can overshoot to unstable values.
                           Collocation keeps `itp_type`. Reduced Exa always
                           samples x, u and L from `sol.nlp` and uses the
                           default split-step SDE integrator. Forcing the
                           discretization selects linear interpolation for K.
- `fix_bounds`           : if `true`, clamp the true physical state `x` to
                           `[xmin, xmax]` and the control `u` to `[u_min, u_max]`
                           during simulation (`:state` / `:control`: only one).
                           The state is projected onto its box at t = 0 and
                           after every integrator step, so the sensors, the
                           recorded `traj.xs` and the costs all see it. The
                           filter estimate `x̂` is never clamped.
- `adaptive`             : deprecated; ignored (a warning is issued if `true`).
                           Simulation always uses fixed-step integration on `ts`;
                           pass a smaller `dt` if finer resolution is needed.
- `ff_control`           : if `true`, disable feedback (L≡0), keeping only
                           feedforward.
- `itp_type`             : interpolation scheme for nominal trajectories
                           (`:cubicspline` or `:linear`); with
                           `force_discretization` and an Euler/trapz scheme,
                           it applies to the states only.
- `x0` and `x0_idx` override the sampled initial state or selected rows.
  Use a vector for all trials or a matrix with one column per trial.
  Other rows retain their marginal distribution. Use `ξ0` alone as
  shorthand for `x0` with `x0_idx=dim.idx_ξ`.
- `ξ0`                   : controls the true `ξ` part of the initial condition.
                           `nothing` → sample from the prior; `Vector{Float64}`
                           of length `nξ` → same value for all trajectories;
                           `Matrix{Float64}` of size `(nξ, n)` → one column per
                           trajectory (use this to pass pre-sampled Bernoulli,
                           Gaussian, etc. draws). The filter always starts at
                           the nominal mean `xₙ₀`.
- `dt`                   : step size for the uniform output grid (and SDE
                           integrator). Defaults to `T / (N - 1)` (the nominal
                           collocation spacing). Pass a smaller value for a
                           finer simulation/save grid; it is rounded to T/n
                           (with a warning) so that the grid ends at T.
- `sim_par`              : parameter values of the true plant, overriding
                           `soffc.data.par` (a NamedTuple, e.g. `(Apert=300.0,)`).
                           The plant (true dynamics, process noise and sensors)
                           uses them, while the controller keeps `soffc.data.par`:
                           policy, Kalman gain and the internal model of the
                           estimator. Use it to apply a policy optimized for one
                           condition in another (e.g. a null-field policy in a
                           force field). The cost terms use `soffc.data.par`.
                           `nothing` (default): plant = model.

# Returns
`cost_std` is the sample standard deviation of costs over successful trials.
It is zero for one successful trial.

A trajectory whose SDE solve fails (e.g. Newton divergence with `adaptive=false`) does
not throw: its samples after the failure and its cost are `NaN`, a warning is issued, and
the means and the expected cost are taken over the successful trajectories only
(`NaN` if none succeeded).
"""
function simulate!(traj::Traj, soffc::Soffc;
    cost_approx::Bool=true,
    force_discretization::Bool=false,
    fix_bounds::Union{Bool,Symbol}=false,
    adaptive::Bool=false,
    ff_control::Bool=false,
    itp_type::Symbol=:cubicspline,
    dt::Union{Nothing,Float64}=nothing,
    x0=nothing, x0_idx=nothing, ξ0=nothing,
    sim_par::Union{Nothing,NamedTuple}=nothing)

    (; lqg, sol, fun, data) = soffc
    lqg === nothing && error("simulate!(traj, soffc): solve! the SOFFC problem first.")
    (; dim, par, bounds) = data
    (; f_fun, g_fun, G_fun, H_fun, ℓ_fun, ϕ_fun, Q_fun, Qf_fun, R_fun,
        i_nnzG, i_nnzH, i_nnzQ, i_nnzQf, i_nnzR) = fun
    (; N, nx, ny, nu, nw, nn) = dim
    (; u_min, u_max, x_min, x_max) = bounds
    (; P0) = lqg

    T = sol.T
    ts, dt_sim = _sim_grid(T, N, dt)
    Nsim = length(ts)
    adaptive && @warn "simulate!: `adaptive = true` is deprecated and ignored; using fixed-step integration with `dt = $dt_sim`. Pass a smaller `dt` if finer resolution is needed." maxlog = 1

    # Reduced Exa solutions own the control midpoints and one-sided gains.
    # Sampling the node table again would smooth jumps and lose substeps.
    in_type, in_data = _input_itp(soffc.discretization, force_discretization, itp_type)
    K_itp = create_interp(sol.t, in_data(reshape(reduce(hcat, lqg.K), nx * ny, :)); type=in_type)
    K_at_ts = [reshape(get_interp(K_itp, t), nx, ny) for t in ts]
    if isnothing(sol.nlp)
        x̄_itp = create_interp(sol.t, @view(sol.x[1:nx, :]); type=itp_type)
        ū_itp = create_interp(sol.t, in_data(sol.u); type=in_type)
        L_itp = ff_control ? nothing :
                create_interp(sol.t, in_data(reshape(reduce(hcat, lqg.L), nu * nx, :)); type=in_type)
        x̄_at_ts = [get_interp(x̄_itp, t) for t in ts]
        ū_at_ts = [get_interp(ū_itp, t) for t in ts]
        L_at_ts = ff_control ? [zeros(nu, nx) for _ in ts] :
                  [reshape(get_interp(L_itp, t), nu, nx) for t in ts]
    else
        x̄_at_ts = map(sol.nlp.x, ts)
        ū_at_ts = map(sol.nlp.u, ts)
        L_at_ts = ff_control ? [zeros(nu, nx) for _ in ts] : map(sol.nlp.L, ts)
    end

    par_array = _at_time(get_par_array(par), T)
    # true plant (dynamics, process noise, sensors): par, or par updated with sim_par;
    # the controller (policy, K, estimator's internal model) always uses par
    par_plant = isnothing(sim_par) ? par_array : _at_time(get_par_array(update_par(par; sim_par...)), T)


    # ---- Bounds -----------------------------------------------------------------
    xmin = x_min
    xmax = x_max
    clamp_state = _fix_state(fix_bounds)
    fix_u = _fix_control(fix_bounds) ? u -> clamp.(u, u_min, u_max) : identity
    fix_x = clamp_state ? x -> clamp.(x, xmin, xmax) : identity

    # ---- Control policy, drift, and diffusion on grid node k --------------------
    control_policy(x̂, k) = fix_u(ū_at_ts[k] .- L_at_ts[k] * (x̂ .- x̄_at_ts[k]))

    function drift_fn(Z, k)
        x = fix_x(@view Z[1:nx])
        x̂ = @view Z[nx+1:end]
        u = control_policy(x̂, k)
        t = ts[k]
        x̄t = x̄_at_ts[k]
        fx = f_fun(x, u, t, x̄t, par_plant)
        fx̂ = f_fun(x̂, u, t, x̄t, par_array) .+
             K_at_ts[k] * (g_fun(x, t, x̄t, par_plant) .- g_fun(x̂, t, x̄t, par_array))
        return vcat(fx, fx̂)
    end

    function diff_fn(Z, k)
        x = fix_x(@view Z[1:nx])
        x̂ = @view Z[nx+1:end]
        u = control_policy(x̂, k)
        t = ts[k]
        x̄t = x̄_at_ts[k]
        Gmat = zeros(2nx, nw + nn)
        Gmat[1:nx, 1:nw] .= vec2mat(G_fun(x, u, t, x̄t, par_plant), nx, nw, i_nnzG)
        Gmat[nx+1:end, nw+1:end] .= K_at_ts[k] * vec2mat(H_fun(x, t, x̄t, par_plant), ny, nn, i_nnzH)
        return Gmat
    end

    # ---- Initial condition distribution -----------------------------------------
    xₙ₀ = Vector{Float64}(@view sol.x[1:nx, 1])
    Σ0 = Symmetric(@view P0[1:nx, 1:nx])
    draw = _initial_sampler(dim, xₙ₀, Σ0, traj.n, x0, x0_idx, ξ0)

    # ---- Native fixed-step SDE integration (thread-parallel, deterministic RNG) -
    method = _sde_method(soffc.discretization, force_discretization)
    if force_discretization && method !== :issem
        @info "Simulating using discretization matched to :$(soffc.discretization)"
    else
        @info "Simulating using robust SDE integration method"
    end

    traj.xs = fill(NaN, nx, Nsim, traj.n)
    traj.x̂s = fill(NaN, nx, Nsim, traj.n)
    traj.us = fill(NaN, nu, Nsim, traj.n)
    traj.Σe = zeros(nx, nx, Nsim)
    traj.P  = zeros(nx, nx, Nsim)
    traj.Σ  = zeros(nx, nx, Nsim)

    seeds = rand(UInt64, traj.n)
    ok = fill(false, traj.n)
    sqrt_dt = sqrt(dt_sim)
    n_noise = nw + nn

    Threads.@threads for i in 1:traj.n
        rng = Random.Xoshiro(seeds[i])
        x₀ = draw(rng, i)
        z = vcat(fix_x(x₀), xₙ₀)
        z_next = similar(z)
        dW = Vector{Float64}(undef, n_noise)

        traj.xs[:, 1, i] .= @view z[1:nx]
        traj.x̂s[:, 1, i] .= @view z[nx+1:end]
        traj.us[:, 1, i] .= control_policy(@view(z[nx+1:end]), 1)

        success = true
        for k in 1:Nsim-1
            randn!(rng, dW)
            dW .*= sqrt_dt
            if !_sde_step!(z_next, z, drift_fn, diff_fn, k, dt_sim, dW, method)
                success = false
                break
            end
            if clamp_state
                v = @view z_next[1:nx]
                v .= clamp.(v, xmin, xmax)
            end
            copyto!(z, z_next)
            traj.xs[:, k+1, i] .= @view z[1:nx]
            traj.x̂s[:, k+1, i] .= @view z[nx+1:end]
            traj.us[:, k+1, i] .= control_policy(@view(z[nx+1:end]), k + 1)
        end
        ok[i] = success
    end
    _warn_failed(ok)

    # ---- Nominal cost for the quadratic approximation (computed once) ----------
    nominal_cost = 0.0
    N_nom = nothing
    if cost_approx

        running_cost_nom = zeros(Nsim)
        final_cost_nom = 0.0
        # Hessians Q, R, Qf (as built by build_funcs from ℓ/ϕ, without the mean-only
        # terms) along the nominal trajectory, as in the NLP objective: shared by all samples
        Q_nom = Vector{Matrix{Float64}}(undef, Nsim)
        R_nom = Vector{Matrix{Float64}}(undef, Nsim)
        Qf_nom = zeros(nx, nx)
        if soffc.backend isa ExaBackend && soffc.backend.cross_terms
            N_fun = fun.user_fun.N_fun
            if N_fun !== nothing
                N_nom = [reshape(N_fun(x̄_at_ts[k], ū_at_ts[k], ts[k], x̄_at_ts[k], par_array), nx, nu)
                         for k in 1:Nsim]
            end
        end
        for k in 1:Nsim
            x̄t = x̄_at_ts[k]
            ūt = ū_at_ts[k]
            running_cost_nom[k] = ℓ_fun(x̄t, ūt, ts[k], x̄t, par_array)
            Q_nom[k] = vec2symm(Q_fun(x̄t, ūt, ts[k], x̄t, par_array), nx, i_nnzQ)
            R_nom[k] = vec2symm(R_fun(x̄t, ūt, ts[k], x̄t, par_array), nu, i_nnzR)
            if k == Nsim
                final_cost_nom = ϕ_fun(x̄t, ts[k], x̄t, par_array)
                Qf_nom = vec2symm(Qf_fun(x̄t, ts[k], x̄t, par_array), nx, i_nnzQf)
            end
        end
        for k in 1:Nsim-1
            if soffc.discretization == :euler
                nominal_cost += dt_sim * running_cost_nom[k]
            elseif soffc.discretization == :euler_implicit
                nominal_cost += dt_sim * running_cost_nom[k+1]
            else
                nominal_cost += 0.5dt_sim * (running_cost_nom[k] + running_cost_nom[k+1])
            end
        end
        nominal_cost += final_cost_nom
    end

    # ---- Cost integration (inline, no running_costs array) ----------------------
    traj.costs .= NaN   # stays NaN for failed trajectories

    Threads.@threads for i in findall(ok)
        cost_i = 0.0
        prev_rc = 0.0

        for k in 1:Nsim
            xt = @view traj.xs[:, k, i]
            ut = @view traj.us[:, k, i]
            x̄t = x̄_at_ts[k]

            rc = if cost_approx
                ūt = ū_at_ts[k]
                dx = xt .- x̄t
                du = ut .- ūt
                cross_cost = N_nom === nothing ? 0.0 : 2 * dot(dx, N_nom[k], du)
                dx' * Q_nom[k] * dx + du' * R_nom[k] * du + cross_cost
            else
                ℓ_fun(xt, ut, ts[k], x̄t, par_array)
            end

            if k > 1
                if soffc.discretization == :euler
                    cost_i += dt_sim * prev_rc
                elseif soffc.discretization == :euler_implicit
                    cost_i += dt_sim * rc
                else
                    cost_i += 0.5dt_sim * (prev_rc + rc)
                end
            end

            if k == Nsim
                if cost_approx
                    dx = xt .- x̄_at_ts[k]
                    cost_i += dx' * Qf_nom * dx
                else
                    cost_i += ϕ_fun(xt, ts[k], x̄t, par_array)
                end
            end

            prev_rc = rc
        end

        traj.costs[i] = cost_i + nominal_cost
    end

    # ---- Summary statistics -----------------------------------------------------
    # (over the successful trajectories only; NaN if none succeeded)
    traj.t = ts
    traj.x̄ = _mean_ok(traj.xs, ok)
    traj.x̂̄ = _mean_ok(traj.x̂s, ok)
    traj.ū = _mean_ok(traj.us, ok)

    traj.ē = traj.x̄ .- traj.x̂̄               # nx × Nsim — mean estimation error

    n_ok = count(ok)
    e = traj.xs[:, :, ok] .- traj.x̂s[:, :, ok]   # nx × Nsim × n_ok
    x̂_ok = traj.x̂s[:, :, ok]
    for k in 1:Nsim
        if n_ok > 1
            ec = e[:, k, :] .- traj.ē[:, k]       # centered estimation error
            Pk = (ec * ec') / (n_ok - 1)
            traj.Σe[:, :, k] = Pk
            traj.P[:, :, k]  = Pk
            x̂c = x̂_ok[:, k, :] .- traj.x̂̄[:, k]   # centered state estimate
            traj.Σ[:, :, k]  = (x̂c * x̂c') / (n_ok - 1)
        else
            traj.Σe[:, :, k] .= NaN
            traj.P[:, :, k]  .= NaN
            traj.Σ[:, :, k]  .= NaN
        end
    end

    return _cost_stats(traj.costs, ok)
end

"""
    simulate!(traj, sooc; kwargs...) -> (expected_cost, cost_std)

Open-loop Monte-Carlo simulation: `traj.n` rollouts of the stochastic system
driven by the nominal feedforward control `ū*(t)` from a solved `Sooc`.

`traj.xs`, `traj.x̄`, `traj.ū` (nominal control, evaluated at the save grid),
`traj.P` (empirical open-loop state covariance), `traj.costs`,
and `traj.t` are populated. Filter/control-sample fields (`x̂s`, `x̂̄`, `us`, `ē`, `Σe`)
retain the NaN placeholders set by `Traj(sooc)` — there is no filter or feedback in an
SOOC rollout.

# Keyword arguments
- `force_discretization` : match the SDE integrator to `sooc.discretization`, and
                           hold `ū` as that scheme does (see `simulate!(traj, soffc)`).
- `fix_bounds`           : clamp `x` to `[xmin, xmax]` and `u` to `[u_min, u_max]`.
- `adaptive`             : deprecated; ignored (a warning is issued if `true`).
                           Simulation always uses fixed-step integration on `ts`.
- `itp_type`             : interpolation scheme (`:cubicspline` or `:linear`).
- `x0` and `x0_idx` override the sampled initial state or selected rows.
  Use a vector for all trials or a matrix with one column per trial.
  Other rows retain their marginal distribution. Use `ξ0` alone as
  shorthand for `x0` with `x0_idx=dim.idx_ξ`.
- `ξ0`                   : initial `ξ` condition (see `simulate!(traj, soffc)` docs).
- `dt`                   : simulation step size (defaults to nominal collocation spacing),
                           rounded to T/n so that the grid ends at T.

# Returns
`cost_std` is the sample standard deviation over successful trials, as in `simulate!(traj, soffc)`.

A trajectory whose SDE solve fails (e.g. Newton divergence with `adaptive=false`) does
not throw: its samples after the failure and its cost are `NaN`, a warning is issued, and
the means and the expected cost are taken over the successful trajectories only
(`NaN` if none succeeded).
"""
function simulate!(traj::Traj, sooc::Sooc;
    force_discretization::Bool=false,
    fix_bounds::Union{Bool,Symbol}=false,
    adaptive::Bool=false,
    itp_type::Symbol=:cubicspline,
    dt::Union{Nothing,Float64}=nothing,
    x0=nothing, x0_idx=nothing, ξ0=nothing)

    isnan(sooc.cost) && error("simulate!(traj, sooc): solve! the SOOC problem first.")
    (; sol, fun, data) = sooc
    (; dim, par, bounds) = data
    (; f_fun, G_fun, ℓ_fun, ϕ_fun, i_nnzG) = fun
    (; N, nx, nw) = dim
    (; u_min, u_max, x_min, x_max) = bounds

    T = sol.T
    ts, dt_sim = _sim_grid(T, N, dt)
    Nsim = length(ts)
    adaptive && @warn "simulate!: `adaptive = true` is deprecated and ignored; using fixed-step integration with `dt = $dt_sim`. Pass a smaller `dt` if finer resolution is needed." maxlog = 1

    # ---- Pre-evaluated grid tables (thread-safe, evaluated once) ----------------
    if isnothing(sol.nlp)
        in_type, in_data = _input_itp(sooc.discretization, force_discretization, itp_type)
        ū_itp = create_interp(sol.t, in_data(sol.u); type=in_type)
        x̄_itp = create_interp(sol.t, sol.x; type=itp_type)
        ū = [get_interp(ū_itp,t) for t in ts]
        x̄ = [get_interp(x̄_itp,t) for t in ts]
    else
        ū, x̄ = map(sol.nlp.u,ts), map(sol.nlp.x,ts)
    end

    par_array = _at_time(get_par_array(par), T)

    # ---- Bounds -----------------------------------------------------------------
    xmin = x_min
    xmax = x_max
    clamp_state = _fix_state(fix_bounds)
    fix_u = _fix_control(fix_bounds) ? u -> clamp.(u, u_min, u_max) : identity
    fix_x = clamp_state ? x -> clamp.(x, xmin, xmax) : identity

    u_at_ts = map(fix_u,ū)

    # ---- Drift and diffusion (state x only, no filter) --------------------------
    drift_fn(Z, k) = f_fun(fix_x(Z), u_at_ts[k], ts[k], x̄[k], par_array)
    diff_fn(Z, k) = vec2mat(G_fun(fix_x(Z), u_at_ts[k], ts[k], x̄[k], par_array), nx, nw, i_nnzG)

    # ---- Initial condition distribution -----------------------------------------
    xₙ₀ = Vector{Float64}(@view sol.x[1:nx, 1])
    draw = _initial_sampler(dim, xₙ₀, bounds.P0, traj.n, x0, x0_idx, ξ0)

    # ---- Native fixed-step SDE integration (thread-parallel, deterministic RNG) -
    method = _sde_method(sooc.discretization, force_discretization)
    if force_discretization && method !== :issem
        @info "Simulating using discretization matched to :$(sooc.discretization)"
    else
        @info "Simulating using robust SDE integration method"
    end

    traj.xs = fill(NaN, nx, Nsim, traj.n)
    seeds = rand(UInt64, traj.n)
    ok = fill(false, traj.n)
    sqrt_dt = sqrt(dt_sim)

    Threads.@threads for i in 1:traj.n
        rng = Random.Xoshiro(seeds[i])
        x₀ = draw(rng, i)
        z = Vector{Float64}(fix_x(x₀))
        z_next = similar(z)
        dW = Vector{Float64}(undef, nw)
        traj.xs[:, 1, i] .= z

        success = true
        for k in 1:Nsim-1
            randn!(rng, dW)
            dW .*= sqrt_dt
            if !_sde_step!(z_next, z, drift_fn, diff_fn, k, dt_sim, dW, method)
                success = false
                break
            end
            if clamp_state
                z_next .= clamp.(z_next, xmin, xmax)
            end
            copyto!(z, z_next)
            traj.xs[:, k+1, i] .= z
        end
        ok[i] = success
    end
    _warn_failed(ok)

    # ---- Cost integration -------------------------------------------------------
    traj.costs .= NaN   # stays NaN for failed trajectories

    Threads.@threads for i in findall(ok)
        cost_i = 0.0
        prev_rc = 0.0

        for k in 1:Nsim
            xt = @view traj.xs[:, k, i]
            x̄t = x̄[k]
            rc = ℓ_fun(xt, u_at_ts[k], ts[k], x̄t, par_array)

            if k > 1
                if sooc.discretization == :euler
                    cost_i += dt_sim * prev_rc
                elseif sooc.discretization == :euler_implicit
                    cost_i += dt_sim * rc
                else
                    cost_i += 0.5dt_sim * (prev_rc + rc)
                end
            end

            k == Nsim && (cost_i += ϕ_fun(xt, ts[k], x̄t, par_array))

            prev_rc = rc
        end

        traj.costs[i] = cost_i
    end

    # ---- Summary statistics -----------------------------------------------------
    traj.t = ts
    traj.x̄ = _mean_ok(traj.xs, ok)           # over the successful trajectories only
    traj.ū = reduce(hcat, u_at_ts)
    n_ok = count(ok)
    traj.P = zeros(nx, nx, Nsim)
    x_ok = traj.xs[:, :, ok]
    for k in 1:Nsim
        if n_ok > 1
            xc = x_ok[:, k, :] .- traj.x̄[:, k]
            traj.P[:, :, k] = (xc * xc') / (n_ok - 1)
        else
            traj.P[:, :, k] .= NaN
        end
    end

    return _cost_stats(traj.costs, ok)
end

"""
    simulate!(traj, deter; kwargs...) -> (cost, 0.0)

Noise-free simulation of the deterministic solution: integrate the drift
`ẋ = f(x, u, t)` from the nominal initial state `deter.sol.x[:, 1]` under the
open-loop controls `deter.sol.u` (interpolated), and evaluate `∫ℓ + ϕ` along the
result. There is a single trajectory (`traj.n == 1`, see `Traj(deter)`); the
returned standard deviation is `0.0`, for the same `(mean, std)` form as the
stochastic methods.

Results are written into `traj.xs` (nx × Nsim × 1), `traj.x̄` (nx × Nsim),
`traj.ū` (nu × Nsim), `traj.t` and `traj.costs[1]`. With a fine `dt` the
cost approaches `deter.cost` up to the discretization error of the NLP.

# Keyword arguments
- `fix_bounds` : `true` clamps `x` to `[xmin, xmax]` and `u` to `[u_min, u_max]`
                 (`:state` / `:control` for one of them).
- `itp_type`   : control interpolation (`:cubicspline` or `:linear`).
- `dt`         : output grid step (defaults to `T / (N - 1)`, rounded to T/n so
                 that the grid ends at T); the ODE itself
                 is integrated adaptively (`Rodas5P`; step capped at `dt` when
                 `fix_bounds` clamps the state).
"""
function simulate!(traj::Traj, det::Det;
    fix_bounds::Union{Bool,Symbol}=false,
    itp_type::Symbol=:cubicspline,
    dt::Union{Nothing,Float64}=nothing)

    (; sol, fun, data) = det
    (; f_fun, ℓ_fun, ϕ_fun) = fun
    (; N, nx) = data.dim
    (; u_min, u_max, x_min, x_max) = data.bounds
    isnan(det.cost) && error("simulate!(traj, det): solve! the Det problem first.")

    T = sol.T
    ts, dt_sim = _sim_grid(T, N, dt)
    Nsim = length(ts)
    par_array = _at_time(get_par_array(data.par), T)

    ū_itp = if isnothing(sol.nlp)
        itp = create_interp(sol.t, sol.u; type=itp_type)
        s -> get_interp(itp, s)
    else
        sol.nlp.u
    end
    xmin, xmax = x_min, x_max
    fix_u = _fix_control(fix_bounds) ? u -> clamp.(u, u_min, u_max) : identity
    fix_x = _fix_state(fix_bounds) ? x -> clamp.(x, xmin, xmax) : identity
    control_policy(t) = fix_u(ū_itp(t))

    drift!(dx, x, _, t) = (dx .= f_fun(fix_x(x), control_policy(t), t, x, par_array))
    ode = SciMLBase.solve(SciMLBase.ODEProblem(drift!, fix_x(sol.x[:, 1]), (0.0, ts[end])), ODER.Rodas5P();
        saveat=ts, reltol=1e-8, abstol=1e-10, _proj_dtmax(_fix_state(fix_bounds), dt_sim)...,
        callback=_fix_state(fix_bounds) ? _clamp_state_cb(1:nx, xmin, xmax) : nothing)
    SciMLBase.successful_retcode(ode) ||
        @warn "Deterministic simulation stopped early: $(ode.retcode)."
    xs = reduce(hcat, ode.u)
    size(xs, 2) < Nsim && (xs = hcat(xs, repeat(xs[:, end], 1, Nsim - size(xs, 2))))
    _fix_state(fix_bounds) && (xs .= clamp.(xs, xmin, xmax))   # saveat interpolates between projected steps

    # Cost, with the quadrature rule of the NLP discretization
    us = reduce(hcat, [control_policy(t) for t in ts])
    rc = [ℓ_fun(xs[:, k], us[:, k], ts[k], xs[:, k], par_array) for k in 1:Nsim]
    run = det.discretization == :euler ? dt_sim * sum(rc[1:end-1]) :
          det.discretization == :euler_implicit ? dt_sim * sum(rc[2:end]) :
          0.5dt_sim * sum(rc[1:end-1] .+ rc[2:end])
    cost = run + ϕ_fun(xs[:, end], ts[end], xs[:, end], par_array)

    traj.t = ts
    traj.xs = reshape(xs, nx, Nsim, 1)
    traj.x̄ = xs
    traj.ū = us
    traj.costs .= cost
    return cost, 0.0
end

# Uniform simulation grid over [0, T] and its step: `dt` (default T/(N-1)) is
# rounded to T/n so that the grid ends exactly at T (the terminal cost is
# evaluated there), with a warning when the requested `dt` does not divide T.
function _sim_grid(T, N, dt)
    dt === nothing && return collect(range(0.0, T; length=N)), T / (N - 1)
    n = max(1, round(Int, T / dt))
    dt_grid = T / n
    isapprox(dt_grid, dt; rtol=1e-9) ||
        @warn "simulate!: dt = $dt does not divide T = $T; using dt = $dt_grid ($n steps)."
    return collect(range(0.0, T; length=n + 1)), dt_grid
end

# ---- Step inputs under force_discretization -----------------------------------
# (interpolation type, data transform) for the quantities the NLP scheme holds over a
# step (ū, K, L): implicit Euler uses the node-(k+1) values on (t_k, t_{k+1}] and never
# the node-1 ones (u₁ = u₂ is pinned; K₁, L₁ are replaced by K₂, L₂ likewise), explicit
# Euler the node-k values on [t_k, t_{k+1}), trapz is linear. Otherwise: `itp_type`.
function _input_itp(disc::Symbol, force::Bool, itp_type::Symbol)
    force || return itp_type, identity
    disc == :euler_implicit && return :hold_right, M -> (M = copy(M); M[:, 1] .= M[:, 2]; M)
    disc == :euler && return :hold_left, identity
    disc in (:trapz, :implicit_midpoint) && return :linear, identity
    return itp_type, identity
end

# ---- Native fixed-step SDE integrators ----------------------------------------
function _sde_method(disc::Symbol, force::Bool)
    force || return :issem
    disc === :euler && return :em
    disc === :euler_implicit && return :implicit_em
    disc === :trapz && return :trapz
    return :issem
end

# Solve z - α * drift_fn(z, k_end) = rhs via Newton with ForwardDiff Jacobian.
function _newton_implicit_drift!(z_next::Vector{Float64}, z_init::Vector{Float64},
    rhs::Vector{Float64}, drift_fn, α::Float64, k_end::Int;
    tol::Float64=1e-10, maxiter::Int=12)
    copyto!(z_next, z_init)
    all(isfinite, z_next) || return false
    n = length(z_next)
    for _ in 1:maxiter
        fval = drift_fn(z_next, k_end)
        r = z_next .- α .* fval .- rhs
        all(isfinite, r) || return false
        maximum(abs, r) <= tol && return true
        Jf = ForwardDiff.jacobian(y -> drift_fn(y, k_end), z_next)
        all(isfinite, Jf) || return false
        A = -α .* Jf
        @inbounds for j in 1:n
            A[j, j] += 1.0
        end
        F = lu!(A; check=false)
        issuccess(F) || return false
        Δ = ldiv!(F, r)
        z_next .-= Δ
        all(isfinite, z_next) || return false
        if maximum(abs, Δ) <= tol * (1.0 + maximum(abs, z_next))
            break
        end
    end
    r = z_next .- α .* drift_fn(z_next, k_end) .- rhs
    return all(isfinite, r) && maximum(abs, r) <= 1e-6
end

function _sde_step!(z_next::Vector{Float64}, z::Vector{Float64}, drift_fn, diff_fn,
    k::Int, h::Float64, dW::Vector{Float64}, method::Symbol)
    if method === :em
        f0 = drift_fn(z, k)
        G0 = diff_fn(z, k)
        z_next .= z .+ h .* f0 .+ G0 * dW
        return all(isfinite, z_next)
    elseif method === :implicit_em
        f0 = drift_fn(z, k)
        G0 = diff_fn(z, k)
        rhs = z .+ G0 * dW
        z_pred = rhs .+ h .* f0
        return _newton_implicit_drift!(z_next, z_pred, rhs, drift_fn, h, k + 1)
    elseif method === :trapz
        f0 = drift_fn(z, k)
        G0 = diff_fn(z, k)
        hh = 0.5 * h
        rhs = z .+ hh .* f0 .+ G0 * dW
        z_pred = rhs .+ hh .* f0
        return _newton_implicit_drift!(z_next, z_pred, rhs, drift_fn, hh, k + 1)
    else # :issem (split-step implicit Euler-Maruyama; diffusion at start state z)
        f0 = drift_fn(z, k)
        G0 = diff_fn(z, k)
        z_pred = z .+ h .* f0
        _newton_implicit_drift!(z_next, z_pred, z, drift_fn, h, k + 1) || return false
        z_next .+= G0 * dW
        return all(isfinite, z_next)
    end
end

# ---- Failed trajectories ------------------------------------------------------
function _warn_failed(ok::AbstractVector{Bool})
    all(ok) && return nothing
    nfail = count(!, ok)
    @warn("SDE simulation failed for $nfail of $(length(ok)) trajectories " *
          "(non-finite state or Newton divergence). Their samples after the failure " *
          "and their costs are NaN; the means and the expected cost use the " *
          "$(count(ok)) successful trajectories only. Consider lowering `dt`.")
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

# fix_bounds on the deterministic ODE: project the integrator's state `u[idx]` onto
# [xmin, xmax] after every accepted step.
_clamp_state_cb(idx, xmin, xmax) = SciMLBase.DiscreteCallback((u, t, integ) -> true,
    integ -> (v = view(integ.u, idx); v .= clamp.(v, xmin, xmax); nothing);
    save_positions=(false, false))

# An adaptive ODE solver sees a smooth drift (the vector field clamps its argument) and may
# take steps spanning many output intervals, overshooting the bound before the projection runs.
# Capping the step at the output grid keeps the projection at least as frequent as `dt`.
_proj_dtmax(on::Bool, dt) = on ? (; dtmax=dt) : (;)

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
