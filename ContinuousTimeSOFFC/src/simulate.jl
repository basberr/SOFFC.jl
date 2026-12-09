"""
    simulate!(traj, soffc; cost_approx=true, kwargs...) -> (expected_cost, expected_cost_std)
 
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
                           Collocation keeps `itp_type`.
- `fix_bounds`           : if `true`, clamp the true physical state `x` to
                           `[xmin, xmax]` and the control `u` to `[umin, umax]`
                           during simulation (`:state` / `:control`: only one).
                           The state is projected onto its box at t = 0 and
                           after every integrator step, so the sensors, the
                           recorded `traj.xs` and the costs all see it. The
                           filter estimate `x̂` is never clamped.
- `adaptive`             : passed through to the SDE solver; when `true`, stops at every output
                           grid node (`tstops = ts, dtmax = dt`) so it can sub-step stiff
                           intervals without skipping piecewise-constant controls/gains or
                           linearly interpolating Brownian paths across grid points.
- `ff_control`           : if `true`, disable feedback (L≡0), keeping only
                           feedforward.
- `itp_type`             : interpolation scheme for nominal trajectories
                           (`:cubicspline` or `:linear`); with
                           `force_discretization` and an Euler/trapz scheme,
                           it applies to the states only.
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
                           `soffc.ocp.par` (a NamedTuple, e.g. `(Apert=300.0,)`).
                           The plant (true dynamics, process noise and sensors)
                           uses them, while the controller keeps `soffc.ocp.par`:
                           policy, Kalman gain and the internal model of the
                           estimator. Use it to apply a policy optimized for one
                           condition in another (e.g. a null-field policy in a
                           force field). The cost terms use `soffc.ocp.par`.
                           `nothing` (default): plant = model.

# Returns
`expected_cost_std` is the sample standard deviation over successful trials
divided by the square root of their count. It is zero for one successful trial.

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
    ξ0::Union{Nothing,Vector{Float64},Matrix{Float64}}=nothing,
    sim_par::Union{Nothing,NamedTuple}=nothing)

    (; lqg, sol, fun, ocp) = soffc
    lqg === nothing && error("simulate!(traj, soffc): solve! the SOFFC problem first.")
    (; dim, par, set) = ocp
    (; f_fun, g_fun, G_fun, H_fun, ℓ_fun, ϕ_fun, Q_fun, Qf_fun, R_fun,
        i_nnzG, i_nnzH, i_nnzQ, i_nnzQf, i_nnzR) = fun
    (; N, ns, nx, ny, nu, nw, nn) = dim
    (; ref, umin, umax, smin, smax, ξmin, ξmax) = set
    (; P0) = lqg

    T = sol.T
    ts, dt_sim = _sim_grid(T, N, dt)
    Nsim = length(ts)

    x̄_nom = @view sol.x[1:nx, :]
    ū_nom = sol.u

    # ---- Interpolants -----------------------------------------------------------
    # States use `itp_type`; the step inputs ū, K, L follow the NLP scheme when
    # force_discretization (see _input_itp).
    in_type, in_data = _input_itp(soffc.discretization, force_discretization, itp_type)
    x̄_itp = let itp = create_interp(sol.t, x̄_nom; type=itp_type)
        s -> get_interp(itp, s)
    end
    ū_itp = let itp = create_interp(sol.t, in_data(ū_nom); type=in_type)
        s -> get_interp(itp, s)
    end
    K_itp = let itp = create_interp(sol.t, in_data(reshape(reduce(hcat, lqg.K), nx * ny, :)); type=in_type)
        s -> reshape(get_interp(itp, s), nx, ny)
    end
    L_itp = if ff_control
        s -> zeros(nu, nx)
    else
        let itp = create_interp(sol.t, in_data(reshape(reduce(hcat, lqg.L), nu * nx, :)); type=in_type)
            s -> reshape(get_interp(itp, s), nu, nx)
        end
    end
    par_array = get_par_array(par)
    # true plant (dynamics, process noise, sensors): par, or par updated with sim_par;
    # the controller (policy, K, estimator's internal model) always uses par
    par_plant = isnothing(sim_par) ? par_array : get_par_array(update_par(par; sim_par...))
    # reference: ref(t, T), or with xref_mean the nominal mean trajectory
    xᵣ_itp(s) = _xr(fun, ref, x̄_itp(s), s, T)

    # ---- Bounds -----------------------------------------------------------------
    xmin = vcat(smin, ξmin)
    xmax = vcat(smax, ξmax)
    fix_u = _fix_control(fix_bounds) ? u -> clamp.(u, umin, umax) : identity
    fix_x = _fix_state(fix_bounds) ? x -> clamp.(x, xmin, xmax) : identity

    # ---- Control policy ---------------------------------------------------------
    control_policy(x̂, t) = fix_u(ū_itp(t) .- L_itp(t) * (x̂ .- x̄_itp(t)))

    # ---- Drift and diffusion ----------------------------------------------------
    function drift!(dZ, Z, p, t)
        x = fix_x(@view Z[1:nx])
        x̂ = @view Z[nx+1:end]
        u = control_policy(x̂, t)
        xᵣ = xᵣ_itp(t)
        dZ[1:nx] .= f_fun(x, u, t, xᵣ, par_plant)
        dZ[nx+1:end] .= f_fun(x̂, u, t, xᵣ, par_array) .+
                        K_itp(t) * (g_fun(x, t, par_plant) .- g_fun(x̂, t, par_array))
    end

    function diffusion!(dZ, Z, p, t)
        x = fix_x(@view Z[1:nx])
        x̂ = @view Z[nx+1:end]
        u = control_policy(x̂, t)
        xᵣ = xᵣ_itp(t)
        dZ[1:nx, 1:nw] .= vec2mat(G_fun(x, u, t, xᵣ, par_plant), nx, nw, i_nnzG)
        dZ[nx+1:end, nw+1:end] .= K_itp(t) * vec2mat(H_fun(x, t, par_plant), ny, nn, i_nnzH)
    end

    # ---- SavingCallback ---------------------------------------------------------
    saving_function(Z, t, integrator) = control_policy(@view(Z[nx+1:end]), t)

    # ---- Initial condition ------------------------------------------------------
    xₙ₀ = @view sol.x[1:nx, 1]
    Σ0 = Symmetric(@view P0[1:nx, 1:nx])

    # Reference trajectory on uniform grid (computed once)
    xr = reduce(hcat, [xᵣ_itp(ts[k]) for k in 1:Nsim])

    # ---- Ensemble problem -------------------------------------------------------
    prob = DE.SDEProblem(drift!, diffusion!, vcat(xₙ₀, xₙ₀), (0.0, ts[end]);
        noise_rate_prototype=zeros(2nx, nw + nn))

    control_saves = [DCB.SavedValues(Float64, Vector{Float64}) for _ in 1:traj.n]

    function prob_func(prob, ctx)
        i = ctx.sim_id
        x₀ = if isnothing(ξ0)
            rand(MvNormal(xₙ₀, make_psd(Σ0)))
        else
            s₀ = rand(MvNormal(xₙ₀[1:ns], make_psd(Σ0[1:ns, 1:ns])))
            ξ0_i = ξ0 isa Matrix ? ξ0[:, i] : ξ0
            vcat(s₀, ξ0_i)
        end
        cb = DCB.SavingCallback(saving_function, control_saves[i]; saveat=ts)
        _fix_state(fix_bounds) && (cb = DE.CallbackSet(_clamp_state_cb(1:nx, xmin, xmax), cb))
        DE.remake(prob; u0=vcat(fix_x(x₀), xₙ₀), callback=cb)
    end

    ensemble_prob = DE.EnsembleProblem(prob; prob_func=prob_func)

    # ---- Solver selection -------------------------------------------------------
    alg_map = Dict(
        :euler => SDE.EM(),
        :trapz => SDE.STrapezoid(),
        :euler_implicit => SDE.ImplicitEM(),
    )
    alg = if force_discretization && haskey(alg_map, soffc.discretization)
        @info "Simulating using discretization matched to :$(soffc.discretization)"
        alg_map[soffc.discretization]
    else
        @info "Simulating using robust SDE integration method"
        SDE.ISSEM() # or SOSRA2()
    end

    sim_sol = DE.solve(ensemble_prob, alg, DE.EnsembleThreads();
        trajectories=traj.n, saveat=ts, dt=dt_sim, adaptive=adaptive,
        _sde_adaptive_kw(adaptive, ts, sol.t, force_discretization, dt_sim)...)

    ok = _sde_ok(sim_sol, Nsim)
    _warn_failed(ok, sim_sol)

    # ---- Unpack into 3-D arrays -------------------------------------------------
    # A failed trajectory keeps what was integrated before it stopped; the rest is NaN.
    traj.xs = fill(NaN, nx, Nsim, traj.n)
    traj.x̂s = fill(NaN, nx, Nsim, traj.n)
    traj.us = fill(NaN, nu, Nsim, traj.n)
    traj.Σe = zeros(nx, nx, Nsim)
    traj.P  = zeros(nx, nx, Nsim)
    traj.Σ  = zeros(nx, nx, Nsim)

    for i in 1:traj.n
        zs = sim_sol.u[i].u
        for k in 1:min(length(zs), Nsim)
            traj.xs[:, k, i] = zs[k][1:nx]
            traj.x̂s[:, k, i] = zs[k][nx+1:end]
        end
        us = control_saves[i].saveval
        for k in 1:min(length(us), Nsim)
            traj.us[:, k, i] = us[k]
        end
    end
    # StochasticDiffEq records the saveat points BEFORE the discrete callbacks act: the
    # saved value is the step's end state before its projection — clamp it the same way.
    _fix_state(fix_bounds) && (traj.xs .= clamp.(traj.xs, xmin, xmax))   # NaN stays NaN

    # ---- Nominal cost for the quadratic approximation (computed once) ----------
    nominal_cost = 0.0
    N_nom = nothing
    if cost_approx

        x̄_at_ts = [x̄_itp(ts[k]) for k in 1:Nsim]
        ū_at_ts = [ū_itp(ts[k]) for k in 1:Nsim]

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
                N_nom = [reshape(N_fun(x̄_at_ts[k], ū_at_ts[k], ts[k], view(xr, :, k), par_array), nx, nu)
                         for k in 1:Nsim]
            end
        end
        for k in 1:Nsim
            x̄t = x̄_at_ts[k]
            ūt = ū_at_ts[k]
            xrt = @view xr[:, k]
            running_cost_nom[k] = ℓ_fun(x̄t, ūt, ts[k], xrt, par_array)
            Q_nom[k] = vec2symm(Q_fun(x̄t, ūt, ts[k], xrt, par_array), nx, i_nnzQ)
            R_nom[k] = vec2symm(R_fun(x̄t, ūt, ts[k], xrt, par_array), nu, i_nnzR)
            if k == Nsim
                final_cost_nom = ϕ_fun(x̄t, ts[k], xrt, par_array)
                Qf_nom = vec2symm(Qf_fun(x̄t, ts[k], xrt, par_array), nx, i_nnzQf)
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
            xrt = @view xr[:, k]

            rc = if cost_approx
                x̄t = x̄_at_ts[k]
                ūt = ū_at_ts[k]
                dx = xt .- x̄t
                du = ut .- ūt
                cross_cost = N_nom === nothing ? 0.0 : 2 * dot(dx, N_nom[k], du)
                dx' * Q_nom[k] * dx + du' * R_nom[k] * du + cross_cost
            else
                ℓ_fun(xt, ut, ts[k], xrt, par_array)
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
                    cost_i += ϕ_fun(xt, ts[k], xrt, par_array)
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
    simulate!(traj, sooc; kwargs...) -> (expected_cost, expected_cost_std)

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
- `fix_bounds`           : clamp `x` to `[xmin, xmax]` and `u` to `[umin, umax]`.
- `adaptive`             : passed through to the SDE solver; when `true`, stops at every output
                           grid node (`tstops = ts, dtmax = dt`) so sub-stepping is allowed
                           without coarse-step interpolation smoothing.
- `itp_type`             : interpolation scheme (`:cubicspline` or `:linear`).
- `ξ0`                   : initial `ξ` condition (see `simulate!(traj, soffc)` docs).
- `dt`                   : simulation step size (defaults to nominal collocation spacing),
                           rounded to T/n so that the grid ends at T.

# Returns
`expected_cost_std` uses the successful trial count, as in `simulate!(traj, soffc)`.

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
    ξ0::Union{Nothing,Vector{Float64},Matrix{Float64}}=nothing)

    (; sol, fun, ocp) = sooc
    (; dim, par, set) = ocp
    (; f_fun, G_fun, ℓ_fun, ϕ_fun, i_nnzG) = fun
    (; N, ns, nx, nw) = dim
    (; ref, umin, umax, smin, smax, ξmin, ξmax) = set

    T = sol.T
    ts, dt_sim = _sim_grid(T, N, dt)
    Nsim = length(ts)

    # ---- Interpolant ------------------------------------------------------------
    # ū follows the NLP scheme when force_discretization (see _input_itp)
    in_type, in_data = _input_itp(sooc.discretization, force_discretization, itp_type)
    ū_itp = let itp = create_interp(sol.t, in_data(sol.u); type=in_type)
        s -> get_interp(itp, s)
    end

    par_array = get_par_array(par)
    # reference: ref(t, T), or with xref_mean the nominal mean trajectory
    x̄_itp = let itp = create_interp(sol.t, sol.x; type=itp_type)
        s -> get_interp(itp, s)
    end
    xᵣ_itp(s) = _xr(fun, ref, x̄_itp(s), s, T)

    # ---- Bounds -----------------------------------------------------------------
    xmin = vcat(smin, ξmin)
    xmax = vcat(smax, ξmax)
    fix_u = _fix_control(fix_bounds) ? u -> clamp.(u, umin, umax) : identity
    fix_x = _fix_state(fix_bounds) ? x -> clamp.(x, xmin, xmax) : identity

    control_policy(t) = fix_u(ū_itp(t))

    # ---- Drift and diffusion (state x only, no filter) --------------------------
    function drift!(dZ, Z, _, t)
        dZ .= f_fun(fix_x(Z), control_policy(t), t, xᵣ_itp(t), par_array)
    end

    function diffusion!(dZ, Z, _, t)
        dZ .= vec2mat(G_fun(fix_x(Z), control_policy(t), t, xᵣ_itp(t), par_array), nx, nw, i_nnzG)
    end

    # ---- Initial condition ------------------------------------------------------
    xₙ₀ = @view sol.x[1:nx, 1]
    cₙ₀ = @view sol.p[:, 1]
    Σ0 = vech2symm(cₙ₀)

    xr = reduce(hcat, [xᵣ_itp(ts[k]) for k in 1:Nsim])

    # ---- Ensemble problem -------------------------------------------------------
    prob = DE.SDEProblem(drift!, diffusion!, copy(xₙ₀), (0.0, ts[end]);
        noise_rate_prototype=zeros(nx, nw))

    function prob_func(prob, ctx)
        i = ctx.sim_id
        x₀ = if isnothing(ξ0)
            rand(MvNormal(xₙ₀, make_psd(Σ0)))
        else
            s₀ = rand(MvNormal(xₙ₀[1:ns], make_psd(Σ0[1:ns, 1:ns])))
            ξ0_i = ξ0 isa Matrix ? ξ0[:, i] : ξ0
            vcat(s₀, ξ0_i)
        end
        DE.remake(prob; u0=fix_x(x₀),
            callback=_fix_state(fix_bounds) ? _clamp_state_cb(1:nx, xmin, xmax) : nothing)
    end

    ensemble_prob = DE.EnsembleProblem(prob; prob_func=prob_func)

    # ---- Solver selection -------------------------------------------------------
    alg_map = Dict(
        :euler => SDE.EM(),
        :trapz => SDE.STrapezoid(),
        :euler_implicit => SDE.ImplicitEM(),
    )
    alg = if force_discretization && haskey(alg_map, sooc.discretization)
        @info "Simulating using discretization matched to :$(sooc.discretization)"
        alg_map[sooc.discretization]
    else
        @info "Simulating using robust SDE integration method"
        SDE.ISSEM()
    end

    sim_sol = DE.solve(ensemble_prob, alg, DE.EnsembleThreads();
        trajectories=traj.n, saveat=ts, dt=dt_sim, adaptive=adaptive,
        _sde_adaptive_kw(adaptive, ts, sol.t, force_discretization, dt_sim)...)

    ok = _sde_ok(sim_sol, Nsim)
    _warn_failed(ok, sim_sol)

    # ---- Unpack states ----------------------------------------------------------
    # A failed trajectory keeps what was integrated before it stopped; the rest is NaN.
    traj.xs = fill(NaN, nx, Nsim, traj.n)
    for i in 1:traj.n
        zs = sim_sol.u[i].u
        for k in 1:min(length(zs), Nsim)
            traj.xs[:, k, i] = zs[k]
        end
    end
    # StochasticDiffEq records the saveat points BEFORE the discrete callbacks act: the
    # saved value is the step's end state before its projection — clamp it the same way.
    _fix_state(fix_bounds) && (traj.xs .= clamp.(traj.xs, xmin, xmax))   # NaN stays NaN

    # ---- Cost integration -------------------------------------------------------
    traj.costs .= NaN   # stays NaN for failed trajectories

    # control_policy(ts[k]) depends only on k: evaluate it once, outside the threaded
    # loop (which would repeat it n times and share the interpolant's mutable search hint).
    u_at_ts = [control_policy(ts[k]) for k in 1:Nsim]

    Threads.@threads for i in findall(ok)
        cost_i = 0.0
        prev_rc = 0.0

        for k in 1:Nsim
            xt = @view traj.xs[:, k, i]
            xrt = @view xr[:, k]
            rc = ℓ_fun(xt, u_at_ts[k], ts[k], xrt, par_array)

            if k > 1
                if sooc.discretization == :euler
                    cost_i += dt_sim * prev_rc
                elseif sooc.discretization == :euler_implicit
                    cost_i += dt_sim * rc
                else
                    cost_i += 0.5dt_sim * (prev_rc + rc)
                end
            end

            k == Nsim && (cost_i += ϕ_fun(xt, ts[k], xrt, par_array))

            prev_rc = rc
        end

        traj.costs[i] = cost_i
    end

    # ---- Summary statistics -----------------------------------------------------
    traj.t = ts
    traj.x̄ = _mean_ok(traj.xs, ok)           # over the successful trajectories only
    traj.ū = reduce(hcat, [control_policy(ts[k]) for k in 1:Nsim])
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
    simulate!(traj, det; kwargs...) -> (cost, 0.0)

Noise-free simulation of the deterministic solution: integrate the drift
`ẋ = f(x, u, t)` from the nominal initial state `det.sol.x[:, 1]` under the
open-loop controls `det.sol.u` (interpolated), and evaluate `∫ℓ + ϕ` along the
result. There is a single trajectory (`traj.n == 1`, see `Traj(det)`); the
returned standard error is `0.0`, for the same `(mean, std)` form as the
stochastic methods.

Results are written into `traj.xs` (nx × Nsim × 1), `traj.x̄` (nx × Nsim),
`traj.ū` (nu × Nsim), `traj.t` and `traj.costs[1]`. With a fine `dt` the
cost approaches `det.cost` up to the discretization error of the NLP.

# Keyword arguments
- `fix_bounds` : `true` clamps `x` to `[xmin, xmax]` and `u` to `[umin, umax]`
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

    (; sol, fun, ocp) = det
    (; f_fun, ℓ_fun, ϕ_fun) = fun
    (; N, nx) = ocp.dim
    (; ref, umin, umax, smin, smax, ξmin, ξmax) = ocp.set
    isnan(det.cost) && error("simulate!(traj, det): solve! the Det problem first.")

    T = sol.T
    ts, dt_sim = _sim_grid(T, N, dt)
    Nsim = length(ts)
    par_array = get_par_array(ocp.par)

    ū_itp = let itp = create_interp(sol.t, sol.u; type=itp_type)
        s -> get_interp(itp, s)
    end
    xmin, xmax = vcat(smin, ξmin), vcat(smax, ξmax)
    fix_u = _fix_control(fix_bounds) ? u -> clamp.(u, umin, umax) : identity
    fix_x = _fix_state(fix_bounds) ? x -> clamp.(x, xmin, xmax) : identity
    control_policy(t) = fix_u(ū_itp(t))

    drift!(dx, x, _, t) = (dx .= f_fun(fix_x(x), control_policy(t), t, _xr(fun, ref, x, t, T), par_array))
    ode = DE.solve(DE.ODEProblem(drift!, fix_x(sol.x[:, 1]), (0.0, ts[end])), DE.Rodas5P();
        saveat=ts, reltol=1e-8, abstol=1e-10, _proj_dtmax(_fix_state(fix_bounds), dt_sim)...,
        callback=_fix_state(fix_bounds) ? _clamp_state_cb(1:nx, xmin, xmax) : nothing)
    DE.SciMLBase.successful_retcode(ode) ||
        @warn "Deterministic simulation stopped early: $(ode.retcode)."
    xs = reduce(hcat, ode.u)
    size(xs, 2) < Nsim && (xs = hcat(xs, repeat(xs[:, end], 1, Nsim - size(xs, 2))))
    _fix_state(fix_bounds) && (xs .= clamp.(xs, xmin, xmax))   # saveat interpolates between projected steps

    # Cost, with the quadrature rule of the NLP discretization
    us = reduce(hcat, [control_policy(t) for t in ts])
    rc = [ℓ_fun(xs[:, k], us[:, k], ts[k], _xr(fun, ref, xs[:, k], ts[k], T), par_array) for k in 1:Nsim]
    run = det.discretization == :euler ? dt_sim * sum(rc[1:end-1]) :
          det.discretization == :euler_implicit ? dt_sim * sum(rc[2:end]) :
          0.5dt_sim * sum(rc[1:end-1] .+ rc[2:end])
    cost = run + ϕ_fun(xs[:, end], ts[end], _xr(fun, ref, xs[:, end], ts[end], T), par_array)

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
    disc == :trapz && return :linear, identity
    return itp_type, identity
end

# ---- Failed trajectories ------------------------------------------------------
# A trajectory succeeded iff the SDE solver says so AND it reached the end of the save grid
# (with `adaptive=false`, a failed Newton step aborts the solve early).
_sde_ok(sim_sol, Nsim) = [s.retcode in (DE.ReturnCode.Success, DE.ReturnCode.Terminated) &&
                          length(s.u) >= Nsim for s in sim_sol.u]

function _warn_failed(ok, sim_sol)
    all(ok) && return nothing
    failed = findall(!, ok)
    @warn("SDE simulation failed for $(length(failed)) of $(length(ok)) trajectories " *
          "(return codes: $(unique(map(i -> sim_sol.u[i].retcode, failed)))). Their samples " *
          "after the failure and their costs are NaN; the means and the expected cost use " *
          "the $(count(ok)) successful trajectories only. Consider lowering `dt`.")
end

# mean over the trajectories `ok` (3rd dimension); NaN if there are none
_mean_ok(A, ok) = any(ok) ? dropdims(mean(A[:, :, ok]; dims=3); dims=3) : fill(NaN, size(A, 1), size(A, 2))

# (expected cost, standard error) over the successful trajectories; NaN if there are none
function _cost_stats(costs, ok)
    c = costs[ok]
    isempty(c) && return NaN, NaN
    return mean(c), length(c) > 1 ? std(c) / sqrt(length(c)) : 0.0
end

_fix_control(fb) = fb === true || fb === :control
_fix_state(fb) = fb === true || fb === :state

# fix_bounds on the state: project the integrator's state `u[idx]` onto [xmin, xmax]
# after every accepted step, so the next step, the saved trajectory and the costs see
# the clamped state (clamping only the vector-field argument would let the state wander
# past the bound with a drift frozen at the bound). The vector fields still clamp their
# argument too, for the solver's intermediate stages.
_clamp_state_cb(idx, xmin, xmax) = DE.DiscreteCallback((u, t, integ) -> true,
    integ -> (v = view(integ.u, idx); v .= clamp.(v, xmin, xmax); nothing);
    save_positions=(false, false))

# An adaptive solver sees a smooth drift (the vector field clamps its argument) and may take
# steps spanning many output intervals, overshooting the bound before the projection runs
# (a later reversal then restarts from below it). Capping the step at the output grid keeps
# the projection at least as frequent as with the default fixed step.
_proj_dtmax(on::Bool, dt) = on ? (; dtmax=dt) : (;)

# On SDEs (Soffc / Sooc), adaptive=true must never take steps coarser than the output/control
# grid `ts` (doing so skips piecewise-constant controls/gains under force_discretization,
# linearly interpolates Brownian fluctuations across saveat points, and makes fix_bounds
# silently alter the step grid). `tstops = ts` + `dtmax = dt` keeps sub-stepping active inside
# each grid interval while hitting every grid node exactly regardless of `fix_bounds`.
_sde_adaptive_kw(on::Bool, ts, sol_t, force::Bool, dt) =
    on ? (; tstops=(force && ts != sol_t ? sort!(unique(vcat(ts, sol_t))) : ts), dtmax=dt) : (;)
