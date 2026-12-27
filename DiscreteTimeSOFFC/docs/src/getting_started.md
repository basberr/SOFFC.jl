# Getting started

The three solver levels build on each other and share the same problem
definition. This page walks through all three using the inverted cartpole as
a running example.

| Level | What it solves | API |
|-------|---------------|-----|
| **1 — Deterministic** | Noise-free optimal control | `build_det` + `solve!` |
| **2 — SOOC** | Stochastic feedforward-only controller | `build_sooc` + `solve!` |
| **3 — SOFFC** | Feedforward-feedback controller with partial observations | `build_soffc` + `solve!` |

---

## Problem definition

```julia
using DiscreteTimeSOFFC

const problem_name = "cartpole"

# ── Parameters ───────────────────────────────────────────────────────────────
par = Parameters(;
    mp = 0.01,   # pole mass [kg]
    mc = 1.0,    # cart mass [kg]
    l = 0.5,     # pole half-length [m]
    g = 9.81,    # gravity [m/s²]
    σ = 0.05,    # motor-noise amplitude
    η = 1e-2,    # observation-noise amplitude
)

# ── Problem functions ─────────────────────────────────────────────────────────
#
# State:   s = [x, θ, ẋ, θ̇]   (ns = 4)
# Control: u = [F]            (nu = 1)
# Output:  y = [x, θ]         (ny = 2)
# ξ = optional parametric uncertainty
# t = optional explicit time dependence
# xᵣ = optional reference trajectory

function dynamics(s, u, t, ξ, xᵣ; ocp)
    (; mp, mc, l, g, σ) = ocp.par
    _, θ, ẋ, θ̇ = s
    D = mc + mp * sin(θ)^2
    f = [ẋ;
         θ̇;
         (mp * sin(θ) * (l * θ̇^2 + g * cos(θ)) + u[1]) / D;
         (-mp * l * θ̇^2 * cos(θ) * sin(θ) - (mc + mp) * g * sin(θ) - u[1] * cos(θ)) / (l * D)]
    G = [0    0    0             0          ;
         0    0    0             0          ;
         1    0    σ*u[1]/D      0          ;
         0    1    0            -σ*u[1]*cos(θ)/(l*D)]
    return f, G
end

function costs(s, u, t, ξ, xᵣ; ocp)
    (; Q, Qf, R) = ocp.set
    x = s
    ℓ = u' * R * u + (x - xᵣ)' * Q  * (x - xᵣ)
    ϕ =              (x - xᵣ)' * Qf * (x - xᵣ)
    return ℓ, ϕ
end

function outputs(s, t, ξ; ocp)
    (; η) = ocp.par
    g = s[1:2]
    H = η * eye(2)
    return g, H
end

# ── Dimensions and settings ───────────────────────────────────────────────────
dim = Dimensions(N=101, ns=4, nξ=0, nu=1, ny=2, nw=4, nn=2)

settings = Settings(;
    umin = [-50.0], umax = [50.0],
    smin = [-10.0, -2π, -50.0, -50.0],
    smax = [ 10.0,  2π,  50.0,  50.0],
    Q    = diagm([0.0, 6.0, 0.3, 0.3]),
    Qf   = diagm([0.0, 6.0, 0.3, 0.3]),
    R    = [0.5;;],
    s0   = zeros(4),
    P0   = 1e-4 * eye(4),          # initial state covariance (used by levels 2 & 3)
    T    = 1.0,
    ref  = (t, tf) -> [0.0, π, 0.0, 0.0])   # target: upright pole at rest

prob = build_problem(; problem_name, dim, par, settings, dynamics, costs, outputs)
```

[`build_problem`](@ref) uses `dim` to fill in defaults and validate `settings`,
then compiles the model once. Omit `outputs` for models used only with
`build_det` and `build_sooc`. To choose compilation options, pass `cse`,
`symbolic_simplify` or `xref_mean` directly to `build_problem`.

For settings that depend on model data, supply a function as the `settings`
keyword. For example, a model with a scalar parameter `u_max` could use

```julia
function control_bounds(dim, par)
    return Settings(T=1.0, umin=fill(-par.u_max, dim.nu), umax=fill(par.u_max, dim.nu))
end
```

Pass `settings=control_bounds` without calling it. It runs once at construction
with the supplied `dim` and `par`. All formulations share `prob.ocp` and
`prob.fun`. Calling `set_par!` on `prob` or a formulation updates their shared
parameters. Rebuild the problem to recompute fixed bounds derived in this
function. Build separate problems for independent parameter values.

The lower-level API remains available. `Parameters(...)` returns a named tuple.
You can pass resolved `Settings(dim; ...)` directly to `build_problem`.
To perform the same steps by hand, use the existing constructors.

```julia
ocp = Ocp(dim, par, prob.ocp.set)
fun = build_funcs(dynamics, costs, outputs, ocp)
det = build_det(ocp, fun; problem_name)
```

---

## Level 1 — Deterministic solve

Ignore all stochastic terms and find the noise-free optimal open-loop trajectory.
This is a classical deterministic optimal control problem (a lean NLP: states,
controls and the dynamics step only) and the fastest solve. Its solution is the
recommended initial guess of the stochastic problems.

```julia
det = build_det(prob)
solve!(det; init=0.0)

# Optimal mean trajectory
det.sol.x     # nx × N
det.sol.u     # nu × N
det.sol.t     # time grid
det.cost      # optimal cost value  Σ ℓ_t + ϕ

# Noise-free replay of the plan (the NLP's own step)
traj = Traj(det)
cost, _ = simulate!(traj, det)
```

---

## Level 2 — SOOC (stochastic feedforward-only)

Account for the initial state uncertainty ``P_0`` and the motor noise ``G_t``.
The solver minimises the expected cost under the open-loop control — no
feedback gains are computed/considered.  The covariance ``P_t`` propagates forward along
the mean trajectory and contributes a trace term to the cost.

```julia
sooc = build_sooc(prob)
solve!(sooc; init=0.0)

sooc.sol.x   # nx × N  mean state
sooc.sol.p   # nc × N  open-loop covariance, vech(P) per node
sooc.cost    # expected cost  Σ (ℓ_t + tr(Q P_t)) + ϕ + tr(Qf P_N)
```

`build_iniguess(sooc, det.sol)` also works, but the open-loop covariance
propagated along the deterministic trajectory can be a poor guess when that
trajectory is unstable open loop (e.g. the cartpole swing-up, where it grows to
~1e9): the SOOC optimum then lies far from it. The SOFFC guess does not have
this issue, as its covariances come from the closed-loop LQG.

---

## Level 3 — SOFFC (stochastic feedforward + feedback)

Build the full stochastic optimal feedforward-feedback controller: the mean
trajectory, the LQ control gains ``L_t`` and the Kalman gains ``K_t`` are
optimised jointly. The recommended initial guess is the LQG completion of the
deterministic solution.

```julia
soffc = build_soffc(prob)
solve!(soffc; init=det.sol)     # = build_iniguess(soffc, det.sol); solve!(soffc)

soffc.sol.x   # nx × N  mean state
soffc.sol.u   # nu × N  open-loop control
soffc.sol.p   # nc × N  vech of the a priori estimation covariance P⁻
soffc.sol.s   # nc × N  vech of the cost-to-go S

# The same quantities as matrices, with the gains
soffc.lqg.P⁻  # Vector of nx × nx matrices — a priori estimation error covariance P⁻_t
soffc.lqg.P⁺  # Vector of nx × nx matrices — a posteriori estimation error covariance P⁺_t
soffc.lqg.Σ   # Vector of nx × nx matrices — closed-loop covariance of the estimate x̂_t (chance_bounds only, NaN otherwise)

# Feedback gains (jointly optimised in the NLP)
soffc.lqg.L   # Vector of nu × nx matrices — LQ control gains
soffc.lqg.K   # Vector of nx × ny matrices — Kalman gains
```

`Σ_t` is the covariance of the state estimate ``\hat x_t`` about the mean
trajectory, not of the state itself; since the estimation error is orthogonal to
the estimate, the closed-loop state covariance is ``\Sigma_t + P^+_t``
(`soffc.lqg.Σ[t] + soffc.lqg.P⁺[t]`), the quantity the chance constraints bound.

Check the solver status before using the solution: after an unsuccessful solve
(e.g. `ITERATION_LIMIT`, `LOCALLY_INFEASIBLE`) `sol` and `cost` hold the last
iterate. With `print_iter = false` such a solve also prints a warning.

```julia
is_solved(soffc) || @warn "SOFFC did not converge"   # also is_solved(det), is_solved(sooc)
```

After a bi-level solve (below) it reports the inner SOOC solve at the returned `λ`.

### Bi-level approximation and sensory delays

The bi-level approximation restricts the policy search to the 1-parameter family
of SOOC solutions whose covariance cost is weighted by ``1 - \lambda``
(`βsooc = 1 - λ`), always completed by an LQG layer:

```julia
solve!(soffc; λ = 0.3)               # fixed λ ∈ [0, 1]
solve!(soffc; bilevel_approx = true) # minimise closed-loop LQG expected cost over λ ∈ [0, 1] (BOBYQA); soffc.λ holds it
```

The result lands in the same fields (`soffc.sol`, `soffc.lqg`, `soffc.cost`).
It is the only path supporting explicit sensory delays `par.δ > 0` (a
delay-augmented LQG, whose gains `simulate!` uses directly; the observation
Jacobians `C`, `H` are evaluated at the delayed state ``x_{i-\delta}``, as the sensors
of `simulate!` see it); the complete SOFFC problem requires `par.δ = 0`.
Conversely, chance constraints are supported by the complete SOFFC problem only:
the SOOC layer has no closed-loop covariance to tighten its bounds
with, so `λ` or `bilevel_approx` with a `chance_bounds` backend throws an error.

### Monte-Carlo simulation

When changing the horizon `T` with `set_par!`, run `solve!` before simulating
so the policy and simulation use the same time grid. You can reuse `traj`.
Each call to `simulate!` refreshes `traj.t` from the solution.

Run closed-loop stochastic roll-outs to evaluate the controller in practice:

```julia
traj = Traj(soffc; n=200)
expected_cost, cost_std = simulate!(traj, soffc; cost_approx=true)

traj.xs    # nx × N × n — simulated state trajectories
traj.us    # nu × N × n — applied controls
traj.costs # n — per-trajectory cost
```

`cost_std` is the sample standard deviation of individual costs over successful
trials. It is zero for one successful trial. If all trials fail, both results are `NaN`.

The default `cost_approx=true` scores the rollouts with the nominal cost plus
quadratic deviations. Use `cost_approx=false` to evaluate the original cost
along each rollout and estimate its expectation by Monte Carlo. The solver's
objective `soffc.cost` uses propagated covariances.

To apply a policy optimised for one condition in another (e.g. a null-field
policy in a force field), give the true plant its own parameter values with
`sim_par`. The plant (dynamics, process noise, observations) uses them; the
controller (feedforward, gains `L`/`K`, the estimator's internal model) and the
cost terms keep `soffc.ocp.par`:

```julia
simulate!(traj, soffc; sim_par=(m=2.0,))
```

`fix_bounds=true` (or `:state` / `:control`) keeps the simulated plant inside
the boxes of `Settings`: the controls are clipped to `[umin, umax]`, and the
true state is projected onto its box at the first node and after every step,
so the observations, the recorded `traj.xs` and the costs all see the clamped
state (the filter estimate is never clamped).

---

## Additional options

### Cost function

`Q`, `Qf`, `R` are always built as `0.5·Hessian(r·dt·ℓ, x)`, `0.5·Hessian(r·ϕ, x)`,
`0.5·Hessian(r·dt·ℓ, u)` from whatever `ℓ`/`ϕ` your `costs` function returns (where `r` is
`Settings.r`, default `1.0`) — there is no separate mode to select. Writing a literal
quadratic form in terms of `Settings.Q`/`Qf`/`R` yields `r·dt·Q`, `r·Qf`, `r·dt·R`
exactly, since the Hessian of a quadratic is constant; a
nonlinear `ℓ`/`ϕ` (e.g. a task-space cost composed with forward kinematics) is
differentiated exactly via the chain rule instead. See [`build_funcs`](@ref) for the
4-tuple `(ℓ, ϕ, ℓ_mean, ϕ_mean)` form when some cost terms should shape the mean
trajectory without entering this Hessian derivation.

Degenerate cost matrices are supported: `Qf = 0` (no terminal state penalty)
and `Q = 0` (running cost driven only by `R`/nonlinear terms) both build and
solve normally — the underlying symbolic-codegen path falls back gracefully
when a cost matrix has zero structural non-zeros.

### Time step of filter and position states (`filter_exact`, `semi_implicit`)

By default every row of the continuous-time drift is stepped by Euler–Maruyama,
`x_{t+1} = x_t + f dt + G √dt ω_t`. Two `build_funcs` keywords step some rows
more accurately; both detect those rows automatically from the symbolic drift:

```julia
prob = build_problem(; dim, par, settings, dynamics, costs, outputs,
    filter_exact=true, semi_implicit=true)
```

- **`filter_exact`**: first-order filter rows, linear in their own state with a
  parameter-only rate, `ẋᵢ = aᵢxᵢ + bᵢ(other states, u, t)` (e.g.
  `(u - e)/γ` or `(θ - z)/ρ`), take the exact exponential step with the inputs
  held over the step, `xᵢ⁺ = xᵢ + fᵢ(e^{aᵢdt} - 1)/aᵢ`. Velocities are excluded:
  a state that is the drift of a position row (`ẋⱼ = xᵢ`, as for `semi_implicit`
  below) keeps the Euler step, even with a linear damping such as
  `q̈ = (u - Bq̇ - Kq)/I`. The noise entering such a row gets
  its exact gain too, `Gᵢ√((e^{2aᵢdt} - 1)/(2aᵢ))` instead of `Gᵢ√dt`, so that
  the stationary variance of a stable noise-driven filter is exact for any `dt`.
  If a tunable rate reaches zero, the drift and noise factors take their
  continuous limits `dt` and `√dt`.
  This per-row gain makes the joint noise exact only when each noise column
  (column of `G`) entering a filter row enters no other row, e.g. a diagonal
  `G`. When a column is shared (two filters with different rates driven by the
  same noise, or a filter and a non-filter state), each row's variance is still
  exact, but their cross-covariance is approximate (overestimated); a warning
  names those rows at build time.
- **`semi_implicit`**: position rows `ẋᵢ = xⱼ` (the drift is exactly another
  state, the velocity) take the velocity already stepped, `xᵢ⁺ = xᵢ + xⱼ⁺dt`
  (symplectic Euler). For `M q̈ = -Kq - Bq̇` the explicit step lowers the
  effective damping to `B - K dt`; the semi-implicit step does not. The noise
  keeps `G√dt`.

The detected rows are reported at build time (`@info`). Both keywords are
ignored, with a warning, for mass-matrix dynamics. The changed step is that of
the model itself: the NLP, the LQG and `simulate!` all use it.

### Solver path (`helper_path`)

The dynamics and helper variables are wired into JuMP via one of two encodings:

```julia
soffc = build_soffc(prob, JuMPBackend(helper_path=:tracing))  # default
soffc = build_soffc(prob, JuMPBackend(helper_path=:oracle))   # mass-matrix dynamics
```

- **`:tracing`** (default) traces the dynamics and costs into JuMP expressions,
  differentiated by JuMP's AD; only the non-constant entries of `A`, `B`, `G`,
  `C`, `H` become per-step helper variables (constant, parameter- and `dt`-only
  entries are folded in). Smaller NLP, fewer helper variables, usually fewer
  IPOPT iterations on small explicit problems. Cannot represent dynamics whose
  right-hand side involves an `M(x)\\rhs` solve (mass-matrix form).
- **`:oracle`** evaluates all residuals of a step with one compiled function
  (common-subexpression elimination across all its rows) inside an
  `MOI.VectorNonlinearOracle`: block-diagonal Jacobian / Hessian, exact by sparse
  forward-mode AD, nodes evaluated in parallel. Mandatory for mass-matrix
  dynamics. It lifts more helper variables than `:tracing` (constants are not
  folded), which can change the number of solver iterations.

If `prob.fun.has_massmatrix == true` (see below), `:oracle` is used regardless of
the requested value.

### Mass-matrix dynamics

When the user `dynamics` function returns a 3-tuple `(f, G, M)` instead of the
usual `(f, G)`, the third return is interpreted as the state-dependent mass
matrix `M(x)` of the implicit step

```math
M(x_t)\,(x_{t+1} - x_t) = f(x_t, u_t, t)\,\Delta t + G(x_t, u_t, t)\sqrt{\Delta t}\,\omega_t
```

This is the natural form for mechanical systems with an inertia matrix.
`build_funcs` detects the 3-tuple form automatically and sets
`prob.fun.has_massmatrix = true`; no extra flag is needed. The mass-matrix path
requires `helper_path = :oracle` (auto-switched). Cartpole example:

```julia
function dynamics(s, u, t, ξ, xᵣ; ocp)
    (; mp, mc, l, g, σ) = ocp.par
    _, θ, ẋ, θ̇ = s
    D = mc + mp * sin(θ)^2
    f = [ẋ; θ̇; mp*sin(θ)*(l*θ̇^2 + g*cos(θ)) + u[1];
              -mp*l*θ̇^2*cos(θ)*sin(θ) - (mc + mp)*g*sin(θ) - u[1]*cos(θ)]
    G = [0 0 0 0;  0 0 0 0;  D 0 σ*u[1] 0;  0 l*D 0 -σ*u[1]*cos(θ)]
    M = [1 0 0 0;  0 1 0 0;  0 0 D 0;  0 0 0 l*D]
    return f, G, M   # third return → mass-matrix form
end
```

`M(x)` must be square (`nx × nx`), **symbolically symmetric** (write mirrored entries
with identical expressions — the natural form for an inertia matrix; an asymmetric `M`
errors at build time), with a **symmetric positive-definite mass sub-block** at every
reachable `x`, and may depend on `x` and parameters only (not `u`, `t`, or `xᵣ`). Use
`blkdiag` to assemble a block-diagonal mass matrix when only part of the state carries
inertia. The oracle path evaluates `M(x)⁻¹(f_rhs, G_rhs)` and the linearised system
matrices with a single `M` evaluation + Cholesky factorisation of the mass sub-block per
call, avoiding any symbolic inversion.

### Multi-threading

The `:oracle` path evaluates the per-node residuals and derivatives in parallel
using chunk-based `Threads.@spawn` over the discretisation nodes. Launching
Julia with `julia -t N` (or setting `JULIA_NUM_THREADS`) gives a measurable
speed-up on this path; no code change is required.

### Probabilistic constraint tightening

Enable probabilistic bounds via the `chance_bounds` field of the backend:

```julia
solve!(soffc, JuMPBackend(soffc.backend; chance_bounds=true))   # or :state, :control
```

This tightens the state bounds by ``\kappa`` (`ocp.par.κ`) standard deviations
of the closed-loop state covariance ``\Sigma_t + P^+_t`` and the control bounds
by ``\kappa`` standard deviations of ``L_t \Sigma_t L_t^\top``. Complete SOFFC
problem only (the bi-level approximation rejects it).

`κ` is read when the model is built: after `set_par!(soffc; κ=3.0)`, call
`reset_model!(soffc)` before the next `solve!`, otherwise the old margin is kept.

### Initial and terminal state constraints

```julia
set = Settings(dim; s0=[0.0, 0.0, 0.0, 0.0], ...)     # fix initial state
set = Settings(dim; s0min=[-0.1, ...], s0max=[0.1, ...], ...)  # box constraint
set = Settings(dim; sf=[0.0, π, 0.0, 0.0], ...)        # fix terminal state
```

### NLP solver

The NLP and linear solvers are fields of the backend given to `build_*(prob, backend)`
(default `JuMPBackend()`); `solve!(x, backend)` replaces it.
Solver options are `solve!` keywords with fixed defaults (`init`, `tol`, `max_iter`, `print_iter`, `warm_start`, `mu_adaptive`,
`nlp_scaling`, `hessian_approx`, `iterative`, `save_inifile`, and
`chol`, `autoscale`, `λ`, `fix_λ`, `bilevel_approx` where they apply). These
options are generic, translated for each solver; solver-specific settings
without a generic option go, verbatim, in the backend's `kwargs`, applied last
(e.g. `JuMPBackend(optim=:ipopt, kwargs=(; bound_relax_factor=1e-10))`).

`set_par!(soffc; η=0.5)` changes parameter values in place (then
`solve!(soffc; iterative=true)` re-solves from the previous solution). Integer
parameter values are stored as `Float64` (`Bool` flags are kept), so a parameter
first given as `k = 15` can later be set to `15.5`.

```julia
soffc = build_soffc(prob, JuMPBackend(optim=:ipopt))    # default
soffc = build_soffc(prob, JuMPBackend(optim=:madnlp, linear_solver=:ma97))
solve!(soffc, JuMPBackend(soffc.backend; optim=:uno); tol=1e-8)
```
