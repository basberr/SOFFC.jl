# Solutions and simulation

The examples use the cartpole problem `prob` from [Getting started](getting_started.md).
Choose a formulation to inspect its solution or simulate the controller.

## Deterministic solve (classical optimal control)

[`build_det`](@ref) sets up a noise-free trajectory optimisation.
For the cartpole, the solver chooses a force profile that trades off
control effort against deviation from the upright target.

```julia
det_prob = build_det(prob)
solve!(det_prob; init=0.0)   # initial guess: constant control u = 0

det_prob.sol.x     # nx × N  states
det_prob.sol.u     # nu × N  controls
det_prob.sol.t     # time grid
det_prob.cost      # Σ ℓ_t + ϕ

# Noise-free replay of the plan (the NLP's own step)
traj = Traj(det_prob)
cost, _ = simulate!(traj, det_prob)
```

---

## SOOC (stochastic optimal open-loop control)

[`build_sooc`](@ref) prepares a problem in which the same force profile
applies on every trial, even if the pole drifts off course. The solver
propagates the state covariance from $P_0$ along the mean trajectory,
including the effect of process noise, to approximate the expected cost.

```julia
sooc_prob = build_sooc(prob)
solve!(sooc_prob; init=0.0)

sooc_prob.sol.x   # nx × N  mean states
sooc_prob.sol.u   # nu × N  controls
sooc_prob.sol.p   # nc × N  open-loop covariance, vech(P) per node
sooc_prob.cost    # expected cost  Σ (ℓ_t + tr(Q P_t)) + ϕ + tr(Qf P_N)
```

You can also pass `init=det_prob.sol` to `solve!`. During a cartpole
swing-up, small deviations can grow rapidly along the deterministic
trajectory. Starting from zero force can give SOOC a better initial guess.

---

## SOFFC (stochastic optimal feedforward-feedback control)

[`build_soffc`](@ref) uses `outputs` to model what the controller can
observe. The Kalman gain `K` updates the state estimate from measurements.
The control gain `L` adjusts the planned force when that estimate deviates
from the mean trajectory. The solver accounts for these corrections when
optimising the feedforward plan.

Here `solve!` completes the deterministic trajectory with a linear-quadratic
Gaussian (LQG) solve to initialise the feedback controller.

```julia
soffc_prob = build_soffc(prob)
solve!(soffc_prob; init=det_prob.sol)

# Solution (vech per node for the covariances)
soffc_prob.sol.x   # nx × N  mean states
soffc_prob.sol.u   # nu × N  open-loop control
soffc_prob.sol.p   # nc × N  a priori estimation error covariance vech(P⁻)
soffc_prob.sol.s   # nc × N  cost-to-go vech(S)
soffc_prob.sol.σ   # nc × N  covariance of the estimate x̂, vech(Σ), or nothing
soffc_prob.cost    # expected cost

# The same quantities as matrices, with the gains
soffc_prob.lqg.P⁻  # Vector of nx × nx matrices — a priori estimation error covariance P⁻_t
soffc_prob.lqg.P⁺  # Vector of nx × nx matrices — a posteriori estimation error covariance P⁺_t
soffc_prob.lqg.Σ   # Vector of nx × nx matrices — closed-loop covariance of the estimate x̂_t (chance_bounds only, NaN otherwise)

# Feedback gains (jointly optimised in the NLP)
soffc_prob.lqg.L   # Vector of nu × nx matrices — LQ control gains
soffc_prob.lqg.K   # Vector of nx × ny matrices — Kalman gains
```

The state estimate $\hat x_t$ has covariance $\Sigma_t$ about the mean
trajectory. Since the estimation error is orthogonal to the estimate,
state chance constraints use the closed-loop state covariance
$\Sigma_t + P^+_t$ (`soffc_prob.lqg.Σ[t] + soffc_prob.lqg.P⁺[t]`).
With chance bounds, read the estimate covariance from `soffc_prob.sol.σ`
(packed) or `soffc_prob.lqg.Σ` (matrices).

Check the solver status before using the solution: after an unsuccessful solve
(e.g. `ITERATION_LIMIT`, `LOCALLY_INFEASIBLE`) `sol` and `cost` hold the last
iterate. With `print_iter = false` such a solve also prints a warning.

```julia
is_solved(soffc_prob) || @warn "SOFFC did not converge"   # also is_solved(det_prob), is_solved(sooc_prob)
```

After a bi-level solve (below) it reports the inner SOOC solve at the returned `λ`.

### Bi-level approximation and sensory delays

The bi-level approximation restricts the policy search to the 1-parameter family
of SOOC solutions whose covariance cost is weighted by $1 - \lambda$
(`βsooc = 1 - λ`), always completed by an LQG layer:

```julia
solve!(soffc_prob; λ = 0.3)               # fixed λ ∈ [0, 1]
solve!(soffc_prob; bilevel_approx = true) # minimise closed-loop LQG expected cost over λ ∈ [0, 1] (BOBYQA); soffc_prob.λ holds it
```

The result lands in the same fields (`soffc_prob.sol`, `soffc_prob.lqg`, `soffc_prob.cost`).
It is the only path supporting explicit sensory delays `par.δ > 0` (a
delay-augmented LQG, whose gains `simulate!` uses directly; the observation
Jacobians `C`, `H` are evaluated at the delayed state $x_{i-\delta}$, as the sensors
of `simulate!` see it); the complete SOFFC problem requires `par.δ = 0`.
Conversely, chance constraints are supported by the complete SOFFC problem only:
the SOOC layer has no closed-loop covariance to tighten its bounds
with, so `λ` or `bilevel_approx` with a `chance_bounds` backend throws an error.

## Monte Carlo simulation

When changing the horizon `T` with `set_par!`, run `solve!` before simulating
so the policy and simulation use the same time grid. You can reuse `traj`.
Each call to `simulate!` refreshes `traj.t` from the solution.

Run closed-loop stochastic roll-outs to evaluate the controller in practice:

```julia
traj = Traj(soffc_prob; n=200)
expected_cost, cost_std = simulate!(traj, soffc_prob; cost_approx=true)

traj.xs    # nx × N × n — simulated state trajectories
traj.us    # nu × N × n — applied controls
traj.costs # n — per-trajectory cost
```

`cost_std` is the sample standard deviation of individual costs over successful
trials. It is zero for one successful trial. If all trials fail, both results are `NaN`.

The default `cost_approx=true` scores the rollouts with the nominal cost plus
quadratic deviations. Use `cost_approx=false` to evaluate the original cost
along each rollout and estimate its expectation by Monte Carlo. The solver's
objective `soffc_prob.cost` uses propagated covariances.

To apply a policy optimised for one condition in another (e.g. a null-field
policy in a force field), give the true plant its own parameter values with
`sim_par`. The plant (dynamics, process noise, observations) uses them; the
controller (feedforward, gains `L`/`K`, the estimator's internal model) and the
cost terms keep `soffc_prob.ocp.par`:

```julia
simulate!(traj, soffc_prob; sim_par=(mc=2.0,))
```

`fix_bounds=true` (or `:state` / `:control`) keeps the simulated plant inside
the boxes of `Settings`: the controls are clipped to `[umin, umax]`, and the
true state is projected onto its box at the first node and after every step,
so the observations, the recorded `traj.xs` and the costs all see the clamped
state (the filter estimate is never clamped).
