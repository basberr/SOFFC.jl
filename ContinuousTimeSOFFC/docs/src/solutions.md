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
det_prob.cost      # ∫ ℓ dt + ϕ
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
sooc_prob.sol.p   # nc × N  open-loop covariance vech(P)
sooc_prob.cost    # expected cost  ∫(ℓ + tr(QP)) dt + ϕ + tr(Qf P_N)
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
soffc_prob.sol.p   # nc × N  estimation error covariance vech(P)
soffc_prob.sol.s   # nc × N  cost-to-go vech(S)
soffc_prob.sol.σ   # nc × N  covariance of the estimate x̂, vech(Σ), when available
soffc_prob.cost    # expected cost

# The same as matrices, with the gains, in the LQG sub-problem
soffc_prob.lqg.P   # Vector of nx × nx matrices — estimation error covariance P(t)
soffc_prob.lqg.Σ   # Vector of nx × nx matrices — covariance of the estimate x̂(t), when available

# Feedback gains (computed by the LQG sub-solver)
soffc_prob.lqg.L   # Vector of nu × nx matrices — LQ control gains
soffc_prob.lqg.K   # Vector of nx × ny matrices — Kalman gains
```

The state estimate $\hat x(t)$ has covariance $\Sigma(t)$ about the mean
trajectory. State chance constraints use the closed-loop state covariance
$\Sigma(t) + P(t)$.
JuMP computes `Σ` with chance bounds. Exa stores it for full KKT covariance
and for both reduced SOFFC formulations. Read the stored values from
`soffc_prob.sol.σ` (packed) or `soffc_prob.lqg.Σ` (matrices). For implicit midpoint,
use these values directly when computing the closed-loop control variance.

Check the solver status before using the solution: after an unsuccessful solve
(e.g. `ITERATION_LIMIT`, `LOCALLY_INFEASIBLE`) `sol` and `cost` hold the last
iterate. With `print_iter = false` such a solve also prints a warning; the
`ExaBackend` always warns.

```julia
is_solved(soffc_prob) || @warn "SOFFC did not converge"   # also is_solved(det_prob), is_solved(sooc_prob)
```

It works with both backends.

## Monte Carlo simulation

Run closed-loop stochastic roll-outs to evaluate the controller in practice:

```julia
traj = Traj(soffc_prob; n=200)
expected_cost, cost_std = simulate!(traj, soffc_prob; cost_approx=true)

traj.xs    # nx × Nsim × n — simulated state trajectories
traj.us    # nu × Nsim × n — applied controls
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
`sim_par`. The plant (dynamics, process noise, sensors) uses them; the
controller (feedforward, gains `L`/`K`, the estimator's internal model) and the
cost terms keep `soffc_prob.ocp.par`:

```julia
simulate!(traj, soffc_prob; sim_par=(mc=2.0,))
```

`fix_bounds=true` (or `:state` / `:control`) keeps the simulated plant inside
the boxes of `Settings`: the controls are clipped to `[umin, umax]`, and the
true state is projected onto its box after every integrator step, so the
sensors, the recorded `traj.xs` and the costs all see the clamped state (the
filter estimate is never clamped). Stochastic simulations use fixed-step
integration on the output grid `dt` (pass a smaller `dt` for finer resolution);
for `simulate!(traj, det_prob)` (`Rodas5P`), the adaptive ODE step is capped at `dt`,
so the projection runs at least once per grid interval.
