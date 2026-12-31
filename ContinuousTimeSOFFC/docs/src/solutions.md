# Solutions and simulation

The examples use the cartpole problem `prob` from [Getting started](getting_started.md).
Choose a formulation to inspect its solution or simulate the controller.

## Deterministic solve (classical optimal control)

[`build_det`](@ref) sets up a noise-free trajectory optimisation.
For the cartpole, the solver chooses a force profile that trades off
control effort against deviation from the upright target.

```julia
deter = build_det(prob)
solve!(deter; init=0.0)   # initial guess: constant control u = 0

deter.sol.x     # nx × N  states
deter.sol.u     # nu × N  controls
deter.sol.t     # time grid
deter.cost      # ∫ ℓ dt + ϕ
```

---

## SOOC (stochastic optimal open-loop control)

[`build_sooc`](@ref) prepares a problem in which the same force profile
applies on every trial, even if the pole drifts off course. The solver
propagates the state covariance from $P_0$ along the mean trajectory,
including the effect of process noise, to approximate the expected cost.

```julia
sooc = build_sooc(prob)
solve!(sooc; init=0.0)

sooc.sol.x   # nx × N  mean states
sooc.sol.u   # nu × N  controls
sooc.sol.p   # nc × N  open-loop covariance vech(P)
sooc.cost    # expected cost  ∫(ℓ + tr(QP)) dt + ϕ + tr(Qf P_N)
```

You can also pass `init=deter.sol` to `solve!`. During a cartpole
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
soffc = build_soffc(prob)
solve!(soffc; init=deter.sol)

# Solution (vech per node for the covariances)
soffc.sol.x   # nx × N  mean states
soffc.sol.u   # nu × N  open-loop control
soffc.sol.p   # nc × N  estimation error covariance vech(P)
soffc.sol.L   # nu × nx × N  feedback gains from the direct solve
soffc.sol.s   # nc × N  cost-to-go vech(S), when available
soffc.sol.σ   # nc × N  covariance of the estimate x̂, vech(Σ), when available
soffc.cost    # approximate expected cost

# Covariances as matrices
soffc.lqg.P   # Vector of nx × nx matrices — estimation error covariance P(t)
soffc.lqg.Σ   # Vector of nx × nx matrices — covariance of the estimate x̂(t), when available

# Feedback gains from the SOFFC solution
soffc.lqg.L   # Vector of nu × nx matrices — LQ control gains
soffc.lqg.K   # Vector of nx × ny matrices — Kalman gains
```

The state estimate $\hat x(t)$ has covariance $\Sigma(t)$ about the mean
trajectory. State chance constraints use the closed-loop state covariance
$\Sigma(t) + P(t)$.
With JuMP, `soffc.formulation` determines which matrix is available.
The `:cost_to_go` solve returns `sol.s` and the `:covariance` solve returns
`sol.σ`. The other field is `nothing`. Reduced Exa solves may return both.
See [Using ExaBackend](@ref) for the solver choices.

Check the solver status before using the solution: after an unsuccessful solve
(e.g. `ITERATION_LIMIT`, `LOCALLY_INFEASIBLE`) `sol` and `cost` hold the last
iterate. With `print_iter = false` such a solve also prints a warning; the
`ExaBackend` always warns.

```julia
is_solved(soffc) || @warn "SOFFC did not converge"   # also is_solved(deter), is_solved(sooc)
```

It works with both backends.

## Monte Carlo simulation

Run closed-loop stochastic roll-outs to evaluate the controller in practice:

```julia
traj = Traj(soffc; n=200)
expected_cost, cost_std = simulate!(traj, soffc; cost_approx=true)

traj.xs    # nx × Nsim × n — simulated state trajectories
traj.us    # nu × Nsim × n — applied controls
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
`sim_par`. The plant (dynamics, process noise, sensors) uses them; the
controller (feedforward, gains `L`/`K`, the estimator's internal model) and the
cost terms keep `prob.par`:

```julia
simulate!(traj, soffc; sim_par=(mc=2.0,))
```

`fix_bounds=true` (or `:state` / `:control`) keeps the simulated plant inside
the problem bounds: the controls are clipped to `[u_min, u_max]`, and the
true state is projected onto its box after every integrator step, so the
sensors, the recorded `traj.xs` and the costs all see the clamped state (the
filter estimate is never clamped). Stochastic simulations use fixed-step
integration on the output grid `dt` (pass a smaller `dt` for finer resolution);
for `simulate!(traj, deter)` (`Rodas5P`), the adaptive ODE step is capped at `dt`,
so the projection runs at least once per grid interval.


### Initial samples

Pass `x0` to `simulate!` as a vector shared by all trials or a matrix with
one column per trial. Use `x0_idx` to override selected rows. Unspecified
components are sampled from their initial marginal distribution.
For models with `nξ > 0`, `ξ0=values` is shorthand for
`x0=values, x0_idx=prob.dim.idx_ξ`. The filter keeps its nominal initial mean.
