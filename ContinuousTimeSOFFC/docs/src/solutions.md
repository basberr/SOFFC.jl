# Solutions and simulation

The examples use the cartpole problem `prob` from [Getting started](getting_started.md).
Choose a formulation to inspect its solution or simulate the controller.

## Deterministic solve

Ignore all stochastic terms and find the noise-free optimal open-loop
trajectory.  This is a classical deterministic optimal control problem (states,
controls and dynamics only) and is the fastest solve.  Its solution is also a
useful starting point for SOFFC.

```julia
det = build_det(prob)
solve!(det; init=0.0)   # initial guess: constant control u = 0

det.sol.x     # nx × N  states
det.sol.u     # nu × N  controls
det.sol.t     # time grid
det.cost      # ∫ ℓ dt + ϕ
```

---

## SOOC (stochastic open-loop control)

Account for the initial state uncertainty $P_0$ and the motor noise $G$.
The solver minimises the expected cost under the open-loop control — no
feedback gains are computed/considered.  The covariance $P(t)$ propagates forward along
the mean trajectory (Lyapunov equation) and contributes a trace term to the cost.

```julia
sooc = build_sooc(prob)
solve!(sooc; init=0.0)

sooc.sol.x   # nx × N  mean states
sooc.sol.u   # nu × N  controls
sooc.sol.p   # nc × N  open-loop covariance vech(P)
sooc.cost    # expected cost  ∫(ℓ + tr(QP)) dt + ϕ + tr(Qf P_N)
```

`build_iniguess(sooc, det.sol)` also works, but the open-loop covariance
propagated along the deterministic trajectory can be a poor guess when that
trajectory is unstable open loop (e.g. the cartpole swing-up, where it grows
very large): the SOOC optimum then lies far from it. The SOFFC guess does not
have this issue, as its covariances come from the closed-loop LQG.

---

## SOFFC (stochastic feedforward and feedback control)

Build the full stochastic optimal feedforward-feedback controller: the mean
trajectory, the estimation-error covariance $P(t)$ and the cost-to-go
$S(t)$ are optimised together, with the LQG feedback gains $L(t)$ (LQ
control) and $K(t)$ (Kalman filter).

The recommended initial guess is the deterministic solution completed by an
LQG solve around it:

```julia
soffc = build_soffc(prob)
solve!(soffc; init=det.sol)     # = build_iniguess(soffc, det.sol); solve!(soffc)

# Solution (vech per node for the covariances)
soffc.sol.x   # nx × N  mean states
soffc.sol.u   # nu × N  open-loop control
soffc.sol.p   # nc × N  estimation error covariance vech(P)
soffc.sol.s   # nc × N  cost-to-go vech(S)
soffc.sol.σ   # nc × N  covariance of the estimate x̂, vech(Σ), when available
soffc.cost    # expected cost

# The same as matrices, with the gains, in the LQG sub-problem
soffc.lqg.P   # Vector of nx × nx matrices — estimation error covariance P(t)
soffc.lqg.Σ   # Vector of nx × nx matrices — covariance of the estimate x̂(t), when available

# Feedback gains (computed by the LQG sub-solver)
soffc.lqg.L   # Vector of nu × nx matrices — LQ control gains
soffc.lqg.K   # Vector of nx × ny matrices — Kalman gains
```

The state estimate $\hat x(t)$ has covariance $\Sigma(t)$ about the mean
trajectory. State chance constraints use the closed-loop state covariance
$\Sigma(t) + P(t)$.
JuMP computes `Σ` with chance bounds. Exa stores it for full KKT covariance
and for both reduced SOFFC formulations. Read the stored values from
`soffc.sol.σ` (packed) or `soffc.lqg.Σ` (matrices). For implicit midpoint,
use these values directly when computing the closed-loop control variance.

Check the solver status before using the solution: after an unsuccessful solve
(e.g. `ITERATION_LIMIT`, `LOCALLY_INFEASIBLE`) `sol` and `cost` hold the last
iterate. With `print_iter = false` such a solve also prints a warning; the
`ExaBackend` always warns.

```julia
is_solved(soffc) || @warn "SOFFC did not converge"   # also is_solved(det), is_solved(sooc)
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
cost terms keep `soffc.ocp.par`:

```julia
simulate!(traj, soffc; sim_par=(mc=2.0,))
```

`fix_bounds=true` (or `:state` / `:control`) keeps the simulated plant inside
the boxes of `Settings`: the controls are clipped to `[umin, umax]`, and the
true state is projected onto its box after every integrator step, so the
sensors, the recorded `traj.xs` and the costs all see the clamped state (the
filter estimate is never clamped). Stochastic simulations use fixed-step
integration on the output grid `dt` (pass a smaller `dt` for finer resolution);
for `simulate!(traj, det)` (`Rodas5P`), the adaptive ODE step is capped at `dt`,
so the projection runs at least once per grid interval.
