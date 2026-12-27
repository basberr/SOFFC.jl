# Solutions and simulation

The examples use the cartpole problem `prob` from [Getting started](getting_started.md).
Choose a formulation to inspect its solution or simulate the controller.

## Deterministic solve

Ignore all stochastic terms and find the noise-free optimal open-loop trajectory.
This is a classical deterministic optimal control problem (a lean NLP: states,
controls and the dynamics step only) and the fastest solve. Its solution is a
useful starting point for SOFFC.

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

## SOOC (stochastic open-loop control)

Account for the initial state uncertainty $P_0$ and the motor noise $G_t$.
The solver minimises the expected cost under the open-loop control — no
feedback gains are computed/considered.  The covariance $P_t$ propagates forward along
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

## SOFFC (stochastic feedforward and feedback control)

Build the full stochastic optimal feedforward-feedback controller: the mean
trajectory, the LQ control gains $L_t$ and the Kalman gains $K_t$ are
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

The state estimate $\hat x_t$ has covariance $\Sigma_t$ about the mean
trajectory. Since the estimation error is orthogonal to the estimate,
state chance constraints use the closed-loop state covariance
$\Sigma_t + P^+_t$ (`soffc.lqg.Σ[t] + soffc.lqg.P⁺[t]`).

Check the solver status before using the solution: after an unsuccessful solve
(e.g. `ITERATION_LIMIT`, `LOCALLY_INFEASIBLE`) `sol` and `cost` hold the last
iterate. With `print_iter = false` such a solve also prints a warning.

```julia
is_solved(soffc) || @warn "SOFFC did not converge"   # also is_solved(det), is_solved(sooc)
```

After a bi-level solve (below) it reports the inner SOOC solve at the returned `λ`.

### Bi-level approximation and sensory delays

The bi-level approximation restricts the policy search to the 1-parameter family
of SOOC solutions whose covariance cost is weighted by $1 - \lambda$
(`βsooc = 1 - λ`), always completed by an LQG layer:

```julia
solve!(soffc; λ = 0.3)               # fixed λ ∈ [0, 1]
solve!(soffc; bilevel_approx = true) # minimise closed-loop LQG expected cost over λ ∈ [0, 1] (BOBYQA); soffc.λ holds it
```

The result lands in the same fields (`soffc.sol`, `soffc.lqg`, `soffc.cost`).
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
simulate!(traj, soffc; sim_par=(mc=2.0,))
```

`fix_bounds=true` (or `:state` / `:control`) keeps the simulated plant inside
the boxes of `Settings`: the controls are clipped to `[umin, umax]`, and the
true state is projected onto its box at the first node and after every step,
so the observations, the recorded `traj.xs` and the costs all see the clamped
state (the filter estimate is never clamped).
