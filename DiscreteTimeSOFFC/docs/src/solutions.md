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
deter.cost      # Σ ℓ_t + ϕ

# Noise-free replay of the plan (the NLP's own step)
traj = Traj(deter)
cost, _ = simulate!(traj, deter)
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
sooc.sol.p   # nc × N  open-loop covariance, vech(P) per node
sooc.cost    # expected cost  Σ (ℓ_t + tr(Q P_t)) + ϕ + tr(Qf P_N)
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
soffc.sol.p   # nc × N  a priori estimation error covariance vech(P⁻)
soffc.sol.L   # nu × nx × N  feedback gains from the direct solve
soffc.sol.s   # nc × N  cost-to-go vech(S), when available
soffc.sol.σ   # nc × N  covariance of the estimate x̂, vech(Σ), or nothing
soffc.cost    # approximate expected cost

# Covariances as matrices
soffc.lqg.P⁻  # Vector of nx × nx matrices — a priori estimation error covariance P⁻_t
soffc.lqg.P⁺  # Vector of nx × nx matrices — a posteriori estimation error covariance P⁺_t
soffc.lqg.Σ   # Vector of nx × nx matrices — closed-loop covariance of the estimate x̂_t (NaN when unavailable)

# Feedback gains from the SOFFC solution
soffc.lqg.L   # Vector of nu × nx matrices — LQ control gains
soffc.lqg.K   # Vector of nx × ny matrices — Kalman gains
```

The state estimate $\hat x_t$ has covariance $\Sigma_t$ about the mean
trajectory. Since the estimation error is orthogonal to the estimate,
state chance constraints use the closed-loop state covariance
$\Sigma_t + P^+_t$ (`soffc.lqg.Σ[t] + soffc.lqg.P⁺[t]`).
With JuMP, `soffc.formulation` determines which matrix is available.
The `:cost_to_go` solve returns `sol.s` and the `:covariance` solve returns
`sol.σ`. The other field is `nothing`.

Check the solver status before using the solution: after an unsuccessful solve
(e.g. `ITERATION_LIMIT`, `LOCALLY_INFEASIBLE`) `sol` and `cost` hold the last
iterate. With `print_iter = false` such a solve also prints a warning.

```julia
is_solved(soffc) || @warn "SOFFC did not converge"   # also is_solved(deter), is_solved(sooc)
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
The bi-level approximation has no closed-loop covariance for constraint
tightening. Use the complete SOFFC formulation for chance bounds, chance
constraints and terminal probability targets.

## Monte Carlo simulation

Simulation, cost evaluation and LQG construction use the saved solution's
horizon and the current values of other parameters. After `set_par!(prob; T=...)`,
call `solve!` to obtain a policy for the new horizon. Each call to `simulate!`
refreshes `traj.t` from the solution. Seed Julia's RNG before the call to
reproduce the random draws independently of thread scheduling.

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
cost terms keep `prob.par`:

```julia
simulate!(traj, soffc; sim_par=(mc=2.0,))
```

`fix_bounds=true` (or `:state` / `:control`) keeps the simulated plant inside
the problem bounds: the controls are clipped to `[u_min, u_max]`, and the
true state is projected onto its box at the first node and after every step,
so the observations, the recorded `traj.xs` and the costs all see the clamped
state (the filter estimate is never clamped).


### Initial samples

Pass `x0` to `simulate!` as a vector shared by all trials or a matrix with
one column per trial. Use `x0_idx` to override selected rows. Unspecified
components are sampled from their initial marginal distribution.
For models with `nξ > 0`, `ξ0=values` is shorthand for
`x0=values, x0_idx=prob.dim.idx_ξ`. The filter keeps its nominal initial mean.
