# State chance constraints

Use `solve_chance` with a fixed- or free-time `SOFFCProblem` and `formulation=:covariance`. At `noise_order=0`, select this formulation explicitly. At `noise_order=1`, it is automatic. Both KKT methods use Float64.

Supply at least one of the three options below. This call assumes the first two states of `p` are Cartesian coordinates.

```julia
position(x,t) = x[1:2]
obstacle(x,t) = 0.15^2 - (x[1] - 0.45 - 0.1t)^2 - x[2]^2

result = solve_chance(p;
    chance_bounds = 0.95,
    chance_path = obstacle, path_probability = 0.99,
    chance_terminal = InRegion(position, Disk((1.0, 0.5), 0.1)),
    terminal_probability = 0.95,
)
```

If the problem declares parameters, use `position(x,t,params)` and `obstacle(x,t,params)`. Time is in physical units. All probabilities must be strictly between 0.5 and 1. Path and terminal probabilities default to 0.99.

## Free final time

Set `Tmin < Tmax` in `ProblemData` to optimize duration. `T` is the starting
value. Read `final_time(result.solution)` for the chosen duration. The same
probability thresholds apply at every trial duration.

The maps receive physical time `t`. A third argument gives access to
`params.tf`, even when the problem declares no other parameters. At the final
node `t == params.tf`. To follow a moving target, return hand position
relative to the target center at time `t` and use a disk centered at the origin.
Use `t / params.tf` for a path specified by movement phase.

The optimized duration is deterministic. A terminal map can depend on it,
but the task covariance uses only the state columns of the map Jacobian.
Both solvers differentiate the map and its state Jacobian with respect to time.

## State bounds

`chance_bounds=0.95` uses the finite `x_lb` and `x_ub` in `ProblemData`. It requests at least 95% coverage **per state at each node**. With both limits finite, each tail gets 2.5% failure probability. With one finite limit, that tail gets 5%. The original bounds on the mean still apply. The terminal bounds `xf`, `xf_lb` and `xf_ub` constrain only the final mean.

## Nonlinear path inequalities

`chance_path` returns a scalar or vector of inequalities with feasible side `g(x,t) ≤ 0`. Set `path_probability` to a scalar or one probability per component. Bounds and path inequalities apply at all `N` state nodes, including both endpoints. Both solvers reject an infeasible initial event before optimization unless it depends on the free duration through `params.tf`. In that case the event at time zero is also optimized. Fixed initial margins are reported with zero multipliers and excluded from outer updates. Increasing `substeps` refines the moment integration without adding constraint checks.

To change an event at the final node, use `ifelse(t >= T - Δt/2, final_value, path_value)` with `Δt = T/(N-1)`. For free time, use `T = params.tf` inside the path function. Julia's ternary operator requires a concrete Boolean during symbolic tracing. Both expressions must be defined and the component count must stay fixed.

At each node, let ``\bar x`` be the mean, ``V=P+\Sigma`` the state covariance and ``a=\nabla_x g(\bar x,t)``. For a requested probability ``q``, the solver enforces

```math
g(\bar x,t) + \Phi^{-1}(q)\sqrt{a^\top V a + \varepsilon} \le 0.
```

Here ``\Phi^{-1}`` is the standard normal quantile and ``\varepsilon`` is `variance_floor` (default `1e-12`). The formula is exact for affine events under a Gaussian state up to this regularization. For nonlinear events the approximation can miss uncertainty where the gradient vanishes. Check the original event by simulation. Pointwise probabilities do not guarantee success over a trajectory or between nodes.

## Terminal targets

`chance_terminal=InRegion(map, region)` requests **one probability for the entire target**. Choose a region in the coordinates returned by the map.

| Region | Map output |
|---|---|
| `Interval(lower, upper)` | One scalar. One endpoint may be infinite. |
| `Disk(center, radius)` | Two coordinates. |
| `Rectangle(lower, upper)` | Two coordinates. Supply opposite corners in increasing order. |

For a reaching task, let the map ``h`` return hand position at the final time. The solver approximates its distribution by a Gaussian with mean ``h(\bar x_N)`` and covariance ``J V_N J^\top + \varepsilon I``, where ``J`` is the hand Jacobian at the final mean.

For a bounded target, the constraint is ``q-P_{\rm hit}\le 0``. The solver computes the Gaussian probability inside the target analytically for a finite interval and by numerical integration for a disk or rectangle. This accounts for spread even at the center of a disk. A one-sided interval uses the equivalent scalar quantile formula above.

Use maps that Symbolics can differentiate twice. Full KKT needs three derivatives for path inequalities and one-sided intervals. For a nonlinear map, verify the result with samples as in `test/experiments/planar_arm_regions.jl`. See `test/experiments/planar_arm_duration.jl` for a free-time reach and a comparison with fixed durations.

## Chance solver options and status

- `method=:reduced_kkt` (default) uses midpoint integration on CPU with `gain_policy=:eliminated` and `substeps=:auto`. Use `gain_policy=:explicit` for held or bounded gains. A positive integer `substeps` sets the same number of moment steps per interval.
- `method=:full_kkt` uses implicit Euler and explicit gains. Direct solvers (`:mumps` by default on CPU) use native inequalities when there is no bounded target.

Reduced KKT, full KKT with `:sweeps` and all solves with bounded targets warm-start successive subproblems. Each outer iteration solves one subproblem and checks the updated margins.

| Keyword | Default | Role |
|---|---|---|
| `tol` | `1e-8` | MadNLP tolerance for the final inner solve. Intermediate solves may use a looser tolerance. |
| `chance_tol` | `1e-6` | Tolerance for native chance violations or for the outer residuals, including changes in covariance weights. |
| `variance_floor` | `1e-12` | Positive regularization added to each scalar variance or target covariance diagonal. |
| `penalty` | `10.0` | Initial penalty for scalar margins. Also sets the initial multiplier step scale for bounded targets. |
| `chance_update` | `:auto` | Update rule for scalar margins in outer iterations. |
| `max_outer` | `150` | Maximum outer iterations. Defaults to `50` for `:lagged` and `25` for `:coupled`. |

`:lagged` holds the spread fixed during each inner solve. `:anderson` mixes recent updates to the spread and multipliers. `:auto` starts with `:lagged` and switches to `:anderson` if the path residual exceeds both previous values and `chance_tol`. Use `:coupled` to recompute the full margin at each trial point. Native inequalities use a single solve and reject `:lagged` and `:anderson`.

With `linear_solver=:sweeps`, `autoscale=:auto` scales the full KKT moments unless manual scales were supplied. Set `autoscale=false` to disable scaling.

Bounded targets require host evaluation. Their multiplier step adapts to the cost scale and progress toward the requested probability. Below 50% coverage, a temporary centering cost guides the endpoint toward the target. The stopping test uses the Gaussian probability and its derivatives.

Check `result.status` before using the trajectory. The last inner solve can succeed while the outer iteration reaches its limit.

| `result.status` | Meaning |
|---|---|
| `:SOLVE_SUCCEEDED` | The inner solver and the chance checks converged. Also check `psd_report(result.solution).ok`. |
| `:OUTER_LIMIT` | The outer iteration reached `max_outer` before confirming convergence at the requested tolerance. |
| `:CHANCE_VIOLATION` | A native solve succeeded but a chance margin exceeded `chance_tol`. |
| `:INNER_FAILED` | MadNLP did not report success or the final chance evaluation was invalid. Inspect `last(result.history)`. |

To restart, call `solve_chance` again with the same events and `guess=result.solution`. Both methods reuse the optimized duration. Full KKT can also reuse the moment trajectories and gains.

Pass `x_guess`, `u_guess` or `tf_guess` to override individual starting values. Use `warm_start=true` for a nearly optimal start and `mu_init` to set the initial barrier. `use_cache`, `cache_dir` and `verbose` control coefficient compilation.

- `result.objective` excludes auxiliary costs. `result.solution.objective` is the last inner objective. `violation` is the largest positive margin or zero.
- `margins` and `multipliers` list finite lower bounds, finite upper bounds, then path components, each in node order, followed by the terminal event. For bounded regions the final margin is the requested probability minus the computed probability. Other margins are in event units.
- `history` records each inner solve, including iterations, solver seconds, seconds per iteration and convergence residuals. For a bounded target, `last(result.history).hit` gives the final probability.

## Physical actuator limits

Use `saturation(u, lower, upper; ϵ=0.01)` in the dynamics to smooth a physical limit. Apply the same map in simulations and in noise that depends on delivered input. Penalizing the raw command discourages excessive commands beyond saturation.
