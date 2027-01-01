# State chance constraints

Use [`solve_chance`](@ref) with a `SOFFCProblem` and
`formulation=:covariance`. The solver estimates probabilities under a
local Gaussian model. Choose one or more events. A `SOOCProblem`
supports the same events using the open-loop covariance with either KKT method.

| Option | Probability applies to |
|---|---|
| `chance_bounds=0.95` | Each state at each node, using finite `x_lb` and `x_ub`. Two finite limits share the failure probability equally. |
| `chance_path=path` | Each component of `path(x,t) ≤ 0` at each node. Set `path_probability` to a scalar or one value per component. |
| `chance_terminal=InRegion(map, region)` | The entire target at the final node. Set `terminal_probability` for the joint event. |

Probabilities must lie strictly between 0.5 and 1. Path and terminal
probabilities default to 0.99. Ordinary terminal bounds constrain the mean.

## Define the events

For the [pendulum](index.md), constrain the state bounds and request a
95% probability that the final angle lies within 0.1 radians of upright.

```julia
cov = SOFFCProblem(data, f, G, g, H, l, phi; formulation=:covariance)
angle(x,t) = x[1]
result = solve_chance(cov; chance_bounds=0.95,
    chance_terminal=InRegion(angle, Interval(-0.1, 0.1)),
    terminal_probability=0.95)
```

Use `Interval(lower, upper)` for a scalar map. For two coordinates,
use `Disk(center, radius)` or `Rectangle(lower, upper)`. A disk target
accounts for uncertainty even when the mean is at its center.

If `position(x)` is your function mapping the plant state to two coordinates,
pass it as `InRegion((x, t) -> position(x), Disk((0.0, 0.0), 0.5))`.

Path and target functions receive physical time. Append `params` if the
model declares parameters. With free duration, use `params.tf` for the
current duration. For time-dependent branches use `ifelse` and keep the
output size fixed.

## What the probabilities mean

Bounds and paths include both endpoints. A fixed initial event must
already be feasible. More moment substeps do not add checks between
nodes. Pointwise probabilities do not guarantee success over a whole
trajectory.

The solver linearizes nonlinear paths and target maps. A path with
a vanishing gradient can hide uncertainty. Validate nonlinear events by
simulation. Use functions that Symbolics can differentiate twice.
Full KKT with native inequalities needs three derivatives of nonlinear event maps
because the projected covariance already contains the map's Jacobian.

## Chance solver options and status

| Method | How constraints enter the solve |
|---|---|
| [Full KKT](backends.md) with `:mumps` (CPU default), `:ma97`, `:sds` (Metal) or `:cudss` | Native inequalities for all events |
| Full KKT with `:sweeps`, `chance_update=:native` | Native inequalities on CPU. Automatic for SOOC. |
| Full KKT with `:sweeps`, SOFFC default | Repeated solves with updated penalties and multipliers |
| [Reduced KKT](reduced.md) (default) | Repeated solves with eliminated or explicit gains |

For a bounded interval, disk or rectangle, a native full KKT solve adds
one inequality for the probability of reaching the entire target. MadNLP
computes its multiplier in the same solve as the path and dynamics constraints.
The host computes the probability and its derivatives in Float64, even with
`eval_on=:device`. The remaining callbacks can run on the device.

For a target probability above 0.5, the projected Gaussian mean must lie
inside the convex target. Otherwise a separating half-space limits the
probability to at most 0.5. Outside the target the native inequality adds
a cubic distance term to guide the solver when probability gradients vanish.
The term and its first two derivatives vanish inside and on the boundary.
The reported terminal margin always uses the requested probability minus
the computed hit probability.

To compare native inequalities against MUMPS on the same implicit Euler grid,
use the same guess and scaling for both solvers.

```julia
opts = (; method=:full_kkt, chance_bounds=0.95, autoscale=true)
direct = solve_chance(cov; opts..., linear_solver=:mumps)
swept = solve_chance(cov; opts..., linear_solver=:sweeps, chance_update=:native)
stats = only(swept.history).linear_stats
```

The native sweep option is experimental. Many active inequalities can
increase PCG iterations and trigger sparse factorizations. Check
`stats.fallbacks`, `stats.direct_factorizations` and `stats.inner_fallbacks`.
Native sweeps initialize the chance and moment multipliers together.
For integrated terminal targets the default inertia correction also
regularizes the covariance step. For scalar margins it regularizes the
reduced variables. To match MadNLP's usual regularization on all variables,
pass `sweep_reduced_regularization=false`.

For SOFFC with full KKT and `:sweeps`, use `chance_update=:auto` (the
default) for outer iterations. Reduced KKT always uses outer iterations.
For bounded targets, the solver updates the target multiplier and the
terminal mean and covariance weights between solves.

For scalar margins, `:auto` starts with `:lagged` and can switch to
`:anderson`. Set `chance_update=:lagged` or `:anderson` to choose one
strategy throughout. With `:coupled`, the solver recomputes the full margin
at each trial point and still updates multipliers between solves.

`tol` controls the inner solve and `chance_tol` the chance checks.
The defaults are `tol=1e-8` and `chance_tol=1e-6` in Float64, and `1e-4`
for both in Float32. `max_iter` limits each inner solve. `max_outer`
limits outer iterations.

Check **`result.status`** before using `result.solution`. Only
`:SOLVE_SUCCEEDED` confirms both checks. For `:OUTER_LIMIT`,
`:CHANCE_VIOLATION` or `:INNER_FAILED`, inspect `result.violation` and
`last(result.history)`. For bounded targets, the latter includes `hit`.
Each history entry reports the inner solver time and `sec_per_iter`.
For `ExaBackend`, see [event options and diagnostics](bridge.md).

`result.objective` excludes auxiliary penalties. To restart, repeat
`solve_chance` with the same events and `guess=result.solution`.
