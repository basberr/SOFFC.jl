# State chance constraints

Use [`solve_chance`](@ref) with a `SOFFCProblem` and
`formulation=:covariance`. The solver estimates probabilities under a
local Gaussian model. Choose one or more events.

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
Full KKT needs three derivatives for paths and one-sided intervals.

## Chance solver options and status

| Method | How constraints enter the solve |
|---|---|
| [Full KKT](backends.md) with `:mumps` (CPU default), `:ma97`, `:sds` (Metal) or `:cudss` | Native inequalities unless there is a bounded target |
| Full KKT with `:sweeps` | Repeated solves with updated penalties and multipliers |
| [Reduced KKT](reduced.md) (default) | Repeated solves with eliminated or explicit gains |

For bounded targets, the host computes the hit probability and updates
the multiplier in Float64 between solves. With `eltype=Float32`, MadNLP
and the KKT solver still use Float32. Full KKT converts the penalty
coefficients before sending them to the GPU with `eval_on=:device`.
Reduced KKT uses the GPU only for linear solves.

For scalar margins, `chance_update=:auto` starts with `:lagged` and can
switch to `:anderson`. Use `:coupled` to recompute the margin at each
trial point. `tol` controls the inner solve and `chance_tol` the chance checks.
Both default to `1e-4` in Float32. Use Float64 for tighter margins.

Check **`result.status`** before using `result.solution`. Only
`:SOLVE_SUCCEEDED` confirms both checks. For `:OUTER_LIMIT`,
`:CHANCE_VIOLATION` or `:INNER_FAILED`, inspect `result.violation` and
`last(result.history)`. For bounded targets, the latter includes `hit`.

`result.objective` excludes auxiliary penalties. To restart, repeat
`solve_chance` with the same events and `guess=result.solution`.
