# Problem setup

Use [`ProblemData`](@ref) for dimensions, initial conditions, bounds and
duration. Choose the problem type according to the information available
during the movement.

| Constructor | What the controller uses |
|---|---|
| `DetProblem(data, f, l, phi)` | A nominal plan |
| `SOOCProblem(data, f, G, l, phi)` | A plan that accounts for process noise, executed open loop |
| `SOFFCProblem(data, f, G, g, H, l, phi)` | A plan and feedback on a Kalman estimate from partial or full observations |

## Model functions

| Function | Returns |
|---|---|
| `f(x,u,t)` | State derivative |
| `G(x,u,t)` | Process noise amplitude, `nx × nw` |
| `g(x,t)` | Observed quantities, length `ny` |
| `H(x,t)` | Sensor noise amplitude with `ny` independent rows. Pass `nothing` for identity noise. |
| `l(x,u,t)`, `phi(x,t)` | Scalar running and terminal costs |

Use physical time `t`. If `data.params` is a named tuple of scalars,
append a parameter argument to every function, for example `f(x,u,t,p)`.
For mechanics, pass `mass_matrix=M` with symmetric positive definite
`M(x,t)` and supply the right-hand sides of the drift and noise equations.

## Feedback and noise

The applied command is `u - L * (xhat - x)`. Here `x` and `u` are the nominal
plan and `xhat` is the estimated state. Both formulations leave `L` unbounded.
Choose the formulation when constructing `SOFFCProblem`.

| Setting | Use it when |
|---|---|
| `formulation=:cost_to_go` (default at `noise_order=0`) | You use order-zero noise without chance constraints. A backward Riccati equation determines the gain. |
| `formulation=:covariance` | You need first-order noise or [state chance constraints](chance.md). The solver tracks the spread of the estimate. |
| `noise_order=1` | State or control deviations change the noise appreciably. This selects `:covariance` and excludes `:cost_to_go`. |

Order zero evaluates noise along the nominal plan. In SOFFC, `P` measures
estimation error and `Σ` measures the spread of the estimate. The state
covariance is `P + Σ`. In SOOC, `P` alone is the state covariance.

At order one, the solver expands both noise maps to first order. The
filter gain uses the expected observation noise covariance,
$K = P C^\top \bigl(\mathbb{E}[H H^\top]\bigr)^{-1}$, where $C$ is the
observation Jacobian. Both formulations have the same
continuous-time optimum for unconstrained feedback at order zero without
chance constraints. Holding gains constant on each midpoint interval can
change the discrete optimum.

## Costs, bounds and duration

- The solver derives uncertainty weights from `l` and `phi`. Set `cross_terms=true`
  for mixed state–control terms. Use `l_mean` and `phi_mean` for nominal costs
  only. `Qf` overrides the terminal weight.
- `N` counts state nodes. Each of the `N-1` intervals has one control.
  `x_lb` and `x_ub` bound the mean. `u_lb` and `u_ub` bound nominal controls.
  For physical limits on the applied command, use [`saturation`](@ref) in the dynamics.
- Set `xf` to pin terminal components, with `NaN` for free entries, or
  use `xf_lb` and `xf_ub`. Terminal bounds must intersect the state bounds.
- Set `T` for fixed duration. With `Tmin < Tmax`, both methods optimize
  duration starting from `T`.
