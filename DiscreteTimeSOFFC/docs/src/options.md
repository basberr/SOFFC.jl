# Model and solver options

## Dimensions and parameters

Pass ordinary named tuples to [`build_problem`](@ref). For example,
`dim = (; N=51, nx=2, nu=1, nw=1)` declares two states, one control and one
process noise source. Only `N`, `nx` and `nu` are required. The counts `nw`,
`ny` (observations) and `nξ` (uncertain parameters at the end of `x`) default
to zero. Callback sizes must match these counts.

`prob.dim` includes derived fields such as `ns`, `idx_ξ` and `nn`.
The observation noise dimension `nn` always equals `ny`.

Supply scalar parameters as `par = (; σ=0.1)`. For a model without user
parameters, omit `par` or pass `(;)` or `nothing`.

## Parameter-dependent settings

Pass arrays or functions of `p` for `x0`, `xf`, `P0` and state, endpoint
or control bounds. For example, the cartpole can have a tunable force limit.

```julia
prob = build_problem(; dim, dynamics, costs, outputs,
    par=(; par..., u_max=50.0), T=1.0, x0=zeros(dim.nx),
    u_min=p -> fill(-p.u_max, dim.nu), u_max=p -> fill(p.u_max, dim.nu))
set_par!(prob; u_max=40.0)
```

`set_par!` validates and recomputes these arrays for every formulation sharing
`prob`. JuMP rebuilds the model at the next solve if the resolved bounds,
endpoints, `P0`, `κ` or `ϵmin` change. The Cholesky floor `ϵmin` must be
positive and the margin factor `κ` nonnegative. Both must be finite.
The observation delay `δ` must also be finite and nonnegative.
Arrays such as `prob.u_max` and `prob.P0` are read-only. Use `copy(prob.u_max)`
for an editable copy. To vary a limit between solves, use a function of `p` as above.

## Callback signatures

| Callback | Return value |
|---|---|
| `dynamics(x,u,t,p)` | Drift `f` alone for `nw=0`, otherwise `(f,G)` or `(f,G,M)` |
| `costs(x,u,t,p)` | Running and terminal costs `(ℓ,ϕ)` |
| `outputs(x,t,p)` | Observation and noise matrix `(g,H)` for SOFFC |

Use `p.T` for the horizon. Define a desired trajectory locally, for example
`target = t / p.T`. Each of the three callbacks above can take a final argument `x̄`,
the nominal mean state. When both forms exist, the longer signature takes
precedence. The following example penalises variance around the mean and
tracks a terminal target of 1.

```julia
function costs(x, u, t, p, x̄)
    return (x[1] - x̄[1])^2 + u[1]^2, (x[1] - 1)^2
end
```

## Cost function modes

Local derivatives hold `x̄` fixed. Thus `(x[1] - x̄[1])^2` evaluates to zero
at the mean and still contributes a unit weight to the variance.
To add terms evaluated only at the mean, return `(ℓ, ϕ, ℓ_mean, ϕ_mean)`.
The last two terms are excluded from the local cost Hessians. Terminal
terms must be independent of `u`. Use `cost_scale` in `build_problem` to
multiply the whole objective by a positive constant (default 1).

## Time step of filter and position states (`filter_exact`, `semi_implicit`)

By default every row of the continuous-time drift is stepped by Euler–Maruyama,
`x_{t+1} = x_t + f dt + G √dt ω_t`. Two `build_problem` keywords step some rows
more accurately; both detect those rows automatically from the symbolic drift:

```julia
prob = build_problem(; dim, par, T=1.0, dynamics, costs, outputs,
    filter_exact=true, semi_implicit=true)
```

- **`filter_exact`**: first-order filter rows, linear in their own state with a
  parameter-only rate, `ẋᵢ = aᵢxᵢ + bᵢ(other states, u, t)` (e.g.
  `(u - e)/γ` or `(θ - z)/ρ`), take the exact exponential step with the inputs
  held over the step, `xᵢ⁺ = xᵢ + fᵢ(e^{aᵢdt} - 1)/aᵢ`. Velocities are excluded:
  a state that is the drift of a position row (`ẋⱼ = xᵢ`, as for `semi_implicit`
  below) keeps the Euler step, even with a linear damping such as
  `q̈ = (u - Bq̇ - Kq)/I`. The noise entering such a row gets
  its exact gain too, `Gᵢ√((e^{2aᵢdt} - 1)/(2aᵢ))` instead of `Gᵢ√dt`, so that
  the stationary variance of a stable noise-driven filter is exact for any `dt`.
  If a tunable rate reaches zero, the drift and noise factors take their
  continuous limits `dt` and `√dt`.
  This per-row gain makes the joint noise exact only when each noise column
  (column of `G`) entering a filter row enters no other row, e.g. a diagonal
  `G`. When a column is shared (two filters with different rates driven by the
  same noise, or a filter and a non-filter state), each row's variance is still
  exact, but their cross-covariance is approximate (overestimated); a warning
  names those rows at build time.
- **`semi_implicit`**: position rows `ẋᵢ = xⱼ` (the drift is exactly another
  state, the velocity) take the velocity already stepped, `xᵢ⁺ = xᵢ + xⱼ⁺dt`
  (symplectic Euler). For `M q̈ = -Kq - Bq̇` the explicit step lowers the
  effective damping to `B - K dt`; the semi-implicit step does not. The noise
  keeps `G√dt`.

The detected rows are reported at build time (`@info`). Both keywords are
ignored, with a warning, for mass-matrix dynamics. The changed step is that of
the model itself: the NLP, the LQG and `simulate!` all use it.

## Solver path (`helper_path`)

The dynamics and helper variables are wired into JuMP via one of two encodings:

```julia
soffc = build_soffc(prob, JuMPBackend(helper_path=:tracing))  # default
soffc = build_soffc(prob, JuMPBackend(helper_path=:oracle))   # mass-matrix dynamics
```

- **`:tracing`** (default) traces the dynamics and costs into JuMP expressions,
  differentiated by JuMP's AD; only the non-constant entries of `A`, `B`, `G`,
  `C`, `H` become per-step helper variables (constant, parameter- and `dt`-only
  entries are folded in). Smaller NLP, fewer helper variables, usually fewer
  IPOPT iterations on small explicit problems. Cannot represent dynamics whose
  right-hand side involves an `M(x)\rhs` solve (mass-matrix form).
- **`:oracle`** evaluates all residuals of a step with one compiled function
  (common-subexpression elimination across all its rows) inside an
  `MOI.VectorNonlinearOracle`: block-diagonal Jacobian / Hessian, exact by sparse
  forward-mode AD, nodes evaluated in parallel. Mandatory for mass-matrix
  dynamics. It lifts more helper variables than `:tracing` (constants are not
  folded), which can change the number of solver iterations.

If `prob.fun.has_massmatrix == true` (see below), `:oracle` is used regardless of
the requested value.

## Mass-matrix dynamics

When the user `dynamics` function returns a 3-tuple `(f, G, M)` instead of the
usual `(f, G)`, the third return is interpreted as the state-dependent mass
matrix `M(x)` of the implicit step

```math
M(x_t)\,(x_{t+1} - x_t) = f(x_t, u_t, t)\,\Delta t + G(x_t, u_t, t)\sqrt{\Delta t}\,\omega_t
```

This is the natural form for mechanical systems with an inertia matrix.
`build_problem` detects the 3-tuple form automatically and sets
`prob.fun.has_massmatrix = true`; no extra flag is needed. The mass-matrix path
requires `helper_path = :oracle` (auto-switched). Cartpole example:

```julia
function dynamics(x, u, t, p)
    (; mp, mc, l, g, σ) = p
    q, θ, q̇, θ̇ = x
    D = mc + mp * sin(θ)^2
    f = [q̇; θ̇; mp*sin(θ)*(l*θ̇^2 + g*cos(θ)) + u[1];
              -mp*l*θ̇^2*cos(θ)*sin(θ) - (mc + mp)*g*sin(θ) - u[1]*cos(θ)]
    G = [0 0 0 0;  0 0 0 0;  D 0 σ*u[1] 0;  0 l*D 0 -σ*u[1]*cos(θ)]
    M = [1 0 0 0;  0 1 0 0;  0 0 D 0;  0 0 0 l*D]
    return f, G, M   # third return → mass-matrix form
end
```

`M(x)` must be square (`nx × nx`), **symbolically symmetric** (write mirrored entries
with identical expressions — the natural form for an inertia matrix; an asymmetric `M`
errors at build time), with a **symmetric positive-definite mass sub-block** at every
reachable `x`, and may depend on `x` and parameters only (not `u`, `t`, or `x̄`). Use
`blkdiag` to assemble a block-diagonal mass matrix when only part of the state carries
inertia. The oracle path evaluates `M(x)⁻¹(f_rhs, G_rhs)` and the linearised system
matrices with a single `M` evaluation + Cholesky factorisation of the mass sub-block per
call, avoiding any symbolic inversion.

## Multi-threading

The `:oracle` path evaluates the per-node residuals and derivatives in parallel
using chunk-based `Threads.@spawn` over the discretisation nodes. Launching
Julia with `julia -t N` (or setting `JULIA_NUM_THREADS`) gives a measurable
speed-up on this path; no code change is required.

## SOFFC feedback

`JuMPBackend(formulation=:auto)` chooses the feedback equations when
you call `build_soffc`. Read the choice in `soffc.formulation`.

- `:cost_to_go` uses the backward Riccati equation for `S` to determine
  the feedback gain `L` along the nominal trajectory.
- `:covariance` optimises `L` and propagates the covariance `Σ` of the
  estimate. This lets feedback trade control effort against uncertainty
  when a constraint is active.

Any of `chance_bounds`, `chance_path`, `chance_terminal`, a `target`,
finite bounds on `Σ` or `noise_order=1` selects `:covariance`. Otherwise
`:auto` selects `:cost_to_go`. An incompatible explicit choice raises
an error. Nominal path, terminal and boundary constraints leave the default unchanged.

```julia
backend = JuMPBackend(noise_order=1, cross_terms=true)
soffc = build_soffc(prob, backend)
```

By default, the solver evaluates the noise amplitudes along the nominal
trajectory. `noise_order=1` adds the covariance contributions from their
first derivatives. Set `cross_terms=true` to include the mixed state–control
Hessian of the running cost in either feedback formulation. The nominal
cost always uses the complete callback.

These options apply to the SOFFC optimisation. A separate
`solve!(build_lqg(soffc))` computes the standard order-zero regulator
without mixed curvature. Use `soffc.sol.L` and `soffc.lqg.K` to inspect the
feedback from the actual SOFFC solution.

Use the direct SOFFC solve for covariance feedback and mixed curvature.
The bi-level approximation uses the standard Riccati regulator.

## Chance bounds

Set `chance_bounds=true` in [`build_problem`](@ref) to tighten each finite
side of `x_min` and `x_max` by `p.κ` standard deviations in SOOC and SOFFC.
The default is `false`. Change the default `κ=1.645` with
`set_par!(prob; κ=2.0)`. Endpoint boxes stay nominal.

## Command bounds and actuator saturation

`u_min` and `u_max` always bound the nominal command. Feedback can move
the requested command outside that range. Model a smooth physical limit
explicitly in the dynamics with [`saturation`](@ref).

```julia
function dynamics(x, u, t, p)
    torque = saturation(u[1], -p.limit, p.limit; ϵ=0.01)
    return [x[2], torque / p.inertia]
end
```

Here `ϵ` is the smoothing width in torque units. If noise depends on the
applied torque, use the same value in the diffusion. Costs still receive
the requested command. In simulation, `fix_bounds=:control` optionally
clips that command before calling the dynamics. Leave clipping off to
simulate the smooth actuator model alone.

## Nonlinear path and terminal constraints

Use `path(x,t,p)` at every state node, including both endpoints, and
`terminal(xf,T,p)` only at the final node. You can supply either or both to
[`build_problem`](@ref). For example, keep a planar position outside an
obstacle and finish within a disk centered at `(1, 0)`.

```julia
path(x, t, p) = (x[1] - 0.5)^2 + (x[2] - 0.1)^2
terminal(xf, T, p) = (xf[1] - 1)^2 + xf[2]^2

prob = build_problem(;
    dim = (; N=21, nx=2, nu=2, ny=2, nw=2), T=1.0, x0=zeros(2),
    par = (; clearance=0.05, radius=0.1),
    dynamics = (x,u,t,p) -> (u, 0.01 * eye(2)),
    outputs = (x,t,p) -> (x, 0.1 * eye(2)),
    costs = (x,u,t,p) -> (sum(abs2, u), 0.0),
    path,     path_min = p -> p.clearance^2,
    terminal, terminal_max = p -> p.radius^2,
)
```

| Callback | Lower limit | Upper limit |
|---|---|---|
| `path` | `path_min` | `path_max` |
| `terminal` | `terminal_min` | `terminal_max` |

Return a smooth scalar or a fixed-length vector. **Omit both limits to
set every component to zero.** For example, `terminal(xf,T,p) = xf[1] - 1`
fixes the first terminal coordinate at 1. Supply just one limit for a one-sided inequality.
Limits can be matching values or functions of `p`. For mixed bounds, use
`-Inf` or `Inf` on unbounded sides and provide at least one finite limit
per component. Equal finite limits impose an equality.

The three arguments are the full state, physical time and parameters.
By default all three formulations enforce the limits on the nominal
trajectory. They give no guarantee between nodes or for individual noisy
trajectories. `chance_bounds` does not tighten these rows.

The bi-level approximation enforces the same nominal limits in its inner SOOC solve.

## Chance constraints on nonlinear functions

Pass `chance_path=true` or `chance_terminal=true` to `build_problem`.
Both default to `false`. Each flag requires its matching callback and inequality
bounds when enabled. A joint `target` works independently of `terminal` and
both flags. For example,
the following model keeps a margin around the obstacle, fixes the final
vertical coordinate at its nominal value, and requests a 95% probability
of landing in a disk.

```julia
position(x,t,p) = x
constraints = (;
    path, path_min = p -> p.clearance^2, chance_path = true,
    terminal = (xf,T,p) -> xf[2],  # xf[2] == 0
    target = InRegion(position, Disk((1.0, 0.0), 0.1); probability=0.95),
)
reach = build_problem(;
    dim = (; N=21, nx=2, nu=2, ny=2, nw=2), T=1.0, x0=zeros(2),
    par = (; clearance=0.05, κ=1.645),
    dynamics = (x,u,t,p) -> (u, 0.01 * eye(2)),
    outputs = (x,t,p) -> (x, 0.1 * eye(2)),
    costs = (x,u,t,p) -> (sum(abs2, u), 0.0),
    constraints...,
)
soffc = build_soffc(reach)
solve!(soffc; init=[1.0, 0.0])
```

For each selected component, let `a` be the state gradient of `h(x,t,p)`
at the mean. The local Gaussian approximation tightens each finite side by
`p.κ * sqrt(a' * V * a)`, where `V = P` in SOOC and `V = P⁺ + Σ⁺` in SOFFC.
With `κ=1.645`, the approximate Gaussian model assigns at most 5% risk
to each side, or up to 10% for a two-sided interval. The margin applies separately
at each node. A zero gradient can hide uncertainty, for example at the center
of a disk. These margins do not give a joint probability for a region or trajectory.

Selected groups must contain inequalities only. With `κ=0` their margins
vanish. Det always keeps path and terminal bounds nominal.

## Terminal targets

A [`target`](@ref InRegion) requests a probability for the entire region.
It is independent of `chance_terminal` and `κ`. Use `Interval(lo, hi)` for a
scalar map, or `Disk(center, radius)` or `Rectangle(lower, upper)` for a
two-coordinate map. The probability must lie strictly between 0.5 and 1.

Det constrains the mapped mean to lie in the region. SOOC uses the open-loop
state covariance and SOFFC uses the full closed-loop state covariance.
Both linearize the coordinate map at the final mean and integrate the
resulting Gaussian over the region. This accounts for correlation and for
spread even at the center of the disk. For nonlinear maps this is a local
approximation. Check the resulting policy in simulation.
The bi-level approximation rejects probability targets and chance constraints.

## Initial and terminal state constraints

Pass `x0=zeros(dim.nx)` to fix the initial mean or use `x0_min` and
`x0_max` for a box. The corresponding terminal keywords are `xf`, `xf_min`
and `xf_max`. A `NaN` entry in `x0` or `xf` leaves that component free.

Omit `x0` to optimize the entire initial mean. State bounds still apply at
both endpoints. The initial covariance `P0` remains prescribed.

Use `boundary(x0, xf, T, p)` to relate the endpoint means. For periodicity,
omit both bounds so that `xf - x0 == 0` componentwise.

```julia
boundary(x0, xf, T, p) = xf - x0
prob = build_problem(; dim, par, dynamics, costs, T=1.0, boundary)
```

Use `boundary_min` and `boundary_max` for other limits. Supplying only one
gives a one-sided inequality. Each limit can be a scalar, a matching vector
or a function of `p`. The callback receives the fixed horizon `T = p.T`.
In Det, SOOC and SOFFC, these constraints apply only to the mean.
The covariance and feedback need not be periodic.

For diagnostics, JuMP accepts symmetric `nx × nx` matrices `P_min` and
`P_max` in `build_sooc` and `build_soffc`. Feedback also accepts `S_min`,
`S_max`, `Σ_min` and `Σ_max`. These are entrywise bounds in physical units.
Finite bounds on `S` require `:cost_to_go` and finite bounds on `Σ` require
`:covariance`. The two sets of finite bounds cannot be combined.
Upper bounds on diagonal entries must be nonnegative. With `chol=true`,
the limits still apply to the reconstructed matrices in physical units.

With `:covariance`, JuMP stores the independent entries of `P` and `Σ` with
nonnegative diagonal bounds. It checks both matrices for positive
semidefiniteness after the solve. Use `solve!(soffc; chol=true)` to
represent both covariances by triangular factors throughout optimisation.
The initial estimate covariance is exactly zero in both cases.

When you pass a SOFFC solution as `init`, JuMP reuses its feedback gains
and recomputes the covariance start on the current grid. For first-order
noise the forward pass updates both process and sensor covariances.

The following defaults apply whenever SOFFC uses covariance feedback, including
when `formulation=:auto` selects it for chance constraints, a target,
finite estimate covariance bounds or `noise_order=1`.

With `chol=false`, MadNLP defaults to `warm_start=true` to keep small
variances close to their starting values. Pass `warm_start=false` to
restore the usual barrier and bound push.

With `chol=false`, Ipopt defaults to an adaptive barrier and keeps the
original bounds. This prevents a large gain from amplifying a small
negative variance allowed by relaxed bounds. Override these settings
with `solve!(soffc; mu_adaptive=false)` and the backend's
`bound_relax_factor` option.

JuMP scales both covariance equations by default. Pass `autoscale=false`
to disable scaling.

For SOFFC, matrix bounds require the complete formulation. The bi-level
approximation (`λ` or `bilevel_approx=true`) rejects them.

## NLP solver

The NLP and linear solvers are fields of the backend given to `build_*(prob, backend)`
(default `JuMPBackend()`); `solve!(x, backend)` replaces it.
Solver options are `solve!` keywords with fixed defaults (`init`, `tol`, `max_iter`, `print_iter`, `warm_start`, `mu_adaptive`,
`nlp_scaling`, `hessian_approx`, `iterative`, `save_inifile`, and
`chol`, `autoscale`, `λ`, `fix_λ`, `bilevel_approx` where they apply). These
options are generic, translated for each solver; solver-specific settings
without a generic option go, verbatim, in the backend's `kwargs`, applied last
(e.g. `JuMPBackend(optim=:ipopt, kwargs=(; bound_relax_factor=1e-10))`).

`set_par!(soffc; η=0.5)` changes parameter values in place (then
`solve!(soffc; iterative=true)` re-solves from the previous solution). Integer
parameter values are stored as `Float64` (`Bool` flags are kept), so a parameter
first given as `k = 15` can later be set to `15.5`.

```julia
soffc = build_soffc(prob, JuMPBackend(optim=:ipopt))    # default
soffc = build_soffc(prob, JuMPBackend(optim=:madnlp, linear_solver=:ma97))
solve!(soffc, JuMPBackend(soffc.backend; optim=:uno); tol=1e-8)
```
