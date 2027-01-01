# Using Exa with ContinuousTimeSOFFC

Use `ExaBackend` when you already have a `ContinuousTimeSOFFC` model.
The package extension translates the model and stores the result on the
problem passed to `solve!`. For the direct Exa API, start with the
[pendulum example](index.md).

## Scope of the bridge

Full KKT uses implicit Euler. Reduced KKT uses implicit midpoint. Choose
full KKT for a comparison on the same grid as JuMP's implicit Euler method.

Both methods support fixed, free and bounded initial means. Use `NaN` in
`x0` for free coordinates or supply `x0_min` and `x0_max`. The guess only
initializes the free coordinates. `P0` stays fixed. Couple the endpoint means
with `boundary(x0, xf, T, p)`. As for `path` and `terminal`, omitting both
bounds sets the callback to zero. For example, `boundary = (x0, xf, T, p) -> xf - x0`
imposes periodicity. Use `boundary_min` or `boundary_max` for a one-sided limit.

Use at least four nodes. On CPU, leave `linear_solver=:auto`. Adding a
nominal path, a free initial mean or a coupled boundary preserves the
usual [linear solver selection](backends.md). To select the structured
solvers explicitly, use `:sweeps` with full KKT or `:blocktridiag` with
reduced KKT. Reduced KKT with explicit feedback gains still requires
`:mumps` on CPU.

Mean-dependent callbacks with `x̄`, matrix bounds and `chol=true` require JuMP. Both backends
accept `cross_terms=true` and `noise_order=1` for SOFFC.

## Solve a model

An overdamped spring with unit damping has one state, the displacement `x[1]`.
The two controls are the applied force `f` and the added stiffness `k`.
Increasing the total stiffness `p.k0 + k` helps suppress random
displacements, even when the mean is zero.

Loading `ContinuousTimeSOFFCExa` activates the extension. If you installed
the umbrella package, replace the two imports below with
`using SOFFC.ContinuousTime` and `import SOFFC.ContinuousTimeSOFFCExa as Exa`.

```julia
using ContinuousTimeSOFFC
import ContinuousTimeSOFFCExa as Exa

dim = (; N=51, nx=1, nu=2, ny=1, nw=1)
par = (; k0=1.0, σ=0.3, η=0.1)

function dynamics(x, u, t, p)
    f, k = u
    return [f - (p.k0 + k) * x[1]], [p.σ;;]
end

function costs(x, u, t, p)
    f, k = u
    ℓ = 10 * x[1]^2 + f^2 + 0.1 * k^2
    ϕ = 50 * x[1]^2
    return ℓ, ϕ
end

outputs(x, t, p) = (x, [p.η;;])

prob = build_problem(;
    problem_name = "variable_stiffness",
    dim, par, dynamics, costs, outputs,
    T = 1.0, x0 = [1.0], P0 = [0.01;;],
    u_min = [-10.0, 0.0], u_max = [10.0, 5.0],
)

backend = ExaBackend(method=:reduced_kkt)
deter = build_det(prob, backend)
solve!(deter; init=0.0)
is_solved(deter) || error("Deterministic solve failed")

sooc = build_sooc(prob, backend)
solve!(sooc; init=deter.sol)
is_solved(sooc) || error("SOOC solve failed")

soffc = build_soffc(prob, backend)
solve!(soffc; init=sooc.sol)
is_solved(soffc) || error("SOFFC solve failed")
```

Each solve can also start independently with `init=0.0`. For covariance
problems sensitive to the initial trajectory, try a deterministic solution
or a converged cost-to-go solution on the same grid. The [starting point
guide](guide.md) covers the formats accepted by both APIs.

## Map solver options

| Task | ContinuousTimeSOFFC interface |
|---|---|
| Choose [full KKT](backends.md) or [reduced KKT](reduced.md) | `ExaBackend(method=:full_kkt)` or `ExaBackend(method=:reduced_kkt)` |
| Change precision or linear solver | Set `eltype` or `linear_solver` on `ExaBackend`. |
| Use a [GPU](backends.md) | Pass the KernelAbstractions backend as `device`. The corresponding keyword in Exa's `solve` is `backend`. |
| Set solver tolerances or iteration limits | `solve!(soffc; tol=1e-8, max_iter=500)` |
| Choose reduced curvature or moment integration | `ExaBackend(backend; kwargs=(; hessian=:approx, substeps=counts))` |
| Include mixed state–control cost terms | `ExaBackend(backend; cross_terms=true)` also includes them in `simulate!` with `cost_approx=true`. |

Copying a backend with `ExaBackend(backend; ...)` preserves its KKT method.
It also preserves your [feedback formulation](formulation.md) request.
With `formulation=:auto`, `build_soffc` selects `:covariance` for chance
constraints, terminal targets or `noise_order=1`, and `:cost_to_go` otherwise.
Read the result in `soffc.formulation`. An explicit `:cost_to_go` request
raises an error when covariance feedback is required.

For example, the following solve starts from the cost-to-go solution above
and enables first-order noise corrections. The spring has constant
noise amplitudes, so their derivatives vanish in this example.

```julia
feedback = ExaBackend(backend; noise_order=1)
covariance = build_soffc(prob, feedback)
solve!(covariance; init=soffc.sol)
```

For free duration, `p.T` gives the trial horizon in the model callbacks.
Reserve `tf` for the backend and read the optimized duration from `soffc.sol.T`.
When comparing unconstrained cost-to-go solutions, full KKT evaluates
the backward Riccati flow one node later than JuMP's implicit Euler
scheme. Expect differences of order `dt` on a finite grid.

## Read the native grid

The wrapper stores `N` samples in `sol.x` and `sol.u`. Reduced solutions
also retain the native midpoint controls and moment grids in `sol.nlp`.

```julia
P_final = sooc.sol.nlp.P(sooc.sol.T)
grid = Exa.nominal_grid(soffc.sol)
nlp = soffc.sol.nlp
t = 0.37 * soffc.sol.T
x, u, L = nlp.x(t), nlp.u(t), nlp.L(t)
P, S = nlp.P(t), nlp.S(t)
```

- `P` is the state covariance in SOOC and the estimation error covariance
  in SOFFC. Use `soffc.sol.σ` or `soffc.lqg.Σ` for the estimate covariance
  when available. With explicit reduced gains, `grid.S` and `nlp.S` are
  `nothing`, as is `soffc.sol.s`.
- Keep `sol.nlp` when saving reduced solutions for `compute_cost!`. Det
  and SOOC use `nlp.u.values` at interval midpoints. SOOC integrates the
  covariance on every substep with one state weight per nominal interval.
- For reduced SOFFC, `simulate!` samples `x`, `u` and `L` from the stored
  policy and interpolates `K` from node values. The simulation uses
  split-step implicit Euler–Maruyama. Refine `dt` to resolve gain changes
  and check both cost and terminal covariance.

## Reuse a solve

```julia
set_par!(soffc; σ=0.2)
solve!(soffc; iterative=true)
is_solved(soffc) || error("Restart failed")
stats = soffc.exa_stats
```

For ordinary solves, `iterative=true` calls [`resolve!`](@ref) on a
compatible engine. Both KKT methods reuse primal values and MadNLP's
constraint and bound multipliers. This works with `warm_start=false`.
The separate `warm_start` option changes the barrier and bound push.

Parameter values and the initial distribution can change in place.
Changing the horizon, state or control bounds, backend or solver
options such as `tol`, `max_iter`, `print_iter`, `mu_adaptive` and `warm_start`
requires a rebuild. Changing `autoscale` or `nlp_scaling` matters only
for full KKT. Reduced KKT disables NLP scaling. A rebuild can still use
the previous trajectory.

On a matching grid, `init=previous.sol` preserves reduced midpoint controls
and explicit interval gains unless `L_guess` overrides them. Full KKT
covariance solves can also transfer the two covariances and feedback gains.
Use `save_inifile=true` and `init=:file` for trajectory files. Ordinary
stochastic solves and reduced deterministic solves also save a matching
primal-dual restart beside the trajectory. Set `kwargs=(; warm_state=false)`
on the backend to skip reading and writing that extra file.

## Path and terminal constraints

Define state constraints on the continuous-time problem. Reuse the
spring model above, with a chance constraint on displacement and a
terminal target around the rest position.

```julia
bounded = build_problem(;
    dim, par, dynamics, costs, outputs,
    T = 1.0, x0 = [1.0], P0 = [0.01;;],
    u_min = [-10.0, 0.0], u_max = [10.0, 5.0],
    path = (x,t,p) -> x[1]^2, path_max = 2.0, chance_path = true,
    target = InRegion((x,t,p) -> x[1], Interval(-0.4, 0.4); probability=0.95),
)
soffc = build_soffc(bounded, ExaBackend(method=:reduced_kkt))
solve!(soffc; init=deter.sol)
```

Use `import ContinuousTimeSOFFCExa as Exa` with `using ContinuousTimeSOFFC`.
The unqualified region constructors above belong to `ContinuousTimeSOFFC`.
The standalone Exa interface uses `Exa.InRegion` and a separate probability.

The path includes both endpoints. Only the last node receives terminal
constraints. Nominal rows require the CPU. Each path multiplier and its
inequality slack stay in the corresponding time block. The structured
solver can pair stages from opposite ends of the trajectory to handle
a coupled boundary at the same time. Nominal rows require a rebuild on
each solve, so `iterative=true` reuses the trajectory without the multipliers.

For SOOC and SOFFC, `chance_path` and `chance_terminal` independently tighten each
finite side by `p.κ` projected standard deviations. Both default to `false`.
Enable each flag on `build_problem` only with its matching callback and
inequality bounds. Set `chance_bounds=true` for the same convention on state boxes.
Control bounds apply to nominal commands. To model the actuator in the
dynamics, use e.g. `saturation(u[1], -p.limit, p.limit)`.
A `target` works without a `terminal` callback or any chance flag. It enforces
membership at the mean for Det and a joint Gaussian hit probability for
SOOC and SOFFC. To put the probability inequalities directly in a single
full KKT solve with structured CPU sweeps, use

```julia
backend = ExaBackend(method=:full_kkt, linear_solver=:sweeps,
                     kwargs=(; chance_update=:native))
```

This is automatic for SOOC sweeps. SOFFC sweeps default to the
[outer method](chance.md).

## Probability-based events

For a reaching task, use `InRegion` when success means landing anywhere
inside the target. Exa linearizes the position map and integrates its
Gaussian approximation over the region. This matters at the center of
a disk, where the gradient of squared distance vanishes. For example,
a centered isotropic Gaussian with standard deviation equal to the disk
radius on each axis has only a 39.3% hit probability.

Use either the problem-level `target` or the explicit backend event below.
Backend events apply to SOOC and SOFFC. Deterministic solves ignore them.
To set separate probability levels, let
`obstacle(x, t)` return inequalities with feasible side `≤ 0` and
`position(x)` return the two coordinates of the hand. Given a disk with
the desired `center` and `radius`, combine the events as follows.

```julia
target = Exa.InRegion((x, t) -> position(x), Exa.Disk(center, radius))
constrained = ExaBackend(
    chance_bounds=0.95,
    chance_path=obstacle, path_probability=0.99,
    chance_terminal=target, terminal_probability=0.95,
    kwargs=(; chance_tol=1e-6, max_outer=150),
)
```

Event maps receive the augmented mean state `x = [s; ξ]` and physical
time. They may take a third argument for the parameter named tuple.
State boxes `x_min` and `x_max` cover the full state. Terminal bounds `xf_min` and `xf_max`
constrain the mean. See [state chance constraints](chance.md) for the
probability model and solver choices.

Check `is_solved(soffc)` on the constrained problem. `soffc.exa_stats`
and `Exa.solver_stats(soffc)` give the same report. Before an Exa solve or
after switching to JuMP, the report is `nothing`.

- `status` describes the entire solve. `iter` and `time` sum the inner
  iterations and solver seconds. `inner_status`, `primal_feas` and
  `dual_feas` describe the final MadNLP solve.
- Inspect `soffc.chance.violation`, `margins`, `multipliers` and `history`
  for event diagnostics. `soffc.cost` excludes auxiliary penalties.
- Each chance solve rebuilds the events and starts with fresh multipliers.
  `iterative=true` reuses the trajectory and duration.
