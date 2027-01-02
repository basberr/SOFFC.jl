# API reference

See [problem setup](formulation.md), [full KKT](backends.md) and
[reduced KKT](reduced.md) for the main choices.

```@meta
CurrentModule = ContinuousTimeSOFFCExa
DocTestSetup = quote
    using ContinuousTimeSOFFCExa
end
```

```@index
```

## Defining a problem

| keyword | default | meaning |
|---|---|---|
| `problem_name` | `"problem"` | label; part of the cache file name |
| `nx, nu, nw, ny` | — (`ny = 0`) | state, control, process-noise and output dimensions |
| `N` | — | number of nodes; `N ≥ 4` |
| `T` | — | horizon when fixed, starting guess when free |
| `Tmin, Tmax` | `T, T` | `Tmin < Tmax` makes the horizon a variable |
| `x0` | `nothing` | initial mean, with `NaN` for free components. Omit for a free start |
| `x0_lb, x0_ub` | `nothing` | initial box, mutually exclusive with `x0` |
| `x0_guess` | `nothing` | initial mean for model checks and initialization, projected into the box |
| `P0` | — | initial covariance, `nx × nx` |
| `Qf` | `zeros(0,0)` | terminal weight: empty ⇒ from `phi`; a matrix pins it; a function follows `x` |
| `params` | `nothing` | a `NamedTuple` of scalars; makes every user function take a trailing `p` |
| `x_lb, x_ub` | `∓Inf` | path box on the state |
| `u_lb, u_ub` | `∓Inf` | box on the control |
| `xf` | `nothing` | terminal box shorthand; `NaN` leaves a component free |
| `xf_lb, xf_ub` | `nothing` | terminal box, long form; mutually exclusive with `xf` |

State bounds apply at both endpoints. A free initial mean adds a first
state block. Its optimized value is `sol.x[:, 1]`. The initial covariance
is always data. Free initial means work with full-KKT `:sweeps` and
the reduced `:blocktridiag` solver.

Full KKT bounds the diagonals of `P` and `S` below by zero and leaves
`Σ` unbounded. Check positive semidefiniteness with [`psd_report`](@ref).

```@docs
ProblemData
DetProblem
SOOCProblem
SOFFCProblem
kind_of
```

## Experimental state chance constraints

[`solve_chance`](@ref) supports `SOOCProblem` and `SOFFCProblem` with fixed or free final time.
Feedback problems require `formulation=:covariance`.
See [State chance constraints](chance.md) for the probability model and
[Chance solver options and status](@ref) for defaults and convergence checks.

```@docs
solve_chance
InRegion
Interval
Disk
Rectangle
saturation
```

## Solving

```@docs
solve
solve_continuation
WarmState
warm_state
Engine
build_node_code
build_model
build_solver
can_resolve
resolve!
restoration_stats
```

## Reading the answer

`P` and `S` come back in physical units whatever scaling was used, and are `0×0`
for kinds that do not carry them, so generic code can test `isempty` rather than
branch on the kind.

`sol.stats` is MadNLP's own result object. Its `multipliers` field holds
the Lagrange multipliers, which are a different object from `S`.
Use the module prefix `ContinuousTimeSOFFCExa.` for `can_resolve`,
`build_iniguess`, `is_solved`, `solver_stats`, `feedback_gains` and `kalman_gains`.

```@docs
Solution
is_solved
solver_stats
states
controls
psdstates_cov
psdstates_cost
feedback_gain_cov
feedback_gains
kalman_gains
final_time
times
nominal_grid
psd_report
weights_report
pack_vech
unpack_P
```

`pack_vech` and `unpack_P` are inverses, and the `vech` order is the lower
triangle read column by column:

```jldoctest
julia> P = [1.0 2.0 4.0; 2.0 3.0 5.0; 4.0 5.0 6.0];

julia> v = pack_vech(P)
6-element Vector{Float64}:
 1.0
 2.0
 4.0
 3.0
 5.0
 6.0

julia> unpack_P(v, 3) == P
true
```

## Initial guesses

```@docs
build_iniguess
complete_guess
lqg_guess
gn_weight
```

## Parameters and boundary data

```@docs
params
update_params!
update_boundary!
```

## Scaling

```@docs
autoscale!
set_scales!
scales_P
scales_S
```

## Diagnostics

```@docs
check_derivatives
gpu_readiness
sweep_stats
```

## The oracle

For driving the residual, Jacobian and Hessian directly. `residual_oop` is
single-threaded and AD-transparent — it accepts a `v` of ForwardDiff `Dual`s — and
is what [`check_derivatives`](@ref) differentiates.

```@docs
residual!
residual_oop
jacobian!
hessian!
jac_structure!
hess_structure!
```

## Caching

```@docs
clear_cache!
DEFAULT_CACHE_DIR
```

## Generated code

```@docs
NodeCode
```
