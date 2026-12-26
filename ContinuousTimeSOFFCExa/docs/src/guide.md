# Results and restarts

## Read a solution

Check `sol.status` before using a trajectory. `sol.time` measures elapsed
seconds inside `MadNLP.solve!`, including any compilation during that call.
It excludes model setup and solution extraction. For timing, repeat
`solve` from the same guess in the same Julia session. A warm restart
with `resolve!` can change the starting point and iteration count.

Use `import ContinuousTimeSOFFCExa as Exa` for the qualified names below.
`Exa.is_solved(result)` requires `:SOLVE_SUCCEEDED`. With chance constraints,
check the outer result, since the final inner solve can succeed even when
the outer iteration reaches its limit.

| Accessor | Result |
|---|---|
| `states(sol)`, `times(sol)` | State columns and their physical times at `N` nodes |
| `controls(sol)` | One control per interval, `nu × (N-1)` |
| `final_time(sol)` | Fixed or optimized duration |
| `psdstates_cov(sol, i)` | Unpacked `P` at node `i` |
| `feedback_gain_cov(sol)` | SOFFC gains `L` and packed estimate covariances `Σ` |
| `Exa.feedback_gains(sol)` | Control gain on each interval, with the convention `u = ū - L (x̂ - x̄)` |
| `Exa.kalman_gains(sol)` | Filter gains at all `N` nominal state nodes |
| `Exa.solver_stats(result)` | Status, total iterations, solver seconds and final MadNLP feasibility measures |
| `sol.stats` | MadNLP result and constraint multipliers |

For either SOFFC solution in the [quick start](@ref "Quick start"), compute
the state covariance at the final node with

```julia
sol = full  # or mid
i = data.N
fb = feedback_gain_cov(sol)
V = psdstates_cov(sol, i) + unpack_P(fb.Σ[:, i], data.nx)
```

For [reduced KKT](reduced.md), `sol.nlp` also provides signals in physical
time. Full KKT returns `sol.nlp === nothing`.

## Check accuracy

Run [`psd_report`](@ref) to check the matrices and [`weights_report`](@ref)
to check the cost weights. Convergence alone does not establish grid
accuracy. Double the intervals with `N_fine = 2N - 1` and compare the
cost, duration and quantities of interest at common times.

## Choose a starting point

Like ContinuousTimeSOFFC, Exa accepts `init` and `print_iter`. Both KKT
methods default to `max_iter=500`. An explicit `print_level` takes precedence
over `print_iter`.

Use `init=0.0` for zero controls, a vector for one constant per actuator,
or `init=(u0, uf)` for a linear ramp between scalar or vector endpoints.
A `nu × N` matrix gives controls at the state nodes. Exa clips the nodes to
the control bounds, then takes right endpoints for full KKT or averages
adjacent nodes for reduced KKT. A `nu × (N-1)` matrix supplies stages directly.
Inspect the resulting trajectory with `Exa.build_iniguess(prob, init; method)`.

For a free horizon, `tf_guess` overrides the trajectory duration. A finite
value outside the time bounds is clipped to the nearest bound. The mean
rollout and any moments computed by Exa use that same duration. Inspect
the initial state grid with `times(prob.data; tf_guess)`.

Both `init` and `guess` accept a native solution or trajectory named tuple.
Supply only one. With ContinuousTimeSOFFC loaded, `init=cfg.sol` also accepts
its solutions. Use `ContinuousTimeSOFFC.solve!(cfg; init=:file)` for its
named JLD2 files.

| Starting point | What to pass to `solve` |
|---|---|
| Deterministic plan for a full stochastic solve | `guess=complete_guess(prob, det)` to initialize the moments |
| Previous trajectory, including a different method | `guess=previous` on the same nominal grid |
| Nearly optimal guess | Add `warm_start=true` to start close to bounds with a small barrier |
| Converged solution with matching layout | `warm=warm_state(previous)` to reuse multipliers, barrier and scales |

Keep the method, formulation, gain policy, dimensions and grid unchanged
when reusing a warm state. Individual `x_guess` and `u_guess` override
the corresponding samples in `guess`.

## Reuse an engine

For repeated solves with the same model, change the boundary data or
declared parameters on the engine. Use the same `method` and gain policy
when building and solving.

```julia
e = Engine(prob)
first_sol = solve(prob; engine=e, guess)
update_boundary!(e; x0=[0.01, 0.0])
next_sol = resolve!(e)
```

When both the initial distribution and the parameters change, pass the
new `ProblemData` to `resolve!(e, data)` so the sensor map is checked with
both updates together. `Exa.can_resolve(e, data)` checks the fixed data,
including bounds, against the built model. This operation keeps the original
maps and solver options. Rebuild with `solve` when either changes.

- [`update_params!`](@ref) changes declared scalar parameters without retracing.
  `resolve!` uses the updated engine. `solve(prob; engine=e)` reloads the
  values in `prob`.
- `resolve!(e; warm=false)` uses the current starting vector. A previous
  warm restart may already have changed it. Use a fresh engine to start over.
- After [`set_scales!`](@ref), rebuild with `solve(prob; engine=e, autoscale=false)`.
- For [chance constraints](chance.md), repeat `solve_chance` with the same
  events and `guess=result.solution`.

Generated code is cached by default. Set `use_cache=false` to bypass
the cache or use [`clear_cache!`](@ref) to clear it.
