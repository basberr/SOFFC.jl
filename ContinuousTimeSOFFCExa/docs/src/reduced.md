# Reduced KKT

Use `method=:reduced_kkt` when the matrix variables
would make the full problem large. The solver uses implicit midpoint
for the nominal motion and eliminates the matrix trajectories **before
MadNLP forms the KKT system**.

For example, consider a change in one control with cost-to-go feedback.

1. For the new trial motion, compute the estimation error covariance `P`
   forward in time and the cost-to-go matrix `S` backward.
2. Evaluate the cost using that motion and the resulting matrices.
3. Reverse both passes with adjoints. This adds the indirect effect of
   changes in `P` and `S` to the direct cost gradient for all controls at once.

With the [quick start](@ref "Quick start") model and guess, run

```julia
mid = solve(prob; method=:reduced_kkt, guess)
```

With cost-to-go or eliminated feedback, MadNLP sees the same number of
variables as in the deterministic problem. Explicit feedback adds one
gain matrix per interval. The solver recomputes the moments at each
trial motion. [Full KKT sweeps](@ref "Structured sweeps") instead solve
for matrix increments within each Newton step.

## Feedback and linear solver

For `formulation=:covariance`, the solver computes both covariances
(`P` and `Σ`) internally. Choose whether MadNLP should also optimize
the feedback gains directly. Both policies support free duration and
both noise orders.

| `gain_policy` | Feedback | CPU `linear_solver=:auto` |
|---|---|---|
| `:eliminated` (default) | Varies within each interval. At order one, an inner iteration reconciles the gain and noise. | `:blocktridiag` |
| `:explicit` | One optimized gain per interval. Accepts `L_guess`, `L_lb` and `L_ub`. | `:mumps` |

On CPU, deterministic, open-loop and cost-to-go solves default to `:blocktridiag`.
Use `:mumps` to compare direct solvers on the same grid. Leave
`nlp_scaling=false`. Moment guesses and the shared `autoscale` option have
no effect. Both `solve` and `build_solver` reject non-default values of the
full KKT options `structural_restoration`,
`structural_order`, `gain_start` and `sweep_dual_init`.

## Accuracy and cost

- Use `eltype=Float32` for single precision. With a [GPU backend](@ref "GPU execution"),
  `eval_on=:auto` and `:host` keep model evaluation on the CPU and send
  the sparse linear system to the GPU. Reduced KKT does not support `:device`.
- `substeps=:auto` refines moment integration where the matrices change
  quickly. The controls and constraint nodes stay fixed. To test accuracy,
  repeat the solve with `substeps=2 .* diff(mid.nlp.nodes)`.
  Automatic selection runs again when parameters or initial conditions
  change. To fix the grid across restarts, supply one positive integer
  per nominal interval. The current solver settings determine the grid
  even when loading a saved warm state.
- Deterministic and open-loop solves default to `hessian=:exact`.
  SOFFC defaults to `:approx` with six symmetric rank-one (SR1) updates.
  `memory=0` disables those updates. Exact curvature is experimental
  for cost-to-go SOFFC and unavailable for covariance. SOOC also accepts
  `hessian=:approx`. Exact Hessian–vector products can reduce the iteration
  count at the expense of more work per iteration.

## Sampling the policy

After checking `mid.status`, use physical time to sample a reduced SOFFC
solution. For an eliminated gain, `mid.L` stores only midpoint values.
Use `mid.nlp.L(t)` to retain the variation within an interval.

```julia
t = final_time(mid) / 2
x, u, L = mid.nlp.x(t), mid.nlp.u(t), mid.nlp.L(t)
V = mid.nlp.P(t) + mid.nlp.Σ(t)
```

The state and moments interpolate linearly between their nodes.
The control interpolates between midpoints. Explicit gains stay constant
over each interval. Use [`nominal_grid`](@ref) to align signals at the
state nodes for plotting. Keep the original solution for restarts.
