# Full KKT

`solve(prob)` uses `method=:full_kkt`. MadNLP updates the nominal motion
and the matrices together. For SOFFC these are the estimation error
covariance `P` and either the cost-to-go matrix `S` or the estimate
covariance `Σ`. Their implicit Euler equations are constraints.

A **sparse direct solver** factors the entire KKT system. Examples include
MUMPS (`:mumps`) and licensed HSL MA97 (`:ma97`) on CPU, and cuDSS
(`:cudss`) on [NVIDIA GPUs](@ref "GPU execution"). As the state dimension
grows, the matrix equations can dominate the factorization cost.
That is where [structured sweeps](@ref "Structured sweeps") can help.

Use the [quick start](@ref "Quick start") to define `prob` and `guess`.

For `:covariance`, full KKT optimizes one feedback gain per interval.
Use `L_guess` of size `(nu, nx, N-1)` and optional `L_lb` and `L_ub`
of size `(nu, nx)`. Gains and bounds use physical units.

## Linear solvers

Start with `linear_solver=:auto`. On CPU it selects `:sweeps` with
moment scaling for standard Float64 SOOC and SOFFC problems.
Float32 models, deterministic problems, other KKT layouts and `nlp_scaling=true` use
`:mumps`. [Chance solves](chance.md) have separate defaults.

| `linear_solver` | When to use it |
|---|---|
| `:mumps` | General sparse direct solve. A useful reference for comparing with sweeps. |
| `:ma27`, `:ma57`, `:ma77`, `:ma86`, `:ma97` | Sparse direct alternatives with licensed HSL. Check `ContinuousTimeSOFFCExa.hsl_functional()`. |
| `:blocktridiag` | Deterministic CPU problem with the standard KKT layout. Also used inside sweeps. |
| `:sweeps` | Structured CPU solve for SOOC and SOFFC. |
| `:umfpack`, `:ldl`, `:lapack` | Other MadNLP factorizations. `:lapack` uses dense matrices. |
| `:cholmod` | Requires a positive definite system. The default KKT matrix is indefinite. |
| `:cudss` | NVIDIA GPU with CUDA and MadNLPGPU. |
| `:sds`, `:accelerate` | Platform-dependent options with MadNLP 0.12 and SparseDirectSolver or AppleAccelerate, respectively. |

With MadNLP 0.10 or 0.11, load `MadNLPHSL` for HSL solvers other than
`:ma77`, which requires MadNLP 0.12.
When choosing a solver explicitly, set `autoscale=true` to scale the
moments. Use the same guess and scaling to compare solvers.

```julia
direct = solve(prob; method=:full_kkt, linear_solver=:mumps, autoscale=true, guess)
swept  = solve(prob; method=:full_kkt, linear_solver=:sweeps, autoscale=true, guess)
sweep_stats(swept.engine)
```

## Structured sweeps

Each matrix equation links neighboring time nodes. Given a proposed
change in the motion, the linearized equations tell us how the matrices
must change. For cost-to-go feedback, we can compute the change in `P`
forward from the initial condition and the change in `S` backward from
the terminal condition.

`:sweeps` combines these passes with a direct solve for the remaining
variables. Together they form a preconditioner for projected conjugate
gradients. The inner solver, `sweep_inner`, factors only that smaller block.

- Keep `nlp_scaling=false`. For manual moment scales use `pack_vech(d * d')`
  with positive `d`.
- `sweep_inner=:auto` uses `:blocktridiag` on the standard layout.
  `sweep_inner=:mumps` changes only the inner factorization.
- If the iterative solve fails its residual check or reaches `sweep_maxit`,
  the solver can factor the full system with MA97 when available or MUMPS
  otherwise. `sweep_rtol` sets the residual target.

Call [`sweep_stats`](@ref) on `swept.engine` for iterations,
full-system `fallbacks` and `inner_fallbacks`. Set `sweep_verbose=true`
to see individual solves.

## Precision

Both methods accept `eltype=Float32` or `Float64` (default except on Metal).
Float32 uses `tol=1e-4` by default. Check `eltype(sol.stats.solution)` for
the solver precision. Returned trajectories and warm starts use Float64.
Initialization, restoration and probability calculations can also use Float64.

## GPU execution

Load the device packages before ContinuousTimeSOFFCExa in a fresh session.

```julia
using KernelAbstractions, CUDA, MadNLPGPU, ContinuousTimeSOFFCExa

# After constructing prob
sol = solve(prob; backend=CUDABackend(), linear_solver=:cudss)
```

On Apple Silicon, use MadNLP 0.12 and SparseDirectSolver. Metal defaults
to Float32.

```julia
using Metal, SparseDirectSolver, KernelAbstractions, ContinuousTimeSOFFCExa

sol = solve(prob; method=:reduced_kkt, backend=Metal.MetalBackend(), eval_on=:host)
```

- Full KKT keeps MadNLP on the device. `eval_on=:host` copies data for
  each function evaluation. `:auto` uses device evaluation except for
  bounded probability targets, which require host evaluation.
- Reduced KKT with `:auto` or `:host` sends only the sparse linear system
  to the GPU (`:sds` on Metal, `:cudss` on NVIDIA). SOOC and SOFFC keep
  moment sweeps and Hessian updates on the CPU.
- For a `DetProblem`, try device evaluation with the same backend.
  This runs the midpoint objective, constraints, derivatives and MadNLP
  on the GPU. The trajectory is copied back for reporting.

```julia
det = DetProblem(data, f, l, phi)
sol = solve(det; method=:reduced_kkt, backend=Metal.MetalBackend(), eval_on=:device)
```

When reusing an engine, `:auto` keeps its evaluation mode. Compare warm
timings with the CPU solver, especially for small problems.

GPU covariance support is experimental. Structural restoration and some
first-order noise initialization steps are CPU-only. For full KKT,
[`gpu_readiness`](@ref) checks kernel arguments. Verify the solve on the target device.
