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
Gains are unbounded. Supply `L_guess` of size `(nu, nx, N-1)` in physical units
to initialize them.

The default CPU generator (`codegen=:rgf`) uses the product rule to assemble
the Jacobian and constraint Hessian of the moment equations for all SOOC
and SOFFC models. Symbolics differentiates the factors, including the gain
and noise terms. This limits the size of the generated functions.
Device kernels (`codegen=:eval`) use fully symbolic derivatives.
Compare assembled sparse matrices across these modes, since their coordinate
order can differ.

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
With `autoscale=:auto`, Exa scales moments when it selects `:sweeps`
automatically or when a chance solve requests `:sweeps` explicitly.
For ordinary solves with an explicit solver, set `autoscale=true` to scale
both moment blocks. Use `autoscale=:P` or `autoscale=:S` to scale just one.
In the covariance formulation, `:S` selects the estimate covariance `Σ`
and the associated gain columns. An unselected block keeps its current
scale. Use `autoscale=false` to preserve both scales. For an existing
engine, pass the same choices as `target` to [`autoscale!`](@ref).

Nominal path constraints from the [bridge](bridge.md) keep the same solver
selection. The block solver groups the mean variables, constraint multipliers
and inequality slacks by time stage. With mixed path and boundary constraints
it pairs stages from opposite ends so that endpoint couplings stay within
one block. For a fixed number of rows per node, the block sizes remain
independent of the horizon length.

Use the same guess and scaling to compare solvers.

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

For [native chance inequalities](chance.md), a linearized row has the form
``a^T \Delta y + b^T \Delta z - \Delta s = r``, where ``z`` contains the
moments and ``s`` is its slack. In the preconditioner, substitute
``\Delta s = \Delta u_s + b^T \Delta z``. The row then involves only
the non-moment variables and the transformed slack. Applying the transposed change
to the right-hand side and undoing the substitution after the forward
sweep keeps the projection symmetric. PCG uses the original KKT equations
for curvature and residual checks.

Call [`sweep_stats`](@ref) on `swept.engine` for iterations,
full-system `fallbacks` and `inner_fallbacks`. Set `sweep_verbose=true`
to see individual solves.

## Precision

Both methods accept `eltype=Float32` or `Float64` (default except on Metal).
Float32 uses `tol=1e-4` by default. Check `eltype(sol.stats.solution)` for
the solver precision. Returned trajectories and warm starts use Float64.
Initialization, restoration and probability calculations can also use Float64.

For poorly scaled problems, prefer Float64. In Float32 the objective may
stabilize while the dual residual stays large. Check `sol.status`,
`sol.stats.primal_feas` and `sol.stats.dual_feas` before using the trajectory.

## GPU execution

Omit `backend` to run on CPU. With a GPU, `linear_solver=:auto` picks
`:sds` on Metal or `:cudss` on NVIDIA.

| Method | CPU | GPU with `eval_on=:host` | GPU with `eval_on=:device` |
|---|---|---|---|
| Full KKT, direct solver | Yes | Yes | Yes |
| Full KKT, `:sweeps` | Yes | No | No |
| Reduced KKT | Yes | Yes | No |

**Full KKT** keeps MadNLP and the linear solver on the GPU. With
`:host`, the solver copies data for each model evaluation. With `:device`,
the GPU also evaluates the model and derivatives. The default `:auto`
uses `:device` except for bounded probability targets, where it uses `:host`.

**Reduced KKT** sends only the sparse linear system to the GPU.
MadNLP, midpoint evaluation, moment sweeps, adjoints and SR1 updates
stay on the CPU. Both `:auto` and `:host` select this route, including
for deterministic problems.

On Apple Silicon, use MadNLP 0.12 and SparseDirectSolver. Metal defaults
to Float32.

```julia
using Metal, SparseDirectSolver, KernelAbstractions, ContinuousTimeSOFFCExa

gpu = Metal.MetalBackend()
full = solve(prob; method=:full_kkt, backend=gpu, eval_on=:device)
mid = solve(prob; method=:reduced_kkt, backend=gpu, eval_on=:host)
```

On NVIDIA, use CUDA and MadNLPGPU.

```julia
using KernelAbstractions, CUDA, MadNLPGPU, ContinuousTimeSOFFCExa

sol = solve(prob; backend=CUDABackend(), linear_solver=:cudss)
```

Setup, reporting and chance multiplier updates run on the host.
Full KKT with device evaluation uses MadNLP restoration by default.
Setting `structural_restoration=true` transfers failed iterates to the CPU.
First-order noise initialization may need a host guess.

Compare warmed solves on your own model, including convergence, objective
and seconds per iteration. For full KKT, [`gpu_readiness`](@ref) checks
kernel arguments.
