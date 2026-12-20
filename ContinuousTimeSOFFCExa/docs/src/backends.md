# Backends

## Backend and code generation

For full KKT, **`backend`** selects where the residual, Jacobian and Hessian
kernels run.

- `nothing` (default): `Polyester.@batch` over OS threads.
- any `KernelAbstractions.Backend` — `CPU()`, `CUDABackend()`, `MetalBackend()`:
  the KA kernels in `oracle.jl`.

Reduced KKT runs on the CPU in Float64. With `linear_solver=:auto`,
reduced covariance with explicit gains uses `:mumps`. All other reduced
problems select `:blocktridiag`, including those with free final time.
Use `linear_solver=:mumps` to compare sparse factorization on the same
midpoint problem. The moment integrator distributes work across intervals
with `Threads.@threads`. SOFFC can also run independent Riccati sweeps
concurrently with `Threads.@spawn`. The specialized block solver uses
`Polyester.@batch` for stage elimination. See [Reduced CPU callbacks](@ref).

`KA.CPU()` is not a performance option. It is how the device code path gets
exercised on a machine with no device, and it is what the test suite uses to assert
that the two backends are the same problem. From KernelAbstractions 0.10 it is a
PoCL (OpenCL) backend: its kernels are compiled through GPUCompiler as a device's
are, so it checks that the oracle compiles as device code, not only that it runs,
and it is treated as a device (`:rgf` is refused). Its arrays are still host
`Array`s, so `:sweeps` accepts a model on it.

**`codegen`** decides how the generated functions are compiled.

- `:rgf` — `RuntimeGeneratedFunction`. CPU only: it carries its body as a field, so
  it is not `isbits` and can never be a kernel argument.
- `:eval` — an ordinary anonymous function whose type is a singleton: `isbits`,
  and therefore admissible on a device.

`:auto` picks `:rgf` when `backend === nothing` and `:eval` otherwise. A real
device backend with `:rgf` is refused at construction, with the reason, rather
than at kernel launch with a type name.

## `eval_on`

When `backend` is a device, `eval_on` decides whether the oracle follows it.

- `:device` (the `:auto` choice for a device model) runs the constraint and
  objective kernels on `backend`. Some safeguards for the covariance
  formulation still run on the host.
- `:host` — the model, MadNLP and the linear solver stay on the device, but the
  constraint and objective oracles run on the host (Polyester threads) exactly as
  a CPU solve runs them. ExaModels copies `x`
  down and the values up on every evaluation.

With `:host`, the device still factorises the KKT matrix. Compiling the oracle
on the host can reduce start-up cost for large generated kernels. Each
evaluation then transfers the iterate and results between host and device.

## Turning on CUDA

```julia
using CUDA, MadNLPGPU, ContinuousTimeSOFFCExa

e   = Engine(prob; backend = CUDABackend(), codegen = :eval)
ips = build_solver(prob; engine = e, linear_solver = :cudss)
```

or, in one call:

```julia
sol = solve(prob; backend = CUDABackend(), linear_solver = :cudss)
```

`MadNLPGPU` is looked up by name at call time, so it is not a dependency of this
package and a machine with no device loads it unchanged.

**`formulation = :covariance` on a device.** CUDA support for this formulation
is experimental. The regression tests exercise the device code path with
`backend = KernelAbstractions.CPU()`. Some safeguards use host LAPACK routines.
- **The closed-loop domain guard** evaluates the Jacobian on the device and
  checks it with the iterate on the host once per objective evaluation.
- **The noise-1 start** (the moments and the gain recursion) and **the gain
  completion** at trial points call the oracle with host arrays. That works on
  `KernelAbstractions.CPU()`. On a GPU the start is skipped (the model's start
  vector lives on the device), and the completion's trials fail and are dropped.
- **The structural restoration** is host-only.

Under noise 1, a GPU solve therefore has the domain guard but not the start or the
completion, and it rests on cuDSS, whose static pivoting can struggle on the augmented KKT.

**Load `KernelAbstractions` and the device package before this module.** ExaModels'
KernelAbstractions extension must be visible when `model.jl` is included, or the
device Hessian methods that carry the objective oracle are never defined — the
objective's curvature would then silently read as zero. `Engine` checks this and
errors rather than letting it happen.

## Linear solvers

For `solve`, full KKT accepts a solver symbol or a solver type. The default
`:auto` selects `:sweeps` with automatic moment scaling for Float64 CPU
models with moments, the standard sparse KKT layout and `nlp_scaling=false`.
Other CPU configurations use MUMPS. Metal retains `:sds`.
For reduced KKT see [Full and reduced KKT systems](@ref).

For [`solve_chance`](chance.md), full KKT accepts `:mumps` (CPU default),
`:ma97`, `:cudss` (NVIDIA default) or `:sweeps`. A bounded terminal target
requires host evaluation and uses an outer iteration with every solver.

| symbol | solver |
|---|---|
| `:mumps` | `MadNLP.MumpsSolver` |
| `:umfpack` | `MadNLP.UmfpackSolver` |
| `:ldl` | `MadNLP.LDLSolver` |
| `:cholmod` | `MadNLP.CHOLMODSolver` — **Cholesky, needs a POSITIVE-DEFINITE matrix; the default `SparseKKTSystem` is indefinite, so this is only usable with a `kkt_system` that condenses to one** |
| `:lapack` | `MadNLP.LapackCPUSolver` |
| `:cudss` | `MadNLPGPU.CUDSSSolver` |
| `:ma27`, `:ma57`, `:ma86`, `:ma97` | Licensed HSL solvers. MadNLP 0.12 provides them directly. With MadNLP 0.10 or 0.11, load `MadNLPHSL` first. Use `ContinuousTimeSOFFCExa.hsl_functional()` to check availability. |
| `:sweeps` | CPU solver for SOOC and SOFFC. See [The structured solver](@ref). |
| `:blocktridiag` | CPU `Float64` direct solver for `DetProblem` and the inner block of `:sweeps`. See [The block-tridiagonal solver](@ref). |

MUMPS runs with Ipopt's defaults (`mumps_permuting_scaling = 7`, `mumps_pivot_order =
7`, `mumps_scaling = 77`, `mumps_mem_percent = 1000`, `mumps_pivtol = 1e-6`,
`mumps_pivtolmax = 1e-1`) rather than MadNLP's, which turn the scalings off. MA97 (once
loaded) uses METIS, MC64 scaling and Ipopt's pivot tolerances (`ma97_u = 1e-8`,
`ma97_umax = 1e-4`), with as many threads as Julia was started with. Any of these can
be passed explicitly.

`:ma97` analyses the KKT with the structural pivot order of the `:sweeps` fallback
(`structural_order = true`, the default; each row paired with its own variable, the
stages by nested dissection in time) instead of METIS: the analysis then costs a pass
over the structure instead of a graph partition of the whole KKT, at the price of
somewhat slower factorisations. For a solve with many factorisations, pass
`structural_order = false`; an explicit `ma97_order` also keeps MA97's own.

`nlp_scaling` defaults to off (CPU and device alike); pass `nlp_scaling = true` to enable MadNLP's gradient-based scaling.

## The block-tridiagonal solver

Select `linear_solver = :blocktridiag` for a `DetProblem` with the default
MadNLP options `SparseKKTSystem`, `RelaxBound`, and `EnforceEquality`. The
solver uses the one-to-one coupling between adjacent stages of implicit Euler
and supports fixed and free final times. It eliminates stage-local variables
in parallel and then factors the remaining block-tridiagonal system in time
order, using dense Bunch–Kaufman pivots. On a deterministic problem,
`linear_solver = :sweeps` selects `:blocktridiag` on the default layout. For
alternate layouts it selects MA97 when licensed HSL is available and MUMPS
otherwise.

A failed stage factorisation or a linear solve that exceeds the componentwise
backward-error tolerance triggers a sparse direct solve of the same matrix
with MA97 when licensed HSL is available, or MUMPS otherwise. The tolerance
defaults to `residual_tol = 1e-9`. For `DetProblem`, pass `residual_tol` and
`sweep_threads` directly to `solve`. For the inner solver in SOOC and SOFFC,
pass the inner tolerance in `sweep_inner_opts`.

## The structured solver

`linear_solver = :sweeps` uses projected conjugate gradients (Gould, Hribar and
Nocedal, 2001) on the KKT system. A constraint preconditioner combines Lyapunov
sweeps for the moment variables and rows (`P` and `S` or `Σ`) with a direct
factorisation of the remaining KKT block. The option `sweep_inner` selects
that direct solver. The coupled `noise_order = 1` stage solves are
described in the [formulation](@ref multiplicative-noise).

For a standard Lyapunov block `X ↦ F X + X Fᵀ`, a real Schur decomposition
and solve cost O(nx³) per stage. Treating the same block as a dense matrix on
the O(nx²) symmetric unknowns gives O(nx⁶) dense factorisation cost. These
estimates concern the moment blocks. The cost of the full solve also depends
on the inner factorisation, the Krylov iteration count and any direct
fallbacks.

**Restrictions.**

- CPU only, by design: a model on a device is refused (use `:cudss` there). The
  sweeps are sequential in time, since stage b needs stage b − 1, and each stage is a
  few small dense operations (nx × nx Schur forms and Lyapunov solves): a GPU would run
  one tiny kernel per stage, in sequence. Start Julia with several threads: the `P`
  and `S` sweeps run in parallel, and so do the products (`sweep_threads`).
- It needs `nlp_scaling = false`, the default: MadNLP's row scaling would break the
  Lyapunov form (passing `nlp_scaling = true` warns and overrides it to `false`).
  `autoscale` is fine, because it is a congruence and keeps the form.

Pass sweep options alongside the MadNLP options. For example,
`solve(prob; linear_solver = :sweeps, sweep_rtol = 1e-13)` sets the target
for the linear residual ratio.

| option | default | meaning |
|---|---|---|
| `sweep_dual_init` | `:auto` | try the moment adjoint for noise order zero unless a MadNLP multiplier limit was supplied. Use `:madnlp` for the previous behaviour or `:adjoint` to request the adjoint explicitly. |
| `sweep_rtol` | `min(richardson_tol, 1e-12)` | target for the reduced KKT residual ratio. If omitted, `richardson_tol` defaults to `tol^(5/4)`. Set `sweep_rtol = nothing` to use `sweep_tol`. |
| `sweep_tol` | `1e-8` | relative preconditioned residual tolerance when `sweep_rtol = nothing` |
| `sweep_inner` | `:auto` | direct solver for the deterministic-size KKT. `:auto` selects `:blocktridiag`. Pass a solver symbol such as `:mumps` or `:ma27`, or a solver type, to override it. |
| `sweep_inner_opts` | `Dict()` | overrides for the inner solver. With `:blocktridiag`, `Dict(:residual_tol => 1e-10)` sets its backward-error tolerance. A positive `:sweep_threads` overrides the outer thread count for stage-local work. |
| `sweep_maxit` | `500` | Krylov iterations per solve before the direct fallback |
| `sweep_fallback` | `true` | factorise the full KKT with a direct solver when the Krylov solve fails |
| `sweep_fallback_solver` | `:auto` | direct solver for the full KKT, e.g. `:mumps` or `:ma97`. `:auto` selects MA97 with licensed HSL and MUMPS otherwise. |
| `sweep_fallback_order` | `:structural` | its pivot order, with MA97: `:structural` (each row with its own variable, the stages by nested dissection in time) or `:solver` (MA97's own METIS) |
| `sweep_reduced_regularization` | `true` | apply the inertia-correction shift `δ_w` to the `y` variables only. With `false`, apply MadNLP's default shift to every primal variable. |
| `sweep_gain_regularization` | `0.0` | add a nonnegative diagonal shift to the scaled covariance gain variables in each Newton system. The solver evaluates convergence with the original objective and constraints. |
| `sweep_mreg` | `:auto` | adapt between MadNLP's inertia correction and a local shift of the preconditioner. Use `true` for local shifts or `false` to always pass the inner inertia to MadNLP. |
| `sweep_threads` | `0` | threads of the solver's parallel loops; `0` = all of Julia's |
| `sweep_pipeline` | `true` | `:covariance`: the P and Σ sweeps of each `J_zz` solve run pipelined on two threads, the Σ sweep one stage behind (bit-identical) |
| `sweep_check_inertia` | `false` | diagnostic: compare each inertia verdict with the fallback direct solver's true inertia (MA97 with licensed HSL, MUMPS otherwise; slow) |
| `sweep_verbose` | `false` | diagnostic: one line per factorisation and per solve (shift, Krylov iterations, outcome, fallbacks) |

After a solve, [`sweep_stats`](@ref) reports the Krylov work:

```julia
sol = solve(prob; linear_solver = :sweeps)
sweep_stats(sol.engine)    # solves, iterations, per_solve, max, unconverged, fallbacks, ...
```

`fallbacks` and `direct_factorizations` in `sweep_stats` cover the full KKT,
while `inner_fallbacks` counts how often `:blocktridiag` fell back to MA97 or
MUMPS on the inner `K_y` block (allowing projected CG to continue).

**Initial multipliers.** For a cold start, split the variables into moments
`z` and the remaining variables `y`. At MadNLP's initial point, a transposed
sweep solves `J_zz' λ_z = -g_z` for the moment multipliers, where `g` is the
objective gradient. One inner solve then minimises
`‖g_y + J_zy' λ_z + J_yy' λ_y‖₂`. This skips the forward sweep and the PCG
iterations of a full least-squares initialisation. The unit bound multipliers
that MadNLP sets at startup can dominate the moment adjoints, so they are
excluded from this estimate. MadNLP retains them in its own convergence tests.

`sweep_stats(sol.engine).dual_init` reports the infinity norms of `g`
(`before`), `g + J'λ` (`after`) and `λ` (`magnitude`), plus `accepted`.
These are in the model's coordinates after any `autoscale`. They differ from
MadNLP's `inf_du`, which includes bound terms and multiplier scaling.
The solver accepts a finite estimate if it strictly reduces this residual.
Otherwise it reuses the initial factorisation for MadNLP's least-squares
rule. Only that rule applies `constr_mult_init_max`. The report is `nothing`
when no adjoint was attempted, including on a saved primal-dual warm start.
An explicit `dual_initialization_method` takes precedence.

For `noise_order=1`, `:auto` keeps MadNLP's initialisation. The coupled
moment system can give a small adjoint residual and still fail to converge
from the resulting multipliers. Explicit `:adjoint` is experimental there.

**Fallback.** With `sweep_fallback = true`, Krylov breakdown or exhaustion of
`sweep_maxit` triggers a direct factorisation of the full KKT matrix. That
factorisation also serves later refinement solves on the same matrix. A
singular Lyapunov block or a nonzero diagonal on the constraint rows, as in
dual regularisation and elastic restoration, uses the direct solver
immediately. A nonpositive curvature direction signals a need for
regularisation.

**Diagnosing slow sweeps.** Start with `print_level=MadNLP.INFO` and
`sweep_verbose=true` on a short run. Compare MadNLP's linear solver time
with its NLP evaluation time. If `maxit_fallbacks` is positive, look for the
first PCG solve that reaches `sweep_maxit`. A single full factorisation can
dominate the solve on a large grid. Raising the cap gives PCG more time
without changing the residual tolerance.

If this happens on the first Newton step, check the initial dual
infeasibility. MadNLP's least-squares initialisation discards the constraint
multipliers when their infinity norm exceeds `constr_mult_init_max`. For
descriptor models with large multipliers, try a higher limit and compare
the initial dual infeasibility and PCG counts. If repeated preconditioner
shifts lead to expensive negative-curvature tests, try `sweep_mreg=false`.
This lets MadNLP regularise the Newton system as soon as the inner inertia
is wrong. It can also introduce unnecessary regularisation when the moment
curvature makes the full reduced Hessian positive definite. Check the final
status, residuals, objective and [`psd_report`](@ref) for each run.

**Accuracy.** Projected CG uses the reduced KKT residual ratio
`‖b − Kx‖∞ / (min(‖x‖∞, 10⁶‖b‖∞) + ‖b‖∞)`. It checks the ratio with a
matrix-vector product against half of `sweep_rtol`. The projection subtracts
a multiplier contribution that can nearly cancel the residual. Its computed
product `r'g` can then be negative or zero even with a definite preconditioner.

With the default residual test, a negative product or a relative preconditioned
residual at the rounding floor (`1e-12` in Float64) triggers a check of the
original equations. When the product is nonnegative and the stationarity
part of the ratio is at most `sqrt(eps(T))`, MadNLP's full-system refinement
handles any remaining error. This matters for feasibility drift because
the projected directions satisfy `Jp = 0` and cannot correct it.

If the check fails and the inner inertia is correct, PCG recomputes the
residual, projects it again and restarts once on the same matrix within
`sweep_maxit`. A second failure uses the usual fallback. Negative curvature
of the Newton system still requests regularisation. `sweep_stats` reports
these restarts as `pcg_restarts`. The explicit `sweep_rtol=nothing` mode uses
`sweep_tol` alone.

**Choosing who regularises the system.** Smooth control saturation can make
`H_yy` indefinite on the null space of `J_yy` even when the moment curvature
keeps the full reduced Hessian positive definite. The default
`sweep_mreg=:auto` starts by letting MadNLP handle an indefinite inner
block. This often saves work on the arm examples. If the inner inertia
is too pessimistic, the Newton steps can become too small to restore
feasibility, as in the double cart-pole swing-up.

The automatic rule tracks consecutive steps in which the preconditioner
passed an indefinite inner block to MadNLP and the line search accepted
at least 90% of the step. Halving the overall KKT error restarts the
count. After eight such steps, the solver enables local shifts if primal
infeasibility exceeds both dual infeasibility and complementarity by a
factor of ten. A new solve starts with fresh history.

If the preconditioned residual norm still exceeds 1% of its initial value
after 64 PCG iterations on a Newton step, the automatic rule asks MadNLP
for another regularisation and returns to using the unshifted inner
inertia. This can happen once per Newton step, only if `sweep_maxit > 64`.
The retry uses the usual residual targets and the full iteration budget.
`sweep_stats` reports the number of delegated factorisations (`delegated`),
switches from stalled steps (`recoveries`) and early retries (`pcg_retries`).
These thresholds are experimental. Check the objective and residuals as
well as the work counts.

With `sweep_mreg=true`, the preconditioner shifts its own `H_yy` along
Ipopt's ladder of trial shifts. PCG still operates on MadNLP's original
KKT matrix. MadNLP can apply its own regularisation if PCG detects negative
curvature. The automatic rule keeps this behaviour for coupled first-order
noise, inertia-free and inertia-ignoring correction, and the quality
function barrier update. Some of these paths solve without an inertia check.
When MadNLP rebuilds the diagonal outside the regular phase, the solver
also resumes local shifts as a precaution. These resets do not increment
`recoveries`.

With `sweep_mreg=false`, MadNLP's inertia-based method sees the unshifted
inner inertia and can regularise the Newton system before starting PCG.
Both fixed settings disable automatic switching and early PCG retries.
Avoid `false` with `MadNLP.InertiaFree` or `MadNLP.InertiaIgnore` because
an indefinite preconditioner can cause PCG breakdown and a full direct
factorisation.

**What the curvature test cannot see.** CG only meets the directions its right-hand side
excites: it can converge on a `K` whose reduced Hessian has a negative direction.
Eliminating `P`/`S` (variables and rows) contributes exactly `(n_z, 0, n_z)` to the
inertia, and the rest is the inertia of the `y`-sized KKT with the condensed Hessian
`H_yy + H_yz T + Tᵀ H_zy + Tᵀ H_zz T`, `T = −J_zz⁻¹ J_zy`, of which the preconditioner
sees only `H_yy`; the other terms are dense in time. Where that matters, use
inertia-free regularisation:

**Inertia-free.** `solve(prob; linear_solver = :sweeps, inertia_correction_method =
MadNLP.InertiaFree)` needs no inertia at all: MadNLP tests the curvature of the step
actually computed (Chiang & Zavala, 2016), which is what its convergence theory
requires. Its regularisation also adds a dual `δ_c` with every `δ_w`, which `:sweeps`
cannot carry (every such factorisation would go to the direct fallback), so
`build_solver` sets `jacobian_regularization_value = 0` unless you pass one: the
Jacobian has full row rank by construction.

**The regularisation is applied in the reduced space.** When the reduced Hessian is not
positive definite, MadNLP's inertia correction adds `δ_w` to the diagonal of every
variable. On the null space of the constraints, `P` and `S` are functions of `y`
(`z = T y`, `T = −J_zz⁻¹ J_zy`), so that shifts the reduced Hessian by
`δ_w (I + TᵀT)`. The `TᵀT` part is curvature the preconditioner does not carry, and
every regularised solve then needs many PCG iterations, or the direct fallback.
`:sweeps` puts `δ_w` on the `y` variables only: the reduced Hessian is then shifted by
`δ_w I`, which is what an inertia correction needs, and the preconditioner carries it
exactly. Both are valid primal regularisations; they give different iterates whenever
`δ_w > 0`. `sweep_reduced_regularization = false` restores MadNLP's rule.

**Restoration.** When MadNLP's line search fails, the restoration first tries a
projection onto the flow rows (with every linear solver; `structural_restoration =
true` in `solve`/`build_solver`): `P` and `S` re-solved at the current `(x, u)` by
`complete_guess`'s Riccati steps, failing that `x` rolled out from `x0` under `u` as
well. For given controls the flow rows determine everything else, so this is a
feasibility restoration in the problem's own variables, with no KKT factorisation. The
point is kept if it passes MadNLP's own test for leaving restoration; MadNLP's elastic
restoration runs otherwise. `restoration_stats(sol.engine)` counts both. With
`noise_order = 1` the P rows read the gains and Σ, so `P`, `Σ` and `W` are re-solved
together by Newton on their own rows, with `x`, `u` and the gains kept.

## Why this formulation suits a device

Every node has the same block size, the same constraint count and the same
sparsity stencil; the CONSTRAINT Jacobian's block-tridiagonal structure repeats
identically at every node; and no thread ever factorises anything, because the
mass-matrix solve was replaced by lifted identities. The Lagrangian Hessian,
objective included, is block-diagonal by node. A non-lifted
formulation would need a per-thread LU of `M(x)` at every step — warp divergence
and register pressure.

cuDSS pivots **statically**, so it cannot recover from a scale spread the way MUMPS
does with `mumps_scaling = 77`. On a device, `P` sitting at 1e-5 while `S` sits at
1e4 is a factorisation problem and not merely a complementarity nuisance, so
`autoscale = true` matters more there than on CPU.

## Checking readiness without a device

```julia
gpu_readiness(engine)
```

reports whether every generated kernel is `isbits`, which strategy is in force,
whether the step vector is `isbits`, and whether the boundary data is
device-resident. It does not prove a CUDA kernel compiles — nothing on a machine
without CUDA can — but it proves the arguments are admissible, which is what
actually goes wrong.
