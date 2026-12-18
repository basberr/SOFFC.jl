# Internals

## Variable layout

One **node block** per stage, contiguous:

```
v = [ node_1 | node_2 | ... | node_M | s_N | tf_0 ]        M = N - 1
```

`s_N` is present only when the tail exists, `tf_0` only when the horizon is free.

Each node block is

```
node_t = [ x | P | S/Σ | u | gain | ẋ | a | b | g | jg | c | w | R | tf ]
```

with offsets `ox, oP, oS, ou, oxd, oa, ob, og, ojg, oc, ow, oR, otf` recorded in a
`NodeLayout` (`gain` sits between `u` and `ẋ`, holding `-L` when
`formulation = :covariance`, and `jg` holds lifted first-order noise Jacobians
when `noise_order = 1` with a mass matrix). The same layout is stored in the on-disk `NodeAST` and in the
compiled `NodeCode`, whose fields forward to it (`code.oS`). Stochastic
problems carry `P`. SOFFC stores either the cost-to-go `S` or the estimate
covariance `Σ` in the second moment block. When a mass row needs a solve,
the stage stores the whole drift `ẋ`. In stochastic problems the blocks `a`, `b` and `g` store
lifted derivatives and diffusion only on the mass rows and the active
columns. The blocks `c`, `w` and `R` hold the lifted observation Jacobian
and inverse weights described in the [formulation](@ref "What is lifted").
Each stage stores a copy of `tf` for a free horizon.

## Blocks and nodes

Stage `t`'s block holds `x`, `P` and the lifted variables at node `t+1`,
the control `u_t` applied over the interval, and either the cost-to-go `S_t` at
node `t` (`:cost_to_go`) or the estimate covariance `Σ_{t+1}` and gain `-L_t`
(`:covariance`). The forward rows (`rx`, `rP`, and `rΣ` in `:covariance`) take
their neighbour from block `t−1` (`x_1`, `P_1`, `Σ_1 = 0` are constants for
`t = 1`); the backward `rS` row takes it from block `t+1`. For `t = M` that
neighbour is `S_N = Qpsi`: a constant of the residual, or the tail `s_N` when
`Qpsi` depends on endpoint variables or parameters (`:covariance` has no tail).
A single kernel evaluates the stage rows. The `S` row and the innovation cost
pair `S_t` with the right-endpoint coefficients and covariance, as described in
the [discrete objective](@ref "The objective").

## Rows

```
r = [ stage_1 | stage_2 | ... | stage_M | tail ]
```

Every residual row is produced by the generated kernel from the self node alone.
The only thing assembled by hand is the constant `−1` each collocation row carries
on its neighbour (moment rows are divided by their congruence scale `sP`/`sS`):

| row | self part (traced) | neighbour (structural) |
|---|---|---|
| `rx` | `x⁺ − h ẋ⁺`, or `x⁺ − h f(x⁺,u_t)` | `−x_t` |
| `rP` | `vech(P⁺ − h·flowP) ./ sP` | `−vech(P_t) ./ sP` |
| `rS` (`:cost_to_go`) | `vech(S + h·flowS) ./ sS` | `−vech(S_{t+1}) ./ sS` |
| `rΣ` (`:covariance`) | `vech(Σ⁺ − h·flowΣ) ./ sS` | `−vech(Σ_t) ./ sS` |
| `rtf` | `tf_t` | `−tf_{t−1}` |

A boundary stage simply has no neighbour entry — its neighbour is a constant and
folds into the residual value.

## The tail

In `:cost_to_go`, whenever the terminal weight `Qpsi` (default `½ ∂²phi/∂x²`, or
a user-supplied `Qf`) depends on `x_N`, time `t`/`tf`, or any declared parameter,
there is no constant to fold into stage `M`'s `S` row, so `s_N` becomes a
variable, appended after the `M` node blocks with its own defining rows:

```
r_tail = s_N − vech(Qpsi) ./ sS,     np rows
```

The `M` node blocks are left untouched — same kernel, same offsets, same uniform
launch — and stage `M`'s `S` row reads a variable where it used to read a constant,
which is the same shape as every other stage's neighbour term. `node_M` and `s_N`
are contiguous, so the tail kernel takes one view and needs no gather.

It also *removes* a special case: with a constant terminal weight, stage `M`'s `S` row was the
one collocation row in the problem with no neighbour entry.

The tail is traced over the whole node block, not just `x`; every other column
comes out structurally zero today, but the same trace covers a `phi` that reads
more.

## The clock

`tf` is one scalar, but a scalar read by every stage would be a dense column in the
Jacobian and a dense row in the Hessian. So it is carried per node and tied by an
ordinary scheme row, `tf_t − tf_{t−1} = 0`. Stage 1's neighbour is the single
clock variable `tf_0`, which sits after the tail — exactly where the mean rows
read `x0`. One variable, read by one stage.

## The parameter vector

```
par = [ dtau | tau | p... | sP... | sS... ]
```

An `SVector`, held in a `Ref` on the engine so values can be overwritten without
rebuilding anything: the struct stays immutable and the vector stays `isbits`, so a
kernel launch still gets a value type.

`tau` is a placeholder in the stored vector and is filled **per lane** with that
node's own time by `_at(par, t)`, which returns a new `SVector` on the stack. The
kernel therefore stays one uniform launch and time costs no variable and no row.

`dtau` is the step in the *integration* variable. With a fixed horizon it is the
physical step; with a free one it is `1/(N−1)` and the flows carry `dtau · tf`.

The scales go last so user parameters keep the slots `params`/`update_params!`
index, and `sP` precedes `sS` so the accessors can offset into it blindly.

## The oracle

`_node_res!`, `_node_jac!` and `_node_hess!` are the entire oracle. They are
`@inline`, take only `isbits` scalars plus the arrays, and touch nothing global,
which is what lets the same source compile for a CPU thread and a GPU lane.

Two drivers call them:

- `backend === nothing` — `Polyester.@batch` over stages.
- any `KernelAbstractions.Backend` — one `@index(Global)` per stage, a flat
  uniform launch, plus a one-lane launch for the tail.

There is no gather and no scatter: the kernels write straight into the caller's
arrays. Because the CONSTRAINT part of the Lagrangian Hessian (`hessian!` in
oracle.jl, driven by the constraint multipliers) is block-diagonal by node, the
Hessian kernel needs no reduction and no atomics. The objective's Hessian
(the `ScalarNonlinearOracle` in model.jl) is block-diagonal too, so the whole
Lagrangian Hessian is.

The tail's curvature lands on node `M`'s own `(x, x)` block, so its entries
coincide with entries the node kernel already emits. Duplicate `(i,j)` pairs are
summed on the way into the KKT matrix, which is the same mechanism that lets the
objective's Hessian share coordinates with the constraints'.

## The objective oracle

The objective is registered as an `ExaModels.ScalarNonlinearOracle`; `build.jl`
traces the whole node-local stage cost and emits value, gradient and sparse-Hessian
kernels, and `obj_val` / `obj_grad!` / `obj_hess!` drive them across the horizon.

In the cost-to-go formulation, stage `b` carries the running cost evaluated at
node `b+1` using the interval control `u_b`.

```
dt · ( l(x_{b+1}, u_b) + tr(Q P_{b+1}) + tr(W C P_{b+1} S_b P_{b+1} C') )
```

and stage `M` carries that plus the terminal `phi(x_N) + tr(Qpsi P_N)`.

Every term reads **one block**: the stage kernel is called on a view of block
`b`, the terminal kernel on a view of block `M`, and each writes its own block of
the gradient. There is no gather and no accumulation, and the objective Hessian
is block-diagonal. The tail `s_N` and the clock have no objective term.

The objective runs where the constraints run: one lane per stage on `backend`
with `eval_on = :device`, one Polyester thread per stage on the host. The value is
one stage cost per lane into `e.objbuf`, then one sum; `obj_hprod!` adds `H_b u_b`
into block `b` of the result, again one lane per block. The oracle is registered
with `adapt = Val(false)`, so ExaModels hands it the model's arrays unchanged;
only `eval_on = :host` with a device model copies `x` down and the values up.
`obj_val_oop` is the serial, element-type-generic value that `check_derivatives`
differentiates.

### The objective's Hessian block in ExaModels

The oracle gives ExaModels both second-order callbacks. `hess!(vals, x)` is
`obj_hess!` with unit weight: ExaModels writes it into the objective's slots of
`hess_coord!` scaled by `obj_weight`: one call, instead of the one `hvp!` per
distinct column ExaModels would otherwise spend reconstructing the values.
`hvp!(Hv, x, u)` is `obj_hprod!` into a zeroed `Hv`, and is what `hprod!` uses.

## Code generation

`build_function` emits an `Expr`, which is compiled one of two ways:

- `:rgf` — a `RuntimeGeneratedFunction`. Carries its own world-age escape, so no
  `invokelatest` is needed. Not `isbits`: it holds its body as a field, so it can
  never be a kernel argument. The CPU default.
- `:eval` — `Base.eval` into a private module, giving an ordinary anonymous
  function whose type is a **singleton**: zero bytes, `isbits`, passes into a
  kernel as a type. Required on a device.

The price of `:eval` is world age: an `eval`ed function is not callable from code
compiled before it existed. One `invokelatest` at the outermost call is enough, and
`solve` carries it, so a user who calls `solve` cannot hit this. Assembling
`Engine` + `build_model` + `MadNLP.solve!` by hand can, which is why the harnesses
carry `Base.invokelatest` explicitly.

## Caching

Two tiers.

**Disk** (`caching.jl`) — the `NodeAST`, holding the emitted `Expr` trees and all
the sparsity, serialised to `<name>_<kind>_<digest>.jls` in `DEFAULT_CACHE_DIR`
(the user's cache directory, never the package's). Saves the trace.

**Session** (`_SESSION_CODE`) — the compiled `NodeCode`, keyed on the disk key plus
`codegen`. Saves the JIT, which is the larger cost: `materialize_node_code` makes
functions of *new types* on every call, and everything specialised on those types
is then new too — the Polyester drivers on the host, every KA kernel on a device.
Handing back the same object keeps the types, so both method caches hit.

The key covers the traced plant and cost, the dimensions, whether the horizon is
free, the parameter names, a fingerprint of every source file that shapes the
AST (`_GENERATOR_FILES`), and the Julia and Symbolics versions that emitted it. Files that only *consume* the AST are left out, so
editing them does not force a re-trace.

`N`, `x0`, `P0` and the boxes are deliberately absent: none is baked into the
generated code, which is why one trace serves many horizons.

### Reusing compiled CPU callbacks

A different plant can have a different `Engine` type even on the same grid.
The CPU oracles capture a model-local `_CPUOracleContext` whose type is
independent of the plant and generated code. Each bulk call dispatches
to the kernel for its own engine. This allows models with the same scalar
type, oracle features and solver configuration to share compiled ExaModels
and MadNLP methods. Each model retains its own data, domain check and
workspaces. Device models keep concrete captures.

The CPU adapter returns the objective through a typed scalar slot. For
contiguous unit-range views into Julia vectors, three reusable slots hold
the input and output view descriptors during dispatch. Ordinary vectors
pass through directly. The adapter adds no per-call allocation for these
inputs. The underlying threaded Polyester launch, covariance domain checks
and ExaModels indexing can still allocate. The backend tests compare the
registered callbacks against the same kernels with concrete captures.

This complements both trace caches. A new plant can still require tracing,
kernel compilation and solver setup. For repeated solves of the same model,
use [`resolve!`](@ref) to reuse the existing model and solver as well.

## Tracing and solve cost

The constraint Hessian is assembled as the sum of the individual row Hessians,
each weighted by its multiplier. Differentiating a row only over the variables
it uses limits the size of the symbolic expressions. The session cache then
reuses the generated functions and their compiled specialisations.

During optimisation, the linear algebra cost depends on the KKT structure,
the solver, and the number of factorisations. The [structured solver](@ref "The structured solver")
can use a full KKT factorisation when the iterative solve falls back.

## Reduced moment multipliers

Write `z` for the retained variables and `m` for all eliminated moment
values. Let `F(z,m) = 0` denote the discrete moment updates and boundary
equations. With the convention `J + λᵀ F`, the adjoint sweep solves
`Fₘᵀ λ = −Jₘ`. These multipliers give the reduced gradient
`J_z + F_zᵀ λ` without storing the sensitivities of all moments to all
variables. Reversing the sign of a residual reverses its multiplier.
MadNLP returns multipliers for the retained constraints separately.

## Reduced midpoint control curvature

Let `cᵣ` denote a scalar raw coefficient before the descriptor solves,
and `wᵣ` the derivative of the stochastic objective with respect to that
coefficient. With `hessian=:approx`, the reduced oracle adds the following
block to the nominal control Hessian at each interval.

```math
2 \sum_j (\partial_u G_j)^\top W (\partial_u G_j)
  + \sum_r w_r \nabla^2_{uu} c_r .
```

Here `G_j` is a column of the solved process diffusion and `W` is the
adjoint of its process covariance. The first term comes from the quadratic
map `G Gᵀ`. The second differentiates the coefficient maps themselves.
The two terms share the same reverse pass. For explicit gains with first-order
noise, both predictor and corrector contribute to the adjoints. The raw
coefficients include the Jacobians of the noise maps. The independent
solved diffusion in the descriptor derivative has a control-independent
coefficient, so its adjoint can be folded back into the diffusion weight
before the contraction.

The symbolic trace retains only nonzero lower-triangular entries from
differentiating control columns of the coefficient Jacobian. This can
require selected third derivatives of drift and diffusion when their
linearizations are nonlinear in controls. For weights derived from a
nonquadratic running cost, differentiating its second derivatives twice
can require fourth derivatives. Each chunk reuses a numeric buffer.
Positive SR1 updates approximate the remaining curvature, including
changes of moment adjoints and mixed control and gain terms.

## Exact reduced Hessian products

For SOOC and cost-to-go SOFFC, let `z` denote the nominal decisions,
`c(z)` the collocation constraints, and `J(z)` the objective including
the propagated moments. At fixed constraint multipliers `λ`, Krylov
requests products in trial directions `v`,

```math
H_{\mathcal L}v =
\nabla^2 J(z) v + \sum_i \lambda_i \nabla^2 c_i(z) v.
```

The nominal callbacks supply the constraint term and the nominal part of
the objective. The remaining term is the directional derivative of the
moment gradient. The calculation splits into two parts.

1. Once per Hessian evaluation, differentiate each step with its incoming
   moments and outgoing adjoints held fixed. The resulting local blocks
   enter the sparse KKT matrix. Substeps share the interval coefficients,
   so the solver sums their adjoints before applying ForwardDiff to the
   generated sparse Jacobian. The matrix solves use Float64 tangents.
2. For each Krylov direction, propagate the incoming moment perturbations
   through the linearized steps, then differentiate the adjoint sweeps.
   This supplies the coupling omitted by holding the incoming data fixed.
   MadNLP uses the same product for iterative refinement.

SOOC propagates a covariance perturbation forward and its adjoint
perturbation backward. Cost-to-go SOFFC also differentiates the backward
regulator, the innovation cost that couples the two trajectories, and the
regulator adjoint. A variable terminal weight contributes both its own
curvature and the change in the regulator boundary condition. The
implementation caches local maps for each moment substep. With fixed
state and control dimensions, storage grows linearly with the number
of substeps.

## Reduced feedback iteration

Only `formulation=:covariance` with `gain_policy=:eliminated` and
`noise_order=1` uses this iteration. At a new trial point, `policy_setup!`
evaluates the nominal coefficients and noise Jacobians once per interval.
Each pass rebuilds the flows with the current corrections, propagates P and
S, then runs both adjoints. These adjoints supply the new noise and cost
corrections even for an objective-only evaluation.

For each moment substep, `policy_weights!` compares the current and target
corrections for V, W, Q, R and N. For each block it divides the largest
absolute entry of the difference by the larger of `1e-4` and the largest
absolute target entry. When all five errors are below `1e-10` on a substep,
`policy_pullback!` computes its gradient contribution and local control
curvature. The oracle accepts these derivatives only if **every** substep
passes in the same iteration. Otherwise the next pass recomputes them.

The solver reuses the previous corrections as a starting point. If an
attempt fails numerically or reaches 80 passes without convergence, it
retries once from zero corrections. A second failure returns `Inf` for
that trial point.

## Reduced CPU callbacks

Det uses the nominal objective and constraint callbacks in `mean.jl`
directly. The solver skips the moment workspace and SR1 history.
SOOC adds the forward Lyapunov propagation and reverse pass in
`openloop.jl`. It shares the Padé step and coefficient derivatives
with SOFFC. Only the terminal weight is needed from the regulator storage.

The Riccati integrator distributes independent interval work with
`Threads.@threads`, using separate scratch buffers for each chunk.
`riccati_pair!` runs one sweep on the calling task and starts the other
with `Threads.@spawn`. Both finish before the running cost is evaluated.
The reverse sweeps can then run as another pair. Each pair runs sequentially
if Julia has one thread or `nsteps * nx^3 < 32768`, where `nsteps` counts
all moment substeps. This threshold applies only to pairing.

The midpoint oracle wraps the generated nominal callbacks before composing
them with the moment integrator and chosen Hessian. This keeps plant-specific
function types out of the outer solver. Each wrapper owns reusable slots
for input and output views and for its scalar return value. Dispatch occurs
once per bulk operation. The device kernels keep their concrete types.

Near convergence, the default CPU callback can prune filter entries
indistinguishable from the current barrier objective within roundoff.
It runs only when the primal residual is at most `tol`, the barrier
parameter is at most `2 * tol`, and the total KKT residual is above `tol`
and at most `sqrt(tol)`. This lets the line search progress just before
the final barrier decrease without changing the stopping criteria.
The callback checks the MadNLP filter representation before modifying it.
Recheck this assumption when upgrading MadNLP.

A trial can pass the filter and still fail MadNLP's sufficient progress
test. After severe backtracking the change in gradient can be too small
to give reliable curvature information. Under the same residual and
barrier conditions, if the last accepted step fraction satisfies
`0 < α ≤ sqrt(tol)`, the callback clears the SR1 history before the next
Hessian evaluation. The next direction uses the nominal Hessian and
local stochastic curvature. New secants start at the current iterate.
The primal and dual variables, barrier and stopping tolerances are preserved.
This reset is inactive at iteration zero, with `memory=0` and with exact
Hessian products. A user-supplied `intermediate_callback` replaces the
default callback.
