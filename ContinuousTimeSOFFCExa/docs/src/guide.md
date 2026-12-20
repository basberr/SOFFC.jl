# User guide

## Defining a problem

`ProblemData` carries dimensions, horizon, boundary data and boxes; the problem
type carries the functions.

```julia
data = ProblemData(; problem_name = "arm",
    nx, nu, nw, ny, N, T,
    x0, P0,
    Qf     = zeros(0, 0),          # omitted ⇒ derived from `phi`
    params = nothing,              # or a NamedTuple of scalars
    Tmin = T, Tmax = T,            # Tmin < Tmax ⇒ free horizon
    x_lb, x_ub, u_lb, u_ub,        # path boxes, default ±Inf
    xf = nothing,                  # terminal box shorthand, NaN = free
    xf_lb = nothing, xf_ub = nothing)

det   = DetProblem(data, f_rhs, l, phi; mass_matrix = M)
sooc  = SOOCProblem(data, f_rhs, G_rhs, l, phi; mass_matrix = M)
soffc = SOFFCProblem(data, f_rhs, G_rhs, g, H, l, phi; mass_matrix = M)
```

`g` and `H` are positional on `SOFFCProblem`: they are the observation model
`y = g(x) + H(x) w`, as much part of what makes the problem a SOFFC one as the
dynamics. `H = nothing` means identity noise, but must be passed explicitly.

`mass_matrix` is a keyword because it is an independently omittable refinement;
`nothing` means the identity, and then nothing is lifted for the mean channel.

Only SOFFC needs `g`, `H` and the observation dimension `ny`. SOOC needs
the initial state covariance `P0` and the process diffusion `G_rhs`.
Det uses the nominal dynamics and costs. See [the objective](@ref "The objective").

## Feedback formulation

At noise order zero, `formulation=:cost_to_go` is the default and obtains
the feedback gain from a backward Riccati equation. Order one requires and
selects `formulation=:covariance`. Full KKT optimizes covariance gains directly
and uses implicit Euler for both formulations. Reduced covariance defaults
to [time-varying feedback](@ref "Choosing feedback for reduced covariance").

With the convention
`u_applied = u - L * (xhat - m)` (as in `ContinuousTimeSOFFC`), the estimation error has covariance `P`,
the estimate has covariance `Σ`, and the physical state has covariance
`P + Σ`. The covariance objective charges for state uncertainty through
`tr(Q*(P+Σ))` and for feedback effort through `tr(R*L*Σ*L')`. The diagonal
of `P` is bounded below by zero in full KKT. `Σ` has no bounds, because its implicit Euler
rows keep it positive semidefinite wherever they hold. The objective is
infinite where a stage's closed loop leaves the implicit Euler domain, so the
solver never steps there. The start must lie inside it, as the completed
guess does. Check `psd_report(sol)`
after solving. For each failing block, `cov` and `Σ` report the most negative
eigenvalue outside tolerance and its node. A
covariance can legitimately be singular, including the initial estimate
covariance. Compare solutions on finer grids when checking accuracy.

```julia
prob = SOFFCProblem(data, f_rhs, G_rhs, g, H, l, phi; formulation=:covariance)
sol = solve(prob)
fb = feedback_gain_cov(sol)
Lk = fb.L[:, :, k]                   # stage k
Σ = unpack_P(fb.Σ[:, k+1], data.nx) # right endpoint: estimate covariance
```

Σ is the covariance of the estimate about the mean; the state covariance is
P + Σ.  `feedback_gain_cov` also reconstructs these quantities for a cost-to-go
solution. Supply that solution as `guess` to initialize a covariance solve.
Full KKT and reduced `gain_policy=:explicit` accept `L_guess` of size
`(nu, nx, N-1)` and gain bounds `L_lb` and `L_ub` of size `(nu, nx)` applied
at every stage. Reduced `:eliminated` computes the gain internally and rejects
these three keywords.

Full KKT also accepts packed `Σ_guess` of size `(nx*(nx+1)÷2, N)`.
Here the second packed block in the scaling API
(`scales_S`) scales the estimate covariance. With `autoscale=true`, the
solver writes `Σ = D * Σ_scaled * D` and uses `L_scaled = L * D` for the
gain. It chooses the diagonal scale once when building the model. Gain
guesses, optional bounds, and `sol.L` use physical units. Gains remain
unbounded by default.

Where `Σ` is weak, the free gains are barely determined: the stationarity condition
is `(R L + B'Y) Σ = 0`, which leaves `L` free in the directions `Σ` does not excite,
and the interior-point method can converge slowly there. The cost-to-go formulation,
which recovers the Riccati gain, avoids this degeneracy and is the default at noise order zero.

### Multiplicative noise in the feedback

With `noise_order=0` (the default), `G` and `H` are evaluated along the mean.
The feedback therefore does not see the noise it causes, for example
signal-dependent noise `σ u` driven by the corrections `−L δx̂`, or a sensor
whose noise grows with the state. Setting `noise_order=1` selects
`formulation=:covariance` automatically. The solver expands `G(x, u)` and
`H(x)` to first order around the mean. The
second moments then include these terms, and the optimal gains account for them
(see the [first-order noise formulation](@ref multiplicative-noise)).

```julia
prob = SOFFCProblem(data, f_rhs, G_rhs, g, H, l, phi; noise_order=1)
sd = solve(DetProblem(data, f_rhs, l, phi))
sol = solve(prob; guess=sd)       # the start's gains computed for sd's mean
```

In this full KKT solve, the start keeps the guess's mean and computes gains
for it under the first-order noise model (`gain_start=:auto` selects
`:recursion` here). The computation
alternates forward moments and backward multipliers until the gains are stationary,
usually in a few passes. The Riccati gains of the noise along the
mean are too large under multiplicative noise, and at large σ their moments may not
exist at all. A guess without gains, such as a deterministic or SOOC solution, is
completed along its mean first. A `noise_order=1` solution as the guess keeps its
gains, and so does an explicit `L_guess`. The recursion runs at the point MadNLP
starts from, after its push off the bounds.

Starting from the `noise_order=0` optimum also works, and its mean is often closer.
`warm_start = true` keeps the barrier near zero from such a start; it claims the start
is nearly optimal, so it can stall a start that is not.

In full KKT, structural restoration re-solves the first-order rows for
`P`, `Σ` and the inverse sensor covariance `W`. It stays on by default.

The full KKT solver `linear_solver=:sweeps` works with `noise_order=1`, whether `G` depends on
`(x, u)` or `H` on `x`. The P rows now read Σ, and the solver absorbs this
per stage with a low-rank correction. When `H` depends on the state, the
lifted `W̃ = E[HHᵀ]⁻¹` reads `P + Σ`; the solver then treats `W̃` as a third
part of each stage, eliminated by a small Schur complement.

The objective is infinite where some stage's `P` or `P + Σ` is not positive
semidefinite. Such points are never feasible. At an infeasible iterate,
though, an indefinite covariance would make the multiplicative noise
negative, so the solver is kept out of that region.

## Solving

```julia
sol = solve(prob; kwargs...)
```

Choose the noise model when constructing `SOFFCProblem`. Choose the
transcription when calling `solve`. If you supply an `engine`, build it
with the same method and gain policy.

| Choice | Where to set it | Default and alternatives |
|---|---|---|
| Noise and feedback | `SOFFCProblem` | `noise_order=0` defaults to `:cost_to_go`. Order one selects `:covariance` and rejects `:cost_to_go`. |
| Time discretization | `solve` or `Engine` | `method=:full_kkt` uses implicit Euler. `:reduced_kkt` uses implicit midpoint. |
| Reduced covariance gains | `solve` or `Engine` | `gain_policy=:eliminated` for varying feedback, `:explicit` for held or bounded gains. |
| Reduced moment integration | `solve` | `substeps=:auto` or a vector of `data.N - 1` positive integers. |
| Reduced curvature | `solve` | `hessian=:exact` for Det and by default for SOOC. SOFFC defaults to `:approx`. |

Use `guess` for a trajectory or `warm` for a saved primal-dual state.
Individual `x_guess` and `u_guess` override the corresponding trajectory
samples. Full KKT also uses moment guesses. Only explicit covariance gains
accept `L_guess`, `L_lb` and `L_ub`. Both methods accept `linear_solver`,
`max_iter`, `tol` and `print_level`.

For model construction and validation, see [Backends](@ref) and the
[`solve`](@ref) reference for `code`, `backend`, `eval_on`, `codegen`,
`use_cache`, `cache_dir`, `verbose`, `check_psd` and `check_weights`.

### Full and reduced KKT systems

```julia
full = solve(soffc; guess)                       # method=:full_kkt
mid  = solve(soffc; method=:reduced_kkt, guess)
```

`method=:full_kkt` keeps the moment equations in the implicit Euler NLP.
For SOOC and SOFFC with moments, the default `linear_solver=:auto` selects
`:sweeps` and automatic moment scaling on Float64 CPU models using the
standard sparse KKT layout and `nlp_scaling=false`. Lyapunov sweeps eliminate
the moment increments at O(nx³) per stage. The inner solver uses a
block-tridiagonal factorization. Other CPU configurations use MUMPS.
See [The structured solver](@ref).

The experimental `method=:reduced_kkt` works on Float64 CPU models.
A single midpoint grid can carry the initial guess from Det through SOOC
to SOFFC. Each solve can also start independently.

```julia
method = :reduced_kkt
initial = solve(det; method)
openloop = solve(sooc; method, guess=initial)
s = solve(soffc; method, guess=openloop, tol=1e-8)
x, u = states(s), controls(s)
P = psdstates_cov(s)
L, Σ = feedback_gain_cov(s)
```

The table lists the default curvature model and the available signals.
All three problem types support fixed and free final time in these formulations.

| Problem | Default Hessian | Stored signals | Meaning of P |
|---|---|---|---|
| Det | `:exact` | `x, u` | Absent |
| SOOC | `:exact` | `x, u, P` | State covariance |
| SOFFC cost-to-go | `:approx` | `x, u, P, S, Σ, L` | Estimation-error covariance |

The solver optimizes a nominal trajectory with `data.N` state nodes and
`data.N - 1` midpoint controls. A descriptor model can add drift variables.
The solver computes the moments internally and uses
[adjoints for the gradient](@ref "How the adjoints give the gradient").
Leave `nlp_scaling=false`. Moment guesses and `autoscale` have no effect
on eliminated variables.

For example, with 34 states, each symmetric moment matrix has 595
independent entries. Storing both `P` and `S` as variables would add
1,190 entries per stage. Over 130 intervals that is 154,700 entries.
Reduced cost-to-go keeps the same outer problem dimensions as Det.
The Riccati and adjoint sweeps still take time and memory, and their
cost grows with the number of moment substeps.

For free time, set `T`, `Tmin` and `Tmax` on `ProblemData`. A solution
passed as `guess` also seeds the clock. Read `final_time(s)` and `times(s)`
for the optimized duration and physical grid.

#### Sampling at the nominal state nodes

For plots and tables, `nominal_grid(s)` evaluates the controls and gains
at the state nodes. The moments already include these nodes. Time is the
last dimension, symmetric matrices are packed and absent signals are `nothing`.

```julia
grid = nominal_grid(s)
@assert grid.t == times(s)
@assert grid.x == s.x && grid.P == s.P
@assert size(grid.u, 2) == length(grid.t)
```

The original `s.u` retains the optimized midpoint samples for warm starts.

#### Using the stored grids for simulation

Use `s.nlp` to evaluate a reduced solution at physical times from zero
through `s.tf`. Symmetric matrices are packed in `.values` and returned
as full matrices when evaluated.

```julia
tx, X = s.nlp.x.t, s.nlp.x.values
tu, U = s.nlp.u.t, s.nlp.u.values
tm, P = s.nlp.P.t, s.nlp.P.values
@assert tm[s.nlp.nodes] == tx

t = 0.37 * s.tf
x, u, gain = s.nlp.x(t), s.nlp.u(t), s.nlp.L(t)
state_covariance = s.nlp.P(t) + s.nlp.Σ(t)
# Given an estimate xhat at t, apply u - gain * (xhat - x).
```

| Signal | Sampling and interpolation |
|---|---|
| `s.nlp.x` | Linear between nominal state nodes |
| `s.nlp.u` | Linear between nominal midpoints with bounded endpoint extrapolation |
| `s.nlp.P`, `s.nlp.Σ` | Linear between moment nodes, including both endpoints |
| `s.nlp.S` | Same grid as P for cost-to-go and eliminated feedback. Absent for explicit gains. |
| `s.nlp.L` | Linear between one-sided Riccati gains, including eliminated midpoint samples. Explicit gains are held over each interval. |

Repeated gain times mark a jump. `s.nlp.L(t)` selects the right limit at
a shared boundary and the left limit at final time. Both access methods
preserve their own data after `resolve!`. Full KKT solutions have
`s.nlp === nothing` and do not support `nominal_grid`.

Check `s.status` before using a trajectory. If a failed reduced solve cannot
propagate moments at its final iterate, `s.x` and `s.u` still contain that
iterate. The moment and gain arrays are empty and their signals are
`nothing`. An invalid final time also leaves `s.nlp` unavailable.

#### Choosing feedback for reduced covariance

Reduced `:covariance` supports fixed and free final time. Both gain policies support
noise orders zero and one and require `hessian=:approx`. At order zero,
request `formulation=:covariance` explicitly. At order one it is automatic.

```julia
cov = SOFFCProblem(data, f_rhs, G_rhs, g, H, l, phi; mass_matrix=M, noise_order=1)
varying = solve(cov; method=:reduced_kkt, guess=s)
held = solve(cov; method=:reduced_kkt, gain_policy=:explicit, guess=s)
```

| Gain policy | Use it for | Moment computation | Automatic linear solver |
|---|---|---|---|
| `:eliminated` (default) | Unconstrained feedback varying within each interval | Riccati sweeps and recovery of Σ, with an inner iteration at order one | `:blocktridiag` |
| `:explicit` | One held gain per interval, optionally bounded | Forward P and Σ, coupled at order one | `:mumps` |

Choose the policy based on how you will apply feedback. If the controller
holds one gain for a whole interval, keep `:explicit` even without bounds.
If the gain can vary within an interval and has no bounds, `:eliminated`
removes `nu * nx * (N-1)` variables from the outer optimization. Full KKT
keeps explicit gains in the covariance formulation.

An existing engine retains its gain policy. When supplying gain bounds or
a gain guess, create the reduced engine with `gain_policy=:explicit`.

**Explicit gains.** Pass a covariance solution or `L_guess` of size
`(nu,nx,N-1)`. Bounds `L_lb` and `L_ub` have size `(nu,nx)`. Without a gain
guess, the solver samples a Riccati solution at the control midpoints.
Order one adds a correction from the process covariance adjoint.

**Eliminated gains.** Start from a converged cost-to-go solution.
At order one, even an objective evaluation needs the
[inner iteration](@ref "Eliminating unconstrained feedback").
`varying.L` contains midpoint samples. Use `varying.nlp.L(t)` for simulation
to preserve the variation used in the objective and covariance.
For either policy, `feedback_gain_cov` returns the gains and the estimate
covariance. The latter starts at zero.

When a transferred reduced solution satisfies the new nominal constraints
within `sqrt(tol)`, the solver uses a small bound push and barrier.
Explicit feedback also sets `max_soc=0`, `obj_max_inc=-1` and `delta=1e-4`
to limit objective jumps. Explicit options take precedence. Set
`warm_start=false` to disable this treatment. The KKT tolerance stays unchanged.

#### Choosing the reduced Hessian

Both options use the same gradient. Det always uses the exact nominal
Lagrangian Hessian. For stochastic problems the choice concerns how to
account for curvature across intervals.

- **`:approx`** adds [local stochastic curvature](@ref "Reduced midpoint control curvature")
  and positive SR1 updates to the nominal Hessian. The history holds six
  updates by default. Use `memory=0` to retain only the nominal and local terms.
- **`:exact`** differentiates the moment and adjoint recursions for
  [Hessian–vector products](@ref "Exact reduced Hessian products").
  Projected conjugate gradients use the sparse local KKT factorization
  as a preconditioner. This option is experimental for cost-to-go SOFFC.

```julia
open_approx = solve(sooc; method=:reduced_kkt, hessian=:approx)
feedback_exact = solve(soffc; method=:reduced_kkt, hessian=:exact)  # cost-to-go
```

Compare wall time and seconds per iteration alongside the iteration count.
The Krylov solve can fall back to the local KKT step on nonpositive
curvature or after 60 iterations. A numerical failure in the local
derivative triggers nominal and local stochastic curvature for that evaluation.

#### Moment integration and threading

The [subdivision rule](@ref "Substeps and free time") keeps the moment
grid fixed during each solve. With `substeps=:auto`, `resolve!` checks the
grid again on the restart trajectory when parameters, the initial state or
the initial covariance change. This preserves the nominal mesh and the
MadNLP solver. Grid selection is setup work and is excluded from `s.time`.
To compare methods on identical substeps, pass the same vector of counts
to both solves.

Convergence of the optimizer does not guarantee accurate moment integration.
For a refinement check, solve again with `substeps=2 .* diff(s.nlp.nodes)`
and compare both the cost and terminal covariance. The cost can be
sensitive to a fast filter transient in the first interval or a fast
regulator transient in the last, even if the terminal covariance barely
changes.

Use `linear_solver=:auto` for the reduced method. It selects `:blocktridiag`
except for explicit gains. The solver exploits stage-local variables for
fixed-time lifted dynamics and retains neighboring couplings for endpoint
averaging and free time. Both factorizations can retry with a sparse
solver on bad pivots or excessive backward error. To compare with `:mumps`,
use the same grid and guess. `:sweeps` applies only to full KKT.

For timing, try `julia -t4` with `LinearAlgebra.BLAS.set_num_threads(1)`
to avoid nested parallelism. The solver leaves BLAS settings unchanged.
See [Reduced CPU callbacks](@ref) for when the sweeps run concurrently.

High-dimensional arm problems can fail to converge. Explicit gains reject
trials with indefinite P or Σ beyond roundoff. Strong multiplicative noise
can prevent the eliminated iteration from converging. Try `warm_start=false`
when a transfer substantially changes the stochastic cost. Always check
the solver status and `psd_report(s)`.

Use the same `method` with `Engine`, `build_solver` and `solve`.
Reuse `warm_state` only with matching method, formulation, gain policy,
dimensions and nominal grid. Use `guess=s` to transfer a trajectory across methods.
For parameter and boundary updates, see [Re-solving without rebuilding](@ref).

## Reading the answer

```julia
states(sol)             # nx x N      column 1 is x0
controls(sol)           # nu x (N-1)  stage t, midpoint for :reduced_kkt
psdstates_cov(sol)      # np x N      vech(P); column 1 is P0
psdstates_cost(sol)     # np x N      vech(S); column N is the terminal weight
psdstates_cov(sol, t)   # nx x nx     the covariance at node t, unpacked
final_time(sol)         # the horizon flown (solved for, if free)
times(sol)              # node times
psd_report(sol)         # (ok, cov = (ok, worst, at), cost = (ok, worst, at))
sol.objective, sol.status, sol.iter, sol.time
sol.stats               # MadNLP's own result, including the real multipliers
```

`P` and `S` come back in physical units whatever scaling was used. They are empty
`0×0` for kinds that do not carry them, so generic code can test `isempty` rather
than branch on the kind.

`sol.stats.multipliers` are the Lagrange multipliers; `S` is a value-function
matrix and a different object.

### Checking the grid

A loss of positive semidefiniteness in `psd_report(sol)` can signal an
under-resolved covariance or Riccati flow. To check accuracy even when the
solver converges and the PSD check passes, double the number of intervals
(`N_fine = 2N - 1`) and compare the objective and the trajectories of interest
at common times. For free-horizon problems, compare the final times too.
Choose the grid using the tolerances that matter for the application.

## Initial guesses

A good `(x, u)` with `P` and `S` left at their defaults is not a neutral start —
it is a bad one. The covariance rows are then violated by O(1) at every node.
`complete_guess` fills them by re-running the same implicit step the constraints
impose, so the guess *satisfies* those rows rather than sitting near them.

```julia
complete_guess(prob, x, u)      # states and controls, both as given
complete_guess(prob, u)         # controls only; the state is rolled forward from x0
complete_guess(prob, sol)       # from anything carrying .x and .u
complete_guess(prob, 5.0)       # every actuator at 5.0, state rolled out
```

It fills `P` by the filter Riccati and `S` by the backward control Riccati
(returning `(x, u, P, S)`); for `formulation = :covariance`, it also recovers
`L` and propagates `Σ` forward (returning `(x, u, P, Σ, L)`). For `:sooc` the
innovation term vanishes and the first degenerates to the Lyapunov equation.
For `:det` there is nothing to complete and the guess comes back untouched, so
one call site serves every kind.

Pass the result straight through:

```julia
sol_det   = solve(det_prob)
guess     = complete_guess(soffc_prob, states(sol_det), controls(sol_det))
sol_soffc = solve(soffc_prob; guess = guess)
```

Passing `guess = sol_det` directly would hand over `x` and `u` only — a
deterministic `Solution` has no `P` or `S` — which is the case above that is worse
than starting cold.

`project = true` projects each step onto the PSD cone.

### Warm-start a covariance problem from cost-to-go

For a fixed-horizon problem, solve the cost-to-go formulation first and pass
its `Solution` with status `:SOLVE_SUCCEEDED` to the matching covariance
problem. Both problems should use the same grid, model, parameters, and
initial conditions.

```julia
ref = solve(cost_to_go_prob; linear_solver = :sweeps)
sol = solve(covariance_prob; linear_solver = :sweeps,
    guess = ref, warm_start = true)
```

On the CPU with MadNLP's NLP scaling off and the default bound and equality
treatments, `solve` can also seed the covariance problem's multipliers. It
reuses the compatible cost-to-go multipliers and computes the covariance
adjoint along the starting trajectory. This works with either noise order.
Keep `ref` as the latest solve on its engine so its multipliers are available.

If the gain directions are weakly curved, `sweep_gain_regularization` adds a
diagonal shift to the scaled gain variables in the Newton system. The default
is zero, and MadNLP checks convergence against the original problem.

### Continuation: start from a neighbouring solution

On hard problems the interior-point path, not the linear solver, sets the time, and
it depends on the start: approaching a problem through an easier neighbour (a larger
noise, a weaker field) is often the fastest way to solve it. `solve_continuation`
chains such solves on one engine, so nothing is traced again:

```julia
g = complete_guess(prob, states(sol_det), controls(sol_det))
sols = solve_continuation(prob, :eta => deg2rad.([5.0, 0.05]); guess = g,
    linear_solver = :sweeps)
sol = last(sols)
```

The steps can also be a vector of NamedTuples of parameter values, or a function
building each problem (`solve_continuation(v -> make_problem(v), values)`). Only
problems that differ in declared parameters or the initial condition share an
engine: if `make_problem` returns maps that capture `v`, every value is another plant
and is traced on its own (once, then cached), so prefer `params` there. A solve
that does not converge stops the chain unless `on_failure = :continue`.

### A caveat

`complete_guess` solves the exact implicit-Euler moment step by Newton at each
stage; on a very stiff step where Newton does not converge, it falls back to a
substepped continuous-flow integration (emitting a warning), which can differ
from the single implicit-Euler step of size `h`. Check the residual at the guess
before trusting it — `residual!` on `build_model`'s start vector.

## Costs along the mean: `l_mean`, `phi_mean`

The running and terminal costs `l`, `phi` are expanded to second order. That gives
the weights `Q = ½∂²l/∂x²`, `R = ½∂²l/∂u²` and
`Qpsi = ½∂²phi/∂x²`, and the variance terms `tr(QP)` and `tr(Qpsi P_N)`. Set
`cross_terms=true` on `SOFFCProblem` to include `N = ½∂²l/∂x∂u`. The
feedback pays `tr((L'R L − N L − L'N') Σ)`, with `N = 0` by default (see
[the cross weight](formulation.md#The-cross-weight)). The theory behind the
expansion assumes `l` and `phi` quadratic in `(x, u)`, with `R ≻ 0`, `Q ⪰ 0`,
`Qpsi ⪰ 0` and, with a cross term, `Q − N R⁻¹ N' ⪰ 0`.

Anything outside that goes in `l_mean`/`phi_mean`, which are costed along the mean
only. That covers a non-convex penalty, and a cost you only want to apply to the
planned trajectory:

```julia
prob = SOFFCProblem(data, f_rhs, G_rhs, g, H, l, phi;
                    l_mean   = (x, u, t) -> 0.1 * cos(3x[1]),   # no weight, no variance
                    phi_mean = (x, t)    -> barrier(x))
```

They take the same signatures as `l` and `phi` (with a trailing `p` when parameters
are declared). For a `DetProblem` they simply add to `l` and `phi`.

`weights_report(sol)` checks the hypotheses along a solution, and `solve` warns
when they fail (`check_weights = false` turns that off). It checks the joint
weight when mixed curvature is enabled in either SOFFC formulation.

## Terminal conditions

The state bounds `x_lb` and `x_ub` apply to the mean at every node, including
the fixed initial state. Use `xf` or `xf_lb`/`xf_ub` to constrain the final mean.
To require a probability of landing inside a target, see
[State chance constraints](chance.md).

```julia
ProblemData(; ..., xf = [0.0, 0.7, NaN, 0.35])   # NaN ⇒ that component is free
```

It is a **bound**, not a constraint row, and that is the better of the two: a
variable with `lb == ub` is pinned by the solver from the first iterate, so every
intermediate trajectory already ends where it was told to. It costs no row, no
multiplier and no Jacobian nonzero.

The terminal box is intersected with the path box; a terminal value outside it is
an error at construction rather than `INFEASIBLE_PROBLEM_DETECTED` after a build.

`xf` and `xf_lb`/`xf_ub` are mutually exclusive.

## Free horizon

`Tmin < Tmax` makes the horizon a variable, bounded by `[Tmin, Tmax]` and started
at `T`. With `Tmin == Tmax` (the default) `tf` never appears and `T` is the
horizon.

```julia
data = ProblemData(; ..., T = 2.0, Tmin = 1.0, Tmax = 4.0)
sol  = solve(prob)
final_time(sol)      # what the solver chose
```

`tf` is carried per node and tied by an ordinary scheme row `tf_t − tf_{t−1} = 0`,
so the KKT stays block-tridiagonal and the launch stays uniform. A single scalar
read by every stage would have been a dense column instead.

## Parameters

Declaring scalar parameters lets **one symbolic trace serve a whole sweep**: a
parameter is symbolic in the generated kernels, so changing it is a number to
overwrite rather than a re-trace.

```julia
data = ProblemData(; ..., params = (sigma = 0.1, kstiff = 3.0))

f_rhs(x, u, t, p) = [x[2], (u[1] - p.kstiff * x[1]) / J]
l(x, u, t, p)     = 10 * x[1]^2 + p.sigma * u[1]^2
phi(x, t, p)      = 10 * x[1]^2

e    = Engine(prob)                       # traces once
sol1 = solve(prob; engine = e)
update_params!(e; sigma = 0.5)
sol2 = resolve!(e)                        # rebuilds nothing at all
params(e)                                 # (sigma = 0.5, kstiff = 3.0)
```

The declaration decides which arity your functions are called with — not
introspection, which cannot tell (`hasmethod` on a closure with `Any` arguments
answers yes to everything, and the trace passes `Num`, not `Float64`).

`update_params!` writes `e.par[]`, which is where BOTH the constraint kernels
and the objective read a live parameter from -- there is only the one channel in
practice, so one call reaches both without the two ever being able to disagree.

Parameter **values** are not part of the cache key — they are read at run time —
but parameter **names** are, because the functions are traced against a
`NamedTuple` built from them.

## Re-solving without rebuilding

For a result from `solve_chance`, call `solve_chance` again with the same
events and `guess=result.solution`. Its engine rejects `resolve!` because
the chance constraints require separate feasibility checks and updates.

`resolve!` runs MadNLP again on the same model, the same solver and the same KKT
structure. Each call resets the restoration and sweep statistics.

```julia
sol = solve(prob; engine = e)      # builds once
update_params!(e; sigma = 2.0)
sol2 = resolve!(e)                 # reuse the previous solution and multipliers
sol3 = resolve!(e; warm = false)   # skips that copy -- see the note below
```

With the default `warm_barrier=true` and a monotone barrier, a warm restart
after convergence measures the larger of the primal and dual errors `E` on
the updated problem. When `E < mu_init`, `:sweeps` with `sweep_mreg=:auto`
uses the smaller of `E` and the complementarity error. A change in the moment
equations can leave the bound slacks and multipliers well centred. This rule
keeps the barrier small in that case. The result is always clamped to
`[mu_min, mu_init]`. Use `warm_barrier=false` to restart with `mu_init`.

`resolve!` mutates the engine's cached starting vector (`meta.x0`) in place: a warm call overwrites it with
the solution it just found, and that overwrite persists.  So `warm = false`
does NOT mean "start over from the original guess" once ANY warm call has run --
it means "solve from whatever is currently in `x0`", which by then is the
previous solution too.  A true cold restart needs a fresh `x_guess=`/`u_guess=`/
etc. passed explicitly, or a new `Engine`.

To start a NEW solve (another session, another engine) as warmly as `resolve!` does,
save the state of a converged solve and pass it back:

```julia
ws = warm_state(sol)                         # point, multipliers, barrier, P/S scales
Serialization.serialize("arm.ws", ws)        # plain data
# ... later
sol = solve(prob; warm = Serialization.deserialize("arm.ws"), linear_solver = :sweeps)
```

The same problem then takes no iteration and a neighbouring one a few; for a state far
from the new problem the barrier restarts at MadNLP's own `mu_init`. The
horizon `N` must be the same, and the state's scales replace `autoscale`.

`update_boundary!(e; x0 = ..., P0 = ...)` changes the initial condition
without retracing the model. The starting trajectory still corresponds
to the previous condition. Supply a fresh guess if the two conditions
are far apart. Reduced KKT rechecks automatic moment subdivisions
on the next `resolve!`.

## Reusing a trace or an engine

A traced `NodeCode` depends only on the plant, the cost and the problem's shape,
so one trace can serve many horizons:

```julia
code = build_node_code(build(N = 11, T = 0.5))
e    = Engine(build(N = 501, T = 4.0); code = code)   # other N and T: fine
```

`Engine` checks the symbolic plant and costs, including the terminal weight,
along with the dimensions, fixed/free horizon layout and ordered parameter names.
The problem name, grid, boundary values, boxes and numerical parameter values
can change when reusing code from `build_node_code`.

`solve(prob; engine = e)` and `build_solver(prob; engine = e)` solve `prob` with the
engine's traced code and layout.  They refuse a `prob` that does not fit them; only
the initial condition `x0`/`P0` and the parameter values may differ, and those are
copied from `prob` into the engine first.  So `prob` is what gets solved: to solve
with values set by `update_boundary!`/`update_params!` instead, call `resolve!(e)`.

## Scaling

This section applies to `method=:full_kkt`. The reduced method accepts
`autoscale` for compatibility and has no explicit moment variables to scale.

`P` and `S` are second moments and nothing makes them O(1). `S` typically starts
at `vech(Qf) ~ 1e4` and `P` at `vech(P0) ~ 1e-5`. With the PSD diagonal bound in
place, a bound multiplier starting at 1 against `mu = 0.1` means the first
iterations go into repairing an artefact of magnitude.

```julia
solve(prob; autoscale = true)      # both blocks
solve(prob; autoscale = :P)        # or :S
autoscale!(e; target = :both)      # by hand, on an engine
set_scales!(e; sP = ..., sS = ...) # explicit factors
scales_P(e), scales_S(e)           # what is in force
```

Per state component, `S` is scaled from the terminal weight and `P` from `P0`,
each rounded to a power of two. A fresh engine starts with unit scales.
The default `autoscale=:auto` scales both blocks when `linear_solver=:auto`
selects sweeps. Non-unit engine scales and explicit block settings take
precedence. If you specify the solver yourself, pass `autoscale=true` to
request scaling. Use `autoscale=false` to keep the current scales. A saved
warm state always restores its own scales.

Changing a scale with `set_scales!` or `autoscale!` invalidates the solver
because its starting point and gain bounds use the old units. Rebuild with
`solve(prob; engine=e, autoscale=false)` to retain the new scales and reuse
the traced code. For `:sweeps`, supply each scale as `pack_vech(d * d')` for
a positive vector `d`. With other positive factors, `:auto` uses MUMPS.

When a `guess` is passed, `build_solver` widens the boundary-only scale by the
envelope of that guess's `P`/`S` trajectory automatically — `P0` and `Qf` pin the
scale at one end of the horizon, and `P` in particular grows away from it.

## Warm starting

```julia
solve(prob; guess = g, warm_start = true)
```

`warm_start = true` is a **claim**, not a hint: it sets
`bound_push = bound_fac = mu_init = 1e-8`, asserting the guess is already
essentially optimal, so the solver starts where the guess is rather than 1e-2
inside every bound. On a problem whose solution sits on its bounds that is the
difference between an initial primal infeasibility of 1e-8 and 5e-1.

The two move together or not at all: sitting 1e-8 from a bound while `mu = 1e-1`
is a point the barrier subproblem hates and pushes straight back off.

Use it when the guess comes from the same problem family (det → SOFFC, or a
previous solve at another parameter). From a guess that is *not* near-optimal it
costs iterations rather than saving them.

`nothing` (the default) writes nothing and takes MadNLP's own defaults.

## Caching

Two tiers, both on by default.

**Disk** — the traced AST is serialised to `<name>_<kind>_<digest>.jls` in
`DEFAULT_CACHE_DIR`: `~/.cache/ContinuousTimeSOFFCExa` (`$XDG_CACHE_HOME` when set),
or `cache_dir`. Files are written to a temporary name and renamed, so parallel
runs never read a partial one.
This saves the symbolic trace, which is the expensive part of a cold build. One
line per build says whether it hit.

**Session** — the *compiled* `NodeCode` is kept for the life of the process, keyed
on the disk key plus `codegen`. The disk cache saves the trace; this saves the JIT,
which is larger. Re-running a script in the same session reuses the same object,
so both method caches hit.

```julia
solve(prob; use_cache = false)               # trace afresh, bypassing both tiers
solve(prob; cache_dir = "/somewhere/else")
clear_cache!()                               # everything
clear_cache!("arm")                          # one problem name (whole-name match)
```

The key covers the traced plant and cost, the dimensions, whether the horizon is
free, the parameter names, the source of every file that shapes the AST, and the
Julia and Symbolics versions that emitted it -- so upgrading either re-traces. It
does **not** cover `N`, `x0`, `P0` or the boxes — none of those is baked into the
generated code, which is why one trace serves many horizons.

## Diagnostics

```julia
check_derivatives(prob)     # generated J and H against ForwardDiff on the residual
gpu_readiness(e)            # are the kernel arguments admissible on a device
psd_report(sol)             # are P and S actually PSD
weights_report(sol)         # evaluate R, Q, Qpsi with the parameters saved in sol.params
```

`check_derivatives` checks the full KKT residual and objective against ForwardDiff.
It builds a full KKT engine by default and rejects a reduced engine. For reduced
KKT, compare the midpoint objective's directional derivative with a centered
difference, keeping the substep counts fixed. The reduced tests in
`test/test_reduced.jl` also check the exact Hessian action against differences
of gradients.
