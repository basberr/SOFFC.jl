# Model and solver options

## Parameter-dependent settings

When a bound depends on a parameter, pass a function as `set`. For example,
to make the cart force limit in [Getting started](getting_started.md) depend
on `par.u_max`, use the same model functions with the following settings.

```julia
par = merge(par, (u_max=50.0,))

function build_settings(dim, par)
    umax = fill(par.u_max, dim.nu)
    return Settings(
        umin = -umax, umax = umax,
        smin = [-10.0, -2π, -50.0, -50.0],
        smax = [ 10.0,  2π,  50.0,  50.0],
        Q    = diagm([0.0, 6.0, 0.3, 0.3]),
        Qf   = diagm([0.0, 6.0, 0.3, 0.3]),
        R    = [0.5;;],
        s0   = zeros(dim.ns),
        P0   = 1e-4 * eye(dim.ns),
        T    = 1.0,
        ref  = (t, tf) -> [0.0, π, 0.0, 0.0],  # upright pole at rest
    )
end

prob = build_problem(; dim, par, set=build_settings, dynamics, costs, outputs)
```

[`build_problem`](@ref) calls `build_settings(dim, par)` once. Rebuild the
problem to recompute the bounds after changing `u_max` with `set_par!`.

## Cost function modes

`Q`, `Qf`, `R` are always computed automatically as second derivatives of
$\ell$ and $\phi$ when `build_problem` compiles the cost function.

For a literal quadratic cost written directly in terms of `Q`, `Qf`, `R` from
`Settings` (the common case — see [Getting started](getting_started.md)), this reproduces
those matrices exactly, since the Hessian of a quadratic form is constant.
Degenerate cost matrices are supported: `Qf = 0` (no terminal state penalty)
and `Q = 0` (running cost driven only by `R`/nonlinear terms) both build and
solve normally.

For cost terms whose local curvature is a poor stand-in for the true
covariance sensitivity (barriers, saturating/robust penalties, obstacle
avoidance), have `costs` return a 4-tuple `(ℓ, ϕ, ℓ_mean, ϕ_mean)` instead of
a 2-tuple: `ℓ_mean`/`ϕ_mean` are added to the running/terminal cost evaluated
along the mean trajectory, exactly like `ℓ`/`ϕ`, but are excluded from the
`Q`/`Qf`/`R` derivation above — they shape the mean trajectory but never
enter the Riccati/feedback-gain machinery (with either backend, JuMP or Exa):

```julia
function costs(s, u, t, ξ, xᵣ; ocp)
    (; Q, Qf, R) = ocp.set
    x = s
    ℓ = u' * R * u + (x - xᵣ)' * Q  * (x - xᵣ)
    ϕ =              (x - xᵣ)' * Qf * (x - xᵣ)
    ℓ_mean = 10.0 * max(0.0, x[1] - 1.5)^4   # e.g. a soft barrier, mean-only
    ϕ_mean = 0.0
    return ℓ, ϕ, ℓ_mean, ϕ_mean
end
```

## Backend, solver and options

Three places, one role each:

| Where | What |
|-------|------|
| `build_problem(; dim, par, set, dynamics, costs, outputs)` | Compile the model for reuse across formulations and backends. |
| `build_det` / `build_sooc` / `build_soffc(prob, backend; ...)` | **what** is solved (`problem_name`) and **how**: the backend, `JuMPBackend(; optim, linear_solver, helper_path, discretization, chance_bounds, kwargs)` (default) or `ExaBackend(; method, gain_policy, linear_solver, device, eval_on, eltype, formulation, noise_order, cross_terms, chance_bounds, chance_path, path_probability, chance_terminal, terminal_probability, kwargs)`. `solve!(x, backend)` can replace it |
| `solve!(x; kwargs...)` | per-call options: `init` (the initial guess: a control guess, a solution or `:file`), `tol`, `max_iter`, `print_iter`, `warm_start`, `mu_adaptive`, `nlp_scaling`, `hessian_approx`, `iterative`, `save_inifile`, and `chol`, `autoscale` for the stochastic problems |

The `solve!` options are generic: each backend translates them for its solver
(`mu_adaptive = true` is Ipopt's `mu_strategy = "adaptive"` and a MadNLP barrier
update). Solver-specific settings without a generic option go, verbatim, in the
backend's `kwargs`, applied last:

```julia
backend = JuMPBackend(optim=:ipopt, kwargs=(; bound_relax_factor=1e-10, max_cpu_time=600.0))
```

`solve!` options have fixed defaults on every call (nothing is remembered), so
reuse them with a NamedTuple:

```julia
backend = JuMPBackend(optim=:madnlp, linear_solver=:ma97)
soffc_prob = build_soffc(prob, backend)
opts  = (tol=1e-8, max_iter=500, print_iter=false, save_inifile=true)
solve!(soffc_prob; init=0.0, opts...)
solve!(soffc_prob, JuMPBackend(soffc_prob.backend; optim=:ipopt); opts...)  # switch solver (kept in soffc_prob.backend)
```

`iterative=true` re-solves the model already built, from the previous solution,
typically after a parameter change:

```julia
set_par!(soffc_prob; η=0.5)
solve!(soffc_prob; opts..., iterative=true)
```

Integer parameter values are stored as `Float64` (`Bool` flags are kept), so a
parameter first given as `k = 15` can later be set to `15.5`.

With `JuMPBackend` the JuMP model is updated in place. Exa chance solves
reuse the previous trajectory and rebuild the events with the current parameters.
For ordinary `ExaBackend` solves the cached Exa engine (`soffc_prob.engine`) is re-solved by `resolve!`: parameter values
and the initial condition (`s0`, `μ`, `P0`, `Σ`) are overwritten, nothing is
re-traced. Changes to dimensions, horizon `T`, bounds, backend or solver options
(`tol`, `max_iter`, `print_iter`, `mu_adaptive`, `warm_start`) trigger a rebuild.
Changing `autoscale` or `nlp_scaling` also triggers a rebuild for full KKT only.

## Solver path (`helper_path`)

The dynamics and helper variables are wired into JuMP via one of two encodings,
chosen by the backend:

```julia
JuMPBackend(helper_path=:tracing)  # default — explicit dynamics
JuMPBackend(helper_path=:oracle)   # used automatically for mass-matrix dynamics
```

- **`:tracing`** (default) traces the dynamics and costs into JuMP expressions,
  differentiated by JuMP's AD; only the non-constant entries of `A`, `B`, `G`,
  `C`, `H` become per-node helper variables (constant and parameter-only
  entries are folded in). Smaller NLP, fewer helper variables, usually fewer
  IPOPT iterations on small explicit problems. Cannot represent dynamics whose
  right-hand side involves an `M(x)\rhs` solve (mass-matrix form).
- **`:oracle`** evaluates all residuals of a node with one compiled function
  (common-subexpression elimination across all its rows) inside an
  `MOI.VectorNonlinearOracle`: block-diagonal Jacobian / Hessian (arrowhead with
  the extra `T`-column in free-time mode), exact by sparse forward-mode AD, nodes
  evaluated in parallel. Mandatory for mass-matrix dynamics. It lifts more helper
  variables than `:tracing` (constants are not folded), which can change the
  number of solver iterations.

If `prob.fun.has_massmatrix == true` (see below), `:oracle` is used regardless of the
requested value.

## Mass-matrix dynamics

When the user `dynamics` function returns a 3-tuple `(f_rhs, G_rhs, M)` instead
of the usual `(f, G)`, the third return is interpreted as the state-dependent
mass matrix `M(x)` of the implicit SDE

```math
M(x)\,dx = f_{\text{rhs}}(x, u, t)\,dt + G_{\text{rhs}}(x, u, t)\,dw
```

This is the natural form for mechanical systems with an inertia matrix.
`build_funcs` detects the 3-tuple form automatically and sets
`prob.fun.has_massmatrix = true`; no extra flag is needed. The JuMP mass-matrix path
uses `helper_path = :oracle` automatically. Cartpole example:

```julia
function dynamics(s, u, _, _, _; ocp)
    (; mp, mc, l, g, σ) = ocp.par
    _, θ, ẋ, θ̇ = s
    D = mc + mp * sin(θ)^2
    f = [ẋ; θ̇; mp*sin(θ)*(l*θ̇^2 + g*cos(θ)) + u[1];
              -mp*l*θ̇^2*cos(θ)*sin(θ) - (mc + mp)*g*sin(θ) - u[1]*cos(θ)]
    G = [0 0 0 0;  0 0 0 0;  D 0 σ*u[1] 0;  0 l*D 0 -σ*u[1]*cos(θ)]
    M = [1 0 0 0;  0 1 0 0;  0 0 D 0;  0 0 0 l*D]
    return f, G, M   # third return → mass-matrix form
end
```

`M(x)` must be square (`nx × nx`), **symbolically symmetric** (write mirrored
entries with identical expressions — the natural form for an inertia matrix;
an asymmetric `M` errors at build time), with a **symmetric positive-definite
mass sub-block** at every reachable `x`, and may depend on `x` and parameters
only (not `u`, `t`, or `xᵣ`). Use `blkdiag` to assemble a block-diagonal mass
matrix when only part of the state carries inertia. The oracle path evaluates
$M(x)^{-1}\bigl(f_{\text{rhs}}, G_{\text{rhs}}\bigr)$ and the linearised
system matrices with a single `M` evaluation + Cholesky factorisation of the
mass sub-block per call, avoiding any symbolic inversion.

## Multi-threading

The `:oracle` path evaluates the per-node residuals and derivatives in parallel
using chunk-based `Threads.@spawn` over the discretisation nodes. Launching
Julia with `julia -t N` (or setting `JULIA_NUM_THREADS`) gives a measurable
speed-up on this path; no code change is required.

## Free time horizon

```julia
set = Settings(T=2.0, Tmin=1.0, Tmax=5.0)
```

## Choosing chance bounds

| Backend | Disabled | Enabled | Bounds covered |
|---|---|---|---|
| Exa | `nothing` | Probability in `(0.5, 1)` for each state at each node | Physical states and uncertain parameters `ξ` |
| JuMP | `false` | `:state`, `:control` or `true` for both, with margin factor `ocp.par.κ` | Physical states and controls |

Exa computes the Gaussian margin from the requested probability. It splits
the failure probability equally between two finite limits. For a physical
actuator limit, apply `saturation` in the dynamics and in the simulation.

## State chance constraints with Exa

For SOFFC with fixed or free final time, choose any combination of state bounds, path inequalities
and a terminal target. The solver uses the observation model supplied to
`build_funcs`. Feedback acts on the estimated state. The probability calculation
uses the total state covariance $P + \Sigma$, including estimation error $P$.
The following call assumes a hand position map, a path inequality and a disk
with a known center and radius. With the umbrella package, import the region
types from `SOFFC.ContinuousTimeSOFFCExa`.

```julia
using ContinuousTimeSOFFCExa: InRegion, Disk

backend = ExaBackend(method=:reduced_kkt, noise_order=1,
    chance_bounds=0.95,
    chance_path=obstacle, path_probability=0.99,
    chance_terminal=InRegion((x, t) -> position(x), Disk(center, radius)),
    terminal_probability=0.95)
solve!(soffc_prob, backend; init=det_prob.sol)
is_solved(soffc_prob) || error("Chance solve stopped with $(soffc_prob.chance.status)")
```

- `chance_bounds` applies to each finite state box (`smin/smax`, `ξmin/ξmax`) at
  each node. Terminal
  `sfmin/sfmax` still constrain the mean.
- `obstacle(x,t)` returns one or more inequalities with feasible side `≤ 0`.
  `path_probability` can be a scalar or one probability per component. Bounds
  and paths include the fixed initial distribution and the final node.
- `position(x)` is your function mapping the state to two Cartesian coordinates.
  The wrapper `(x, t) -> position(x)` ignores time for a stationary target.
  One probability applies to the entire disk. Exa also provides `Rectangle` and scalar `Interval` targets.

Both maps receive the mean state `x = [s; ξ]` (plant state followed by
uncertain parameters) and physical time. They can accept a third
argument for the model parameters as a named tuple. With `Tmin < Tmax` in
`Settings`, this tuple includes `tf`, the trial duration. A moving target
can be expressed relative to its center at time `t`. Read `soffc_prob.sol.T` for
the optimized duration. Probabilities must lie in
`(0.5, 1)`. Path and terminal probabilities default to `0.99`. These Gaussian
approximations are pointwise. Check nonlinear events in closed-loop simulations.

Chance constraints select `:covariance` and support both `Float64` and `Float32`.
Both `ExaBackend(chance_bounds=0.95)` and the direct Exa call `solve_chance`
default to `:reduced_kkt` with `gain_policy=:eliminated`. The same default
applies to a new backend with a path or terminal event. Copying an existing
backend keeps its KKT method. Pass `method=:full_kkt` for implicit Euler.

With a direct linear solver, full KKT enforces the joint probability of a
bounded terminal interval, disk or rectangle as a single inequality in MadNLP.
Reduced KKT and full KKT with `linear_solver=:sweeps` update the terminal
probability multiplier between solves.

The inner and chance tolerances default to `1e-8` and `1e-6` for `Float64`,
and both default to `1e-4` for `Float32`. Set the inner tolerance with `solve!(soffc_prob; tol=1e-8)`. Pass chance
options through `ExaBackend`, for example `kwargs=(; chance_tol=1e-6, max_outer=150)`.
Check `is_solved(soffc_prob)` even if the last inner solve succeeded.

`soffc_prob.cost` excludes auxiliary penalties. Inspect `soffc_prob.chance` for
`violation`, `margins`, `multipliers` and `history`. For bounded targets,
`last(soffc_prob.chance.history).hit` gives the final probability. Each history entry
includes the inner solver time and seconds per iteration (`sec_per_iter`).
`iterative=true` restarts from the last trajectory and its duration.
For full KKT covariance solves, `init=previous_solution` also transfers the
estimation and estimate covariances and the feedback gains. Each chance
solve rebuilds its events and starts with fresh multipliers.

## Probabilistic constraint tightening with JuMP

Chance constraints tighten the state/control bounds by `κ` (`ocp.par.κ`) standard
deviations of the closed-loop state/control; they are a field of the JuMP backend:

```julia
solve!(soffc_prob, JuMPBackend(soffc_prob.backend; chance_bounds=true))   # or :state, :control
```

`κ` is read when the model is built: after `set_par!(soffc_prob; κ=3.0)`, call
`reset_model!(soffc_prob)` before the next `solve!`, otherwise the old margin is kept.

## Initial and terminal state constraints

```julia
set = Settings(s0=zeros(4))                            # fixed initial state
set = Settings(s0min=fill(-0.1, 4), s0max=fill(0.1, 4)) # initial bounds
set = Settings(sf=[0.0, π, 0.0, 0.0])                  # fixed terminal state
```

## NLP solver

```julia
JuMPBackend(optim=:ipopt)    # default
JuMPBackend(optim=:madnlp)
JuMPBackend(optim=:uno)
JuMPBackend(optim=:madnlp, linear_solver=:ma97)   # HSL: `import MadNLPHSL` (Ipopt: a licensed HSL_jll in the environment)
ExaBackend()                                      # ExaModels + MadNLP (`using ContinuousTimeSOFFCExa`)
ExaBackend(noise_order=1)                         # first-order noise selects covariance
ExaBackend(cross_terms=true)                       # include mixed state–control cost curvature
```

Without chance constraints, order zero defaults to `:cost_to_go`. Use `ExaBackend(formulation=:covariance)`
for order-zero covariance. Setting `noise_order=1` selects `:covariance` automatically,
including when copying a backend. Switching back to `noise_order=0` selects
`:cost_to_go` unless you request `:covariance` or keep chance constraints active. The constructor rejects
`noise_order=1` with `formulation=:cost_to_go`.

With the covariance formulation, the solve can be sensitive to the
initial trajectory, especially when observation noise depends on the state.
If no guess has been set, `solve!` draws a constant control at random within
each finite control interval. Use `solve!(soffc_prob; init=det_prob.sol)` to start from a
solved deterministic trajectory, or pass a known constant control vector as
`init`. For `noise_order=0`, a solved `:cost_to_go` problem with the same model
and parameters can also seed the covariance solve with
`solve!(soffc_prob; init=ctg.sol, warm_start=true)`.

## Solving and restarting with Exa

Both `solve!(cfg; init=previous.sol)` and the direct Exa call
`solve(prob; init=previous.sol)` accept a ContinuousTimeSOFFC solution when
both packages are loaded. Both also accept scalar controls, a vector of
one value per actuator, endpoint pairs `(u0, uf)` and `nu × N` node matrices.
Use `solve!(cfg; init=:file)` for the toolbox's saved trajectories.
The toolbox stores the result in `cfg.sol`. Direct Exa calls return the result.

All solvers default to `max_iter=500`. With chance constraints this limits
each inner solve. Use `max_outer` to control the number of outer iterations.

Check `is_solved(cfg)` before using the solution. `cfg.exa_stats` and
`ContinuousTimeSOFFCExa.solver_stats(cfg)` give the same diagnostics.
For chance constraints, `status` describes the outer solve, and `iter` and
`time` sum the inner iterations and solver seconds. `inner_status`,
`primal_feas` and `dual_feas` describe the last MadNLP solve. Check
`cfg.chance.violation` separately. The diagnostics are `nothing` before
the first solve and after switching to JuMP.

For both KKT methods, `solve!(cfg; iterative=true)` calls `resolve!` when
the cached solver is compatible. It starts from the previous primal solution
and keeps MadNLP's constraint and bound multipliers. This works with the
default `warm_start=false`. The separate `warm_start` option adjusts the
initial barrier and bound push. Changing it triggers a rebuild.

Parameter values and the initial distribution can change between calls.
Edits to bounds, including in-place changes to `cfg.ocp.set.umax` or gain
bounds, trigger a rebuild. The previous trajectory can still seed the new
solver. Chance solves rebuild their events on every call and reuse the
inner solver only within that call.

## Reduced KKT with Exa

Choose `ExaBackend(method=:reduced_kkt)` to use implicit midpoint.
Add `eltype=Float32` for single precision. The same backend selects the Hessian for each problem.

| Problem | What the solver optimizes | Hessian | Meaning of `P` |
|---|---|---|---|
| Det | Nominal trajectory cost | Exact Lagrangian Hessian | Absent |
| SOOC | Nominal cost plus the cost of state uncertainty under open-loop control | `:exact` by default, or `:approx` with SR1 | State covariance |
| SOFFC | Expected cost with feedback from the state estimate | `:approx` with SR1 by default, experimental `:exact` for cost-to-go | Estimation-error covariance |

Solve any of the three independently, or transfer the nominal trajectory
with `init`. For example, `solve!(sooc_prob; init=0.0)` starts SOOC directly.
The sequence below uses each solution to initialize the next problem.

```julia
using ContinuousTimeSOFFC, ContinuousTimeSOFFCExa

backend = ExaBackend(method=:reduced_kkt)
det_prob = build_det(prob, backend)
solve!(det_prob; init=0.0)

sooc_prob = build_sooc(prob, backend)
solve!(sooc_prob; init=det_prob.sol)
P_final = sooc_prob.sol.nlp.P(sooc_prob.sol.T)  # nx × nx state covariance

ctg = build_soffc(prob, backend)
solve!(ctg; init=sooc_prob.sol, tol=1e-8)

feedback = ExaBackend(backend; noise_order=1)
cov = build_soffc(prob, feedback)
solve!(cov; init=ctg.sol, tol=1e-8)
```

Det, SOOC and SOFFC cost-to-go support fixed and free final time.
With `linear_solver=:auto` all three use `:blocktridiag`. To compare with
MUMPS, use `ExaBackend(backend; linear_solver=:mumps)` on the same grid.
SOOC propagates `P` from the initial covariance and differentiates the
cost with one backward pass. It requires no covariance guess or gains.

Choose the Hessian through the backend's `kwargs` field. SOOC uses exact
Hessian–vector products from the first evaluation. SOFFC defaults to an
approximation with SR1 updates. The examples below override these defaults.

```julia
approx_sooc = ExaBackend(method=:reduced_kkt, kwargs=(; hessian=:approx))
exact_ctg = ExaBackend(method=:reduced_kkt, kwargs=(; hessian=:exact))
```

Exact products can reduce the iteration count while increasing the work
per iteration. They are experimental for cost-to-go SOFFC.

The reduced SOFFC covariance formulation supports fixed and free final time
at noise order zero or one. By default, `gain_policy=:eliminated`
recovers unconstrained, time-varying feedback with `:blocktridiag`.
Choose `gain_policy=:explicit` to hold one gain per interval, supply a gain
guess or impose gain bounds. This selects `:mumps` automatically. Extra
solver options such as `substeps` go in `ExaBackend(kwargs=(; substeps=counts))`,
where `counts` contains one positive integer per nominal interval.
This fixes the moment grid across solves. By default, reduced KKT checks
the subdivisions again when parameters or initial conditions change,
including on iterative solves. A saved warm start supplies the trajectory
and multipliers. The current backend chooses the subdivisions.

For ordinary Float64 CPU full KKT models without chance constraints, `ExaBackend()` selects sweeps
and automatic moment scaling for stochastic problems. If you choose
`linear_solver=:sweeps` explicitly, chance solves still scale moments automatically.
For other solves with explicit sweeps, pass `autoscale=true` to `solve!` to
scale moments. Reduced KKT eliminates the moments, so `autoscale` has no
effect. Leave `nlp_scaling=false`. The wrapper warns and disables NLP
scaling if requested for reduced KKT.

All three models retain the optimized controls in `sol.nlp.u.values`.
Passing a solution on the same grid via `init` preserves these midpoint
controls. Between explicit reduced covariance solves it also preserves the
held feedback gain on each interval. A supplied `L_guess` takes precedence.
The usual solution fields and `nominal_grid(sol)` give samples
at the N state nodes. Unavailable fields such as `grid.L` for SOOC are
`nothing`.

For reduced Det and SOOC, `compute_cost!` uses the native controls in
`sol.nlp.u.values` at the interval midpoints. SOOC also integrates the
covariance on every substep in `sol.nlp.P`, with one state weight per
nominal interval. Keep `sol.nlp` when saving a solution for recomputation.
The node table alone loses these samples.

With `save_inifile=true`, reduced solves without chance constraints also save a primal-dual restart
beside the trajectory. Set `ExaBackend(backend; kwargs=(; warm_state=false))`
to skip both reading and writing this extra file.

```julia
grid = nominal_grid(ctg.sol)
t = 0.37 * ctg.sol.T
nlp = ctg.sol.nlp
x, u, L = nlp.x(t), nlp.u(t), nlp.L(t)
P, S = nlp.P(t), nlp.S(t)
```

For explicit covariance, `grid.S` and `nlp.S` are `nothing` and the legacy
`sol.s` is zero. `simulate!` samples the stored x, u and L directly and
interpolates K from node values. It keeps the split-step implicit
Euler–Maruyama integrator for midpoint solutions. Use a sufficiently
small simulation step to resolve feedback changes, and check terminal
covariance as well as cost when refining the optimization grids.

## Feedback-gain inverses

With `JuMPBackend`, the gains `L = R⁻¹B'S` and `K = PC'(HHᵀ)⁻¹` are expressions
in the NLP. When `R` (resp. `HHᵀ`) depends only on parameters, its inverse is formed
symbolically once; when it depends on the state, control or time, its inverse is
lifted in the NLP as a symmetric `nu×nu` (resp. `ny×ny`) block per node, stored as
vech in `Ri` (resp. `HHi`) and tied by `R·Ri + Ri·R = 2I` (resp. `HHᵀ·HHi + HHi·HHᵀ = 2I`).
This is automatic.

With `ExaBackend(formulation=:covariance)`, full KKT optimizes the
feedback gains `L` as NLP variables. Reduced KKT recovers time-varying
gains internally by default. Choose `gain_policy=:explicit` for one gain
per interval or for gain bounds. Both methods compute the Kalman gain
`K` from the filter equations.

## Time discretization (`discretization`)

Multiple continuous-time discretization schemes are available:
- **`:euler_implicit`** (default): Implicit (backward) Euler scheme (L-stable, most robust and convergent scenario).
- **`:trapz`**: Trapezoidal collocation rule.
- **`:euler`**: Explicit Euler scheme.
- **`:gausslegendre`**: High-order orthogonal collocation at Gauss--Legendre quadrature nodes.
- **`:gaussradau`**: Orthogonal collocation at Gauss--Radau quadrature nodes (L-stable forward).
- **`:gaussradau_backward`**: Backward Gauss--Radau collocation (L-stable backward, ideal for stiff terminal cost-to-go $S$).

With orthogonal collocation, the controls at nodes that no collocation
equation uses ($t = 0$ for `:gaussradau`, $t = T$ for
`:gaussradau_backward`, every mesh boundary for `:gausslegendre`) do not
enter the dynamics; they are pinned to their nearest collocation node.

The discretization is a field of `JuMPBackend`. Exa selects `:implicit_midpoint`
for reduced KKT and `:euler_implicit` otherwise. A problem is built on the
grid of its backend. Solving
it with a backend of another discretization re-grids it, interpolating the current
solution (or guess):

```julia
soffc_prob = build_soffc(prob, JuMPBackend(discretization=:gaussradau))
solve!(soffc_prob)
solve!(soffc_prob, JuMPBackend(soffc_prob.backend; discretization=:euler_implicit))   # re-grid + solve
```

## LQG sub-problem solver

The LQG completing an initial guess (gains $L, K$ and $P, S, \Sigma$) is solved
by scheme-exact discrete Riccati/Lyapunov equations on the NLP nodes, matching the
`discretization` (Newton-Sylvester solver), and falls back to the continuous
Riccati ODEs (`Rodas5P`) if they fail. `solve!(lqg; lqg_method=:ode)` forces the
ODE solver on a stand-alone `Lqg`.
