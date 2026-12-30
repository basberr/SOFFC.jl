# Model and solver options

## Dimensions and parameters

Pass ordinary named tuples to [`build_problem`](@ref). For example,
`dim = (; N=51, nx=2, nu=1, nw=1)` declares two states, one control and one
process noise source. Only `N`, `nx` and `nu` are required. The counts `nw`,
`ny` (observations) and `nξ` (uncertain parameters at the end of `x`) default
to zero. Callback sizes must match these counts.
Continuous-time collocation also accepts positive `Nmeshes` and `Nnodes`, defaulting to `N` and `1`.

`prob.dim` includes derived fields such as `ns`, `idx_ξ` and `nn`.
The observation noise dimension `nn` always equals `ny`.

Supply scalar parameters as `par = (; σ=0.1)`. For a model without user
parameters, omit `par` or pass `(;)` or `nothing`.

## Parameter-dependent settings

Pass arrays or functions of `p` for `x0`, `xf`, `P0` and state, endpoint
or control bounds. For example, the cartpole can have a tunable force limit.

```julia
prob = build_problem(; dim, dynamics, costs, outputs,
    par=(; par..., u_max=50.0), T=1.0, x0=zeros(dim.nx),
    u_min=p -> fill(-p.u_max, dim.nu), u_max=p -> fill(p.u_max, dim.nu))
set_par!(prob; u_max=40.0)
```

`set_par!` validates and recomputes these arrays for every formulation sharing
`prob`. JuMP rebuilds the model at the next solve if the resolved bounds,
endpoints, `P0`, `κ` or `ϵmin` change. The Cholesky floor `ϵmin` must be
positive and the margin factor `κ` nonnegative. Both must be finite.
For free time, supply a strictly positive `T_min`.
Arrays such as `prob.u_max` and `prob.P0` are read-only. Use `copy(prob.u_max)`
for an editable copy. To vary a limit between solves, use a function of `p` as above.

## Callback signatures

| Callback | Return value |
|---|---|
| `dynamics(x,u,t,p)` | Drift `f` alone for `nw=0`, otherwise `(f,G)` or `(f,G,M)` |
| `costs(x,u,t,p)` | Running and terminal costs `(ℓ,ϕ)` |
| `outputs(x,t,p)` | Observation and noise matrix `(g,H)` for SOFFC |

Use `p.T` for the horizon. Define a desired trajectory locally, for example
`target = t / p.T`. Each of the three callbacks above can take a final argument `x̄`,
the nominal mean state. When both forms exist, the longer signature takes
precedence. The following example penalises variance around the mean and
tracks a terminal target of 1.

```julia
function costs(x, u, t, p, x̄)
    return (x[1] - x̄[1])^2 + u[1]^2, (x[1] - 1)^2
end
```

## Cost function modes

Local derivatives hold `x̄` fixed. Thus `(x[1] - x̄[1])^2` evaluates to zero
at the mean and still contributes a unit weight to the variance.
To add terms evaluated only at the mean, return `(ℓ, ϕ, ℓ_mean, ϕ_mean)`.
The last two terms are excluded from the local cost Hessians. Terminal
terms must be independent of `u`. Use `cost_scale` in `build_problem` to
multiply the whole objective by a positive constant (default 1).

## Backend, solver and options

| Call | What it sets up |
|---|---|
| `build_problem(...)` | The model and compiled functions shared by all formulations. |
| `build_det`, `build_sooc` or `build_soffc` | The formulation and its backend. The default is [`JuMPBackend`](@ref). |
| [`solve!`](@ref) | The initial guess and solver options for this call. Passing a backend here also changes the stored backend. |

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
soffc = build_soffc(prob, backend)
opts  = (tol=1e-8, max_iter=500, print_iter=false, save_inifile=true)
solve!(soffc; init=0.0, opts...)
solve!(soffc, JuMPBackend(soffc.backend; optim=:ipopt); opts...)  # switch solver (kept in soffc.backend)
```

`iterative=true` re-solves the model already built, from the previous solution,
typically after a parameter change:

```julia
set_par!(soffc; η=0.5)
solve!(soffc; opts..., iterative=true)
```

Integer parameter values are stored as `Float64` (`Bool` flags are kept), so a
parameter first given as `k = 15` can later be set to `15.5`.

JuMP can update ordinary parameters in place. Changes to embedded bounds or initial data trigger a rebuild. For Exa, see [Using ExaBackend](@ref).

## Using ExaBackend

Load `ContinuousTimeSOFFCExa` to use ExaModels and MadNLP with the same
`prob` and callbacks as in [Getting started](getting_started.md).

```julia
using ContinuousTimeSOFFCExa

backend = ExaBackend(method=:reduced_kkt)
soffc = build_soffc(prob, backend)
solve!(soffc; init=deter.sol)
is_solved(soffc) || error("SOFFC solve failed")
soffc.exa_stats
```

You can also pass `backend` to `build_det` or `build_sooc`. To switch an
existing problem, call `solve!(soffc, backend)`. Use `solve!(soffc, JuMPBackend())`
to return to JuMP.

| Method | Time grid | Treatment of covariances |
|---|---|---|
| [`:full_kkt`](https://github.com/basberr/SOFFC.jl/blob/main/ContinuousTimeSOFFCExa/docs/src/backends.md) | Implicit Euler | The solver includes them as optimisation variables. |
| [`:reduced_kkt`](https://github.com/basberr/SOFFC.jl/blob/main/ContinuousTimeSOFFCExa/docs/src/reduced.md) | Implicit midpoint | The solver computes them along each trial trajectory. |

`ExaBackend()` defaults to full KKT. A new backend with chance constraints
defaults to reduced KKT. Both methods support fixed or free final time.
Supply a fixed `x0`. Exa pins unspecified initial components to the guess.
Initial boxes, matrix bounds, `chol=true` and callbacks taking `x̄` are unsupported.

Use `solve!(soffc; iterative=true)` after a parameter update to reuse a
compatible solver. See [`ExaBackend`](@ref) for the interface and the
[Exa guide for ContinuousTimeSOFFC](https://github.com/basberr/SOFFC.jl/blob/main/ContinuousTimeSOFFCExa/docs/src/bridge.md)
for option mapping, restart rules, midpoint controls and diagnostics.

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
`build_problem` detects the 3-tuple form automatically and sets
`prob.fun.has_massmatrix = true`; no extra flag is needed. The JuMP mass-matrix path
uses `helper_path = :oracle` automatically. Cartpole example:

```julia
function dynamics(x, u, t, p)
    (; mp, mc, l, g, σ) = p
    q, θ, q̇, θ̇ = x
    D = mc + mp * sin(θ)^2
    f = [q̇; θ̇; mp*sin(θ)*(l*θ̇^2 + g*cos(θ)) + u[1];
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
only (not `u`, `t`, or `x̄`). Use `blkdiag` to assemble a block-diagonal mass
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
prob = build_problem(; dim, par, dynamics, costs, outputs, T=2.0, T_min=1.0, T_max=5.0)
```

## Choosing chance bounds

| Backend | Disabled | Enabled | Bounds covered |
|---|---|---|---|
| Exa | `nothing` | Probability in `(0.5, 1)` for each state at each node | All states `x` |
| JuMP | `false` | `:state`, `:control` or `true` for both, with margin factor `prob.par.κ` | States and controls |

## State chance constraints with Exa

This SOFFC example requires at least one finite state bound, as in
[Getting started](getting_started.md). The probability applies to each
bounded state at each node. Two finite limits share the failure probability
equally between the tails.

```julia
backend = ExaBackend(chance_bounds=0.95)
solve!(soffc, backend; init=deter.sol)
is_solved(soffc) || error("Chance solve stopped with $(soffc.chance.status)")
soffc.chance.violation
```

The probability applies pointwise under a Gaussian approximation. Terminal
`xf_min` and `xf_max` still constrain the mean. For path inequalities or a
joint terminal target, see [state chance constraints](https://github.com/basberr/SOFFC.jl/blob/main/ContinuousTimeSOFFCExa/docs/src/chance.md).
Chance solves rebuild the events on each call, including iterative solves.

## Probabilistic constraint tightening with JuMP

The default margin is `κ=1.645`. Set `κ=2.0` in `par` to
tighten each selected bound by two standard deviations of the closed-loop
state or control.

```julia
solve!(soffc, JuMPBackend(chance_bounds=true))   # or :state, :control
```

Changing `κ` with `set_par!` takes effect at the next solve.

## Nonlinear path and terminal constraints

Use `path(x,t,p)` at every state node, including both endpoints, and
`terminal(x,t,p)` only at the final node. You can supply either or both to
[`build_problem`](@ref). For example, keep a planar position outside an
obstacle and finish within a disk centered at `(1, 0)`.

```julia
path(x, t, p) = (x[1] - 0.5)^2 + (x[2] - 0.1)^2
terminal(x, t, p) = (x[1] - 1)^2 + x[2]^2

prob = build_problem(;
    dim = (; N=21, nx=2, nu=2), T=1.0, x0=zeros(2),
    par = (; clearance=0.05, radius=0.1),
    dynamics = (x,u,t,p) -> u,
    costs = (x,u,t,p) -> (sum(abs2, u), 0.0),
    path,     path_min = p -> p.clearance^2,
    terminal, term_max = p -> p.radius^2,
)
```

| Callback | Lower limit | Upper limit |
|---|---|---|
| `path` | `path_min` | `path_max` |
| `terminal` | `term_min` | `term_max` |

Return a smooth scalar or a fixed-length vector. Each limit can be a matching
value or a function of `p`. Omit one side or use `-Inf` and `Inf` for individual
unbounded sides. Every component needs a finite limit. Equal limits impose an
equality. For a point target use coordinate equalities, since squared distance
has zero gradient at the target.

The three arguments are the full state, physical time and parameters.
Both Det and the stochastic formulations enforce the limits on the nominal
trajectory. They give no guarantee between nodes or for individual noisy
trajectories. `chance_bounds` does not tighten these rows.

With JuMP, collocation includes the interior points and mesh boundaries.
For free time, put moving limits inside the callback, for example
`terminal(x,t,p) = x[1] - p.speed*t` with `term_min=0.0`. At the final
node `t = p.T`. ExaBackend rejects these callbacks.

## Initial and terminal state constraints

Pass `x0=zeros(dim.nx)` to fix the initial mean or use `x0_min` and
`x0_max` for a box. The corresponding terminal keywords are `xf`, `xf_min`
and `xf_max`. A `NaN` entry in `x0` or `xf` leaves that component free.

For diagnostics, JuMP accepts symmetric `nx × nx` matrices `P_min` and
`P_max` in `build_sooc` and `build_soffc`. Feedback also accepts `S_min`,
`S_max`, `Σ_min` and `Σ_max`. These are entrywise bounds in physical units.
A finite bound on `Σ` activates propagation of the estimate covariance.
Upper bounds on diagonal entries must be nonnegative. With `chol=true`,
the limits still apply to the reconstructed matrices in physical units.

## JuMP solver selection

```julia
JuMPBackend(optim=:ipopt)    # default
JuMPBackend(optim=:madnlp)
JuMPBackend(optim=:uno)
JuMPBackend(optim=:madnlp, linear_solver=:ma97)   # HSL: `import MadNLPHSL` (Ipopt: a licensed HSL_jll in the environment)
```

## Feedback-gain inverses

With `JuMPBackend`, the gains `L = R⁻¹B'S` and `K = PC'(HHᵀ)⁻¹` are expressions
in the NLP. When `R` (resp. `HHᵀ`) depends only on parameters, its inverse is formed
symbolically once; when it depends on the state, control or time, its inverse is
lifted in the NLP as a symmetric `nu×nu` (resp. `ny×ny`) block per node, stored as
vech in `Ri` (resp. `HHi`) and tied by `R·Ri + Ri·R = 2I` (resp. `HHᵀ·HHi + HHi·HHᵀ = 2I`).
This is automatic.

## Time discretization (`discretization`)

`JuMPBackend` supports the following discretizations.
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

Changing the discretization in `solve!` interpolates the current solution
or initial guess onto the new grid.

```julia
soffc = build_soffc(prob, JuMPBackend(discretization=:gaussradau))
solve!(soffc)
solve!(soffc, JuMPBackend(soffc.backend; discretization=:euler_implicit))   # re-grid + solve
```

## LQG sub-problem solver

The LQG completing an initial guess (gains $L, K$ and $P, S, \Sigma$) is solved
by scheme-exact discrete Riccati/Lyapunov equations on the NLP nodes, matching the
`discretization` (Newton-Sylvester solver), and falls back to the continuous
Riccati ODEs (`Rodas5P`) if they fail. `solve!(lqg; lqg_method=:ode)` forces the
ODE solver on a stand-alone `Lqg`.
