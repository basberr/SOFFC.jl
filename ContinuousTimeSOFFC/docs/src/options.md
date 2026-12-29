# Model and solver options

## Parameter-dependent settings

If bounds depend on parameters, define a helper and call it before
[`build_problem`](@ref). For the [cartpole](getting_started.md), you can
derive the force limits from `par.u_max`.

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

set = build_settings(dim, par)
prob = build_problem(; dim, par, set, dynamics, costs, outputs)
```

These bounds are fixed at construction. To change them, update `par`,
call the helper again and rebuild the problem. [`set_par!`](@ref) updates
parameters used directly in callbacks.

## Callback signatures

Choose each callback independently. For tracking, append the reference
state `xᵣ` after `p` in dynamics, costs or both.

| Basic | Basic with reference | General |
| --- | --- | --- |
| `dynamics(x, u, t, p)` | `dynamics(x, u, t, p, xᵣ)` | `dynamics(s, u, t, ξ, xᵣ; ocp)` |
| `costs(x, u, t, p)` | `costs(x, u, t, p, xᵣ)` | `costs(s, u, t, ξ, xᵣ; ocp)` |
| `outputs(x, t, p)` | — | `outputs(s, t, ξ; ocp)` |

In the basic form, `p` is the current `ocp.par`. The augmented state
`x = [s; ξ]` contains the physical state followed by any uncertain parameters.
Use the general form to access `ocp.set` or receive `s` and `ξ` separately.
See [`build_funcs`](@ref) for the return values.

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

JuMP updates the model in place. For Exa, see [Using ExaBackend](@ref).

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
Supply a fixed initial state. Exa pins free `s0` components to the guess
and rejects initial boxes. It ignores `cmin` and `cmax` and does not
support `chol=true` or `xref_mean=true`.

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
`build_funcs` detects the 3-tuple form automatically and sets
`prob.fun.has_massmatrix = true`; no extra flag is needed. The JuMP mass-matrix path
uses `helper_path = :oracle` automatically. Cartpole example:

```julia
function dynamics(s, u, _, _, _; ocp)
    (; mp, mc, l, g, σ) = ocp.par
    q, θ, q̇, θ̇ = s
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
`sfmin` and `sfmax` still constrain the mean. For path inequalities or a
joint terminal target, see [state chance constraints](https://github.com/basberr/SOFFC.jl/blob/main/ContinuousTimeSOFFCExa/docs/src/chance.md).
Chance solves rebuild the events on each call, including iterative solves.

## Probabilistic constraint tightening with JuMP

Include `κ` in `Parameters(...)` when defining the problem. For example,
`κ=2.0` tightens each selected bound by two standard deviations of the
closed-loop state or control.

```julia
solve!(soffc, JuMPBackend(chance_bounds=true))   # or :state, :control
```

JuMP reads `κ` when it builds the model. After `set_par!(soffc; κ=3.0)`, call
`reset_model!(soffc)` before the next `solve!` to apply the new margin.

## Initial and terminal state constraints

```julia
set = Settings(s0=zeros(4))                            # fixed initial state
set = Settings(s0min=fill(-0.1, 4), s0max=fill(0.1, 4)) # initial bounds
set = Settings(sf=[0.0, π, 0.0, 0.0])                  # fixed terminal state
```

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
