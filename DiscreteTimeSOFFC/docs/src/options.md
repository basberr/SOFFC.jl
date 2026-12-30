# Model and solver options

## Dimensions and parameters

Pass ordinary named tuples to [`build_problem`](@ref). For example,
`dim = (; N=51, nx=2, nu=1, nw=1)` declares two states, one control and one
process noise source. Only `N`, `nx` and `nu` are required. The counts `nw`,
`ny` (observations) and `nξ` (uncertain parameters at the end of `x`) default
to zero. Callback sizes must match these counts.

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
The observation delay `δ` must also be finite and nonnegative.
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

## Time step of filter and position states (`filter_exact`, `semi_implicit`)

By default every row of the continuous-time drift is stepped by Euler–Maruyama,
`x_{t+1} = x_t + f dt + G √dt ω_t`. Two `build_problem` keywords step some rows
more accurately; both detect those rows automatically from the symbolic drift:

```julia
prob = build_problem(; dim, par, T=1.0, dynamics, costs, outputs,
    filter_exact=true, semi_implicit=true)
```

- **`filter_exact`**: first-order filter rows, linear in their own state with a
  parameter-only rate, `ẋᵢ = aᵢxᵢ + bᵢ(other states, u, t)` (e.g.
  `(u - e)/γ` or `(θ - z)/ρ`), take the exact exponential step with the inputs
  held over the step, `xᵢ⁺ = xᵢ + fᵢ(e^{aᵢdt} - 1)/aᵢ`. Velocities are excluded:
  a state that is the drift of a position row (`ẋⱼ = xᵢ`, as for `semi_implicit`
  below) keeps the Euler step, even with a linear damping such as
  `q̈ = (u - Bq̇ - Kq)/I`. The noise entering such a row gets
  its exact gain too, `Gᵢ√((e^{2aᵢdt} - 1)/(2aᵢ))` instead of `Gᵢ√dt`, so that
  the stationary variance of a stable noise-driven filter is exact for any `dt`.
  If a tunable rate reaches zero, the drift and noise factors take their
  continuous limits `dt` and `√dt`.
  This per-row gain makes the joint noise exact only when each noise column
  (column of `G`) entering a filter row enters no other row, e.g. a diagonal
  `G`. When a column is shared (two filters with different rates driven by the
  same noise, or a filter and a non-filter state), each row's variance is still
  exact, but their cross-covariance is approximate (overestimated); a warning
  names those rows at build time.
- **`semi_implicit`**: position rows `ẋᵢ = xⱼ` (the drift is exactly another
  state, the velocity) take the velocity already stepped, `xᵢ⁺ = xᵢ + xⱼ⁺dt`
  (symplectic Euler). For `M q̈ = -Kq - Bq̇` the explicit step lowers the
  effective damping to `B - K dt`; the semi-implicit step does not. The noise
  keeps `G√dt`.

The detected rows are reported at build time (`@info`). Both keywords are
ignored, with a warning, for mass-matrix dynamics. The changed step is that of
the model itself: the NLP, the LQG and `simulate!` all use it.

## Solver path (`helper_path`)

The dynamics and helper variables are wired into JuMP via one of two encodings:

```julia
soffc = build_soffc(prob, JuMPBackend(helper_path=:tracing))  # default
soffc = build_soffc(prob, JuMPBackend(helper_path=:oracle))   # mass-matrix dynamics
```

- **`:tracing`** (default) traces the dynamics and costs into JuMP expressions,
  differentiated by JuMP's AD; only the non-constant entries of `A`, `B`, `G`,
  `C`, `H` become per-step helper variables (constant, parameter- and `dt`-only
  entries are folded in). Smaller NLP, fewer helper variables, usually fewer
  IPOPT iterations on small explicit problems. Cannot represent dynamics whose
  right-hand side involves an `M(x)\rhs` solve (mass-matrix form).
- **`:oracle`** evaluates all residuals of a step with one compiled function
  (common-subexpression elimination across all its rows) inside an
  `MOI.VectorNonlinearOracle`: block-diagonal Jacobian / Hessian, exact by sparse
  forward-mode AD, nodes evaluated in parallel. Mandatory for mass-matrix
  dynamics. It lifts more helper variables than `:tracing` (constants are not
  folded), which can change the number of solver iterations.

If `prob.fun.has_massmatrix == true` (see below), `:oracle` is used regardless of
the requested value.

## Mass-matrix dynamics

When the user `dynamics` function returns a 3-tuple `(f, G, M)` instead of the
usual `(f, G)`, the third return is interpreted as the state-dependent mass
matrix `M(x)` of the implicit step

```math
M(x_t)\,(x_{t+1} - x_t) = f(x_t, u_t, t)\,\Delta t + G(x_t, u_t, t)\sqrt{\Delta t}\,\omega_t
```

This is the natural form for mechanical systems with an inertia matrix.
`build_problem` detects the 3-tuple form automatically and sets
`prob.fun.has_massmatrix = true`; no extra flag is needed. The mass-matrix path
requires `helper_path = :oracle` (auto-switched). Cartpole example:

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

`M(x)` must be square (`nx × nx`), **symbolically symmetric** (write mirrored entries
with identical expressions — the natural form for an inertia matrix; an asymmetric `M`
errors at build time), with a **symmetric positive-definite mass sub-block** at every
reachable `x`, and may depend on `x` and parameters only (not `u`, `t`, or `x̄`). Use
`blkdiag` to assemble a block-diagonal mass matrix when only part of the state carries
inertia. The oracle path evaluates `M(x)⁻¹(f_rhs, G_rhs)` and the linearised system
matrices with a single `M` evaluation + Cholesky factorisation of the mass sub-block per
call, avoiding any symbolic inversion.

## Multi-threading

The `:oracle` path evaluates the per-node residuals and derivatives in parallel
using chunk-based `Threads.@spawn` over the discretisation nodes. Launching
Julia with `julia -t N` (or setting `JULIA_NUM_THREADS`) gives a measurable
speed-up on this path; no code change is required.

## Probabilistic constraint tightening

Enable probabilistic bounds via the `chance_bounds` field of the backend:

```julia
solve!(soffc, JuMPBackend(soffc.backend; chance_bounds=true))   # or :state, :control
```

This tightens the state bounds by $\kappa$ (`prob.par.κ`) standard deviations
of the closed-loop state covariance $\Sigma_t + P^+_t$ and the control bounds
by $\kappa$ standard deviations of $L_t \Sigma_t L_t^\top$. Complete SOFFC
problem only (the bi-level approximation rejects it).

The default margin is `κ=1.645`. Set `κ` in `par` to override it.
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

The bi-level approximation enforces the same nominal limits in its inner SOOC solve.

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
For SOFFC, matrix bounds require the complete formulation. The bi-level
approximation (`λ` or `bilevel_approx=true`) rejects them.

## NLP solver

The NLP and linear solvers are fields of the backend given to `build_*(prob, backend)`
(default `JuMPBackend()`); `solve!(x, backend)` replaces it.
Solver options are `solve!` keywords with fixed defaults (`init`, `tol`, `max_iter`, `print_iter`, `warm_start`, `mu_adaptive`,
`nlp_scaling`, `hessian_approx`, `iterative`, `save_inifile`, and
`chol`, `autoscale`, `λ`, `fix_λ`, `bilevel_approx` where they apply). These
options are generic, translated for each solver; solver-specific settings
without a generic option go, verbatim, in the backend's `kwargs`, applied last
(e.g. `JuMPBackend(optim=:ipopt, kwargs=(; bound_relax_factor=1e-10))`).

`set_par!(soffc; η=0.5)` changes parameter values in place (then
`solve!(soffc; iterative=true)` re-solves from the previous solution). Integer
parameter values are stored as `Float64` (`Bool` flags are kept), so a parameter
first given as `k = 15` can later be set to `15.5`.

```julia
soffc = build_soffc(prob, JuMPBackend(optim=:ipopt))    # default
soffc = build_soffc(prob, JuMPBackend(optim=:madnlp, linear_solver=:ma97))
solve!(soffc, JuMPBackend(soffc.backend; optim=:uno); tol=1e-8)
```
