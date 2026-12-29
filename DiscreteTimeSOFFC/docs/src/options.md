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

## Cost function

`Q`, `Qf`, `R` are always built as `0.5·Hessian(r·dt·ℓ, x)`, `0.5·Hessian(r·ϕ, x)`,
`0.5·Hessian(r·dt·ℓ, u)` from whatever `ℓ`/`ϕ` your `costs` function returns (where `r` is
`Settings.r`, default `1.0`) — there is no separate mode to select. Writing a literal
quadratic form in terms of `Settings.Q`/`Qf`/`R` yields `r·dt·Q`, `r·Qf`, `r·dt·R`
exactly, since the Hessian of a quadratic is constant; a
nonlinear `ℓ`/`ϕ` (e.g. a task-space cost composed with forward kinematics) is
differentiated exactly via the chain rule instead. See [`build_funcs`](@ref) for the
4-tuple `(ℓ, ϕ, ℓ_mean, ϕ_mean)` form when some cost terms should shape the mean
trajectory without entering this Hessian derivation.

Degenerate cost matrices are supported: `Qf = 0` (no terminal state penalty)
and `Q = 0` (running cost driven only by `R`/nonlinear terms) both build and
solve normally — the underlying symbolic-codegen path falls back gracefully
when a cost matrix has zero structural non-zeros.

## Time step of filter and position states (`filter_exact`, `semi_implicit`)

By default every row of the continuous-time drift is stepped by Euler–Maruyama,
`x_{t+1} = x_t + f dt + G √dt ω_t`. Two `build_funcs` keywords step some rows
more accurately; both detect those rows automatically from the symbolic drift:

```julia
prob = build_problem(; dim, par, set, dynamics, costs, outputs,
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
`build_funcs` detects the 3-tuple form automatically and sets
`prob.fun.has_massmatrix = true`; no extra flag is needed. The mass-matrix path
requires `helper_path = :oracle` (auto-switched). Cartpole example:

```julia
function dynamics(s, u, t, ξ, xᵣ; ocp)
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

`M(x)` must be square (`nx × nx`), **symbolically symmetric** (write mirrored entries
with identical expressions — the natural form for an inertia matrix; an asymmetric `M`
errors at build time), with a **symmetric positive-definite mass sub-block** at every
reachable `x`, and may depend on `x` and parameters only (not `u`, `t`, or `xᵣ`). Use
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

This tightens the state bounds by $\kappa$ (`ocp.par.κ`) standard deviations
of the closed-loop state covariance $\Sigma_t + P^+_t$ and the control bounds
by $\kappa$ standard deviations of $L_t \Sigma_t L_t^\top$. Complete SOFFC
problem only (the bi-level approximation rejects it).

The default margin is `κ=1.645`. Set `κ` in `Parameters(...)` to override it.
JuMP reads `κ` when it builds the model. After `set_par!(soffc; κ=3.0)`, call
`reset_model!(soffc)` before the next `solve!` to apply the new margin.

## Initial and terminal state constraints

```julia
set = Settings(s0=zeros(4))                            # fixed initial state
set = Settings(s0min=fill(-0.1, 4), s0max=fill(0.1, 4)) # initial bounds
set = Settings(sf=[0.0, π, 0.0, 0.0])                  # fixed terminal state
```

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
