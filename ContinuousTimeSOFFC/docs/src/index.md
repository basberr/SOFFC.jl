# ContinuousTimeSOFFC.jl

**Stochastic Optimal Feedforward-Feedback Control — continuous-time formulation**

This package finds approximate solutions to the stochastic optimal control problem

```math
dx_t = f(t,x_t,u_t)\,dt + G(t,x_t,u_t)\,dw_t, \qquad x_0 = \chi
```

```math
dy_t = g(t,x_t)\,dt + H(t,x_t)\,dv_t, \qquad y_0 = 0
```

```math
\mathbb{J}(u) = \mathbb{E}\!\left[\phi(x_T) + \int_0^{T} \ell(t,x_t,u_t)\,dt\right]
```

## Augmented state

The state vector ``x_t \in \mathbb{R}^{n_x}`` is an augmented quantity built from
two components:

```math
x_t = \begin{pmatrix} s_t \\ \xi \end{pmatrix}
```

- ``s_t \in \mathbb{R}^{n_s}`` is the **physical state** of the system (positions,
  velocities, filter states, …).  It evolves according to the dynamics ``f``.
- ``\xi \in \mathbb{R}^{n_\xi}`` is a vector of **external uncertainties** — random
  parameters that are drawn once at the beginning of each trial and remain constant
  throughout (e.g. muscle stiffness, limb inertia, model mismatch).  The solver
  treats them as additional state variables with trivial dynamics ``\dot\xi = 0``.

The initial physical state ``s_0`` is Gaussian with mean ``\bar{s}_0`` (set via
`s0` in `Settings`) and covariance ``P_0`` (set via `P0` in `Settings`).
The prior distribution of ``\xi`` is specified via `Settings(dim; μ=..., Σ=...)`,
where ``\mu`` and ``\Sigma`` are either fixed values or functions
`(par) -> value` of the tunable parameters (function-valued fields re-evaluate
automatically after `set_par!`, without rebuilding the model).  When
``n_\xi = 0`` the augmented state reduces to the physical state, ``x_t = s_t``.

## Cost formulation

The running cost ``\ell`` and terminal cost ``\phi`` are provided as arbitrary
functions ``\ell(t,x,u)`` and ``\phi(x)`` in the user-supplied `costs`
function. The matrices ``Q``, ``Q_\phi``, ``R`` used in the Riccati equations
are always computed automatically as second-order Hessians of ``\ell``/``\phi``:

```math
R(t) = \tfrac{1}{2}\frac{\partial^2 \ell}{\partial u^2}, \qquad
Q(t) = \tfrac{1}{2}\frac{\partial^2 \ell}{\partial x^2}, \qquad
Q_\phi = \tfrac{1}{2}\frac{\partial^2 \phi}{\partial x^2}
```

Symbolics.jl differentiates through however ``\ell``/``\phi`` are built via the
chain rule — including a cost expressed in a transformed (e.g. task) space,
such as ``\ell = \bigl(g(x) - x_r(t)\bigr)^\top Q\,\bigl(g(x) - x_r(t)\bigr)``
for a nonlinear map ``g`` (forward kinematics, say). The common case is a
literal quadratic form

```math
\ell(t,x,u) = (x - x_r(t))^\top Q\,(x - x_r(t)) + u^\top R\, u, \qquad
\phi(x)     = (x - x_r(T))^\top Q_f (x - x_r(T))
```

with ``Q``, ``Q_f``, ``R`` supplied directly via `Settings` and ``x_r(t)`` a
reference trajectory (the `ref` keyword in `Settings`, a function
`(t, T) -> Vector` of length ``n_x``; defaults to zero) — the Hessian of a
quadratic form is constant, so this reproduces the supplied ``Q``, ``Q_f``,
``R`` exactly.

### Scope of the stochastic approximation

The full cost ``\ell``/``\phi`` is evaluated along the mean trajectory, but
the stochastic part (the LQ gains and the covariance terms of the expected cost)
sees the cost only through the three blocks above, evaluated along the mean
trajectory. Two consequences:

- **Mixed state–control curvature is ignored.** A cross term such as
  ``x^\top N u`` contributes ``\partial^2\ell/\partial x\,\partial u \neq 0``,
  which is not part of ``Q``/``R``: it shapes the mean trajectory, but the
  gains and the covariance terms are those of the cost without it
  (`build_funcs` warns when it detects such a term). The underlying theory
  assumes a separable quadratic cost ``x^\top Q x + u^\top R u``; handling the
  cross term would need the corresponding extension of the Riccati equations.

### Deterministic-only terms (`ℓ_mean`, `ϕ_mean`)

Some cost terms are a poor fit for the Hessian-derived covariance-sensitivity
role above: sharp or non-smooth features (barriers, saturating/robust
penalties, obstacle avoidance) can have a local Hessian that badly
approximates `E[cost]` under dispersion, or that loses positive
semi-definiteness away from the target. For those, `costs` may return a
4-tuple `(ℓ, ϕ, ℓ_mean, ϕ_mean)`: the `_mean` terms are added to the
running/terminal cost evaluated along the mean trajectory only — exactly
like ``\ell``/``\phi`` themselves — but are excluded from the ``Q``/``Q_f``/``R``
derivation above, so they shape the mean trajectory without ever entering
the Riccati/feedback-gain machinery.

## Control structure

The controller is restricted to the affine feedback form

```math
u_t = \bar{u}(t) - L(t)\bigl(\hat{x}_t - \bar{x}(t)\bigr)
```

where ``\bar{u}(t)`` is an open-loop (feedforward) signal and
``\hat{x}_t`` is the output of a linearised Kalman filter:

```math
d\hat{x}_t = f(t,\hat{x}_t,u_t)\,dt + K(t)\bigl(dy_t - g(t,\hat{x}_t)\,dt\bigr),
\qquad \hat{x}_0 = \mathbb{E}[\chi]
```

## Approximation strategy

Through statistical linearisation, the original stochastic problem is
reduced to a deterministic NLP.  Find ``\bar{u}(\cdot)`` minimising

```math
\mathcal{J} = \phi(\bar{x}(T)) + \operatorname{tr}(Q_\phi P(T))
             + \int_0^T\!\Bigl[\ell(t,\bar{x}(t),\bar{u}(t))
             + \operatorname{tr}\!\bigl(QP + PC^\top(HH^\top)^{-1}CPS\bigr)\Bigr]dt
```

subject to the mean dynamics and two Riccati ODEs:

```math
\dot{\bar{x}} = f(t,\bar{x},\bar{u}), \qquad \bar{x}(0)=\mathbb{E}[\chi]
```

```math
-\dot{S} = A^\top S + SA - SBR^{-1}B^\top S + Q, \qquad S(T)=Q_\phi
```

```math
\dot{P} = AP + PA^\top - PC^\top(HH^\top)^{-1}CP + GG^\top, \qquad P(0)=\operatorname{cov}(\chi)
```

The Jacobians are linearised around the open-loop solution:

```math
A = \tfrac{\partial f}{\partial x},\quad B = \tfrac{\partial f}{\partial u},\quad
C = \tfrac{\partial g}{\partial x},\quad G = G(t,\bar{x},\bar{u}),\quad H = H(t,\bar{x})
```

Optimal gains:

```math
K(t) = P(t)C(t)^\top(H(t)H(t)^\top)^{-1}, \qquad
L(t) = R(t)^{-1}B(t)^\top S(t)
```

## Implementation

The package uses [Symbolics.jl](https://github.com/JuliaSymbolics/Symbolics.jl) to
derive all Jacobians automatically, and
[JuMP.jl](https://jump.dev) with **Ipopt**, **MadNLP**, or **Uno** as NLP back-ends.

The dynamics and per-step residuals can be assembled in two ways, selected by
the `helper_path` field of the backend, `JuMPBackend(helper_path=…)`, given to `build_det`/`build_sooc`/`build_soffc`:

- **`:tracing`** (default) — the dynamics and costs are traced into JuMP expressions.
  The non-constant entries of `A`, `B`, `G`, `C`, `H` are JuMP decision variables tied
  by per-node equalities to their compiled expressions; constant and parameter-only
  entries are folded in. All derivatives are produced by JuMP/MOI.
- **`:oracle`** — all residuals of a node are one compiled function (built by
  `build_funcs` with common-subexpression elimination, one per problem kind),
  bundled into an `MOI.VectorNonlinearOracle`: a block-diagonal Jacobian (arrowhead
  with the extra `T`-column in free-time mode) whose Jacobian and Hessian are exact,
  by sparse forward-mode AD of that function. The nodes are evaluated in parallel. Required for **mass-matrix** dynamics ``M(x)\,dx =
  f_{\text{rhs}}\,dt + G_{\text{rhs}}\,dw`` — this path is used automatically
  whenever the user `dynamics` function returns a 3-tuple
  ``(f_{\text{rhs}}, G_{\text{rhs}}, M)``.

An alternative backend, `ExaBackend()` (package `ContinuousTimeSOFFCExa`), models
the same problem with ExaModels and solves it with MadNLP; see [`ExaBackend`](@ref).

## Installation

From its folder of the [SOFFC.jl](https://github.com/basberr/SOFFC.jl) repository:

```julia
pkg> add https://github.com/basberr/SOFFC.jl:ContinuousTimeSOFFC
```

or the whole toolbox, `pkg> add https://github.com/basberr/SOFFC.jl` (Julia 1.13 or later), loaded as
`using SOFFC.ContinuousTime`. For `ExaBackend`, also add
`ContinuousTimeSOFFCExa` (`pkg> add https://github.com/basberr/SOFFC.jl:ContinuousTimeSOFFCExa`); `using SOFFC` loads it.

### HSL linear solvers

The default linear solver is **Mumps**.  To switch to HSL:

1. Follow the [Ipopt.jl HSL instructions](https://github.com/jump-dev/Ipopt.jl).
2. `import Pkg; Pkg.develop(path = "<your-path>/HSL_jll.jl")`
3. For MadNLP, also install `MadNLPHSL`.

```julia
import HSL_jll, MadNLPHSL
backend = JuMPBackend(optim=:ipopt, linear_solver=:ma97)   # or optim=:madnlp; :ma27, :ma57, :ma86
fun = build_funcs(dynamics, costs, outputs, ocp)
soffc = build_soffc(ocp, fun, backend; problem_name)
```
