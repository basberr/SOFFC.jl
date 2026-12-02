# DiscreteTimeSOFFC.jl

**Stochastic Optimal Feedforward-Feedback Control — discrete-time formulation**

This package finds approximate solutions to the stochastic optimal control problem

```math
x_{t+1} = x_t + f_t(x_t, u_t)\,dt + G_t(x_t, u_t)\sqrt{dt}\,\omega_t, \qquad x_0 \sim \mathcal{N}(m_0, \Omega_0)
```

```math
y_t = g_t(x_t)\,dt + H_t(x_t)\sqrt{dt}\,\eta_t, \qquad t = 1, 2, \dots, N
```

```math
\mathbb{J}(u_{0:N-1}) = \mathbb{E}\!\left[\phi_N(x_N) + \sum_{t=0}^{N-1} \ell_t(x_t, u_t)\,dt\right]
```

where ``\omega_t \sim \mathcal{N}(0,I)`` and ``\eta_t \sim \mathcal{N}(0,I)`` are
independent process and observation noise. **``f_t``, ``G_t``, ``\ell_t``, ``g_t``, ``H_t`` are the
continuous-time rates you implement in `dynamics`/`costs`/`outputs`** — the `dt`/`√dt`
scaling above is applied internally (see [`build_funcs`](@ref)), not by the user.

## Augmented state

The state vector ``x_t \in \mathbb{R}^{n_x}`` is an augmented quantity built from
two components:

```math
x_t = \begin{pmatrix} s_t \\ \xi \end{pmatrix}
```

- ``s_t \in \mathbb{R}^{n_s}`` is the **physical state** of the system (positions,
  velocities, filter states, …).  It evolves according to the dynamics ``f_t``.
- ``\xi \in \mathbb{R}^{n_\xi}`` is a vector of **external uncertainties** — random
  parameters drawn once at the beginning of each trial and constant throughout
  (e.g. muscle stiffness, limb inertia, model mismatch), modelled with trivial
  dynamics ``\xi_{t+1} = \xi_t``.

The initial physical state ``s_0`` is Gaussian with mean ``\bar{s}_0`` (set via
`s0` in `Settings`) and covariance ``P_0`` (set via `P0` in `Settings`).
The prior distribution of ``\xi`` is specified via `Settings(dim; μ=..., Σ=...)`.
When ``n_\xi = 0`` the augmented state reduces to the physical state, ``x_t = s_t``.

## Cost formulation

The running cost rate ``\ell_t`` and terminal cost ``\phi_N`` are provided as arbitrary
functions ``\ell_t(x,u)`` and ``\phi_N(x)`` in the user-supplied `costs` function.
Internally, `build_funcs` scales the per-step cost by ``r\,dt`` and the terminal cost by
``r`` (where ``r`` is `Settings.r`, default `1.0`). The matrices ``Q_t``, ``Q_f``, ``R_t``
used in the discrete Riccati recursion are always computed automatically as second-order
Hessians of these discretised costs:

```math
R_t = \tfrac{1}{2}\frac{\partial^2 (r\,\ell_t\,dt)}{\partial u^2}, \qquad
Q_t = \tfrac{1}{2}\frac{\partial^2 (r\,\ell_t\,dt)}{\partial x^2}, \qquad
Q_f = \tfrac{1}{2}\frac{\partial^2 (r\,\phi_N)}{\partial x^2}
```

Symbolics.jl differentiates through however ``\ell_t``/``\phi_N`` are built via the
chain rule — including a cost expressed in a transformed (e.g. task) space. The common
case is a literal quadratic form

```math
\ell_t(x,u) = (x - x_r(t))^\top Q\,(x - x_r(t)) + u^\top R\, u, \qquad
\phi_N(x)   = (x - x_r(T))^\top Q_f (x - x_r(T))
```

with ``Q``, ``Q_f``, ``R`` supplied directly via `Settings` and ``x_r(t)`` a reference
trajectory (the `ref` keyword in `Settings`, a function `(t, T) -> Vector` of length
``n_x``; defaults to zero) — the Hessian of a quadratic form is constant, so this
yields ``Q_t = r\,Q\,dt``, ``R_t = r\,R\,dt``, and ``Q_f = r\,Q_f`` exactly.

### Scope of the stochastic approximation

The full cost ``\ell_t``/``\phi_N`` is evaluated along the mean trajectory, but
the stochastic part (the LQ gains and the covariance terms of the expected cost)
sees the cost only through the three blocks above, evaluated along the mean
trajectory. Two consequences:

- **Mixed state–control curvature is ignored.** A cross term such as
  ``x^\top N u`` contributes ``\partial^2\ell_t/\partial x\,\partial u \neq 0``,
  which is not part of ``Q_t``/``R_t``: it shapes the mean trajectory, but the
  gains and the covariance terms are those of the cost without it
  (`build_funcs` warns when it detects such a term). The underlying theory
  assumes a separable quadratic cost ``x^\top Q x + u^\top R u``; handling the
  cross term would need the corresponding extension of the Riccati equations.

### Deterministic-only terms (`ℓ_mean`, `ϕ_mean`)

Some cost terms are a poor fit for the Hessian-derived covariance-sensitivity role
above: sharp or non-smooth features (barriers, saturating/robust penalties, obstacle
avoidance) can have a local Hessian that badly approximates `E[cost]` under dispersion.
For those, `costs` may return a 4-tuple `(ℓ, ϕ, ℓ_mean, ϕ_mean)`: the `_mean` terms are
added to the running/terminal cost evaluated along the mean trajectory only — exactly
like ``\ell_t``/``\phi_N`` themselves — but are excluded from the ``Q_t``/``Q_f``/``R_t``
derivation above, so they shape the mean trajectory without ever entering the
Riccati/feedback-gain machinery.

## Control structure

In this section and the next, to keep notation compact, ``f_t, G_t, g_t, H_t, \ell_t, \phi_N``
denote the **discretised** per-step maps produced by `build_funcs` (by default
``f_t(x,u) = x + f_{\text{cont}}(x,u)\,dt``, ``G_t = G_{\text{cont}}\sqrt{dt}``,
``g_t = g_{\text{cont}}\,dt``, ``H_t = H_{\text{cont}}\sqrt{dt}``,
``\ell_t = r\,\ell_{\text{cont}}\,dt``, ``\phi_N = r\,\phi_{\text{cont}}``), so that
``x_{t+1} = f_t(x_t, u_t) + G_t(x_t, u_t)\omega_t`` for ``t = 0,\dots,N-1`` and
``y_t = g_t(x_t) + H_t(x_t)\eta_t`` for ``t = 1,\dots,N``.

The controller is restricted to the affine feedback form

```math
u_t = \bar{u}_t - L_t(\hat{x}_t - \bar{x}_t), \qquad t = 0, 1, \dots, N-1
```

where ``\bar{u}_t`` is an open-loop (feedforward) sequence, ``L_t`` are feedback
gains, and ``\hat{x}_t`` is the output of a linearised Kalman filter:

```math
\hat{x}_{t+1} = \hat{x}^-_{t+1} + K_{t+1}\bigl(y_{t+1} - g_{t+1}(\hat{x}^-_{t+1})\bigr),
\qquad \hat{x}_0 = m_0
```

where ``\hat{x}^-_{t+1} = f_t(\hat{x}_t, u_t)`` is the a priori estimate.

## Approximation strategy

Through statistical linearisation, the problem is reduced to a deterministic NLP.
Find ``\bar{u}_{0:N-1}`` minimising

```math
\mathcal{J} = \phi_N(\bar{x}_N) + \operatorname{tr}(S_0 P_0)
             + \sum_{t=0}^{N-1}\Bigl[\ell_t(\bar{x}_t, \bar{u}_t)
             + \operatorname{tr}\!\bigl(S_{t+1}[B_t L_t P_t A_t^\top + G_t G_t^\top]\bigr)\Bigr]
```

subject to the mean dynamics and two Riccati recursions for ``t = 0, 1, \dots, N-1``:

```math
\bar{x}_{t+1} = f_t(\bar{x}_t, \bar{u}_t), \qquad \bar{x}_0 = m_0
```

```math
P^-_{t+1} = A_t P_t A_t^\top + G_t G_t^\top, \qquad P_0 = \Omega_0
```

```math
S_t = A_t^\top S_{t+1} V_t + Q_t, \qquad S_N = Q_f
```

The linearised system matrices are:

```math
A_t = \tfrac{\partial f_t}{\partial x}(\bar{x}_t, \bar{u}_t), \quad
B_t = \tfrac{\partial f_t}{\partial u}(\bar{x}_t, \bar{u}_t), \quad
G_t = G_t(\bar{x}_t, \bar{u}_t) \quad (t = 0,\dots,N-1)
```

```math
C_t = \tfrac{\partial g_t}{\partial x}(\bar{x}_t), \quad
H_t = H_t(\bar{x}_t) \quad (t = 1,\dots,N)
```

Measurement updates for ``t = 1, \dots, N`` (there is no measurement at ``t = 0``, so
``P_0 = \Omega_0`` directly):

```math
K_t = P^-_t C_t^\top \bigl(C_t P^-_t C_t^\top + H_t H_t^\top\bigr)^{-1}, \qquad
P_t = (I - K_t C_t) P^-_t \quad \text{(a posteriori covariance)}
```

Control gains for ``t = 0, \dots, N-1``:

```math
V_t = A_t - B_t L_t \quad \text{(closed-loop transition)}, \qquad
L_t = \bigl(B_t^\top S_{t+1} B_t + R_t\bigr)^{-1} B_t^\top S_{t+1} A_t
```

## Probabilistic constraints

Box constraints can be enforced probabilistically at confidence level ``\kappa``
(e.g. ``\kappa = 1.645`` for 90 %).  With
``\operatorname{cov}(u_t) \approx L_t \Sigma_t L_t^\top`` and
``\operatorname{cov}(x_t) \approx \Sigma_t + P_t`` (state chance bounds apply
to the physical state ``s_t``, ``i = 1, \dots, n_s``, while ``\xi`` keeps
deterministic bounds):

```math
\bar{u}_{t,i} \pm \kappa\sqrt{(L_t \Sigma_t L_t^\top)_{ii}} \in [u_{\min,i},\, u_{\max,i}]
```

```math
\bar{s}_{t,i} \pm \kappa\sqrt{(\Sigma_t + P_t)_{ii}} \in [s_{\min,i},\, s_{\max,i}], \qquad i = 1, \dots, n_s
```

where ``\Sigma_t`` approximates ``\operatorname{cov}(\hat{x}_t)`` and evolves as:

```math
\Sigma_{t+1} = V_t \Sigma_t V_t^\top + K_{t+1} C_{t+1} P^-_{t+1}, \qquad \Sigma_0 = 0
```

## Implementation

The package uses [Symbolics.jl](https://github.com/JuliaSymbolics/Symbolics.jl) to
derive all Jacobians automatically, and
[JuMP.jl](https://jump.dev) with **Ipopt**, **MadNLP**, or **Uno** as NLP back-ends.

The dynamics and per-step residuals can be assembled in two ways, selected by
the `helper_path` field of the backend, `JuMPBackend(; helper_path)`, given to `build_det`/`build_sooc`/`build_soffc`:

- **`:tracing`** (default) — the dynamics and costs are traced into JuMP expressions.
  The non-constant entries of `A`, `B`, `G`, `C`, `H` are JuMP decision variables tied
  by per-node equalities to their compiled expressions; constant and parameter-only
  entries are folded in. All derivatives are produced by JuMP/MOI.
- **`:oracle`** — all residuals of a step are one compiled function (built by
  `build_funcs` with common-subexpression elimination, one per problem kind),
  bundled into an `MOI.VectorNonlinearOracle`: a block-diagonal Jacobian whose
  Jacobian and Hessian are exact, by sparse forward-mode AD of that function. The
  nodes are evaluated in parallel.
  Required for **mass-matrix** dynamics (when ``M(x_t)(x_{t+1}-x_t) =
  f\,\Delta t + G\sqrt{\Delta t}\,\omega_t``), used automatically whenever
  the user `dynamics` function returns a 3-tuple `(f, G, M)`.

## Installation

From its folder of the [SOFFC.jl](https://github.com/basberr/SOFFC.jl) repository:

```julia
pkg> add https://github.com/basberr/SOFFC.jl:DiscreteTimeSOFFC
```

or the whole toolbox, `pkg> add https://github.com/basberr/SOFFC.jl` (Julia 1.13 or later), loaded as
`using SOFFC.DiscreteTime`.

### HSL linear solvers

The default linear solver is **Mumps**.  To switch to HSL:

1. Follow the [Ipopt.jl HSL instructions](https://github.com/jump-dev/Ipopt.jl).
2. `import Pkg; Pkg.develop(path = "<your-path>/HSL_jll.jl")`
3. For MadNLP, also install `MadNLPHSL`.

```julia
import HSL_jll                # HSL for Ipopt
import MadNLPHSL              # HSL for MadNLP
soffc = build_soffc(ocp, fun, JuMPBackend(optim=:madnlp, linear_solver=:ma97); problem_name)
```
