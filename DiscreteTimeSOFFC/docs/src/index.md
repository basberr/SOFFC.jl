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

where $\omega_t \sim \mathcal{N}(0,I)$ and $\eta_t \sim \mathcal{N}(0,I)$ are
independent process and observation noise. **$f_t$, $G_t$, $\ell_t$, $g_t$, $H_t$ are the
continuous-time rates you implement in `dynamics`/`costs`/`outputs`** — the `dt`/`√dt`
scaling above is applied internally (see [`build_problem`](@ref)), not by the user.

In the equations, $N$ counts intervals. In the Julia API, `dim.N` counts
state nodes, so use `dim.N - 1` intervals.

## Variable-stiffness spring

An overdamped spring with unit damping has one state, the displacement `x[1]`.
The two controls are the applied force `f` and the added stiffness `k`.
Increasing the total stiffness `p.k0 + k` helps suppress random
displacements, even when the mean is zero.

```julia
using DiscreteTimeSOFFC

dim = (; N=51, nx=1, nu=2, ny=1, nw=1)
par = (; k0=1.0, σ=0.3, η=0.1)

function dynamics(x, u, t, p)
    f, k = u
    return [f - (p.k0 + k) * x[1]], [p.σ;;]
end

function costs(x, u, t, p)
    f, k = u
    ℓ = 10 * x[1]^2 + f^2 + 0.1 * k^2
    ϕ = 50 * x[1]^2
    return ℓ, ϕ
end

outputs(x, t, p) = (x, [p.η;;])

prob = build_problem(;
    problem_name = "variable_stiffness",
    dim, par, dynamics, costs, outputs,
    T = 1.0, x0 = [1.0], P0 = [0.01;;],
    u_min = [-10.0, 0.0], u_max = [10.0, 5.0],
)

deter = build_det(prob)    # deterministic open-loop control
sooc  = build_sooc(prob)   # stochastic optimal open-loop control
soffc = build_soffc(prob)  # stochastic optimal feedforward-feedback control

solve!(deter; init=0.0)
solve!(sooc; init=deter.sol)
solve!(soffc; init=deter.sol)
```

Compare the added stiffness in `deter.sol.u[2, :]`, `sooc.sol.u[2, :]`
and `soffc.sol.u[2, :]`.

Try `x0 = [0.0]` and rerun the example. The deterministic optimum has zero
force and zero added stiffness, though the solver may return small positive
values for `k` near its lower bound. Under uncertainty, adding stiffness
can reduce the spread of the displacement even at rest.

For a step-by-step example with four states, see the [cart-pole tutorial](getting_started.md).

## Augmented state

The augmented state $x_t \in \mathbb{R}^{n_x}$ combines the physical state
and uncertain parameters.

```math
x_t = \begin{pmatrix} s_t \\ \xi \end{pmatrix}
```

- The **physical state** $s_t \in \mathbb{R}^{n_s}$ contains positions,
  velocities and any filter states. It evolves according to $f_t$.
- The **uncertain parameters** $\xi \in \mathbb{R}^{n_\xi}$ can represent
  quantities such as muscle stiffness or limb inertia. They are sampled once
  per trial and remain constant, so $\xi_{t+1} = \xi_t$.

Use `x0` and `P0` for the mean and covariance of the full initial state.
With `nξ > 0`, the last `nξ` entries represent uncertain parameters. Their
initial cross-covariance with the physical state must be zero. Give constant
parameters zero drift and diffusion in `dynamics`.

## Cost formulation

The running cost rate $\ell_t$ and terminal cost $\phi_N$ are provided as arbitrary
functions $\ell_t(x,u)$ and $\phi_N(x)$ in the user-supplied `costs` function.
Internally, `build_problem` scales the per-step cost by $r\,dt$ and the terminal cost by
$r$ (where $r$ is `cost_scale`, default `1.0`). The matrices $Q_t$, $Q_f$, $R_t$
used in the discrete Riccati recursion are always computed automatically as second-order
Hessians of these discretised costs:

```math
R_t = \tfrac{1}{2}\frac{\partial^2 (r\,\ell_t\,dt)}{\partial u^2}, \qquad
Q_t = \tfrac{1}{2}\frac{\partial^2 (r\,\ell_t\,dt)}{\partial x^2}, \qquad
Q_f = \tfrac{1}{2}\frac{\partial^2 (r\,\phi_N)}{\partial x^2}
```

Symbolics.jl differentiates through however $\ell_t$/$\phi_N$ are built via the
chain rule — including a cost expressed in a transformed (e.g. task) space. The common
case is a literal quadratic form

```math
\ell_t(x,u) = (x - x_r(t))^\top Q\,(x - x_r(t)) + u^\top R\, u, \qquad
\phi_N(x)   = (x - x_r(T))^\top Q_f (x - x_r(T))
```

where the user defines the weights and target $x_r(t)$ inside `costs`.
The optional callback argument `x̄` represents the nominal mean. The local
derivatives above hold this mean fixed.

### Scope of the stochastic approximation

The nominal objective always includes mixed state–control terms. By
default, feedback uses only the three Hessian blocks above. Set
`cross_terms=true` on `JuMPBackend` to include the mixed block
$N_{xu}=\tfrac12\partial^2(r\,\ell_t\,dt)/\partial x\,\partial u$ in both SOFFC
formulations and in quadratic simulation costs. For example, the term
$2x^\top M u$ in the cost rate contributes $N_{xu}=r\,dt\,M$.

### Deterministic-only terms (`ℓ_mean`, `ϕ_mean`)

Some cost terms are a poor fit for the Hessian-derived covariance-sensitivity role
above: sharp or non-smooth features (barriers, saturating/robust penalties, obstacle
avoidance) can have a local Hessian that badly approximates `E[cost]` under dispersion.
For those, `costs` may return a 4-tuple `(ℓ, ϕ, ℓ_mean, ϕ_mean)`: the `_mean` terms are
added to the running/terminal cost evaluated along the mean trajectory only — exactly
like $\ell_t$/$\phi_N$ themselves — but are excluded from the $Q_t$/$Q_f$/$R_t$
derivation above, so they shape the mean trajectory without ever entering the
Riccati/feedback-gain machinery.

## Control structure

In this section and the next, to keep notation compact, $f_t, G_t, g_t, H_t, \ell_t, \phi_N$
denote the **discretised** per-step maps produced by `build_problem` (by default
$f_t(x,u) = x + f_{\text{cont}}(x,u)\,dt$, $G_t = G_{\text{cont}}\sqrt{dt}$,
$g_t = g_{\text{cont}}\,dt$, $H_t = H_{\text{cont}}\sqrt{dt}$,
$\ell_t = r\,\ell_{\text{cont}}\,dt$, $\phi_N = r\,\phi_{\text{cont}}$), so that
$x_{t+1} = f_t(x_t, u_t) + G_t(x_t, u_t)\omega_t$ for $t = 0,\dots,N-1$ and
$y_t = g_t(x_t) + H_t(x_t)\eta_t$ for $t = 1,\dots,N$.

The controller is restricted to the affine feedback form

```math
u_t = \bar{u}_t - L_t(\hat{x}_t - \bar{x}_t), \qquad t = 0, 1, \dots, N-1
```

where $\bar{u}_t$ is an open-loop (feedforward) sequence, $L_t$ are feedback
gains, and $\hat{x}_t$ is the output of a linearised Kalman filter:

```math
\hat{x}_{t+1} = \hat{x}^-_{t+1} + K_{t+1}\bigl(y_{t+1} - g_{t+1}(\hat{x}^-_{t+1})\bigr),
\qquad \hat{x}_0 = m_0
```

where $\hat{x}^-_{t+1} = f_t(\hat{x}_t, u_t)$ is the a priori estimate.

## Approximation strategy

The equations below describe `:cost_to_go` with `noise_order=0`
and `cross_terms=false`. Find $\bar{u}_{0:N-1}$ minimising

```math
\mathcal{J} = \phi_N(\bar{x}_N) + \operatorname{tr}(S_0 P_0)
             + \sum_{t=0}^{N-1}\Bigl[\ell_t(\bar{x}_t, \bar{u}_t)
             + \operatorname{tr}\!\bigl(S_{t+1}[B_t L_t P_t A_t^\top + G_t G_t^\top]\bigr)\Bigr]
```

subject to the mean dynamics and two Riccati recursions for $t = 0, 1, \dots, N-1$:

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

Measurement updates for $t = 1, \dots, N$ (there is no measurement at $t = 0$, so
$P_0 = \Omega_0$ directly):

```math
K_t = P^-_t C_t^\top \bigl(C_t P^-_t C_t^\top + H_t H_t^\top\bigr)^{-1}, \qquad
P_t = (I - K_t C_t) P^-_t \quad \text{(a posteriori covariance)}
```

Control gains for $t = 0, \dots, N-1$:

```math
V_t = A_t - B_t L_t \quad \text{(closed-loop transition)}, \qquad
L_t = \bigl(B_t^\top S_{t+1} B_t + R_t\bigr)^{-1} B_t^\top S_{t+1} A_t
```

With `formulation=:covariance` the solver optimises $L_t$ and propagates
$\Sigma_t$ as described below. At order zero without mixed curvature the
running uncertainty cost is
$\operatorname{tr}(Q_t P_t) + \operatorname{tr}[(Q_t + L_t^\top R_t L_t)\Sigma_t]$.
The terminal term uses $P_N + \Sigma_N$. This formulation also supports
first-order noise corrections and chance constraints.

## Probabilistic constraints

With `chance_bounds=true`, SOOC and SOFFC tighten each finite state bound by $\kappa$ marginal standard deviations.
For a Gaussian marginal, $\kappa = 1.645$ gives approximately 95% coverage
on one side or 90% in a central interval. State chance bounds apply to all
finite entries of `x_min` and `x_max`, including uncertain parameters.
To restrict them to the physical state, set limits only on `prob.dim.idx_s`
and leave the remaining entries at `-Inf` and `Inf`.

Control bounds apply to nominal commands. Use [`saturation`](@ref) for
physical actuator limits. For SOOC the margin uses the open-loop state
covariance. For SOFFC the tightened bounds are

```math
\bar{x}_{t,i} \pm \kappa\sqrt{(\Sigma_t + P_t)_{ii}} \in [x_{\min,i},\, x_{\max,i}], \qquad i = 1, \dots, n_x
```

where $\Sigma_t$ approximates $\operatorname{cov}(\hat{x}_t)$ and evolves as:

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
  `build_problem` with common-subexpression elimination, one per problem kind),
  bundled into an `MOI.VectorNonlinearOracle`: a block-diagonal Jacobian whose
  Jacobian and Hessian are exact, by sparse forward-mode AD of that function. The
  nodes are evaluated in parallel.
  Required for **mass-matrix** dynamics (when $M(x_t)(x_{t+1}-x_t) = f\,\Delta t + G\sqrt{\Delta t}\,\omega_t$), used automatically whenever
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
soffc = build_soffc(prob, JuMPBackend(optim=:madnlp, linear_solver=:ma97))
```
