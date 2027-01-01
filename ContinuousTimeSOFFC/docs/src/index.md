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

## Variable-stiffness spring

An overdamped spring with unit damping has one state, the displacement `x[1]`.
The two controls are the applied force `f` and the added stiffness `k`.
Increasing the total stiffness `p.k0 + k` helps suppress random
displacements, even when the mean is zero.

```julia
using ContinuousTimeSOFFC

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
  velocities and any filter states. It evolves according to $f$.
- The **uncertain parameters** $\xi \in \mathbb{R}^{n_\xi}$ can represent
  quantities such as muscle stiffness or limb inertia. They are sampled once
  per trial and remain constant, so $\dot{\xi} = 0$.

Use `x0` and `P0` for the mean and covariance of the full initial state.
With `nξ > 0`, the last `nξ` entries represent uncertain parameters. Their
initial cross-covariance with the physical state must be zero. Give constant
parameters zero drift and diffusion in `dynamics`.

## Cost formulation

The running cost $\ell$ and terminal cost $\phi$ are provided as arbitrary
functions $\ell(t,x,u)$ and $\phi(x)$ in the user-supplied `costs`
function. The matrices $Q$, $Q_\phi$, $R$ used in the Riccati equations
are half-Hessians of the scaled costs. Here `cost_scale=1`.

```math
R(t) = \tfrac{1}{2}\frac{\partial^2 \ell}{\partial u^2}, \qquad
Q(t) = \tfrac{1}{2}\frac{\partial^2 \ell}{\partial x^2}, \qquad
Q_\phi = \tfrac{1}{2}\frac{\partial^2 \phi}{\partial x^2}
```

Symbolics.jl differentiates through however $\ell$/$\phi$ are built via the
chain rule — including a cost expressed in a transformed (e.g. task) space,
such as $\ell = \bigl(g(x) - x_r(t)\bigr)^\top Q\,\bigl(g(x) - x_r(t)\bigr)$
for a nonlinear map $g$ (forward kinematics, say). The common case is a
literal quadratic form

```math
\ell(t,x,u) = (x - x_r(t))^\top Q\,(x - x_r(t)) + u^\top R\, u, \qquad
\phi(x)     = (x - x_r(T))^\top Q_f (x - x_r(T))
```

where the user defines the weights and target $x_r(t)$ inside `costs`.
The optional callback argument `x̄` represents the nominal mean. The local
derivatives above hold this mean fixed.

### Scope of the stochastic approximation

The nominal objective always includes mixed state–control terms. By
default, feedback uses only the three Hessian blocks above. Set
`cross_terms=true` on either backend to include the mixed block
$N_{xu}=\tfrac12\partial^2\ell/\partial x\,\partial u$ in both SOFFC
formulations and in quadratic simulation costs. For example, the term
$2x^\top M u$ contributes $N_{xu}=M$.

### Deterministic-only terms (`ℓ_mean`, `ϕ_mean`)

Some cost terms are a poor fit for the Hessian-derived covariance-sensitivity
role above: sharp or non-smooth features (barriers, saturating/robust
penalties, obstacle avoidance) can have a local Hessian that badly
approximates `E[cost]` under dispersion, or that loses positive
semi-definiteness away from the target. For those, `costs` may return a
4-tuple `(ℓ, ϕ, ℓ_mean, ϕ_mean)`: the `_mean` terms are added to the
running/terminal cost evaluated along the mean trajectory only — exactly
like $\ell$/$\phi$ themselves — but are excluded from the $Q$/$Q_f$/$R$
derivation above, so they shape the mean trajectory without ever entering
the Riccati/feedback-gain machinery.

## Control structure

The controller is restricted to the affine feedback form

```math
u_t = \bar{u}(t) - L(t)\bigl(\hat{x}_t - \bar{x}(t)\bigr)
```

where $\bar{u}(t)$ is an open-loop (feedforward) signal and
$\hat{x}_t$ is the output of a linearised Kalman filter:

```math
d\hat{x}_t = f(t,\hat{x}_t,u_t)\,dt + K(t)\bigl(dy_t - g(t,\hat{x}_t)\,dt\bigr),
\qquad \hat{x}_0 = \mathbb{E}[\chi]
```

## Approximation strategy

The equations below describe `:cost_to_go` with `noise_order=0`
and `cross_terms=false`. Find $\bar{u}(\cdot)$ minimising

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

### Covariance formulation

With `formulation=:covariance` the solver optimises $L$ and propagates
the estimate covariance $\Sigma$ from $\Sigma(0)=0$. At noise order zero,

```math
\dot\Sigma = (A-BL)\Sigma + \Sigma(A-BL)^\top + KCP .
```

The running uncertainty cost is
$\operatorname{tr}(QP)+\operatorname{tr}[(Q+L^\top R L)\Sigma]$
when mixed curvature is off. The terminal term uses $P(T)+\Sigma(T)$.
State chance constraints use the same sum at each constrained time.
First-order noise corrections also require this formulation.

With unconstrained feedback and well-posed Riccati equations, the two
objectives agree at the optimal gain in continuous time. For Euler schemes
the discrete identity pairs the stage matrices with $S$ at the opposite
endpoint. Implicit Euler uses $S_k$ with $K_{k+1}C_{k+1}P_{k+1}$.
Explicit Euler uses $S_{k+1}$ with $K_k C_k P_k$.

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
  `build_problem` with common-subexpression elimination, one per problem kind),
  bundled into an `MOI.VectorNonlinearOracle`: a block-diagonal Jacobian (arrowhead
  with the extra `T`-column in free-time mode) whose Jacobian and Hessian are exact,
  by sparse forward-mode AD of that function. The nodes are evaluated in parallel. Required for **mass-matrix** dynamics $M(x)\,dx = f_{\text{rhs}}\,dt + G_{\text{rhs}}\,dw$ — this path is used automatically
  whenever the user `dynamics` function returns a 3-tuple
  $(f_{\text{rhs}}, G_{\text{rhs}}, M)$.

To solve the same problem with ExaModels and MadNLP, see [Using ExaBackend](@ref).

## Installation

To install the continuous-time package alone, run

```julia
pkg> add https://github.com/basberr/SOFFC.jl:ContinuousTimeSOFFC
```

For `ExaBackend`, also run `pkg> add https://github.com/basberr/SOFFC.jl:ContinuousTimeSOFFCExa`.

The whole toolbox includes both packages. On Julia 1.13 or later, install it
with `pkg> add https://github.com/basberr/SOFFC.jl` and load it with
`using SOFFC.ContinuousTime`.

### HSL linear solvers

The default linear solver is **Mumps**.  To switch to HSL:

1. Follow the [Ipopt.jl HSL instructions](https://github.com/jump-dev/Ipopt.jl).
2. `import Pkg; Pkg.develop(path = "<your-path>/HSL_jll.jl")`
3. For MadNLP, also install `MadNLPHSL`.

```julia
import HSL_jll, MadNLPHSL
backend = JuMPBackend(optim=:ipopt, linear_solver=:ma97)   # or optim=:madnlp; :ma27, :ma57, :ma86
soffc = build_soffc(prob, backend)
```
