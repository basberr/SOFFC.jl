# Discrete-Time Stochastic Optimal Feedforward-Feedback Control

This package considers discrete time formulations, built from
**continuous-time** dynamics, cost-rate, and observation-rate functions that the user
supplies and that the package discretises internally (Euler–Maruyama by default; see
`build_funcs` for the exact scaling):

$$\mathbf{x}_{t+1} = \mathbf{x}_{t} + \mathbf{f}_{t}(\mathbf{x}_{t}, \mathbf{u}_{t})\,dt + \mathbf{G}_{t}(\mathbf{x}_{t}, \mathbf{u}_{t})\sqrt{dt}\,\boldsymbol{\omega}_{t}, \qquad \mathbf{x}_{0} \sim \mathcal{N}(\mathbf{m}_{0}, \boldsymbol{\Omega}_{0}), \qquad t = 0, 1, \dots, N-1$$

$$\mathbf{y}_{t} = \mathbf{g}_{t}(\mathbf{x}_{t})\,dt + \mathbf{H}_{t}(\mathbf{x}_{t})\sqrt{dt}\,\boldsymbol{\eta}_{t}, \qquad t = 1, 2, \dots, N$$

$$\mathbb{J}(\mathbf{u}_{0:N-1}) = \mathbb{E} \left[ \phi_{N}(\mathbf{x}_{N}) + \sum_{t=0}^{N-1} \ell_{t}(\mathbf{x}_{t}, \mathbf{u}_{t})dt \right] \rightarrow \min $$

where the controller is restricted to an affine estimate-based feedback form. **The `dynamics`, `costs`
and `outputs` functions you implement return $\mathbf{f}$, $\mathbf{G}$, $\ell$, $\phi$,
$\mathbf{g}$, $\mathbf{H}$ — the continuous-time rates above, not the discrete-time map
itself** — the `dt`/`√dt` factors shown here are applied internally, not by you.

---

## Getting started

```julia
using DiscreteTimeSOFFC

# Problem name
const problem_name = "cartpole_discrete"

# Scalar problem parameters
par = Parameters(mp=0.01, mc=1.0, l=0.5, g=9.81, σ=0.01, η=0.01)

# Dynamics, costs, outputs
function dynamics(s, u, t, ξ, xᵣ; ocp)
    (; mp, mc, l, g, σ) = ocp.par
    _, θ, ẋ, θ̇ = s[1], s[2], s[3], s[4]
    D = mc + mp * sin(θ)^2
    f = [ẋ;
         θ̇;
         (mp * sin(θ) * (l * θ̇^2 + g * cos(θ)) + u[1]) / D;
         (-mp * l * θ̇^2 * cos(θ) * sin(θ) - (mc + mp) * g * sin(θ) - u[1] * cos(θ)) / (l * D)]
    G = [ 0 0; 0 0; σ*u[1]/D  0; 0  -σ*u[1]*cos(θ)/(l*D)]
    return f, G
end

function costs(s, u, t, ξ, xᵣ; ocp)
    (; Q, Qf, R) = ocp.set
    x = vcat(s, ξ)
    ℓ = u' * R * u + (x-xᵣ)' * Q * (x-xᵣ)
    ϕ = (x-xᵣ)' * Qf * (x-xᵣ)
    return ℓ, ϕ
end

function outputs(s, t, ξ; ocp)
    (; η) = ocp.par
    g = s[1:2]
    H = [1.0 0.0 ; 0.0 1.0] * η
    return g, H
end

dim = Dimensions(N=101, ns=4, nξ=0, nu=1, ny=2, nw=2)
set = Settings(
    umin=[-50.0], umax=[50.0],
    smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
    Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
    s0=zeros(4), P0=1e-4 * diagm(ones(4)),
    T=1.0, ref=(t, T) -> [0.0, π, 0.0, 0.0],
)

prob = build_problem(; problem_name, dim, par, set, dynamics, costs, outputs)

# Use a noise-free trajectory to initialise the feedback controller.
det_prob = build_det(prob)
solve!(det_prob; init=0.0)

soffc_prob = build_soffc(prob)
solve!(soffc_prob; init=det_prob.sol)

soffc_prob.sol.x, soffc_prob.sol.u    # mean states and open-loop controls
soffc_prob.sol.p, soffc_prob.sol.s    # vech of the a priori estimation covariance P⁻ and cost-to-go S
soffc_prob.lqg.K, soffc_prob.lqg.L    # Kalman and control gains
```

`build_problem` compiles the model once. Choose `build_det` for a noise-free
plan, `build_sooc` for an open-loop plan under uncertainty or `build_soffc`
for feedback from noisy observations. Each builder prepares a problem that
`solve!` optimises. The [settings guide](docs/src/options.md#parameter-dependent-settings)
shows how to use `set=build_settings` when bounds depend on model parameters.


# Installation 

1. You need to install Julia following the instructions here:
https://julialang.org/downloads/

Using juliaup is recommended. 

2. Install the package from its folder of the [SOFFC.jl](https://github.com/basberr/SOFFC.jl) repository:

```julia
pkg> add https://github.com/basberr/SOFFC.jl:DiscreteTimeSOFFC
```

or the whole toolbox, `pkg> add https://github.com/basberr/SOFFC.jl` (Julia 1.13 or later), and load it as
`using SOFFC.DiscreteTime`.

## Using HSL Solvers 

By default, the linear solver is **Mumps**. To use HSL solvers:

1. Follow the [Ipopt.jl HSL instructions](https://github.com/jump-dev/Ipopt.jl).
2. Add the HSL package:
```julia
import Pkg; Pkg.develop(path = "[your-path-to-HSL_jll]/HSL_jll.jl")
```
3. To use with MadNLP, install `MadNLPHSL`.

The solver and its linear solver are fields of the backend given to `build_det`/`build_sooc`/`build_soffc`:
```julia
import HSL_jll                # HSL for Ipopt
import MadNLPHSL              # HSL for MadNLP
backend = JuMPBackend(optim=:ipopt,  linear_solver=:ma97)   # or :ma27, :ma57, :ma86, :mumps (default)
backend = JuMPBackend(optim=:madnlp, linear_solver=:ma97)
soffc_prob = build_soffc(prob, backend)
```

## Bi-level approximation and sensory delays

Besides the complete SOFFC problem, the bi-level approximation searches over the
1-parameter family of SOOC solutions whose covariance cost is weighted by
`1 - λ`, always completed by an LQG layer: `solve!(soffc_prob; λ)` evaluates a fixed
`λ ∈ [0, 1]`, and `solve!(soffc_prob; bilevel_approx=true)` minimises the resulting
closed-loop LQG expected cost over `λ ∈ [0, 1]` (BOBYQA). This path
supports explicit sensory delays (`par.δ > 0`, delay-augmented LQG); the
complete SOFFC problem requires `par.δ = 0`.

# References 

- B Berret, F Jean, Stochastic optimal open-loop control as a theory of force and impedance planning via muscle co-contraction, PLOS computational biology, 2020
- B Berret, F Jean, Efficient computation of optimal open-loop controls for stochastic systems, Automatica, 2020
- B Berret, A Conessa, N Schweighofer, E Burdet, Stochastic optimal feedforward-feedback control determines timing and variability of arm movements with or without vision, PLOS Computational Biology, 2021
- B Berret, D Verdel, E Burdet, F Jean, Co-contraction embodies uncertainty: An optimal feedforward strategy for robust motor control, PLOS Computational Biology, 2024
- B Berret, F Jean, Stochastic Optimal Feedforward-Feedback Control for Partially Observable Sensorimotor Systems, arXiv preprint arXiv:2603.04994, 2026