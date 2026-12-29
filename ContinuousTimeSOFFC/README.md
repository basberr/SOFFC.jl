# Continuous-Time Stochastic Optimal Feedforward-Feedback Control

The class of problems that can be solved, referred to as SOFFC, is: 

```math
dx_t = f(t,x_t,u_t)\,dt + G(t,x_t,u_t)\,dw_t, \qquad x_0 = \chi
```

```math
dy_t = g(t,x_t)\,dt + H(t,x_t)\,dv_t, \qquad y_0 = 0
```

```math
\mathbb{J}(u) = \mathbb{E}\!\left[\phi(x_T) + \int_0^{T} \ell(t,x_t,u_t)\,dt\right] \rightarrow \min
```

where $u_t$ follows an affine estimate-based feedback policy.

Deterministic and stochastic open-loop control (SOOC) optimal control problems can also be solved.

---

# Getting started

```julia 
using ContinuousTimeSOFFC

# Problem name
const problem_name = "cartpole_continuous"

# Scalar problem parameters
par = Parameters(mp=0.01, mc=1.0, l=0.5, g=9.81, σ=0.01, η=0.01)

# Dynamics, costs, outputs
function dynamics(x, u, t, p)
    (; mp, mc, l, g, σ) = p
    _, θ, ẋ, θ̇ = x
    D = mc + mp * sin(θ)^2
    f = [ẋ;
         θ̇;
         (mp * sin(θ) * (l * θ̇^2 + g * cos(θ)) + u[1]) / D;
         (-mp * l * θ̇^2 * cos(θ) * sin(θ) - (mc + mp) * g * sin(θ) - u[1] * cos(θ)) / (l * D)]
    G = [ 0 0; 0 0; σ*u[1]/D  0; 0  -σ*u[1]*cos(θ)/(l*D)]
    return f, G
end

# Use the general form to read the weights from ocp.set.
function costs(s, u, t, ξ, xᵣ; ocp)
    (; Q, Qf, R) = ocp.set
    x = vcat(s, ξ)
    ℓ = u' * R * u + (x-xᵣ)' * Q * (x-xᵣ)
    ϕ = (x-xᵣ)' * Qf * (x-xᵣ)
    return ℓ, ϕ
end

outputs(x, t, p) = (x[1:2], p.η * eye(2))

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
deter = build_det(prob)
solve!(deter; init=0.0)

soffc = build_soffc(prob)
solve!(soffc; init=deter.sol)

soffc.sol.x, soffc.sol.u    # mean states and open-loop controls
soffc.sol.p, soffc.sol.s    # vech of the estimation covariance P and cost-to-go S
soffc.lqg.K, soffc.lqg.L    # Kalman and control gains
```

`build_problem` compiles the model once. Choose `build_det` for a noise-free
plan, `build_sooc` for an open-loop plan under uncertainty or `build_soffc`
for feedback from noisy observations. Each builder prepares a problem that
`solve!` optimises. The [settings guide](docs/src/options.md#parameter-dependent-settings)
shows how to call `set = build_settings(dim, par)` for parameter-dependent bounds.

To use ExaModels and MadNLP, load `ContinuousTimeSOFFCExa` and pass
`ExaBackend()` or `ExaBackend(method=:reduced_kkt)` to the same builders.
See [Using ExaBackend](docs/src/options.md#using-exabackend) for an example
and the [Exa guide](../ContinuousTimeSOFFCExa/docs/src/bridge.md) for
solver options, chance constraints and restarts.

# Installation 

1. You need to install Julia following the instructions here:
https://julialang.org/downloads/

Using juliaup is recommended. 

2. Install the package from its folder of the [SOFFC.jl](https://github.com/basberr/SOFFC.jl) repository:

```julia
pkg> add https://github.com/basberr/SOFFC.jl:ContinuousTimeSOFFC
```

or the whole toolbox, `pkg> add https://github.com/basberr/SOFFC.jl` (Julia 1.13 or later), and load it as
`using SOFFC.ContinuousTime`. For `ExaBackend`, also add
`ContinuousTimeSOFFCExa` (`pkg> add https://github.com/basberr/SOFFC.jl:ContinuousTimeSOFFCExa`); `using SOFFC` loads it.

## Using HSL Solvers 

The default JuMP backend uses **MUMPS**. To use HSL solvers:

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
soffc = build_soffc(prob, backend)
```

## Testing the Exa bridge

From the repository root, instantiate the toolbox environment and run the
[bridge tests](test/runtests_exa.jl) with both local packages loaded.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. ContinuousTimeSOFFC/test/runtests_exa.jl
```

The [extension](ext/ContinuousTimeSOFFCExaExt/ContinuousTimeSOFFCExaExt.jl)
loads only when both packages are present. Standalone ContinuousTimeSOFFC
tests can still run without Exa.

# References

- B Berret, F Jean, Stochastic optimal open-loop control as a theory of force and impedance planning via muscle co-contraction, PLOS computational biology, 2020
- B Berret, F Jean, Efficient computation of optimal open-loop controls for stochastic systems, Automatica, 2020
- B Berret, A Conessa, N Schweighofer, E Burdet, Stochastic optimal feedforward-feedback control determines timing and variability of arm movements with or without vision, PLOS Computational Biology, 2021
- B Berret, D Verdel, E Burdet, F Jean, Co-contraction embodies uncertainty: An optimal feedforward strategy for robust motor control, PLOS Computational Biology, 2024
- B Berret, F Jean, Stochastic Optimal Feedforward-Feedback Control for Partially Observable Sensorimotor Systems, arXiv preprint arXiv:2603.04994, 2026
