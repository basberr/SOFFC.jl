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

The package also supports deterministic optimal control and stochastic optimal open-loop control (SOOC).

---

# Getting started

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
and `soffc.sol.u[2, :]`. The three problems share the parameters and
compiled functions. Use `set_par!(prob; σ=0.2)` to update all three
before their next solves.

For a more detailed example, follow the [cart-pole tutorial](docs/src/getting_started.md).
The [settings guide](docs/src/options.md#parameter-dependent-settings)
shows how to define bounds as functions of the parameters.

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
