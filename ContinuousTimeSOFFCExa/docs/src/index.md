# ContinuousTimeSOFFCExa

Continuous-time stochastic optimal control, transcribed to a sparse NLP and solved
with [ExaModels.jl](https://github.com/exanauts/ExaModels.jl) and
[MadNLP.jl](https://github.com/MadNLP/MadNLP.jl).

Three problem kinds, in order of how much they know about the noise:

| kind           | carries                     | solves for                          |
|----------------|-----------------------------|-------------------------------------|
| `DetProblem`   | nothing stochastic          | a mean trajectory                   |
| `SOOCProblem`  | a covariance `P`            | mean + open-loop covariance (stochastic optimal open-loop control) |
| `SOFFCProblem` | filter covariance and either cost-to-go or estimate covariance | feedforward mean + covariance + feedback policy (stochastic optimal feedforward-feedback control) |

The dynamics support **descriptor form**, `M(x) ẋ = f_rhs(x, u)`. Both methods
avoid a symbolic inverse of `M`. The default for `solve`, `method=:full_kkt`, uses implicit
Euler and lifts the required identities into the NLP. For all three problem types
on the CPU, `solve(prob; method=:reduced_kkt)` uses implicit midpoint.
Det uses the exact Hessian. SOOC and SOFFC propagate moments inside the
objective. SOOC defaults to exact Hessian–vector products and SOFFC to
an approximation with SR1 updates. See [Full and reduced KKT systems](@ref).

## Documentation

- **[formulation.md](formulation.md)** covers the [reduced midpoint method](@ref "Reduced midpoint transcription"),
  [its gradient](@ref "How the adjoints give the gradient") and full KKT collocation.
- **[guide.md](guide.md)** — how to use it: problem setup, initial guesses,
  scaling, parameters, free horizons, terminal conditions, caching.
- **[State chance constraints](chance.md)** covers probabilistic state bounds,
  path inequalities and terminal targets.
- **[api.md](api.md)** — reference for every exported name.
- **[backends.md](backends.md)** — CPU and GPU, code generation, linear solvers,
  including the structured `:sweeps` solver.
- **[internals.md](internals.md)** — variable layout, the oracle, the engine.

## Installation

The installation, documentation build and test commands use Julia 1.12 or
later. Install the package from its subdirectory in the
[SOFFC.jl repository](https://github.com/basberr/SOFFC.jl).

```julia
pkg> add https://github.com/basberr/SOFFC.jl:ContinuousTimeSOFFCExa
```

`using SOFFC` (the whole toolbox, `pkg> add https://github.com/basberr/SOFFC.jl`, Julia 1.13 or later) loads it too.
`ContinuousTimeSOFFC` uses it as `ExaBackend` once both are loaded.

The GPU path additionally needs `CUDA` and `MadNLPGPU`; neither is a dependency of
this package, so a machine with no device loads it unchanged.

## Quick start

```julia
using ContinuousTimeSOFFCExa, LinearAlgebra

# Plant: an inverted pendulum held upright by two antagonist muscles.
const J = 0.336
f_rhs(x, u, t) = [x[2], (u[1] - u[2] - x[2] - (u[1] + u[2]) * x[1] + 9.81 * sin(x[1])) / J]
G_rhs(x, u, t) = reshape([0.0 * x[1], 0.1 + 0.0 * x[1]], 2, 1)   # process noise
g_obs(x, t)    = [x[1], x[2]]                                    # what is measured
H_obs(x, t)    = Matrix(0.1I, 2, 2)                              # ... how noisily

ell(x, u, t) = 1e4 * x[1]^2 + 1e3 * x[2]^2 + u[1]^2 + u[2]^2     # running cost
phi(x, t)    = 1e4 * x[1]^2 + 1e3 * x[2]^2                       # terminal cost

data = ProblemData(; problem_name = "pendulum",
    nx = 2, nu = 2, nw = 1, ny = 2, N = 501, T = 5.0,
    x0 = [0.0, 0.0], P0 = 1e-5 * diagm([1.0, 10.0]),
    x_lb = [-pi/2, -10.0], x_ub = [pi/2, 10.0],
    u_lb = [0.0, 0.0],     u_ub = [30.0, 30.0])

prob = SOFFCProblem(data, f_rhs, G_rhs, g_obs, H_obs, ell, phi)
sol  = solve(prob; guess = complete_guess(prob, 5.0))

x, u = states(sol), controls(sol)      # nx x N,  nu x (N-1)
P    = psdstates_cov(sol, 501)         # the covariance at the last node, nx x nx
```

For [state chance constraints](chance.md), use `solve_chance` with
`formulation=:covariance`. It defaults to reduced KKT. Set `Tmin < Tmax` to optimize duration.

## What the caller writes, and what is derived

You supply the plant, the observation model and the cost. You never supply `Q`,
`R` or `C = ∂g/∂x`: each has exactly one correct value given `l` and `g`, and the
module differentiates them.

```
Q    = ½ ∂²l/∂x²          R    = ½ ∂²l/∂u²          C = ∂g/∂x
Qpsi = ½ ∂²phi/∂x²        (the terminal weight, unless `Qf` pins it)
```

The solver expands the expected cost to second order about the mean.
SOFFC accounts for uncertainty through the regulator and filter in
`:cost_to_go`, or through the state covariance `P + Σ` and feedback effort
in `:covariance`. See [The objective](@ref).

## Function signatures

Every user function takes physical time as its last positional argument, and a
parameter `NamedTuple` after it when the problem declares one:

```julia
f_rhs(x, u, t)          G_rhs(x, u, t)          l(x, u, t)
mass_matrix(x, t)       g(x, t)    H(x, t)      phi(x, t)

f_rhs(x, u, t, p)       ...       phi(x, t, p)      # with `params = (...)`
```

Declared parameters determine which arity the maps receive. See the
[parameter guide](@ref "Parameters").

## Running the tests

From the package folder:

```bash
julia --project=test -e 'using Pkg; Pkg.instantiate()'   # once
julia --project=test test/runtests.jl
```

The default suite checks reduced midpoint with 6 and 12 SR1 updates on
two saved double cart-pole trajectories. Set `SOFFC_PROBLEM_TESTS=true`
to include the full swing-up from a fresh open-loop solve and the inverted
forearm, cart-pole and planar-arm problems. The first run compiles the generated
kernels, and runtime depends on the Julia and BLAS thread counts.
