# ContinuousTimeSOFFCExa

Continuous-time Stochastic Optimal Feedforward-Feedback Control (SOFFC), Stochastic Optimal Open-Loop Control (SOOC), and deterministic trajectory optimization in Julia, built on [ExaModels.jl](https://github.com/exanauts/ExaModels.jl) and [MadNLP.jl](https://github.com/MadNLP/MadNLP.jl).

Part of [SOFFC.jl](https://github.com/basberr/SOFFC.jl): `ContinuousTimeSOFFC` uses it as its `ExaBackend`, and it can also be used directly.

> **Notice.** This package is experimental and vibe-coded. Its author sets the goals, the method and the design decisions, and reviews and validates the results. The code, tests and documentation are mostly written by Claude (Anthropic's AI model). The goal of this package is to experiment quickly and identify an implementation that is fast and robust to solve approximate SOFFC problems by maximally exploiting their mathematical structure.

## Features

- **Lifted descriptor formulation.** The NLP enforces the mass-matrix identities as constraints, avoiding symbolic inversion of $M(x)$.
- **Three Control Regimes**:
  - `DetProblem`: Deterministic continuous-time optimal control.
  - `SOOCProblem`: Stochastic Optimal Open-Loop Control (covariance propagation via Lyapunov dynamics).
  - `SOFFCProblem` uses a nominal control and feedback on a Kalman-filtered estimate. The feedback gain comes from a regulator Riccati equation or is optimized directly in the covariance formulation.
- **Block structure.** The default full KKT method has a block-diagonal Lagrangian Hessian by stage. KernelAbstractions provides device kernels, and MadNLPGPU provides the cuDSS linear solver. The test suite runs on the CPU.
- **Reduced KKT method.** On a Float64 CPU, `method=:reduced_kkt` uses implicit midpoint for Det, SOOC and SOFFC. Stochastic problems integrate the moments inside the objective and use [discrete adjoints for the gradient](docs/src/formulation.md#how-the-adjoints-give-the-gradient). Without explicit feedback variables, the outer KKT system has the same dimensions as for Det.
- **[State chance constraints](docs/src/chance.md)** (experimental). Use `solve_chance` to combine state bounds, time-dependent inequalities and terminal targets with either KKT method and the covariance formulation.
- **Structured linear solvers.** For full KKT on the CPU, `linear_solver=:sweeps` eliminates moment increments by Lyapunov sweeps and uses projected conjugate gradients. Its default inner solver is `:blocktridiag`, with a sparse fallback to licensed HSL MA97 when available or MUMPS otherwise. [Linear solver options](docs/src/backends.md)
- **Scaling and terminal weights.** The standard full KKT Float64 CPU solve for SOOC and SOFFC selects sweeps and scales the moments automatically. Terminal cost weights can depend on the state.
- **Parametric Warm-starts & Free Horizons**: Re-solve with updated parameters without re-tracing, and optimize over free final time $T_f$.

## Installation

The instructions below use Julia 1.12 or later.

```julia
pkg> add https://github.com/basberr/SOFFC.jl:ContinuousTimeSOFFCExa
```

Install the whole toolbox with `pkg> add https://github.com/basberr/SOFFC.jl` (Julia 1.13 or later) and load it with `using SOFFC`.

## Quick Start

```julia
using ContinuousTimeSOFFCExa
using LinearAlgebra

# 1. Define plant dynamics, diffusion, and running/terminal costs
f_rhs(x, u, t) = [x[2], (u[1] - u[2] - 1.0 * x[2] - (u[1] + u[2]) * x[1] + 9.81 * sin(x[1])) / 0.336]
G_rhs(x, u, t) = reshape([0.0 * x[1], 1.0 + 0.0 * x[1]], 2, 1)
g_obs(x, t)    = [x[1], x[2]]
H_obs(x, t)    = Matrix(1.0 * I, 2, 2)

ell(x, u, t)   = 100 * x[1]^2 + 10 * x[2]^2 + u[1]^2 + u[2]^2
phi(x, t)      = 100 * x[1]^2 + 10 * x[2]^2

# 2. Configure problem data
data = ProblemData(;
    nx = 2, nu = 2, nw = 1, ny = 2, N = 501, T = 5.0,
    x0 = [0.0, 0.0], P0 = 1e-5 * diagm([1.0, 10.0]),
    x_lb = [-pi/2, -10.0], x_ub = [pi/2, 10.0],
    u_lb = [0.0, 0.0],     u_ub = [30.0, 30.0],
)

# 3. Formulate and solve
det_prob   = DetProblem(data, f_rhs, ell, phi)
sol_det    = solve(det_prob)

soffc_prob = SOFFCProblem(data, f_rhs, G_rhs, g_obs, H_obs, ell, phi)
guess      = complete_guess(soffc_prob, states(sol_det), controls(sol_det))
sol_soffc  = solve(soffc_prob; guess=guess)  # method=:full_kkt

println("Objective: ", sol_soffc.objective)
```

### Reduced midpoint solves

To keep all three problems on a common midpoint grid, reuse the functions
and data above. Each call accepts a nominal trajectory through `guess`.
The SOOC solve uses the process diffusion `G_rhs` and needs no sensor model.

```julia
method = :reduced_kkt
sooc_prob = SOOCProblem(data, f_rhs, G_rhs, ell, phi)
det = solve(det_prob; method)
sooc = solve(sooc_prob; method, guess=det)
soffc = solve(soffc_prob; method, guess=sooc)

P_final = sooc.nlp.P(sooc.tf)  # open-loop state covariance
gain = soffc.nlp.L(soffc.tf / 2)
```

These solves use `:blocktridiag` for fixed and free final time. Det and SOOC
default to exact curvature and SOFFC to SR1. For SOFFC, `noise_order=0`
defaults to `:cost_to_go`. Setting `noise_order=1` selects `:covariance`.
Reduced covariance requires a fixed horizon and eliminates time-varying
feedback by default. Choose `gain_policy=:explicit` for one held gain per
interval or for gain bounds. This selects MUMPS with `linear_solver=:auto`.
See the [solver guide](docs/src/guide.md#full-and-reduced-kkt-systems)
for moment grids, Hessian choices and sampling the results.

## Documentation

To follow the reduced gradient in the source, start with the
[Padé step and adjoints](docs/src/formulation.md#how-the-cost-is-evaluated).
The [kernel notation table](docs/src/internals.md#reading-the-reduced-kernels)
maps each matrix to its Julia name and workspace field.

From this directory, build the documentation on Julia 1.12 or later with [Documenter.jl](https://documenter.juliadocs.org).

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The site lands in `docs/build/`; open `index.html`.  The sources are in
[`docs/src/`](docs/src/):

| page | what is in it |
|---|---|
| [index.md](docs/src/index.md) | overview, quick start, function signatures |
| [formulation.md](docs/src/formulation.md) | the mathematics and what is lifted |
| [guide.md](docs/src/guide.md) | guesses, scaling, parameters, free horizon, caching |
| [api.md](docs/src/api.md) | every exported name |
| [backends.md](docs/src/backends.md) | CPU and GPU, code generation, linear solvers |
| [internals.md](docs/src/internals.md) | variable layout, the oracle, the engine |

## Tests

Run the regression suite from this directory.

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

The default suite checks reduced midpoint with 6 and 12 SR1 updates on
two saved double cart-pole trajectories. Set `SOFFC_PROBLEM_TESTS=true`
to include the full swing-up from a fresh open-loop solve and the inverted
forearm, cart-pole and planar-arm problems. The examples initialize SOFFC from a
deterministic or stochastic open-loop solution. To run just the planar arm,
including the divergent-field cases, use the test environment.

```bash
julia --project=test -e 'using Pkg; Pkg.instantiate()'
OPENBLAS_NUM_THREADS=1 julia --project=test --threads=4 test/problems/planar_arm.jl
```
