# ContinuousTimeSOFFCExa

Continuous-time Stochastic Optimal Feedforward-Feedback Control (SOFFC), Stochastic Optimal Open-Loop Control (SOOC), and deterministic trajectory optimization in Julia, built on [ExaModels.jl](https://github.com/exanauts/ExaModels.jl) and [MadNLP.jl](https://github.com/MadNLP/MadNLP.jl).

Part of [SOFFC.jl](https://github.com/basberr/SOFFC.jl): `ContinuousTimeSOFFC` uses it through [`ExaBackend`](docs/src/bridge.md), and it can also be used directly.

> **Notice.** This package is experimental and vibe-coded. Its author sets the goals, the method and the design decisions, and reviews and validates the results. The code, tests and documentation are mostly written by Claude Opus 5.5, Gemini Neon and ChatGPT Astra 6.3. The goal of this package is to experiment quickly and identify an implementation that is both fast and robust to solve approximate SOFFC problems, maximally exploiting their mathematical structure.

## Installation

The instructions below use Julia 1.12 or later.

```julia
pkg> add https://github.com/basberr/SOFFC.jl:ContinuousTimeSOFFCExa
```

Install the whole toolbox with `pkg> add https://github.com/basberr/SOFFC.jl` (Julia 1.13 or later) and load it with `using SOFFC`.

## Choose a method

Start with the [runnable pendulum example](docs/src/index.md#quick-start)
or [define your own problem](docs/src/formulation.md). Both methods support
deterministic, stochastic open-loop and partially observed feedback control.

| Approach | How it computes a Newton step |
|---|---|
| [Full KKT](docs/src/backends.md) with a sparse direct solver | Factors the full system. Options include MUMPS and MA97 on CPU and cuDSS on NVIDIA GPUs. |
| Full KKT with [structured sweeps](docs/src/backends.md#structured-sweeps) | Solves the same system by sweeping through time for the matrix increments and factoring a smaller block. |
| [Reduced KKT](docs/src/reduced.md) | Uses implicit midpoint and computes the matrix trajectories internally before forming the KKT system. |

```julia
direct = solve(prob; method=:full_kkt, linear_solver=:mumps, autoscale=true, guess)
swept  = solve(prob; method=:full_kkt, linear_solver=:sweeps, autoscale=true, guess)
mid    = solve(prob; method=:reduced_kkt, guess)
```

See [results and restarts](docs/src/guide.md) for repeated solves,
[state chance constraints](docs/src/chance.md) for probability targets
and the [API reference](docs/src/api.md) for exported functions.

## Source layout

Start at [`solve`](src/api.jl) to follow a solve, or see
[`ContinuousTimeSOFFCExa.jl`](src/ContinuousTimeSOFFCExa.jl) for exports and include order.

| Directory | Contents |
|---|---|
| [`src/`](src/) | Shared API, engines, parameters, evaluation, caching, solver options, restarts and results |
| [`symbolic/`](src/symbolic/) | Symbolic expressions, derivatives, trace keys and kernel generation |
| [`full/`](src/full/) | Full KKT model, oracles, scaling, domain checks and MadNLP setup |
| [`sweeps/`](src/sweeps/) | Structured full KKT solver, projected PCG and MadNLP integration |
| [`linalg/`](src/linalg/) | Shared Lyapunov and block-tridiagonal solvers, KKT layout and ordering |
| [`initialization/`](src/initialization/) | Initial values, moment and gain recursions, restoration and saved warm starts |
| [`reduced/`](src/reduced/) | Implicit midpoint formulation, adjoints, curvature and reduced KKT solver |
| [`chance/`](src/chance/) | Chance events, terminal regions, outer iterations and full KKT penalties |

[`solve`](src/api.jl) and [`build_solver`](src/solver.jl) share `_setup_solver`,
which selects the KKT method, prepares the [engine](src/engine.jl) and builds
the MadNLP solver. Both KKT methods default to `max_iter=500`.
For chance constraints this limit applies to each inner solve.
Both methods support [parameter and boundary updates](src/parameters.jl).
[`resolve!` and `solve_continuation`](src/resolve.jl) reuse a compatible solver
across successive solves.

[`symbolic/build.jl`](src/symbolic/build.jl) generates the node expressions.
[`caching.jl`](src/caching.jl) manages the disk and session caches.
[`evaluation.jl`](src/evaluation.jl) evaluates generated coefficients and
cost weights at a physical state for initialization and diagnostics.

For reduced KKT, [`midpoint.jl`](src/reduced/midpoint.jl) assembles the problem
and selects the moment grid. [`coefficients.jl`](src/reduced/coefficients.jl)
generates and caches the midpoint kernels. [`solution.jl`](src/reduced/solution.jl)
reconstructs physical trajectories and feedback gains from the solver output.

Both formulations separate numerical evaluation ([full oracle](src/full/oracle.jl),
[reduced oracle](src/reduced/oracle.jl)) from ExaModels registration
([full model](src/full/model.jl), [reduced model](src/reduced/model.jl)).
In the reduced oracle, `build_oracle` handles SOOC, `:cost_to_go` and
`:covariance` with eliminated gains. Only `:covariance` with
`gain_policy=:explicit` uses `covariance_oracle` to add gain variables
and connect the [covariance recursions](src/reduced/covariance.jl) to the objective.

## Build the manual

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Open `docs/build/index.html`.

## Tests

Run the default suite from this directory.

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

The suite uses small models to check derivatives, full and reduced KKT solves,
warm starts, scaling and chance constraints. The [mass-spring model](test/plant.jl)
exercises a state-dependent mass matrix. The [chance problems](test/chance_problems.jl)
include a scalar integrator with an analytical reference solution that both
KKT methods must match.

For the full suite, enable the extended comparisons. These exercise additional
Float32 configurations, free-duration chance constraints, large grids, and
combinations of solvers, feedback policies and terminal regions.

```bash
SOFFC_EXTENDED_TESTS=true julia --project=. -e 'using Pkg; Pkg.test()'
```
