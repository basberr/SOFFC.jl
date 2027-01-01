# SOFFC.jl: Stochastic Optimal Feedforward-Feedback Control

Julia package to find approximate solutions of stochastic optimal control problems with partial observations based on statistical linearization.

See each package's `README.md` and `docs/` for the mathematical formulation and tutorials.

## Packages

This repository holds three Julia packages, each in its own folder, and an umbrella
package `SOFFC` that installs them all.

| Package | Folder | What it does |
|---|---|---|
| `ContinuousTimeSOFFC` | [`ContinuousTimeSOFFC/`](ContinuousTimeSOFFC) | Continuous-time problems; the user API (`build_problem`, `build_soffc`, `solve!`, …), modelled with JuMP |
| `ContinuousTimeSOFFCExa` | [`ContinuousTimeSOFFCExa/`](ContinuousTimeSOFFCExa) | Structured solver route for continuous-time problems (ExaModels + MadNLP); used by `ContinuousTimeSOFFC` as `ExaBackend` |
| `DiscreteTimeSOFFC` | [`DiscreteTimeSOFFC/`](DiscreteTimeSOFFC) | Discrete-time problems |

## Installation

Julia 1.13 or later is needed for the umbrella package.

Everything:

```julia
pkg> add https://github.com/basberr/SOFFC.jl
```

```julia
using SOFFC.ContinuousTime      # ContinuousTimeSOFFC
# or
using SOFFC.DiscreteTime        # DiscreteTimeSOFFC
```

One package only (the folder name follows the colon):

```julia
pkg> add https://github.com/basberr/SOFFC.jl:ContinuousTimeSOFFC
```

```julia
using ContinuousTimeSOFFC
```

To use `ExaBackend` this way, add `ContinuousTimeSOFFCExa` as well
(`add https://github.com/basberr/SOFFC.jl:ContinuousTimeSOFFCExa`).

The discrete-time version can be installed similarly: 

```julia
pkg> add https://github.com/basberr/SOFFC.jl:DiscreteTimeSOFFC
```

```julia
using DiscreteTimeSOFFC
```

## Define a problem once

The [continuous](ContinuousTimeSOFFC/README.md#getting-started) and
[discrete](DiscreteTimeSOFFC/README.md#getting-started) packages use the same
construction API. Load either package to run this example.

An overdamped spring with unit damping has one state, the displacement `x[1]`.
The two controls are the applied force `f` and the added stiffness `k`.
Increasing the total stiffness `p.k0 + k` helps suppress random
displacements, even when the mean is zero.

```julia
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

## Paper scripts

[`papers/`](papers) holds the scripts behind published results. It is a Julia environment (not a package) that uses the three packages from this repository through relative paths, so it needs a clone of the whole repository:

```sh
git clone https://github.com/basberr/SOFFC.jl
cd SOFFC.jl
```

The first time, install the environment (this takes several minutes); then run a script.
Each script reads and writes its files in its own folder, so it can be started from any directory.

**From a terminal**, at the root of the repository:

```sh
julia --project=papers -e 'using Pkg; Pkg.instantiate()'
julia --project=papers papers/inverted_forearm/run.jl
```

**From the Julia REPL**, started in the `papers` folder:

```julia
pkg> activate .
pkg> instantiate
julia> include("inverted_forearm/run.jl")
```

(`]` enters the `pkg>` prompt, backspace leaves it.)

**In VS Code** with the [Julia extension](https://www.julia-vscode.org/):

1. *File › Open Folder…* and choose the `papers` folder. The status bar should show
   `Julia env: papers`; if it does not, click it and choose the `papers` folder.
2. Start the REPL (*Julia: Start REPL* in the command palette) and run
   `using Pkg; Pkg.instantiate()` once.
3. Open a script, e.g. `inverted_forearm/run.jl`, and run it with
   *Julia: Execute File in REPL* (the ▶ button at the top right of the editor).
   The figures appear in the plot pane and are also saved to the script's `figures/` folder.

To build the model alone, run the beginning of each `run.jl` through the
`build_problem` call. The grid and parameters are defined there. Bounds
and initial conditions live in `settings.jl`. Use a separate Julia session
for each example because the scripts share callback names.

## References

This work is inspired by a series of previous works using statistical linearization to solve stochastic optimal control problems applied to human sensorimotor control: 

- B Berret, F Jean, Stochastic optimal open-loop control as a theory of force and impedance planning via muscle co-contraction, PLOS Computational Biology, 2020
- B Berret, F Jean, Efficient computation of optimal open-loop controls for stochastic systems, Automatica, 2020
- B Berret, A Conessa, N Schweighofer, E Burdet, Stochastic optimal feedforward-feedback control determines timing and variability of arm movements with or without vision, PLOS Computational Biology, 2021
- B Berret, D Verdel, E Burdet, F Jean, Co-contraction embodies uncertainty: An optimal feedforward strategy for robust motor control, PLOS Computational Biology, 2024
- B Berret, F Jean, Stochastic Optimal Feedforward-Feedback Control for Partially Observable Sensorimotor Systems, arXiv:2603.04994, 2026

## Authorship

SOFFC.jl is developed by Bastien Berret with assistance from frontier AI models (such as Claude Opus 5.5, Gemini Neon, and ChatGPT Astra 6.3). The `DiscreteTimeSOFFC` and `ContinuousTimeSOFFC` packages were initially developed manually, with AI used for code improvements. Note that the `ContinuousTimeSOFFCExa` package was entirely vibe-coded and should be considered experimental.

## Licence

MIT, see [LICENSE](LICENSE).
