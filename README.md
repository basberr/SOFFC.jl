# SOFFC.jl: Stochastic Optimal Feedforward-Feedback Control

Julia package to find approximate solutions of stochastic optimal control problems with partial observations based on statistical linearization.

See each package's `README.md` and `docs/` for the mathematical formulation and tutorials.

## Packages

This repository holds three Julia packages, each in its own folder, and an umbrella
package `SOFFC` that installs them all.

| Package | Folder | What it does |
|---|---|---|
| `ContinuousTimeSOFFC` | [`ContinuousTimeSOFFC/`](ContinuousTimeSOFFC) | Continuous-time problems; the user API (`Ocp`, `build_soffc`, `solve!`, …), modelled with JuMP |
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

### HSL linear solvers (optional)

MUMPS is the default linear solver but it is often not the best choice for speed concerns (especially for large scale problems).

The HSL solvers (MA27, MA57, MA97, …) may be faster but need a licence from [HSL](https://licences.stfc.ac.uk/products/Software/HSL/LibHSL); follow the [Ipopt.jl instructions](https://github.com/jump-dev/Ipopt.jl), then load `MadNLPHSL` (MadNLP) or `HSL_jll` (Ipopt) before solving. HSL is always a separate, licensed installation: the `HSL_jll` that Julia's registry provides is only a placeholder without the HSL routines.

## Paper scripts

[`papers/`](papers) holds the scripts behind published results. It is a Julia environment (not a package) that uses the three packages from this repository through relative paths, so it needs a clone of the whole repository:

```sh
git clone https://github.com/basberr/SOFFC.jl
cd SOFFC.jl
```

The first time, install the environment (this takes several minutes); then run a script.
Each script reads and writes its files in its own folder, so it can be started from any
directory.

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

The number of threads is the `julia.NumThreads` setting of the extension.

| Script folder | Package |
|---|---|
| `inverted_forearm` | `ContinuousTimeSOFFC` |
| `planar_arm` | `ContinuousTimeSOFFC` |
| `wrist_pert` | `DiscreteTimeSOFFC` |

The scripts solve with MA97 when a licensed HSL is installed in this environment, and with
MUMPS otherwise (`LINEAR_SOLVER` at their top). To install HSL here, run
`Pkg.develop(path="<path to your licensed HSL_jll.jl>")` once in the `papers` environment.

The scripts draw their figures with CairoMakie, which only this environment installs.

For `planar_arm` and `wrist_pert`, pre-computed warm-start files in `iniguess/` are
tracked by git and loaded by default (`init = :file`) to ensure reliable convergence;
keep those folders intact when running those scripts. Other generated results (`*.jld2`),
`inverted_forearm/iniguess/`, and `figures/` are not tracked by git.

## References

This work is inspired by a series of previous works using statistical linearization to solve stochastic optimal control problems applied to human sensorimotor control: 

- B Berret, F Jean, Stochastic optimal open-loop control as a theory of force and impedance planning via muscle co-contraction, PLOS Computational Biology, 2020
- B Berret, F Jean, Efficient computation of optimal open-loop controls for stochastic systems, Automatica, 2020
- B Berret, A Conessa, N Schweighofer, E Burdet, Stochastic optimal feedforward-feedback control determines timing and variability of arm movements with or without vision, PLOS Computational Biology, 2021
- B Berret, D Verdel, E Burdet, F Jean, Co-contraction embodies uncertainty: An optimal feedforward strategy for robust motor control, PLOS Computational Biology, 2024
- B Berret, F Jean, Stochastic Optimal Feedforward-Feedback Control for Partially Observable Sensorimotor Systems, arXiv:2603.04994, 2026

## Authorship

SOFFC.jl is developed by Bastien Berret, with the help of frontier AI models (from Claude, Gemini or ChatGPT). The package `ContinuousTimeSOFFCExa` has been entirely written with the help of AI: its purpose was to explore alternative implementations for maximal speed and robustness given the  problem's structure. The author sets the goals, the method and the design decisions, and reviews and validates the results on test problems with previously known solutions.

## Licence

MIT, see [LICENSE](LICENSE).
