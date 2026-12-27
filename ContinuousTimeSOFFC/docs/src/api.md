# API reference

## Problem setup

```@docs
Dimensions
Parameters
Settings
build_problem
CompiledProblem
Ocp
AbstractParams
```

## Compiling model functions

```@docs
build_funcs
```

## Choosing a formulation

[`build_det`](@ref), [`build_sooc`](@ref) and [`build_soffc`](@ref) reuse the
parameters and compiled functions of the same [`CompiledProblem`](@ref).
Each stores the selected backend and allocates its own solution arrays.
The first [`solve!`](@ref) assembles the optimisation model and runs the solver.

```@docs
build_det
build_sooc
build_soffc
```

## Linearising around a trajectory

```@docs
build_lqg
```

## Solving

```@docs
solve!
is_solved
set_par!
```

## Simulation

```@docs
Traj
simulate!
```

## Data structures

```@docs
AbstractSolution
DetSolution
SoocSolution
SoffcSolution
Funcs
Det
Sooc
Soffc
Lqg
OrthogonalCollocation
```

## Save / load

```@docs
saveload
```

## Utilities

```@docs
eye
blkdiag
idiag
vech
unvech
shorten
set_directories
```

## Backends

```@docs
AbstractBackend
JuMPBackend
ExaBackend
```

## Advanced

```@docs
Iniguess
build_iniguess
reset_model!
compute_cost!
get_filename
```
