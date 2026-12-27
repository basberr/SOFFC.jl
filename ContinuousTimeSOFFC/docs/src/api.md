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

## Building the solver

```@docs
build_funcs
build_det
build_soffc
build_sooc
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
