# API reference

## Problem setup

```@docs
Dimensions
Parameters
Settings
build_problem
CompiledProblem
AbstractParams
Ocp
```

## Building the solver

```@docs
build_funcs
build_det
build_sooc
build_soffc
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
```

## Advanced

```@docs
Iniguess
build_iniguess
reset_model!
compute_cost!
get_filename
```
