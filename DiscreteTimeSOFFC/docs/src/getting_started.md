# Getting started

Swing a cartpole from hanging down to upright in one second. The cart force
is the only control. The controller observes the cart position `q` and pole angle `θ`
through noisy sensors.

## Problem definition

The state is `x = [q, θ, q̇, θ̇]`. Define the tracking target and weights in `costs`.
Supply the same continuous-time rates as in `ContinuousTimeSOFFC`. The package
applies the time-step and noise scaling internally.

```julia
using DiscreteTimeSOFFC

dim = (; N=101, nx=4, nu=1, ny=2, nw=4)
par = (; mp=0.01, mc=1.0, l=0.5, g=9.81, σ=0.05, η=0.01)
function dynamics(x, u, t, p)
    (; mp, mc, l, g, σ) = p
    q, θ, q̇, θ̇ = x
    D = mc + mp * sin(θ)^2
    q̈ = (u[1] + mp * sin(θ) * (l * θ̇^2 + g * cos(θ))) / D
    θ̈ = -(g * sin(θ) + q̈ * cos(θ)) / l
    f = [q̇, θ̇, q̈, θ̈]
    G = [0  0  0         0
         0  0  0         0
         1  0  σ*u[1]/D  0
         0  1  0        -σ*u[1]*cos(θ)/(l*D)]
    return f, G
end

function costs(x, u, t, p)
    # Track an upright pole at rest.
    q = 6.0 * (x[2] - π)^2 + 0.3 * (x[3]^2 + x[4]^2)
    return q + 0.5 * u[1]^2, q
end

outputs(x, t, p) = (x[1:2], p.η * eye(2))

prob = build_problem(;
    problem_name="cartpole", dim, par, dynamics, costs, outputs,
    T=1.0, x0=zeros(dim.nx), P0=1e-4 * eye(dim.nx),
    u_min=[-50.0], u_max=[50.0],
    x_min=[-10.0, -2π, -50.0, -50.0],
    x_max=[ 10.0,  2π,  50.0,  50.0],
)
```

## Choose a formulation

[`build_problem`](@ref) compiles the model once. Choose any of the three
builders below. Each returns a problem with its own solution storage.

```julia
deter = build_det(prob)    # deterministic open-loop control
sooc  = build_sooc(prob)   # stochastic optimal open-loop control
soffc = build_soffc(prob)  # stochastic optimal feedforward-feedback control
```

Both open-loop formulations plan the cart force in advance. The deterministic
plan ignores noise. SOOC accounts for initial uncertainty and process noise.
SOFFC uses noisy measurements to adjust the force during the swing, so only
[`build_soffc`](@ref) requires `outputs`.

## Solve and inspect the controller

[`solve!`](@ref) runs the optimisation and stores the result in the problem.
Here we use the deterministic solution as an optional starting point for SOFFC.

```julia
solve!(deter; init=0.0)
is_solved(deter) || error("Deterministic solve failed")

solve!(soffc; init=deter.sol)
is_solved(soffc) || error("SOFFC solve failed")

soffc.sol.x, soffc.sol.u  # mean states and feedforward controls
soffc.lqg.L, soffc.lqg.K  # control and Kalman gains
soffc.cost                # expected cost
```

## What else can I try?

- Try `solve!(sooc; init=0.0)` to plan under uncertainty without feedback.
- [Simulate the controller](solutions.md) with `simulate!` or inspect the covariances.
- [Explore model and solver options](options.md) such as time stepping, chance constraints and solver selection.
- See the [API reference](api.md) for all arguments and defaults.
