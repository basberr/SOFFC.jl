# Getting started

Swing a cartpole from hanging down to upright in one second. The cart force
is the only control. The controller observes the cart position `q` and pole angle `θ`
through noisy sensors.

## Problem definition

The physical state is `s = [q, θ, q̇, θ̇]`. Set the control and state limits, initial uncertainty and
cost weights directly in [`Settings`](@ref).

```julia
using ContinuousTimeSOFFC

dim = Dimensions(N=101, ns=4, nu=1, ny=2, nw=4)
par = Parameters(mp=0.01, mc=1.0, l=0.5, g=9.81, σ=0.05, η=0.01)
set = Settings(
    T = 1.0,
    s0 = zeros(dim.ns), P0 = 1e-4 * eye(dim.ns),
    umin = [-50.0], umax = [50.0],
    smin = [-10.0, -2π, -50.0, -50.0],
    smax = [ 10.0,  2π,  50.0,  50.0],
    Q  = diagm([0.0, 6.0, 0.3, 0.3]),
    Qf = diagm([0.0, 6.0, 0.3, 0.3]),
    R  = [0.5;;],
    ref = (t, tf) -> [0.0, π, 0.0, 0.0],
)
```

The basic callbacks receive the state `x = [s; ξ]` and parameters `p`.
Here `x = s`. For tracking, use `costs(x, u, t, p, xᵣ)`. This example uses
the general form to read the weights from `ocp.set`.

```julia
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

function costs(s, u, t, ξ, xᵣ; ocp)
    (; Q, Qf, R) = ocp.set
    e = s - xᵣ
    return e' * Q * e + u' * R * u, e' * Qf * e
end

outputs(x, t, p) = (x[1:2], p.η * eye(2))

prob = build_problem(; problem_name="cartpole", dim, par, set, dynamics, costs, outputs)
```

## Choose a formulation

[`build_problem`](@ref) compiles the model once. Choose any of the three
builders below. Each returns a problem with its own solution storage.

```julia
deter = build_det(prob)    # deterministic open-loop control
sooc  = build_sooc(prob)   # stochastic open-loop control
soffc = build_soffc(prob)  # stochastic feedforward and feedback control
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
- [Explore model and solver options](options.md) such as a free final time, chance constraints and the Exa backend.
- See the [API reference](api.md) for all arguments and defaults.
