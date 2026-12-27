# Getting started

Swing a cartpole from hanging down to upright in one second. The cart force
is the only control. The controller observes the cart position and pole angle
through noisy sensors.

## Problem definition

The physical state is `s=[x, θ, ẋ, θ̇]`. Set the control and state limits, initial uncertainty and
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

Define the dynamics and process noise, the running and terminal costs,
and the observations and sensor noise. Here `xᵣ` is the reference state.

```julia
function dynamics(s, u, t, ξ, xᵣ; ocp)
    (; mp, mc, l, g, σ) = ocp.par
    _, θ, ẋ, θ̇ = s
    D = mc + mp * sin(θ)^2
    ẍ = (u[1] + mp * sin(θ) * (l * θ̇^2 + g * cos(θ))) / D
    θ̈ = -(g * sin(θ) + ẍ * cos(θ)) / l
    f = [ẋ, θ̇, ẍ, θ̈]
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

outputs(s, t, ξ; ocp) = (s[1:2], ocp.par.η * eye(2))

prob = build_problem(; problem_name="cartpole", dim, par, set, dynamics, costs, outputs)
```

## Solve and inspect the controller

Solve the deterministic problem first. Use its trajectory to initialise
the stochastic controller with feedback from noisy observations.

```julia
det = build_det(prob)
solve!(det; init=0.0)
is_solved(det) || error("Deterministic solve failed")

soffc = build_soffc(prob)
solve!(soffc; init=det.sol)
is_solved(soffc) || error("SOFFC solve failed")

soffc.sol.x, soffc.sol.u  # mean states and feedforward controls
soffc.lqg.L, soffc.lqg.K  # control and Kalman gains
soffc.cost                # expected cost
```

## What else can I try?

- Use `build_sooc(prob)` for stochastic open-loop control. Only `build_soffc` requires `outputs`.
- [Simulate the controller](solutions.md) with `simulate!` or inspect the covariances.
- [Explore model and solver options](options.md) such as a free final time, chance constraints and the Exa backend.
- See the [API reference](api.md) for all arguments and defaults.
