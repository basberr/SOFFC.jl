# ContinuousTimeSOFFCExa

Plan a continuous-time motion with deterministic controls, stochastic
open-loop controls or feedback on a noisy state estimate. The package uses
[ExaModels](https://github.com/exanauts/ExaModels.jl) and
[MadNLP](https://github.com/MadNLP/MadNLP.jl).

## Choose a solver

In SOFFC, a change in the planned motion also changes the uncertainty
and the cost of feedback. The matrices describing these effects grow
quadratically with the state dimension. **Where should we solve their
equations?**

At each Newton step, MadNLP solves a linear system called the
Karush–Kuhn–Tucker (KKT) system. The three approaches differ in what
goes into this system and how it is solved.

| Approach | What happens to the matrix equations? |
|---|---|
| [Full KKT](backends.md) with a sparse direct solver | MadNLP keeps the matrices as variables and their equations as constraints. The solver factors the full system. Examples include MUMPS, MA97 and cuDSS. |
| Full KKT with [`:sweeps`](@ref "Structured sweeps") | MadNLP builds the same system. Inside the linear solve, sweeps recover the matrix increments, so only a smaller block needs direct factorization. |
| [Reduced KKT](reduced.md) | The solver computes the matrices for each trial plan before MadNLP builds the KKT system. Their effect enters through the cost and its derivatives. |

Switching between a direct solver and sweeps keeps the same implicit Euler problem.
Switching to reduced KKT also changes the discretization to implicit
midpoint. `solve` defaults to full KKT and [`solve_chance`](chance.md)
to reduced KKT. Both support fixed or optimized duration.

## Installation

In Julia 1.12 or later, press `]` and run

```julia
pkg> add https://github.com/basberr/SOFFC.jl:ContinuousTimeSOFFCExa
```

Already have a `ContinuousTimeSOFFC` model? See [Using Exa with
ContinuousTimeSOFFC](bridge.md) to solve it with `ExaBackend`.

## Quick start

Two opposing actuators stabilize a pendulum. The controller observes
angle and angular velocity through noisy sensors.

```julia
using ContinuousTimeSOFFCExa, LinearAlgebra

f(x,u,t) = [x[2], (u[1] - u[2] - x[2] - (u[1] + u[2])*x[1] + 9.81*sin(x[1])) / 0.336]
G(x,u,t) = reshape([0.0, 0.1], 2, 1)
g(x,t) = [x[1], x[2]]
H(x,t) = Matrix(0.1I, 2, 2)
phi(x,t) = 1e4*x[1]^2 + 1e3*x[2]^2
l(x,u,t) = phi(x,t) + u[1]^2 + u[2]^2

data = ProblemData(; problem_name="pendulum", nx=2, nu=2, nw=1, ny=2,
    N=501, T=5.0, x0=zeros(2), P0=diagm([1e-5, 1e-4]),
    x_lb=[-pi/2, -10.0], x_ub=[pi/2, 10.0],
    u_lb=zeros(2), u_ub=fill(30.0, 2))

prob = SOFFCProblem(data, f, G, g, H, l, phi)
guess = complete_guess(prob, 5.0)

function solve_both(prob, guess)
    full = solve(prob; method=:full_kkt, linear_solver=:sweeps,
                 autoscale=true, guess, tol=1e-8)
    mid = solve(prob; method=:reduced_kkt, guess, tol=1e-8)
    return full, mid
end

solve_both(prob, guess);              # Warm up both methods in this session
full, mid = solve_both(prob, guess)   # Repeat from the original guess

for (method, sol) in ((:full_kkt, full), (:reduced_kkt, mid))
    seconds_per_iter = sol.iter > 0 ? sol.time / sol.iter : missing
    @show method sol.status sol.objective sol.iter sol.time seconds_per_iter
end
```

The first solve can include Julia compilation in `sol.time`. For timing,
report the second solve from the same guess. For a single solution,
skip the warm-up call.

`linear_solver=:sweeps` applies only to full KKT. The reduced solve
selects `:blocktridiag` here. The two objectives can differ slightly
because the methods use different time discretizations.

See [problem setup](formulation.md) to adapt the model and
[results and restarts](guide.md) to inspect or reuse a solution.
