# Same problem as test_readme_soffc.jl, solved with the ExaModels backend.
# Only the backend changes: the user functions, dimensions and settings are identical.
# The backend is given to build_det/build_soffc (build_funcs is backend-agnostic).
using ContinuousTimeSOFFC
using ContinuousTimeSOFFCExa   # loads the ExaBackend extension

backend = ExaBackend(linear_solver=:sweeps, device=nothing, eval_on=:host)

const problem_name = "cartpole"

# ── Parameters ───────────────────────────────────────────────────────────────
par = Parameters(mp=0.01,   # pole mass [kg]
    mc=1.0,    # cart mass [kg]
    l=0.5,    # pole half-length [m]
    g=9.81,   # gravity [m/s²]
    σ=0.01,  # motor-noise amplitude
    η=0.01)   # observation-noise amplitude

# ── Problem functions ─────────────────────────────────────────────────────────
#
# State:   x = [q, θ, q̇, θ̇]   (nx = 4)
# Control: u = [F]            (nu = 1)
# Output:  y = [q, θ]         (ny = 2)

function dynamics(x, u, t, p)
    (; mp, mc, l, g, σ) = p
    q, θ, q̇, θ̇ = x
    D = mc + mp * sin(θ)^2
    q̈ = (u[1] + mp * sin(θ) * (l * θ̇^2 + g * cos(θ))) / D
    θ̈ = -(g * sin(θ) + q̈ * cos(θ)) / l
    f = [q̇, θ̇, q̈, θ̈]
    G = [0 0; 0 0; σ*u[1]/D 0; 0 -σ*u[1]*cos(θ)/(l*D)]
    return f, G
end

function costs(x, u, t, p)
    q = 6.0 * (x[2] - π)^2 + 0.3 * (x[3]^2 + x[4]^2)
    return q + 0.5 * u[1]^2, q
end

outputs(x, t, p) = (x[1:2], p.η * eye(2))

# ── Dimensions and settings ───────────────────────────────────────────────────
dim = Dimensions(N=301, nx=4, nξ=0, nu=1, ny=2, nw=2)

prob = build_problem(;
    problem_name, dim, par, dynamics, costs, outputs,
    u_min=[-50.0], u_max=[50.0],
    x_min=[-10.0, -2π, -50.0, -50.0],
    x_max=[10.0, 2π, 50.0, 50.0],
    x0=zeros(4), P0=1e-4 * eye(4),    # initial state covariance
    T=3.0,
)

# Recommended initial guess: the deterministic solution, completed by an LQG solve
deter = build_det(prob, backend)

solve!(deter)

soffc = build_soffc(prob, backend)

solve_opts = (;
    max_iter=200,
    tol=1e-8,
    warm_start=true,
    mu_adaptive=false,
    nlp_scaling=false,
    autoscale=true,
    save_inifile=false,
    chol=false,
    iterative=false
)

solve!(soffc; init=deter.sol, solve_opts...)