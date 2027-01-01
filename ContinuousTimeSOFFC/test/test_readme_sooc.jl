using ContinuousTimeSOFFC

backend = JuMPBackend(optim=:madnlp, helper_path=:tracing)

const problem_name = "cartpole"

# ── Parameters ───────────────────────────────────────────────────────────────
par = (;
    mp = 0.01,  # pole mass [kg]
    mc = 1.0,   # cart mass [kg]
    l  = 0.5,   # pole half-length [m]
    g  = 9.81,  # gravity [m/s²]
    σ  = 0.01,  # motor-noise amplitude
    η  = 0.01,  # observation-noise amplitude
)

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

# ── Dimensions and settings ───────────────────────────────────────────────────
dim = (; N=101, nx=4, nu=1, nw=2)

prob = build_problem(;
    problem_name, dim, par, dynamics, costs,
    u_min=[-50.0], u_max=[50.0],
    x_min=[-10.0, -2π, -50.0, -50.0],
    x_max=[10.0, 2π, 50.0, 50.0],
    x0=zeros(4), P0=1e-4 * eye(4),    # initial state covariance
    T=3.0,
)

sooc = build_sooc(prob, backend)

solve!(sooc; init=0.5)

# Optimal mean trajectory and open-loop covariance
sooc.sol.x   # nx × N  mean states
sooc.sol.p   # nc × N  vech(P)
sooc.sol.u   # nu × N
sooc.sol.t   # time grid
sooc.cost    # optimal cost value
