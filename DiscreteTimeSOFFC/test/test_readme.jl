using DiscreteTimeSOFFC

const problem_name = "cartpole"

# ── Parameters ───────────────────────────────────────────────────────────────
par = Parameters(mp = 0.01,   # pole mass [kg]
       mc = 1.0,    # cart mass [kg]
        l = 0.5,    # pole half-length [m]
        g = 9.81,   # gravity [m/s²]
        σ = 0.01,  # motor-noise amplitude
        η = 0.01)   # observation-noise amplitude

# ── Problem functions ─────────────────────────────────────────────────────────
#
# State:   s = [x_cart, θ, ẋ_cart, θ̇]   (ns = 4)
# Control: u = [F]                      (nu = 1)
# Output:  y = [x_cart, θ]              (ny = 2)

function dynamics(x, u, t, p)
    (; mp, mc, l, g, σ) = p
    _, θ, ẋ, θ̇ = x
    D = mc + mp * sin(θ)^2
    f = [ẋ;
         θ̇;
         (mp * sin(θ) * (l * θ̇^2 + g * cos(θ)) + u[1]) / D;
         (-mp * l * θ̇^2 * cos(θ) * sin(θ) - (mc + mp) * g * sin(θ) - u[1] * cos(θ)) / (l * D)]
    G = [ 0 0; 0 0; σ*u[1]/D  0; 0  -σ*u[1]*cos(θ)/(l*D)]
    return f, G
end

function costs(s, u, t, ξ, xᵣ; ocp)
    (; Q, Qf, R) = ocp.set
    x = s
    ℓ = u' * R * u + (x - xᵣ)' * Q  * (x - xᵣ)
    ϕ =              (x - xᵣ)' * Qf * (x - xᵣ)
    return ℓ, ϕ
end

outputs(x, t, p) = (x[1:2], p.η * eye(2))

# ── Dimensions and settings ───────────────────────────────────────────────────
dim = Dimensions(N=101, ns=4, nξ=0, nu=1, ny=2, nw=2)

set = Settings(
    umin = [-50.0], umax = [50.0],
    smin = [-10.0, -2π, -50.0, -50.0],
    smax = [ 10.0,  2π,  50.0,  50.0],
    Q    = diagm([0.0, 6.0, 0.3, 0.3]),
    Qf   = diagm([0.0, 6.0, 0.3, 0.3]),
    R    = [0.5;;],
    s0   = zeros(4),
    P0   = 1e-4 * eye(4),          # initial state covariance (used by levels 2 & 3)
    T    = 3.0,
    ref  = (t, T) -> [0.0, π, 0.0, 0.0])   # target: upright pole at rest

prob = build_problem(; problem_name, dim, par, set, dynamics, costs, outputs)

deter = build_det(prob)
solve!(deter; init=0.0)

# Optimal mean trajectory
deter.sol.x     # nx × N
deter.sol.u     # nu × N
deter.sol.t     # time grid
deter.cost      # optimal cost value