using ContinuousTimeSOFFC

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
# State:   x = [q, θ, q̇, θ̇]   (nx = 4)
# Control: u = [F]            (nu = 1)
# Output:  y = [q, θ]         (ny = 2)
# t = optional explicit time dependence

function dynamics(x, u, t, p)
    (; mp, mc, l, g, σ) = p
    q, θ, q̇, θ̇ = x
    D = mc + mp * sin(θ)^2
    q̈ = (u[1] + mp * sin(θ) * (l * θ̇^2 + g * cos(θ))) / D
    θ̈ = -(g * sin(θ) + q̈ * cos(θ)) / l
    f = [q̇, θ̇, q̈, θ̈]
    G = [ 0 0; 0 0; σ*u[1]/D  0; 0  -σ*u[1]*cos(θ)/(l*D)]
    return f, G
end

function costs(x, u, t, p)
    q = 6.0 * (x[2] - π)^2 + 0.3 * (x[3]^2 + x[4]^2)
    return q + 0.5 * u[1]^2, q
end

outputs(x, t, p) = (x[1:2], p.η * eye(2))

# ── Dimensions and settings ───────────────────────────────────────────────────
dim = Dimensions(N=101, nx=4, nξ=0, nu=1, ny=2, nw=2)

prob = build_problem(;
    problem_name, dim, par, dynamics, costs, outputs,
    u_min = [-50.0], u_max = [50.0],
    x_min = [-10.0, -2π, -50.0, -50.0],
    x_max = [ 10.0,  2π,  50.0,  50.0],
    x0   = zeros(4),
    P0   = 1e-4 * eye(4),    # initial state covariance
    T    = 3.0,
)

deter = build_det(prob)
solve!(deter; init=0.0)

# Optimal deterministic trajectory
deter.sol.x     # nx × N  states
deter.sol.u     # nu × N  controls
deter.sol.t     # time grid
deter.cost      # ∫ ℓ dt + ϕ

sooc = build_sooc(prob)
solve!(sooc; init=0.0)

sooc.sol.x   # nx × N  mean states
sooc.sol.p   # nc × N  open-loop covariance vech(P)
sooc.cost    # expected cost  ∫(ℓ + tr(QP)) dt + ϕ + tr(Qf P_N)

soffc = build_soffc(prob)
solve!(soffc; init=deter.sol)

# Feedforward trajectory and covariances (vech per node)
soffc.sol.x   # nx × N  mean states
soffc.sol.u   # nu × N  open-loop control
soffc.sol.p   # nc × N  estimation error covariance vech(P)
soffc.sol.s   # nc × N  cost-to-go vech(S)

# The same as matrices, with the gains, in the LQG sub-problem
soffc.lqg.P   # Vector of nx × nx matrices — estimation error covariance P(t)
soffc.lqg.Σ   # Vector of nx × nx matrices — estimated state covariance Σ(t), if computed (needed for chance_bounds option)

# Feedback gains from the SOFFC solution
soffc.lqg.L   # Vector of nu × nx matrices — LQ control gains
soffc.lqg.K   # Vector of nx × ny matrices — Kalman gains

traj = Traj(soffc; n=200)
expected_cost, cost_std = simulate!(traj, soffc; dt=0.001)

traj.xs    # nx × Nsim × n — simulated state trajectories
traj.us    # nu × Nsim × n — applied controls
traj.costs # n — per-trajectory cost

println("End of readme examples")