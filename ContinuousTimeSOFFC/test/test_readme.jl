using ContinuousTimeSOFFC

const problem_name = "cartpole"

# ── Parameters ───────────────────────────────────────────────────────────────
par = (mp = 0.01,   # pole mass [kg]
       mc = 1.0,    # cart mass [kg]
        l = 0.5,    # pole half-length [m]
        g = 9.81,   # gravity [m/s²]
        σ = 0.01,  # motor-noise amplitude
        η = 0.01)   # observation-noise amplitude

# ── Problem functions ─────────────────────────────────────────────────────────
#
# State:   s = [x, θ, ẋ, θ̇]   (ns = 4)
# Control: u = [F]            (nu = 1)
# Output:  y = [x, θ]         (ny = 2)
# ξ = optional parametric uncertainty
# t = optional explicit time dependence
# xᵣ = optional reference trajectory

function dynamics(s, u, t, ξ, xᵣ; ocp)
    (; mp, mc, l, g, σ) = ocp.par
    _, θ, ẋ, θ̇ = s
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
    x = vcat(s,ξ)
    ℓ = u' * R * u + (x - xᵣ)' * Q  * (x - xᵣ)
    ϕ =              (x - xᵣ)' * Qf * (x - xᵣ)
    return ℓ, ϕ
end

function outputs(s, t, ξ; ocp)
    (; η) = ocp.par
    g = s[1:2]
    H = η * eye(2)
    return g, H
end

# ── Dimensions and settings ───────────────────────────────────────────────────
dim = Dimensions(N=101, ns=4, nξ=0, nu=1, ny=2, nw=2)

set = Settings(dim;
    umin = [-50.0], umax = [50.0],
    smin = [-10.0, -2π, -50.0, -50.0],
    smax = [ 10.0,  2π,  50.0,  50.0],
    Q    = diagm([0.0, 6.0, 0.3, 0.3]),
    Qf   = diagm([0.0, 6.0, 0.3, 0.3]),
    R    = [0.5;;],
    s0   = zeros(4),
    P0   = 1e-4 * eye(4),    # initial state covariance 
    T    = 3.0,
    ref  = (t, tf) -> [0.0, π, 0.0, 0.0])   # target: upright pole at rest

ocp = Ocp(dim, par, set)
fun = build_funcs(dynamics, costs, outputs, ocp)

det = build_det(ocp, fun; problem_name=problem_name)
solve!(det; init=0.0)

# Optimal deterministic trajectory
det.sol.x     # nx × N  states
det.sol.u     # nu × N  controls
det.sol.t     # time grid
det.cost      # ∫ ℓ dt + ϕ

sooc = build_sooc(ocp, fun; problem_name)
solve!(sooc; init=0.0)

sooc.sol.x   # nx × N  mean states
sooc.sol.p   # nc × N  open-loop covariance vech(P)
sooc.cost    # expected cost  ∫(ℓ + tr(QP)) dt + ϕ + tr(Qf P_N)

soffc = build_soffc(ocp, fun; problem_name)
solve!(soffc; init=det.sol)

# Feedforward trajectory and covariances (vech per node)
soffc.sol.x   # nx × N  mean states
soffc.sol.u   # nu × N  open-loop control
soffc.sol.p   # nc × N  estimation error covariance vech(P)
soffc.sol.s   # nc × N  cost-to-go vech(S)

# The same as matrices, with the gains, in the LQG sub-problem
soffc.lqg.P   # Vector of nx × nx matrices — estimation error covariance P(t)
soffc.lqg.Σ   # Vector of nx × nx matrices — estimated state covariance Σ(t), if computed (needed for chance_bounds option)

# Feedback gains (computed by the LQG sub-solver)
soffc.lqg.L   # Vector of nu × nx matrices — LQ control gains
soffc.lqg.K   # Vector of nx × ny matrices — Kalman gains

traj = Traj(soffc; n=200)
expected_cost, cost_std = simulate!(traj, soffc; dt=0.001)

traj.xs    # nx × Nsim × n — simulated state trajectories
traj.us    # nu × Nsim × n — applied controls
traj.costs # n — per-trajectory cost

println("End of readme examples")