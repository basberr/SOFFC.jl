using ContinuousTimeSOFFC

dim = (; N=51, nx=1, nu=2, ny=1, nw=1)
par = (; k0=1.0, σ=0.3, η=0.1)

function dynamics(x, u, t, p)
    f, k = u
    return [f - (p.k0 + k) * x[1]], [p.σ;;]
end

function costs(x, u, t, p)
    f, k = u
    ℓ = 10 * x[1]^2 + f^2 + 0.1 * k^2
    ϕ = 50 * x[1]^2
    return ℓ, ϕ
end

outputs(x, t, p) = (x, [p.η;;])

prob = build_problem(;
    problem_name = "variable_stiffness",
    dim, par, dynamics, costs, outputs,
    T = 1.0, x0 = [1.0], P0 = [0.01;;],
    u_min = [-10.0, 0.0], u_max = [10.0, 5.0],
)

deter = build_det(prob)    # deterministic open-loop control
sooc  = build_sooc(prob)   # stochastic optimal open-loop control
soffc = build_soffc(prob)  # stochastic optimal feedforward-feedback control

solve!(deter; init=0.0)
solve!(sooc; init=deter.sol)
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
