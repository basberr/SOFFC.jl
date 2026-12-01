# Same problem as test_readme_soffc.jl, solved with the ExaModels backend.
# Only the backend changes: the user functions, dimensions and settings are identical.
# The backend is given to build_det/build_soffc (build_funcs is backend-agnostic).
using ContinuousTimeSOFFC
using ContinuousTimeSOFFCExa   # loads the ExaBackend extension

backend = ExaBackend(linear_solver=:sweeps, device=nothing, eval_on=:host)

const problem_name = "cartpole"

# ── Parameters ───────────────────────────────────────────────────────────────
par = (mp=0.01,   # pole mass [kg]
    mc=1.0,    # cart mass [kg]
    l=0.5,    # pole half-length [m]
    g=9.81,   # gravity [m/s²]
    σ=0.01,  # motor-noise amplitude
    η=0.01)   # observation-noise amplitude

# ── Problem functions ─────────────────────────────────────────────────────────
#
# State:   s = [x, θ, ẋ, θ̇]   (ns = 4)
# Control: u = [F]            (nu = 1)
# Output:  y = [x, θ]         (ny = 2)

function dynamics(s, u, t, ξ, xᵣ; ocp)
    (; mp, mc, l, g, σ) = ocp.par
    _, θ, ẋ, θ̇ = s
    D = mc + mp * sin(θ)^2
    f = [ẋ;
        θ̇;
        (mp * sin(θ) * (l * θ̇^2 + g * cos(θ)) + u[1]) / D;
        (-mp * l * θ̇^2 * cos(θ) * sin(θ) - (mc + mp) * g * sin(θ) - u[1] * cos(θ)) / (l * D)]
    G = [0 0; 0 0; σ*u[1]/D 0; 0 -σ*u[1]*cos(θ)/(l*D)]
    return f, G
end

function costs(s, u, t, ξ, xᵣ; ocp)
    (; Q, Qf, R) = ocp.set
    x = s
    ℓ = u' * R * u + (x - xᵣ)' * Q * (x - xᵣ)
    ϕ = (x - xᵣ)' * Qf * (x - xᵣ)
    return ℓ, ϕ
end

function outputs(s, t, ξ; ocp)
    (; η) = ocp.par
    g = s[1:2]
    H = η * eye(2)
    return g, H
end

# ── Dimensions and settings ───────────────────────────────────────────────────
dim = Dimensions(N=301, ns=4, nξ=0, nu=1, ny=2, nw=2)

set = Settings(dim;
    umin=[-50.0], umax=[50.0],
    smin=[-10.0, -2π, -50.0, -50.0],
    smax=[10.0, 2π, 50.0, 50.0],
    Q=diagm([0.0, 6.0, 0.3, 0.3]),
    Qf=diagm([0.0, 6.0, 0.3, 0.3]),
    R=[0.5;;],
    s0=zeros(4), P0=1e-4 * eye(4),    # initial state covariance 
    T=3.0, Tmin=3.0, Tmax=3.0,
    ref=(t, tf) -> [0.0, π, 0.0, 0.0])   # target: upright pole at rest

ocp = Ocp(dim, par, set)
fun = build_funcs(dynamics, costs, outputs, ocp)

# Recommended initial guess: the deterministic solution, completed by an LQG solve
det = build_det(ocp, fun, backend; problem_name)

solve!(det)

soffc = build_soffc(ocp, fun, backend; problem_name)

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

solve!(soffc; init=det.sol, solve_opts...)