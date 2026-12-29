using ContinuousTimeSOFFC

backend = JuMPBackend(optim=:madnlp, linear_solver=:mumps, helper_path=:oracle, discretization=:euler_implicit, chance_bounds=false)


# Problem name
const problem_name = "cartpole_continuous"

# Scalar problem parameters
par = (mp=0.01,
    mc=1.0,
    l=0.5,
    g=9.81,
    σ=0.01,
    η=0.01)

function dynamics(s, u, t, ξ, xᵣ; ocp)
    (; mp, mc, l, g, σ) = ocp.par
    _, θ, ẋ_cart, θ̇ = s[1], s[2], s[3], s[4]
    D = mc + mp * sin(θ)^2

    # Implicit right-hand side (no denominators)
    f = [ẋ_cart;
        θ̇;
        mp * sin(θ) * (l * θ̇^2 + g * cos(θ)) + u[1];
        -mp * l * θ̇^2 * cos(θ) * sin(θ) - (mc + mp) * g * sin(θ) - u[1] * cos(θ)]

    # Diffusion scaled by M: G_new = M * G_explicit
    G = [0 0; 0 0; σ*u[1] 0; 0 -σ*u[1]*cos(θ)]

    # Mass matrix (state-dependent, diagonal for this example)
    M = [1 0 0 0;
        0 1 0 0;
        0 0 D 0;
        0 0 0 l*D]
    return f, G, M
end

function costs(s, u, t, ξ, xᵣ; ocp)
    (; Q, Qf, R) = ocp.set
    x = vcat(s, ξ)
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

# Note: using nξ=0, so nx = ns = 4
dim = Dimensions(N=301, ns=4, nξ=0, nu=1, ny=2, nw=2, Nmeshes=40, Nnodes=10)
set = Settings(dim; umin=[-50.0], umax=[50.0],
    smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
    Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
    s0=zeros(4), P0=1e-4 * diagm(ones(4)),
    T=3.0, Tmin=3.0, Tmax=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
ocp = Ocp(dim, par, set)

fun = build_funcs(dynamics, costs, outputs, ocp)


# build SOFFC with mass matrix
deter = build_det(ocp, fun, backend; problem_name)
solve!(deter; init=0.0)


solve_opts = (; save_inifile=false,
             mu_adaptive=false,
             warm_start=true,
             nlp_scaling=true,
             autoscale=true,
             max_iter=200, 
             chol=false, 
             iterative=false
)

soffc = build_soffc(ocp, fun, backend; problem_name)
@time solve!(soffc; init=deter.sol,  solve_opts...)
