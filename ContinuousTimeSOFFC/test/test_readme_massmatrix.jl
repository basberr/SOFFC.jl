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

function dynamics(x, u, t, p)
    (; mp, mc, l, g, σ) = p
    q, θ, q̇, θ̇ = x
    D = mc + mp * sin(θ)^2

    # Implicit right-hand side (no denominators)
    f = [q̇;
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

function costs(x, u, t, p)
    q = 6.0 * (x[2] - π)^2 + 0.3 * (x[3]^2 + x[4]^2)
    return q + 0.5 * u[1]^2, q
end

function outputs(x, t, p)
    (; η) = p
    g = x[1:2]
    H = η * eye(2)
    return g, H
end

dim = Dimensions(N=301, nx=4, nξ=0, nu=1, ny=2, nw=2, Nmeshes=40, Nnodes=10)
prob = build_problem(;
    problem_name, dim, par, dynamics, costs, outputs,
    u_min=[-50.0], u_max=[50.0],
    x_min=[-10.0, -2π, -50.0, -50.0], x_max=[10.0, 2π, 50.0, 50.0],
    x0=zeros(4), P0=1e-4 * diagm(ones(4)),
    T=3.0,
)


# build SOFFC with mass matrix
deter = build_det(prob, backend)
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

soffc = build_soffc(prob, backend)
@time solve!(soffc; init=deter.sol,  solve_opts...)
