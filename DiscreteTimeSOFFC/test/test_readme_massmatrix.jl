using DiscreteTimeSOFFC

# Problem name
const problem_name = "cartpole_discrete"

# Scalar problem parameters
par = (mp=0.01,
    mc=1.0,
    l=0.5,
    g=9.81,
    σ=0.01,
    η=0.01)

function dynamics(s, u, t, ξ, xᵣ; ocp)
    (; mp, mc, l, g, σ) = ocp.par
    _, θ, ẋ, θ̇ = s[1], s[2], s[3], s[4]
    D = mc + mp * sin(θ)^2

    # Implicit right-hand side (no denominators)
    f = [ẋ;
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
    H = η * [1.0 0.0; 0.0 1.0]
    return g, H
end

# Note: nx = ns + nξ 
dim = Dimensions(N=101, ns=4, nξ=0, nu=1, ny=2, nw=2)
set = Settings(dim; umin=[-50.0], umax=[50.0],
    smin=[-10.0, -2π, -50.0, -50.0], smax=[10.0, 2π, 50.0, 50.0],
    Q=diagm([0.0, 6.0, 0.3, 0.3]), Qf=diagm([0.0, 6.0, 0.3, 0.3]), R=[0.5;;],
    s0=zeros(4), P0=1e-4 * diagm(ones(4)),
    T=3.0, ref=(t, T) -> [0.0, π, 0.0, 0.0])
ocp = Ocp(dim, par, set)
# Mass-matrix dynamics always use helper_path = :oracle
backend = JuMPBackend(optim=:madnlp)
fun = build_funcs(dynamics, costs, outputs, ocp; filter_exact=false, semi_implicit=false)

# Deterministic solution, used as initial guess (completed by an LQG solve)
deter = build_det(ocp, fun, backend; problem_name=problem_name)
@time solve!(deter; init=0.0)

# Test SOFFC with mass matrix
soffc = build_soffc(ocp, fun, backend; problem_name=problem_name)
@time solve!(soffc; init=deter.sol, autoscale=false, nlp_scaling=false, tol=1e-8)
