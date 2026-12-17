# =============================================================================
# The double cart-pole swing-up, in descriptor form.
#
# A cart (m0) carries two poles in series (m1, l1; m2, l2), driven by a force on the
# cart.  x = [s, theta1, theta2, sdot, theta1dot, theta2dot, delayed s, theta1,
# theta2] (nx = 9): the observations are the three positions through first-order
# delays (rho).  The poles swing from hanging (theta = 0) to upright (theta = pi) in
# T = 4 s, under additive and multiplicative force noise and noise on the delayed
# channels.  M(x) is the 3x3 mass matrix on rows 4-6, identity elsewhere.
#
# Workflow: SOOC from cold, checked against its reference optimum -> its solution,
# completed with the filter and cost-to-go moments, starts the SOFFC.
#
#   julia --project=test test/problems/double_cartpole.jl
# =============================================================================
module DoubleCartpoleProblem

using Test, LinearAlgebra
import MadNLP
using ContinuousTimeSOFFCExa

const par = (σₘ=0.05, σₐ=0.5, ω=0.01, η=0.001, ρ=0.05,
    m₀=50.0, m₁=1.0, m₂=1.0, l₁=1.0, l₂=1.0, g=9.81)
const NX, NU, NW, NY = 9, 1, 4, 3

function M_desc(x, t)
    (; m₀, m₁, m₂, l₁, l₂) = par
    m12, θ₁, θ₂ = m₁ + m₂, x[2], x[3]
    Mq = [(m₀+m12) m12*l₁*cos(θ₁) m₂*l₂*cos(θ₂);
        m12*l₁*cos(θ₁) m12*l₁^2 m₂*l₁*l₂*cos(θ₁ - θ₂);
        m₂*l₂*cos(θ₂) m₂*l₁*l₂*cos(θ₁ - θ₂) m₂*l₂^2]
    M = Matrix{eltype(Mq)}(I, NX, NX)
    M[4:6, 4:6] = Mq
    M
end

function f_rhs(x, u, t)
    (; ρ, m₁, m₂, l₁, l₂, g) = par
    m12 = m₁ + m₂
    θ₁, θ₂, θ̇₁, θ̇₂ = x[2], x[3], x[5], x[6]
    Δθ = θ₁ - θ₂
    C = [0.0 -m12*l₁*sin(θ₁)*θ̇₁ -m₂*l₂*sin(θ₂)*θ̇₂;
        0.0 0.0 m₂*l₁*l₂*sin(Δθ)*θ̇₂;
        0.0 -m₂*l₁*l₂*sin(Δθ)*θ̇₁ 0.0]
    D = Diagonal([1.0, 0.1, 0.1])                     # viscous friction
    Gv = [0.0, m12 * g * l₁ * sin(θ₁), m₂ * g * l₂ * sin(θ₂)]
    v = [x[4], x[5], x[6]]
    rhs = [u[1], 0.0, 0.0] - C * v - D * v - Gv
    [v[1], v[2], v[3], rhs[1], rhs[2], rhs[3],
        (x[1] - x[7]) / ρ, (x[2] - x[8]) / ρ, (x[3] - x[9]) / ρ]
end

function G_rhs(x, u, t)
    (; σₘ, σₐ, ω) = par
    z = zero(x[1])
    a = σₘ * u[1] + σₐ + z
    [z z z z; z z z z; z z z z;
        a z z z; z z z z; z z z z;
        z (ω+z) z z; z z (ω+z) z; z z z (ω+z)]
end

g_obs(x, t) = [x[7], x[8], x[9]]
H_obs(x, t) = Matrix(par.η * I, NY, NY)

const Qd = 1e3 .* [0.05, 1.0, 1.0, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0]
const Qfd = 1e4 .* [0.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0]
const xr = [0.0, π, π, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
ell(x, u, t) = 1.0e-2 * u[1]^2 + sum(Qd[i] * (x[i] - xr[i])^2 for i in 1:NX if Qd[i] != 0)
phi(x, t) = sum(Qfd[i] * (x[i] - xr[i])^2 for i in 1:NX if Qfd[i] != 0)

const XB = [10.0, 2pi, 2pi, 50.0, 50.0, 50.0, 10.0, 2pi, 2pi]
data(N) = ProblemData(; problem_name="double_cartpole", nx=NX, nu=NU, nw=NW, ny=NY, N=N, T=4.0,
    x0=zeros(NX), P0=1e-5 * Matrix(1.0I, NX, NX), Qf=diagm(Qfd),
    x_lb=-XB, x_ub=XB, u_lb=[-1.0e5], u_ub=[1.0e5])

const N = 201
const SOOC_REF = 94242.5462                    # the SOOC optimum at N = 201, T = 4

@testset "double cart-pole swing-up (descriptor form), N = $N" begin
    sooc = solve(SOOCProblem(data(N), f_rhs, G_rhs, ell, phi; mass_matrix=M_desc);
        tol=1e-6, max_iter=500)
    @test sooc.status === :SOLVE_SUCCEEDED
    @test sooc.objective ≈ SOOC_REF rtol = 1e-6

    prob = SOFFCProblem(data(N), f_rhs, G_rhs, g_obs, H_obs, ell, phi; mass_matrix=M_desc)
    guess = complete_guess(prob, states(sooc), controls(sooc))
    sol = solve(prob; guess, linear_solver=:sweeps, tol=1e-6, max_iter=500)
    @test sol.status === :SOLVE_SUCCEEDED
    @test psd_report(sol).ok
    @test all(abs.(states(sol)[2:3, end] .- π) .< deg2rad(5))   # both poles end upright

    # At μ ≈ 1.845e-6 the line search used to enter restoration with
    # feasible dynamics but unresolved stationarity for both histories.
    @testset "Midpoint SR1 memory $memory" for memory in (6, 12)
        mid = solve(prob; guess, method=:reduced_kkt, hessian=:approx, memory,
                    tol=1e-6, max_iter=500)
        @test mid.status === :SOLVE_SUCCEEDED
        @test mid.stats.primal_feas <= 1e-6
        @test mid.stats.dual_feas <= 1e-6
        @test mid.objective ≈ 41980.861294 rtol=1e-6
        @test psd_report(mid).ok
        @test all(abs.(states(mid)[2:3, end] .- π) .< deg2rad(5))
    end
end

end # module
