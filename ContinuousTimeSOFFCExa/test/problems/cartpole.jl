# =============================================================================
# The stochastic cart-pole, in descriptor form.
#
# A cart (mass mc) on a rail carries a pole (mass mp, length l).  x = [s, theta, sdot,
# thetadot], theta from upright; u = [F].  The pole is brought back upright from 15
# degrees under additive and multiplicative force noise (sigma_a + sigma_m F) and noisy
# sensors of s and theta, the angle sensor degrading with theta^2.
#
# The equations of motion couple sdot and thetadot through a 2x2 mass matrix:
# M(x) xdot = f_rhs(x, u) is handed over uninverted, and only the two mass rows are
# lifted (`build_node_code(...).liftrows`).
#
# Workflow: deterministic solve -> complete_guess -> SOFFC.
#
#   julia --project=test test/problems/cartpole.jl
# =============================================================================
module CartpoleProblem

using Test, LinearAlgebra
import MadNLP
using ContinuousTimeSOFFCExa

const mc, mp, l, g = 1.0, 0.3, 0.5, 9.81
const sigma_a, sigma_m = 0.5, 0.05
const eta_s, eta_th = 0.01, 0.01

function M_cartpole(x, t=0.0)
    th = x[2]
    M = Matrix{eltype(x)}(I, 4, 4)
    M[3, 3] = mc + mp
    M[3, 4] = mp * l * cos(th)
    M[4, 3] = mp * l * cos(th)
    M[4, 4] = mp * l^2
    M
end

f_cartpole(x, u, t=0.0) = [x[3], x[4], u[1] + mp * l * sin(x[2]) * x[4]^2, mp * g * l * sin(x[2])]

function G_cartpole(x, u, t=0.0)
    z = zero(x[1])
    [z z; z z; sigma_a+z sigma_m*u[1]+z; z z]
end

g_cartpole(x, t=0.0) = [x[1], x[2]]
function H_cartpole(x, t=0.0)
    z = zero(x[1])
    [eta_s+z z; z eta_th*(1+5*x[2]^2)]
end

ell_cartpole(x, u, t=0.0) = 2.0 * x[1]^2 + 100.0 * (1 - cos(x[2])) + 0.5 * x[3]^2 +
                             0.5 * x[4]^2 + 0.05 * u[1]^2
phi_cartpole(x, t=0.0) = 4.0 * x[1]^2 + 200.0 * (1 - cos(x[2])) + 1.0 * x[3]^2 + 1.0 * x[4]^2

const N = 201
data = ProblemData(; problem_name="cartpole", nx=4, nu=1, nw=2, ny=2, N=N, T=3.0,
    x0=[0.0, deg2rad(15.0), 0.0, 0.0],
    P0=Matrix(Diagonal([1e-4, 1e-4, 1e-3, 1e-3])),
    x_lb=[-5.0, -pi / 2, -10.0, -10.0], x_ub=[5.0, pi / 2, 10.0, 10.0],
    u_lb=[-30.0], u_ub=[30.0])

@testset "cart-pole (descriptor form), N = $N" begin
    prob = SOFFCProblem(data, f_cartpole, G_cartpole, g_cartpole, H_cartpole,
        ell_cartpole, phi_cartpole; mass_matrix=M_cartpole)
    @test build_node_code(prob).liftrows == [3, 4]      # only the mass rows are lifted

    det = solve(DetProblem(data, f_cartpole, ell_cartpole, phi_cartpole; mass_matrix=M_cartpole);
        tol=1e-8)
    @test det.status === :SOLVE_SUCCEEDED

    guess = complete_guess(prob, states(det), controls(det))
    sols = Dict(ls => solve(prob; guess=guess, linear_solver=ls, autoscale=true, tol=1e-8)
                for ls in (:mumps, :sweeps))
    for (ls, s) in sols
        @test s.status === :SOLVE_SUCCEEDED
        @test psd_report(s).ok
        @test abs(states(s)[2, end]) < deg2rad(1)      # the pole ends upright
    end
    @test sols[:sweeps].objective ≈ sols[:mumps].objective rtol = 1e-6
end

end # module
