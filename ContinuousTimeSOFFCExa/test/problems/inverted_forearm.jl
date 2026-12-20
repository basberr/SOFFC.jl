# =============================================================================
# The inverted forearm of the SOFFC paper (papers/inverted_forearm), on this
# package's API.
#
# A forearm held upright against gravity by two antagonist muscles, u in [0, 1]
# through a smooth saturation.  The net torque kn (u1 - u2) moves the joint; the
# co-contraction u1 + u2 stiffens and damps it.  The angle is observed through two
# delayed channels (proprioception, delay rho1; vision, delay rho2), with noise
# eta_i / sqrt(delta): delta is the precision of observation, a live parameter.
#
#   x = [theta, thetadot, delayed theta (proprio), delayed theta (vision)]
#
# Workflow: SOOC from a constant co-contraction -> its solution, completed with the
# filter and cost-to-go moments, starts the SOFFC -> delta swept on one engine.
#
#   julia --project=test test/problems/inverted_forearm.jl
# =============================================================================
module InvertedForearmProblem

using Test, LinearAlgebra
import MadNLP
using ContinuousTimeSOFFCExa

const par = (m5pound=2.26796185, grav=9.81, le=0.35, lc=0.21, ma=1.44, stiff=1.0, visc=0.1,
    J=0.0588 + 2.26796185 * 0.35^2, σₐ=0.1, kn=40.0, ks=20.0, kv=2.0,
    ρ1=0.05, ρ2=0.10, ω1=0.01, ω2=0.01, T=5.0, η1=deg2rad(5.0), η2=deg2rad(1.0))

"Smooth saturation onto [0, 1], width 0.01."
sat(u; ϵ=0.01) = 0.5 + (sqrt(u^2 + ϵ^2) - sqrt((u - 1)^2 + ϵ^2)) / 2

function f_rhs(x, u, t, p)
    (; visc, stiff, grav, lc, ma, m5pound, le, J, kn, ks, kv, ρ1, ρ2) = par
    k = ma * grav * lc + m5pound * grav * le
    u1, u2 = sat(u[1]), sat(u[2])
    [x[2],
        (kn * (u1 - u2) - ks * (u1 + u2) * x[1] - kv * (u1 + u2) * x[2] -
         visc * x[2] - stiff * x[1] + k * sin(x[1])) / J,
        (x[1] - x[3]) / ρ1,
        (x[1] - x[4]) / ρ2]
end

function G_rhs(x, u, t, p)
    z = zero(x[1])
    [z z z; par.σₐ+z z z; z par.ω1+z z; z z par.ω2+z]
end

g_obs(x, t, p) = [x[3], x[4]]                    # the two delayed angles
function H_obs(x, t, p)
    z = zero(x[1])
    [par.η1/sqrt(p.δ)+z z; z par.η2/sqrt(p.δ)+z]
end

ell(x, u, t, p) = 10 * (x[1]^2 + 0.1 * x[2]^2) + u[1]^2 + u[2]^2
phi(x, t, p) = zero(x[1])

const N = 501
const XB = [deg2rad(15), 10.0, deg2rad(15), deg2rad(15)]
data = ProblemData(; problem_name="inverted_forearm", nx=4, nu=2, nw=3, ny=2, N=N, T=par.T,
    x0=zeros(4), P0=1e-6 * Matrix(1.0I, 4, 4), x_lb=-XB, x_ub=XB,
    u_lb=zeros(2), u_ub=ones(2), params=(δ=1.0,))

const DELTAS = [1 / 16, 1.0, 16.0]

@testset "inverted forearm (paper), N = $N" begin
    sooc_prob = SOOCProblem(data, f_rhs, G_rhs, ell, phi)
    # In physical units the open-loop solve matches MUMPS within the default
    # iteration budget on both supported MadNLP versions.
    sooc = solve(sooc_prob; guess=complete_guess(sooc_prob, 0.25), autoscale=false, tol=1e-8)
    @test sooc.status === :SOLVE_SUCCEEDED
    @test sooc.objective ≈ 0.6335305993 rtol=1e-6

    prob = SOFFCProblem(data, f_rhs, G_rhs, g_obs, H_obs, ell, phi)
    guess = complete_guess(prob, states(sooc), controls(sooc))
    sols = solve_continuation(prob, :δ => DELTAS; guess=guess, linear_solver=:sweeps, tol=1e-8)
    @test length(sols) == length(DELTAS)
    @test all(s.status === :SOLVE_SUCCEEDED for s in sols)
    @test all(psd_report(s).ok for s in sols)
    # more precise observations cannot make the optimal expected cost larger
    @test issorted([s.objective for s in sols]; rev=true)
    # the optimal cost lies between full feedback and none: below the open-loop one
    @test all(s.objective < sooc.objective for s in sols)

    # the structured solver and a direct one reach the same optimum (delta = 1)
    ref = solve(prob; guess=guess, linear_solver=:mumps, tol=1e-8)
    @test ref.status === :SOLVE_SUCCEEDED
    @test ref.objective ≈ sols[2].objective rtol = 1e-6
end

end # module
