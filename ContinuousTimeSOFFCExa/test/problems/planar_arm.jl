# =============================================================================
# The planar arm of the SOFFC paper (papers/planar_arm), on this package's API.
#
# A 2-DOF arm (shoulder, elbow) driven by 6 muscles with first-order activation and
# excitation dynamics, reaching from (0, 0.30) to (0, 0.55) m along a minimum-jerk
# hand path in T = 0.75 s.  The joint angles are observed through first-order delays
# (rho) with noise eta I.  The motor noise is signal-dependent, sigma_a + sigma_m sat(u),
# with sat a smooth saturation onto [0, 1].  An optional divergent force field
# Apert [x_hand, 0] acts on the hand.  eta and Apert are live parameters.
#
#   x[1:2] q, x[3:4] qdot, x[5:10] activations, x[11:16] excitations,
#   x[17:18] delayed joint angles                                  (nx = 18, nu = 6)
#
# Two forms of the same plant: explicit (M(q)^-1 applied inside f) and descriptor
# (M(x) xdot = f_rhs, M(q) on the two acceleration rows, handed over uninverted).
#
# Workflow, per form and case (eta, Apert): deterministic solve from u = 0 ->
# complete_guess -> SOFFC with the structured solver.
#
# Run from the package directory.
#   OPENBLAS_NUM_THREADS=1 julia --threads=4 --project=test test/problems/planar_arm.jl
# =============================================================================
module PlanarArmProblem

using Test, LinearAlgebra
import ForwardDiff
using ContinuousTimeSOFFCExa

const par = (m₁=1.59, m₂=1.44, lg₁=0.18, lg₂=0.21, I₁=0.0477, I₂=0.0588, l₁=0.30, l₂=0.35,
    k=10 * 1621.6, k0=10 * 810.8, b=10 * 108.1, b0=10 * 54.1,
    r1=-3.491e-2, r2=3.491e-2, r3=-2.182e-2, r4=2.182e-2, r5=-5.498e-2, r6=5.498e-2,
    lml01=9.076e-2, lml02=-2.793e-2, lml03=5.672e-2, lml04=0.436e-2, lml05=14.294e-2,
    lml06=-1.343e-2,
    a1=0.04, a2=0.04, a3=0.025, a4=0.025, a5=0.028, a6=0.028, a7=0.035, a8=0.035,
    σₐ=0.025, σₘ=0.005, ρ=0.10, ω1=0.01, ω2=0.01, T=0.75, γ=0.06)

const NX, NU, NW, NY = 18, 6, 8, 2

# ---- the muscles and the rigid body --------------------------------------------
# moment-arm matrix: muscle lengths l = -A q
const AM = [par.a1 par.a2 0 0 par.a5 par.a6;
    0 0 par.a3 par.a4 par.a7 par.a8]'

function muscletorque(x)
    (; k0, k, b0, b, r1, r2, r3, r4, r5, r6, lml01, lml02, lml03, lml04, lml05, lml06) = par
    q, qd, a = x[1:2], x[3:4], x[5:10]
    Ku = k0 .+ k .* a                               # stiffness and viscosity grow with activation
    Bu = b0 .+ b .* a
    lr = [r1, r2, r3, r4, r5, r6] .* a              # activation-dependent rest length
    lml0 = [lml01, lml02, lml03, lml04, lml05, lml06]
    fm = Ku .* (lr .- lml0 .+ AM * q) .+ Bu .* (AM * qd)
    -AM' * fm
end

function massmatrix(q)
    (; lg₂, I₁, I₂, l₁, m₂) = par
    c = cos(q[2])
    [I₁+I₂+l₁^2*m₂+2l₁*lg₂*m₂*c I₂+l₁*lg₂*m₂*c;
        I₂+l₁*lg₂*m₂*c I₂]
end

coriolis(x) = par.m₂ * par.l₁ * par.lg₂ * sin(x[2]) * [-2*x[4] -x[4]; x[3] 0] * x[3:4]

function fieldtorque(x, Apert)
    (; l₁, l₂) = par
    q₁, q₂ = x[1], x[2]
    J = [-l₂*sin(q₁ + q₂)-l₁*sin(q₁) -l₂*sin(q₁ + q₂);
        l₂*cos(q₁ + q₂)+l₁*cos(q₁) l₂*cos(q₁ + q₂)]
    J' * (Apert * [l₁ * cos(q₁) + l₂ * cos(q₁ + q₂), 0.0])
end

"Smooth saturation onto [0, 1], width 0.01."
sat(u; ϵ=0.01) = 0.5 + (sqrt(u^2 + ϵ^2) - sqrt((u - 1)^2 + ϵ^2)) / 2

torque(x, p) = muscletorque(x) + fieldtorque(x, p.Apert) - coriolis(x)

# xdot with the joint accelerations given (explicit form: M^-1 tau; descriptor: tau)
function _xdot(x, u, acc)
    s = sat.(u)
    vcat(x[3], x[4], acc,
        (x[11:16] .- x[5:10]) ./ par.γ,             # adot = (e - a)/gamma
        (s .- x[11:16]) ./ par.γ,                   # edot = (sat(u) - e)/gamma
        (x[1] - x[17]) / par.ρ, (x[2] - x[18]) / par.ρ)
end
f_explicit(x, u, t, p) = _xdot(x, u, inv(massmatrix(x[1:2])) * torque(x, p))
f_descriptor(x, u, t, p) = _xdot(x, u, torque(x, p))
function M_descriptor(x, t, p)
    M = Matrix{eltype(x)}(I, NX, NX)
    M[3:4, 3:4] = massmatrix(x[1:2])
    M
end

function G_rhs(x, u, t, p)
    z = zero(x[1])
    G = fill(z, NX, NW)
    for i in 1:NU
        G[10+i, i] = par.σₐ + par.σₘ * sat(u[i])     # signal-dependent motor noise
    end
    G[17, 7] = par.ω1 + z
    G[18, 8] = par.ω2 + z
    G
end

g_obs(x, t, p) = x[17:18]
H_obs(x, t, p) = Matrix(p.η * I, NY, NY)

# ---- the task: a minimum-jerk reach ----------------------------------------------
function inv_kin(c)
    (; l₁, l₂) = par
    r = sqrt(c[1]^2 + c[2]^2)
    α = acos((l₁^2 + l₂^2 - r^2) / (2 * l₁ * l₂))
    β = acos((r^2 + l₁^2 - l₂^2) / (2 * l₁ * r))
    [atan(c[2], c[1]) - β, pi - α]
end

const CART0, CARTF = [0.0, 0.30], [0.0, 0.55]

"Joint angles and velocities along the minimum-jerk hand path."
function qref(t, T=par.T)
    (; l₁, l₂) = par
    τ = t / T
    s = 10τ^3 - 15τ^4 + 6τ^5
    sd = (30τ^2 - 60τ^3 + 30τ^4) / T
    c, cd = CART0 .+ s .* (CARTF .- CART0), sd .* (CARTF .- CART0)
    q = inv_kin(c)
    s1, c1, s12, c12 = sin(q[1]), cos(q[1]), sin(q[1] + q[2]), cos(q[1] + q[2])
    detJ = (l₁ * c1 + l₂ * c12) * l₂ * s12 - (l₁ * s1 + l₂ * s12) * l₂ * c12
    Jinv = [l₂*c12 l₂*s12; -l₁*c1-l₂*c12 -l₁*s1-l₂*s12] ./ detJ   # the hand Jacobian's inverse
    vcat(q, Jinv * cd)
end

const QD = vcat(fill(1e4, 2), fill(1e2, 2), ones(NU), zeros(NU), zeros(2))
const QFD = vcat(fill(1e4, 2), fill(1e2, 2), zeros(NU), zeros(NU), zeros(2))

function ell(x, u, t, p)
    r = qref(t, get(p, :tf, par.T))
    sum(QD[i] * (x[i] - r[i])^2 for i in 1:4) + sum(QD[i] * x[i]^2 for i in 5:10) + sum(u .^ 2)
end
function phi(x, t, p)
    r = qref(t, get(p, :tf, par.T))
    sum(QFD[i] * (x[i] - r[i])^2 for i in 1:4)
end

# ---- the initial state: the arm at rest, held still by its muscles ----------------
# Minimize activation at zero torque by penalty continuation and projected Newton.
# A positive lower bound here affects only the initial posture.
function rest_activation(q0; lower=0.0)
    res(a) = muscletorque(vcat(q0, zeros(2), a, a, q0))
    a = fill(0.1, NU)
    w = 1.0
    while w <= 1e10
        f = aa -> sum(aa .^ 2) + w * sum(res(aa) .^ 2)
        for _ in 1:200
            g = ForwardDiff.gradient(f, a)
            H = ForwardDiff.hessian(f, a)
            free = [!((a[i] <= lower + 1e-12 && g[i] > 0) || (a[i] >= 1 - 1e-12 && g[i] < 0)) for i in 1:NU]
            any(free) || break
            d = zeros(NU)
            d[free] = -((H[free, free] + 1e-10 * norm(H) * I) \ g[free])
            norm(d) < 1e-14 && break
            α, f0 = 1.0, f(a)
            while true
                an = clamp.(a .+ α .* d, lower, 1.0)
                (f(an) <= f0 - 1e-4 * α * dot(g, a .- an) || α < 1e-14) && (a = an; break)
                α /= 2
            end
        end
        w *= 10
    end
    a
end

const Q0, QF = inv_kin(CART0), inv_kin(CARTF)
const A0 = rest_activation(Q0)
const X0 = vcat(Q0, zeros(2), A0, A0, Q0)
const XF = vcat(QF, zeros(2), fill(NaN, 2NU + 2))              # NaN: free at t = T
const X_LB = vcat([-pi, 0.0, -10.0, -10.0], zeros(2NU), [-pi, 0.0])
const X_UB = vcat([pi, pi, 10.0, 10.0], ones(2NU), [pi, pi])

const N = 376
data(η, Apert; x0=X0) = ProblemData(; problem_name="planar_arm", nx=NX, nu=NU, nw=NW, ny=NY,
    N=N, T=par.T, x0, P0=1e-6 * Matrix(1.0I, NX, NX), Qf=diagm(QFD),
    x_lb=X_LB, x_ub=X_UB, xf=XF, u_lb=zeros(NU), u_ub=ones(NU), params=(η=η, Apert=Apert))

const CASES = [(η, Apert) for Apert in (0.0, 300.0) for η in deg2rad.((5.0, 0.05))]
const FORMS = (explicit=(f_explicit, (;)), descriptor=(f_descriptor, (; mass_matrix=M_descriptor)))
const OPTS = (; autoscale=true, tol=1e-8, max_iter=1000, max_wall_time=900.0)
# The scaled KKT error can pass at 1e-8 before the barrier is small enough for
# cross-form objective agreement. Keep the original linear refinement target.
const SOFFC_OPTS = merge(OPTS, (; tol=1e-10, richardson_tol=1e-10))

runtests() = @testset "planar arm (paper), N = $N" begin
    @test norm(muscletorque(X0)) < 1e-6                 # the arm starts at rest
    objectives = Dict{Any,Float64}()
    for (form, (f, mkw)) in pairs(FORMS), (η, Apert) in CASES
        @testset "$form, eta = $(round(rad2deg(η); digits=2)) deg, Apert = $Apert" begin
            det = solve(DetProblem(data(η, Apert), f, ell, phi; mkw...); OPTS...,
                u_guess=zeros(NU, N - 1))
            @test det.status === :SOLVE_SUCCEEDED
            prob = SOFFCProblem(data(η, Apert), f, G_rhs, g_obs, H_obs, ell, phi; mkw...)
            sol = solve(prob; SOFFC_OPTS..., guess=complete_guess(prob, states(det), controls(det)),
                linear_solver=:sweeps)
            @info("planar arm", form, η, Apert, status=sol.status, iterations=sol.iter,
                objective=sol.objective, primal_feas=sol.stats.primal_feas,
                dual_feas=sol.stats.dual_feas, time=sol.time,
                sweeps=sweep_stats(sol.engine), restoration=restoration_stats(sol.engine))
            @test sol.status === :SOLVE_SUCCEEDED
            @test psd_report(sol).ok
            @test norm(states(sol)[1:2, end] - QF) < 1e-6       # the reach ends on target
            objectives[(form, η, Apert)] = sol.objective
        end
    end
    # Compare independently converged solutions of the same discretisation.
    for (η, Apert) in CASES
        haskey(objectives, (:explicit, η, Apert)) && haskey(objectives, (:descriptor, η, Apert)) &&
            @test objectives[(:descriptor, η, Apert)] ≈ objectives[(:explicit, η, Apert)] rtol = 1e-5
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && runtests()

end # module
