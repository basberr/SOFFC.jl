# julia -t4 --project=test test/experiments/planar_arm_duration.jl
module PlanarArmDuration

using ContinuousTimeSOFFCExa, LinearAlgebra, Test
include("planar_arm_regions.jl")
using .PlanarArmRegions: Arm, hand, moments, joint_probability, no_terminal, opts

const disk = Disk(Arm.CARTF,.007)
const target = InRegion(hand,disk)
const probability = .95
const settings = (; opts..., tol=1e-7, max_iter=400)
const N = parse(Int,get(ENV,"ARM_N",string(Arm.N)))

# Retain the same minimum-jerk reach for each candidate duration, including
# the 1/T scaling of the reference velocity. Only final mean velocity is fixed.
function problem(T; free=false)
    d = Arm.data(deg2rad(.05),0.)
    xf = copy(Arm.XF)
    xf[1:2] .= NaN
    params = free ? d.params : (;d.params..., tf=T)
    bounds = free ? (;Tmin=.25,Tmax=1.2) : (;)
    data = ProblemData(; d.nx,d.nu,d.ny,d.nw,N,T,d.x0,d.P0,params,
                       d.x_lb,d.x_ub,d.u_lb,d.u_ub,xf,bounds...)
    SOFFCProblem(data,Arm.f_explicit,Arm.G_rhs,Arm.g_obs,Arm.H_obs,Arm.ell,no_terminal;
                 formulation=:covariance,noise_order=1)
end

function reach(T;free=false)
    p = problem(T;free)
    seed = solve(DetProblem(p.data,Arm.f_explicit,Arm.ell,no_terminal);
                 linear_solver=:blocktridiag,u_guess=zeros(Arm.NU,N-1),tol=settings.tol,max_iter=400)
    @assert seed.status === :SOLVE_SUCCEEDED
    base = solve(p;settings...,guess=(;seed.x,seed.u),substeps=fill(2,N-1))
    prior = joint_probability(disk,moments(base)...)
    println((;free,T,base.status,base.tf,base.objective,prior,base.iter,base.time,sec_per_iter=base.time/max(1,base.iter)))
    flush(stdout)
    @assert base.status === :SOLVE_SUCCEEDED
    warm = ContinuousTimeSOFFCExa._warm_opts(true,nothing,settings.tol)
    r = solve_chance(p;settings...,guess=base,substeps=2,warm...,
                     chance_terminal=target,terminal_probability=probability)
    s = r.solution
    n = sum(h.iter for h in r.history)
    seconds = sum(h.time for h in r.history)
    hit = last(r.history).hit
    nonlinear = joint_probability(disk,moments(s)...)
    println((;free,T,N,r.status,s.tf,r.objective,hit,nonlinear,outer=length(r.history),
             iterations=n,seconds,sec_per_iter=seconds/max(1,n)))
    flush(stdout)
    @assert r.status === :SOLVE_SUCCEEDED && psd_report(s).ok
    @test hit >= probability - 1e-6
    @test abs(nonlinear-hit) <= 5e-5
    (;s.tf,r.objective,hit,nonlinear,prior,seconds,iterations=n)
end

function main()
    BLAS.set_num_threads(1)
    reach(.55;free=true) # warm up
    best = reach(.55;free=true)
    @test best.prior < probability
    @test .25 < best.tf < 1.2
    @test best.hit ≈ probability atol=1e-6
    # Rebuild with an independent deterministic start at each duration.
    reach(.30) # warm up
    sweep = [reach(t) for t in (.29,.30,.305,.31,.32,.35)]
    same = reach(best.tf)
    @test same.objective ≈ best.objective rtol=2e-5
    @test best.objective <= minimum(r.objective for r in sweep) + 1e-6
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
end
