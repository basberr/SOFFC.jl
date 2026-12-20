# julia -t2 --project=ContinuousTimeSOFFCExa/test ContinuousTimeSOFFCExa/test/experiments/planar_arm_regions.jl
module PlanarArmRegions

using ContinuousTimeSOFFCExa, LinearAlgebra, Test
include("planar_arm_target.jl")
using .PlanarArmTarget: Arm, opts, offset, moments, coverage, problem, no_terminal

const CT = ContinuousTimeSOFFCExa
hand(x,t,p) = collect(offset(x)) + Arm.CARTF

# Integrate the joint-angle density over the target using inverse kinematics.
# Only the positive-elbow branch is relevant at this reach.
function joint_probability(shape,q,V)
    R = inv(V)
    mass = 0.
    for (y,area) in CT._rule(shape,40).nodes
        a = Arm.inv_kin(y)
        d = a-q
        jac = Arm.par.l₁*Arm.par.l₂*sin(a[2])
        mass += area*exp(-dot(d,R,d)/2)/jac
    end
    mass/(2π*sqrt(det(V)))
end

inside(d::Disk,y) = norm(collect(y)+Arm.CARTF-d.center) <= d.radius
inside(r::Rectangle,y) = all(r.lower .<= collect(y)+Arm.CARTF .<= r.upper)

function compare(base,p,shape)
    warm = CT._warm_opts(true,nothing,opts.tol)
    wall = @elapsed r = solve_chance(p;opts...,guess=base,substeps=2,warm...,
        chance_terminal=InRegion(hand,shape),terminal_probability=.95)
    n = sum(h.iter for h in r.history)
    seconds = sum(h.time for h in r.history)
    s = r.solution
    println((;p.noise_order,shape,r.status,r.objective,r.violation,outer=length(r.history),
             iterations=n,seconds,sec_per_iter=seconds/max(1,n),wall))
    flush(stdout)
    @assert r.status === :SOLVE_SUCCEEDED
    nonlinear = joint_probability(shape,moments(s)...)
    sample = coverage(s,y -> inside(shape,y);draws=1_000_000)
    hit = last(r.history).hit
    println((;hit,nonlinear,sample.hit_rate))
    flush(stdout)
    @test psd_report(s).ok
    @test norm(s.x[3:4,end],Inf) < 1e-6
    @test hit ≈ .95 atol=1e-6
    @test nonlinear ≈ hit atol=2e-5
    @test sample.hit_rate ≈ nonlinear atol=.0015
    @test r.objective > base.objective
end

function main()
    BLAS.set_num_threads(1)
    # Equal areas and identical nominal targets.
    h = [.008,π*.008/4]
    shapes = (Disk(Arm.CARTF,.008),Rectangle(Arm.CARTF-h,Arm.CARTF+h))
    p0 = problem(0)
    seed = solve(DetProblem(p0.data,Arm.f_explicit,Arm.ell,no_terminal);
                 linear_solver=:blocktridiag,u_guess=zeros(Arm.NU,Arm.N-1),tol=opts.tol,max_iter=300)
    @assert seed.status === :SOLVE_SUCCEEDED
    guess = (;seed.x,seed.u)
    for order in 0:1
        p = problem(order)
        base = solve(p;opts...,guess,substeps=fill(2,p.data.N-1))
        @assert base.status === :SOLVE_SUCCEEDED
        for shape in shapes
            println((;order,shape,base.objective,coverage(base,y -> inside(shape,y))...))
            compare(base,p,shape) # warm up
            compare(base,p,shape)
        end
        guess = base
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
end
