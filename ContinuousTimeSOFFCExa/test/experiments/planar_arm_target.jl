# julia -t2 --project=ContinuousTimeSOFFCExa/test ContinuousTimeSOFFCExa/test/experiments/planar_arm_target.jl
module PlanarArmTarget

using ContinuousTimeSOFFCExa, LinearAlgebra, Random
include("planar_arm_chance.jl")
const Arm = PlanarArmChance.Arm
const opts = PlanarArmChance.opts

no_terminal(x,t,p) = zero(x[1])

function problem(order; terminal=no_terminal, weights=(;))
    d = Arm.data(deg2rad(0.05), 0.)
    # Free the final position, keep zero mean velocity and remove both
    # terminal costs. The running cost still tracks the reference reach.
    xf = copy(Arm.XF)
    xf[1:2] .= NaN
    data = ProblemData(; d.nx,d.nu,d.ny,d.nw,d.N,d.T,d.x0,d.P0,params=merge(d.params,weights),
                       d.x_lb,d.x_ub,d.u_lb,d.u_ub,xf)
    SOFFCProblem(data, Arm.f_explicit, Arm.G_rhs, Arm.g_obs, Arm.H_obs,
                 Arm.ell, terminal; formulation=:covariance, noise_order=order)
end

function offset(x)
    (;l₁,l₂) = Arm.par
    a,b = x[1],x[1]+x[2]
    (l₁*cos(a)+l₂*cos(b)-Arm.CARTF[1], l₁*sin(a)+l₂*sin(b)-Arm.CARTF[2])
end

function targets(r,probability)
    disk(x,t,p) = begin
        a,b = offset(x)
        (a*a+b*b-r*r)/(2r)
    end
    # The octagon lies inside the disk. Use centimetres for the side margins.
    octagon(x,t,p) = begin
        a,b = offset(x)
        [100*(a*cospi(i/4)+b*sinpi(i/4)-r*cospi(1/8)) for i in 1:8]
    end
    ((:disk,disk,probability), (:octagon,octagon,1-(1-probability)/8))
end

function moments(s)
    q = s.x[1:2,end]
    V = ContinuousTimeSOFFCExa.unpack_P(s.P[:,end]+s.Σ[:,end], Arm.NX)[1:2,1:2]
    q,V
end

# Draw terminal joint angles and evaluate the exact hand position on each draw.
coverage(s,r::Real; kwargs...) = coverage(s,y -> hypot(y...) <= r; kwargs...)

function coverage(s,inside; draws=100_000)
    q,V = moments(s)
    angles = q .+ cholesky(Symmetric(V)).L * randn(Xoshiro(42),2,draws)
    hits = count(x -> inside(offset(x)), eachcol(angles))
    (; nominal_mm=1000hypot(offset(q)...), hit_rate=hits/draws, draws)
end

function compare(p,guess,r,probability)
    warm = ContinuousTimeSOFFCExa._warm_opts(true,nothing,opts.tol)
    for (shape,event,q) in targets(r,probability)
        wall = @elapsed result = solve_chance(p;opts...,guess,substeps=2,warm...,
            chance_path=(x,t,p)->ifelse.(t >= Arm.par.T-Arm.par.T/(2*(Arm.N-1)),event(x,t,p),-1.),
            path_probability=q)
        n = sum(h.iter for h in result.history)
        seconds = sum(h.time for h in result.history)
        println((;p.noise_order,shape,result.status,result.objective,result.violation,
                 outer=length(result.history),iterations=n,seconds,sec_per_iter=seconds/max(n,1),wall))
        @assert result.status === :SOLVE_SUCCEEDED
        @assert psd_report(result.solution).ok
        @assert norm(result.solution.x[3:4,end],Inf) < 1e-6
        check = coverage(result.solution,r)
        println(check)
        flush(stdout)
        # A near-zero radial gradient can hide uncertainty in the scalar test.
        if shape === :octagon
            @assert check.hit_rate >= probability
        end
    end
end

function main()
    BLAS.set_num_threads(1)
    r,probability = 0.008,0.95
    p0 = problem(0)
    det = solve(DetProblem(p0.data,Arm.f_explicit,Arm.ell,no_terminal);
                linear_solver=:blocktridiag,u_guess=zeros(Arm.NU,Arm.N-1),tol=opts.tol,max_iter=300)
    @assert det.status === :SOLVE_SUCCEEDED
    guess = (;det.x,det.u)
    for p in (p0,problem(1))
        base = solve(p;opts...,guess,substeps=fill(2,p.data.N-1))
        @assert base.status === :SOLVE_SUCCEEDED
        println((;p.noise_order,baseline=base.objective,coverage(base,r)...))
        compare(p,base,r,probability)  # warm up
        compare(p,base,r,probability)
        guess = base
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
end
