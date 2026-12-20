# From the repository root, run with --project=ContinuousTimeSOFFCExa/test -t2
module ChanceScaling

include("chance_constraints.jl")
using ContinuousTimeSOFFCExa, LinearAlgebra, Printf

# The two cases of test_debug_continuous.jl. Use a deterministic start
# independent of all solvers so the comparison also works outside the sandbox.
function box(N,k)
    x0,T,σ = k == 1 ? (.5,1.,.1) : (.6,.9,.2)
    d = ProblemData(;nx=2,nu=2,ny=1,nw=1,N,T,x0=[x0,0.],params=(;σ),
        P0=[.001 0.;0. .1],x_lb=[0.,-Inf],x_ub=[1.,Inf],u_lb=[-5.,0.],u_ub=[5.,2.])
    p = SOFFCProblem(d,(x,u,t,p)->[u[1]+(2+x[2]-u[2])*x[1],0.],
        (x,u,t,p)->reshape([p.σ,0.],2,1),(x,t,p)->[x[1]],(x,t,p)->fill(.1,1,1),
        (x,u,t,p)->100x[1]^2+sum(abs2,u),(x,t,p)->100x[1]^2;formulation=:covariance)
    x = zeros(2,N)
    x[1,:] .= [.2+(x0-.2)*exp(-5t) for t in range(0,1,length=N)]
    u = ones(2,N-1)
    u[1,:] .= diff(x[1,:]).*((N-1)/T) .- x[1,2:end]
    p,(;chance_bounds=.9000301889217572),(;x,u)
end

function disk(N)
    p,events = ChanceExperiment.obstacle_case(N)
    p,events,ChanceExperiment.disk_start(N)
end

function compare(case,N,policies;update=:auto,kwargs...)
    p,events,start = case === :disk ? disk(N) : box(N,case)
    ref = nothing
    for policy in policies
        options = ChanceExperiment.solver_options(policy)
        guess = haskey(options,:method) ? complete_guess(p,start.x,start.u) : start
        # A large push away from the bounds can perturb the small lifted
        # covariances enough to select a different local route around the disk.
        init = case === :disk && haskey(options,:method) ? (;mu_init=1e-6,bound_push=1e-6) : (;)
        strategy = policy === :mumps ? :native : update
        outer = strategy === :native ? (;) : (;chance_update=update)
        run() = solve_chance(p;events...,options...,guess,init...,outer...,tol=1e-7,chance_tol=1e-6,
                             max_iter=300,kwargs...)
        run()
        wall = @elapsed r = run()
        s = r.solution
        valid = r.status == :SOLVE_SUCCEEDED && psd_report(s).ok
        if policy === :mumps && valid
            ref = s
        end
        dx = isnothing(ref) || !valid ? NaN : maximum(abs,s.x-ref.x)
        n = sum(h.iter for h in r.history)
        t = sum(h.time for h in r.history)
        @printf("case=%s N=%d solver=%s update=%s %s inner=%s valid=%s J=%.9f violation=%.3g max_dx=%.3g outer=%d iter=%d solver_s=%.6f sec/iter=%.7f wall_s=%.6f\n",
            case,N,policy,strategy,r.status,s.status,valid,r.objective,r.violation,dx,length(r.history),n,t,t/max(1,n),wall)
        ChanceExperiment.report_sweeps(r)
        flush(stdout)
    end
end

function main()
    BLAS.set_num_threads(1)
    policies = (:mumps,:sweeps,:eliminated,:explicit)
    for N in (21,81,321)
        compare(:disk,N,policies)
    end
    for k in 1:2, N in (101,1001)
        compare(k,N,policies)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
end
