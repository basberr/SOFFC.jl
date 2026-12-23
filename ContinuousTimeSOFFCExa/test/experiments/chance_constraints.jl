# julia --project=ContinuousTimeSOFFCExa/test -t2 ContinuousTimeSOFFCExa/test/experiments/chance_constraints.jl
module ChanceExperiment

using ContinuousTimeSOFFCExa, LinearAlgebra, Random, Printf, MadNLP

# At order zero, dx = u dt + 0.2 dW and dY = x dt + 0.1 dV. The Kalman
# error variance stays at 0.02 and the innovation variance rate is 0.04.
const κ = 1.6448536269514722
terminal(x,t,p) = p.b - x[1]
path(x,t,p) = x[1] + 0.1*x[1]^2 - 0.405 - 1.6*t^5

function integrator(N; order=0, w=0.2, μ=0., scale=1.)
    d = ProblemData(;nx=1,nu=1,ny=1,nw=1,N,T=1.,x0=[0.],P0=fill(.02,1,1),
                    Qf=fill(scale*w,1,1),params=(;b=.2,noise=.2,μ,scale))
    f(x,u,t,p) = [u[1]]
    G(x,u,t,p) = fill(p.noise+order*.03*u[1],1,1)
    g(x,t,p) = [x[1]]
    h(x,t,p) = fill(.1,1,1)
    l(x,u,t,p) = p.scale*u[1]^2
    phi(x,t,p) = p.scale*(.2*x[1]^2-p.μ*x[1])
    SOFFCProblem(d,f,G,g,h,l,phi;formulation=:covariance,noise_order=order)
end

# Order-zero reference with only a one-sided terminal constraint.
# The least-energy mean control is constant m.
# For terminal weight w the continuous regulator gives Σ(T) = 0.04/(1+w).
function reference()
    w = .2
    for _ in 1:30
        σ = sqrt(.02 + .04/(1+w))
        m = .2 + κ*σ
        μ = 2.4*m
        w = .2 + μ*κ/(2σ)
    end
    Σ = .04/(1+w)
    m = .2 + κ*sqrt(.02+Σ)
    J = 1.2m^2 + .004 + .04log1p(w) - (w-.2)*Σ
    (;w,μ=2.4m,m,Σ,J)
end

# Independent Euler-Maruyama rollout of true and estimated deviations,
# using common random numbers across gains. Check the original nonlinear
# event at each node, and also the stricter event over the whole grid.
function rollout(s,both; trials=30_000)
    rng = Xoshiro(42)
    δ = sqrt(.02)*randn(rng,trials)
    estimate = zeros(trials)
    ok = trues(trials)
    M = length(s.u)
    steps = cld(400,M)
    dt = 1/(steps*M)
    σ = .2sqrt(dt)
    worst = terminal_rate = 1.
    for i in 0:M
        for j in 1:(i == 0 ? 0 : steps)
            L = only(s.nlp.L(((i-1)*steps+j-.5)*dt))
            for k in eachindex(δ)
                u = -L*estimate[k]
                estimate[k] += dt*(u+2*(δ[k]-estimate[k])) + σ*randn(rng)
                δ[k] += dt*u + σ*randn(rng)
            end
        end
        x = s.x[i+1] .+ δ
        if both
            good = [path((y,),i/M,s.params) <= 0 for y in x]
            ok .&= good
            worst = min(worst,count(good)/trials)
        end
        if i == M
            good = x .>= s.params.b
            ok .&= good
            terminal_rate = count(good)/trials
        end
    end
    (;terminal_rate,worst_path=both ? worst : missing,joint=count(ok)/trials)
end

function solver_options(policy)
    policy in (:eliminated,:explicit) && return (;gain_policy=policy,substeps=3)
    (;method=:full_kkt,linear_solver=policy)
end

function report_sweeps(r)
    stats = [h.linear_stats for h in r.history if !isnothing(h.linear_stats)]
    isempty(stats) && return
    solves = sum(s.solves for s in stats)
    iterations = sum(s.iterations for s in stats)
    println((;solves,iterations,pcg_per_solve=iterations/max(1,solves),
        fallbacks=sum(s.fallbacks for s in stats),
        direct_factorizations=sum(s.direct_factorizations for s in stats)))
end

function experiment(N,policy,order,both)
    p = integrator(N;order)
    run() = solve_chance(p; chance_terminal=InRegion(terminal,Interval(-Inf,0.)),terminal_probability=.95,
        chance_path=both ? path : nothing,path_probability=.95,solver_options(policy)...,
        tol=1e-7,chance_tol=2e-6,max_iter=150)
    run()  # compile before measuring
    wall = @elapsed r = run()
    s = r.solution
    n = sum(h.iter for h in r.history)
    t = sum(h.time for h in r.history)
    @printf("N=%d policy=%s order=%d path=%s %s J=%.8f viol=%.3g outer=%d iter=%d solver=%.5fs sec/iter=%.7f wall=%.5fs\n",
            N,policy,order,both,r.status,r.objective,r.violation,length(r.history),n,t,t/max(n,1),wall)
    report_sweeps(r)
    if r.status == :SOLVE_SUCCEEDED
        println((;mean=s.x[end],Σ=s.Σ[end],last_gain=s.L[end]))
        order == 0 && N == 21 && !isnothing(s.nlp) && println(rollout(s,both))
    else
        println(last(r.history))
    end
    flush(stdout)
end

# A nonconvex path event with a moving center and a fixed terminal mean.
function obstacle_case(N)
    d = ProblemData(;nx=2,nu=2,ny=2,nw=2,N,T=1.,x0=[0.,.1],xf=[1.,.1],
                    P0=.002Matrix{Float64}(I,2,2))
    p = SOFFCProblem(d,(x,u,t)->u,(x,u,t)->[.04 0.;0. .04],
        (x,t)->x,(x,t)->[.05 0.;0. .05],(x,u,t)->sum(abs2,u),
        (x,t)->.2sum(abs2,x);formulation=:covariance)
    disk(x,t) = (.15^2 - (x[1]-.45-.1t)^2 - x[2]^2)/.3
    p,(;chance_path=disk,path_probability=.95)
end

function disk_start(N)
    # Select the upper route consistently across grids and solvers.
    t = range(0,1,length=N)
    x = [collect(t)'; (.1 .+ .15sinpi.(t))']
    (;x,u=diff(x;dims=2).*(N-1))
end

function obstacle_solve(policy,N)
    p,events = obstacle_case(N)
    solve_chance(p;events...,solver_options(policy)...,guess=disk_start(N),
        max_iter=300,tol=1e-7,chance_tol=2e-6)
end

function obstacle_trial(policy;N=21)
    obstacle_solve(policy,N)
    r = obstacle_solve(policy,N)
    s = r.solution
    n = sum(h.iter for h in r.history)
    t = sum(h.time for h in r.history)
    println((;policy,N,r.status,r.violation,r.objective,n,t,sec_per_iter=t/max(1,n),
        peak=maximum(s.x[2,:]),last=last(r.history)))
    report_sweeps(r)
    flush(stdout)
end

function main()
    BLAS.set_num_threads(1)
    ref = reference()
    println("Continuous terminal-only reference ",ref)
    policies = (:eliminated,:explicit,:mumps,:sweeps)
    for order in 0:1, both in (false,true), policy in policies
        experiment(21,policy,order,both)
    end
    for policy in policies
        experiment(81,policy,0,false)
    end
    for policy in policies, N in (21,41)
        obstacle_trial(policy;N)
    end
    # Full KKT check of the tangent problem at the analytic multiplier.
    # This supplies the mean and variance prices externally.
    for N in (21,81,321)
        p = integrator(N;ref.w,ref.μ)
        run() = solve(p;method=:full_kkt,linear_solver=:mumps,tol=1e-9,print_level=MadNLP.ERROR)
        run()
        s = run()
        @printf("Full KKT tangent N=%d %s mean=%.8f Σ=%.8f iter=%d solver=%.5fs sec/iter=%.7f\n",
                N,s.status,s.x[end],s.Σ[end],s.iter,s.time,s.time/max(1,s.iter))
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()

end # module
