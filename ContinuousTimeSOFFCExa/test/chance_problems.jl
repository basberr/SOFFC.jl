# Small chance-constrained problems and a reference solution for the solver tests.
module ChanceProblems

using ContinuousTimeSOFFCExa, LinearAlgebra

# At order zero, dx = u dt + 0.2 dW and dY = x dt + 0.1 dV. The Kalman
# error variance stays at 0.02 and the innovation variance rate is 0.04.
const κ = 1.6448536269514722
terminal(xf,T,p) = p.b - xf[1]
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

function solver_options(policy)
    policy in (:eliminated,:explicit) && return (;gain_policy=policy,substeps=3)
    (;method=:full_kkt,linear_solver=policy)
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

end # module
