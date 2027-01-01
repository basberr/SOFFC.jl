# Replay the mean dynamics with fourth-order Runge–Kutta integration to check
# trajectory errors and state bounds.

module Replay
using ..LinearControls
import ...ContinuousTimeSOFFCExa as CT
using LinearAlgebra

function rk4_step(drift,x,u,signal,t0,tm,t1,h)
    isnothing(signal) || LinearControls.value!(u,signal,t0)
    a = drift(x,u,t0)
    isnothing(signal) || LinearControls.value!(u,signal,tm)
    b = drift(x+(h/2)*a,u,tm)
    c = drift(x+(h/2)*b,u,tm)
    isnothing(signal) || LinearControls.value!(u,signal,t1)
    f = drift(x+h*c,u,t1)
    x .+= (h/6).*(a .+ 2 .* b .+ 2 .* c .+ f)
end

"""Integrate the original nominal ODE from x0 using classical RK4.
Return states at the NLP grid times and the largest sampled state-box violation.
Steps land on all control knots, including the half-grid interpolation knots.
At a jump both stage evaluations on one side use that interval's control."""
function simulate(p,U;linear=true,steps=16,reference=nothing,tf=p.data.T,x0=p.data.x0)
    d = p.data
    m = d.N-1
    size(U) == (d.nu,m) || throw(DimensionMismatch("one control per interval"))
    steps isa Integer && steps > 0 && iseven(steps) ||
        throw(ArgumentError("use a positive even step count per interval"))
    par = CT._with_tf(d,d.params,tf)
    signal = linear ? LinearControls.reconstruct(U,tf;lower=d.u_lb,upper=d.u_ub) : nothing
    function drift(x,u,t)
        rhs = CT._u2(p,p.f_rhs,x,u,t,par)
        p.mass_matrix === nothing && return rhs
        CT._u1(p,p.mass_matrix,x,t,par) \ rhs
    end
    X = zeros(d.nx,d.N)
    x = copy(x0)
    X[:,1] = x
    h = tf/(m*steps)
    u = zeros(d.nu)
    peak = zeros(d.nx)
    envelope = zeros(d.nx)
    isnothing(reference) || size(reference) == size(X) || throw(DimensionMismatch("state grid"))
    for i in 1:m
        if !linear
            @views u .= clamp.(U[:,i],d.u_lb,d.u_ub)
        end
        for j in 1:steps
            k = (i-1)*steps+j
            t0,tm,t1 = (k-1)*h,(k-0.5)*h,min(k*h,tf)
            rk4_step(drift,x,u,signal,t0,tm,t1,h)
            for l in eachindex(x)
                peak[l] = max(peak[l],d.x_lb[l]-x[l],x[l]-d.x_ub[l])
                if !isnothing(reference)
                    baseline = reference[l,i]+(j/steps)*(reference[l,i+1]-reference[l,i])
                    envelope[l] = max(envelope[l],abs(x[l]-baseline))
                end
            end
        end
        X[:,i+1] = x
    end
    all(isfinite,X) || error("nonfinite replay, refine the integration grid")
    (;X,violation=maximum(peak),peak,envelope)
end

# Separate integration error from the difference to the NLP trajectory.
function check(p,X,U,nq;linear=true,steps=16,tf=p.data.T)
    coarse = simulate(p,U;linear,tf,steps,x0=X[:,1])
    fine = simulate(p,U;linear,tf,steps=2steps,reference=X,x0=X[:,1])
    q,v = 1:nq,nq+1:2nq
    delta = fine.X-X
    (;linear,steps=2steps,angle=maximum(abs,delta[q,:]),speed=maximum(abs,delta[v,:]),
        endangle=maximum(abs,delta[q,end]),endspeed=maximum(abs,delta[v,end]),
        rk=maximum(abs,coarse.X-fine.X),fine.violation,fine.peak,fine.envelope,X=fine.X)
end
end
