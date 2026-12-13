module LinearControls

using LinearAlgebra

"""Connect interval midpoint samples over a uniform grid. Extrapolate the two
endpoints by half a step and project the knots onto the control box. With
only one interval, use a constant signal. Columns are control vectors."""
function reconstruct(U,T;lower=-Inf,upper=Inf)
    m = size(U,2)
    m > 0 && T > 0 || throw(ArgumentError("need a positive horizon and at least one sample"))
    all(lower .<= upper) || throw(ArgumentError("invalid control bounds"))
    t = [0.; ((1:m) .- 0.5).*(T/m); T]
    left = U[:,1] + (U[:,1]-U[:,min(2,m)])/2
    right = U[:,end] + (U[:,end]-U[:,max(1,m-1)])/2
    (;t,U=clamp.(hcat(left,U,right),lower,upper))
end

"""Evaluate the signal in an existing control vector for rollout loops."""
function value!(out,c,t)
    first(c.t) <= t <= last(c.t) || throw(DomainError(t))
    j = min(searchsortedlast(c.t,t),length(c.t)-1)
    w = (t-c.t[j])/(c.t[j+1]-c.t[j])
    @views out .= (1-w).*c.U[:,j] .+ w.*c.U[:,j+1]
end

value(c,t) = value!(similar(c.U,size(c.U,1)),c,t)

# Exact time RMS by integrating the squared linear difference on each span.
function rms(a,b)
    extrema(a.t) == extrema(b.t) || throw(ArgumentError("different horizons"))
    t = sort!(unique(vcat(a.t,b.t)))
    d = value(a,t[1])-value(b,t[1])
    total = 0.
    for j in 2:length(t)
        e = value(a,t[j])-value(b,t[j])
        total += (t[j]-t[j-1])*(dot(d,d)+dot(d,e)+dot(e,e))/3
        d = e
    end
    sqrt(total/(last(t)-first(t)))
end

end
