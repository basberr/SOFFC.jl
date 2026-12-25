# Reconstruct bounded piecewise-linear control and gain signals from midpoint
# samples and compare them over time.

module LinearControls

"""Connect interval midpoint samples over a uniform grid. Extrapolate the two
endpoints by half a step and project the knots onto the control box. With
only one interval, use a constant signal. The last dimension indexes
time for both vector controls and matrix feedback gains."""
function reconstruct(U,T;lower=-Inf,upper=Inf)
    d = ndims(U)
    m = size(U,d)
    m > 0 && T > 0 || throw(ArgumentError("need a positive horizon and at least one sample"))
    all(lower .<= upper) || throw(ArgumentError("invalid control bounds"))
    # Match the physical times of a half-step simulation grid exactly. A
    # one-ulp offset at a shared Riccati knot can select the opposite gain.
    halfsteps = range(0.,T;length=2m+1)
    t = [0.; [halfsteps[2i] for i in 1:m]; T]
    sample(i) = selectdim(U,d,i)
    left = sample(1) + (sample(1)-sample(min(2,m)))/2
    right = sample(m) + (sample(m)-sample(max(1,m-1)))/2
    (;t,U=clamp.(cat(left,U,right;dims=d),lower,upper))
end

"""Evaluate the signal in an existing control vector or feedback matrix."""
function value!(out,c,t)
    first(c.t) <= t <= last(c.t) || throw(DomainError(t))
    j = min(searchsortedlast(c.t,t),length(c.t)-1)
    w = (t-c.t[j])/(c.t[j+1]-c.t[j])
    d = ndims(c.U)
    out .= (1-w).*selectdim(c.U,d,j) .+ w.*selectdim(c.U,d,j+1)
end

function value(c,t)
    # Adaptive ODE solvers differentiate the interpolated control in time.
    T = promote_type(eltype(c.U),typeof(t))
    value!(similar(c.U,T,size(c.U)[1:end-1]),c,t)
end

# Two Gauss points integrate the squared difference exactly on each span.
# Interior points avoid choosing the wrong limit at a feedback jump.
function rms(a,b)
    extrema(a.t) == extrema(b.t) || throw(ArgumentError("different horizons"))
    t = sort!(unique(vcat(a.t,b.t)))
    total = 0.
    for j in 2:length(t)
        h = t[j]-t[j-1]
        for w in (0.5-sqrt(1/12),0.5+sqrt(1/12))
            s = t[j-1]+w*h
            total += h/2 * sum(abs2,value(a,s)-value(b,s))
        end
    end
    sqrt(total/(last(t)-first(t)))
end

end
