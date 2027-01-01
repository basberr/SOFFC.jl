# Terminal events in task coordinates. A probability applies to the entire region.

"""A scalar target with at least one finite endpoint."""
struct Interval
    lower::Float64
    upper::Float64
    function Interval(lower, upper)
        a, b = Float64(lower), Float64(upper)
        a < b && (isfinite(a) || isfinite(b)) || throw(ArgumentError("Invalid interval"))
        new(a, b)
    end
end

function _point2(x)
    length(x) == 2 && all(isfinite, x) || throw(ArgumentError("Expected two finite coordinates"))
    return (Float64(x[1]), Float64(x[2]))
end

"""A planar target specified by a center and a positive radius."""
struct Disk
    center::NTuple{2,Float64}
    radius::Float64
    function Disk(center, radius)
        isfinite(radius) && radius > 0 || throw(ArgumentError("Expected a positive finite radius"))
        new(_point2(center), radius)
    end
end

"""An axis-aligned planar target specified by its lower and upper corners."""
struct Rectangle
    lower::NTuple{2,Float64}
    upper::NTuple{2,Float64}
    function Rectangle(lower, upper)
        lo, hi = _point2(lower), _point2(upper)
        all(lo .< hi) || throw(ArgumentError("Expected lower < upper on each axis"))
        new(lo, hi)
    end
end

"""
    InRegion(map, region; probability)

Require the final value of `map(x,t,p)` to land in `region` with the specified
probability in (0.5, 1). Return one coordinate for an [`Interval`](@ref) and
two for a [`Disk`](@ref) or [`Rectangle`](@ref). For a state-only position
function, use `InRegion((x,t,p) -> position(x), Disk((0,0), 0.1); probability=0.95)`.
"""
struct InRegion{F,R<:Union{Interval,Disk,Rectangle}}
    map::F
    region::R
    probability::Float64
    function InRegion(map::F, region::R; probability) where {F,R<:Union{Interval,Disk,Rectangle}}
        probability isa Real && 0.5 < probability < 1 ||
            throw(ArgumentError("Target probability must be in (0.5, 1)"))
        new{F,R}(map, region, probability)
    end
end

_compile_target(::Nothing, args...; kwargs...) = nothing
function _compile_target(target, x, t, p, params; kwargs...)
    region = target.region
    n = region isa Interval ? 1 : 2
    coordinates = _constraint_rows(:target, target.map, 1:n, x, t, p, params; kwargs...)
    nominal = if region isa Disk
        function distance(x, t, p)
            y = target.map(x, t, p)
            return sum((y[i] - region.center[i])^2 for i in 1:2)
        end
        rows = _constraint_rows(:target, distance, 1:1, x, t, p, params; kwargs...)
        (; rows, lo=[-Inf], hi=[region.radius^2])
    elseif region isa Interval
        (; rows=coordinates, lo=[region.lower], hi=[region.upper])
    else
        (; rows=coordinates, lo=collect(region.lower), hi=collect(region.upper))
    end
    return (; coordinates, nominal)
end

# Integrate the conditional normal in standardized coordinates so that a narrow
# distribution is resolved even in a large target. The operator has only two
# or five scalar inputs, independently of the dimension of the plant.
const _target_axis = let n = 20
    E = eigen(SymTridiagonal(zeros(n), [i/sqrt(4i^2-1) for i in 1:n-1]))
    collect(zip(E.values, 2 .* E.vectors[1,:].^2))
end

_normal_mass(a, b) = a > 0 ? cdf(Normal(), -a) - cdf(Normal(), -b) :
                              cdf(Normal(), b) - cdf(Normal(), a)
_target_box(r::Disk) = r.center, (r.radius, r.radius)
_target_box(r::Rectangle) = (r.upper .+ r.lower) ./ 2, (r.upper .- r.lower) ./ 2

# Extend the residual to infeasible covariance iterates during line search.
_target_std(v) = sqrt(max(v, zero(v)) + 1e-12)

function _target_mass(r::Interval, x, v)
    σ = _target_std(v)
    return _normal_mass((r.lower-x)/σ, (r.upper-x)/σ)
end

# Branch on primal values, including in the nested duals of a Hessian.
_primal_value(x) = x
_primal_value(x::ForwardDiff.Dual) = _primal_value(ForwardDiff.value(x))

function _target_mass(r, x, y, vxx, vxy, vyy)
    center, h = _target_box(r)
    dx, dy = center[1] - x, center[2] - y
    a = _target_std(vxx)
    b = vxy/a
    c = _target_std(vyy - b*b)
    lo, hi = max(-10.0, (dx-h[1])/a), min(10.0, (dx+h[1])/a)
    mass = zero(x+y+a+b+c)
    lo >= hi && return mass

    # Split near intersections of the conditional mean and the boundary.
    # This also resolves nearly rank-one projected covariances.
    # Interior cuts only partition the integral. Their boundary terms cancel,
    # but differentiating the roots near tangency is ill-conditioned.
    l, u = _primal_value(lo), _primal_value(hi)
    cuts = collect(range(l, u, length=11))
    for k in (-10, 0, 10)
        d = dy - k*c
        if r isa Disk
            A, B = a*a + b*b, a*dx + b*d
            D = A*h[1]^2 - (a*d-b*dx)^2
            _primal_value(D) > 0 || continue
            roots = ((B-sqrt(D))/A, (B+sqrt(D))/A)
        else
            iszero(_primal_value(b)) && continue
            roots = ((d-h[2])/b, (d+h[2])/b)
        end
        for z in roots
            l < _primal_value(z) < u && push!(cuts, _primal_value(z))
        end
    end
    sort!(cuts)
    for i in 2:length(cuts), (t,w) in _target_axis
        left = i == 2 ? lo : cuts[i-1]
        right = i == length(cuts) ? hi : cuts[i]
        half = (right-left)/2
        # A boundary intersection can coincide with a quadrature endpoint.
        _primal_value(half) > 32eps(Float64) || continue
        z = left + half*(1+sinpi(t/2))
        height = h[2]
        if r isa Disk
            rad = h[1]^2 - (a*z-dx)^2
            _primal_value(rad) > 0 || continue
            height = sqrt(rad)
        end
        d = dy-b*z
        mass += w*half*(π/2)*cospi(t/2)*pdf(Normal(),z)*_normal_mass((d-height)/c,(d+height)/c)
    end
    return mass
end

# A Gaussian with mean outside a convex region has hit probability ≤ 1/2.
# For q > 1/2 this cubic term preserves the feasible set and supplies a
# search direction even where the Gaussian tail underflows.
_excess(z) = max(z-1, zero(z))^3/3
_exterior(r::Interval, x) = _excess(abs(2x-r.lower-r.upper)/(r.upper-r.lower))
function _exterior(r, x, y)
    center, h = _target_box(r)
    u, v = (x-center[1])/h[1], (y-center[2])/h[2]
    r isa Rectangle && return _excess(abs(u)) + _excess(abs(v))
    d = u^2 + v^2
    return d > 1 ? _excess(sqrt(d)) : zero(d)
end

function _add_target!(model, target, rows, x, t, params, V)
    r, q = target.region, target.probability
    if r isa Interval && !(isfinite(r.lower) && isfinite(r.upper))
        row = only(rows)
        h = row.value(x,t,params)
        return _add_chance_row!(model, row, x, t, params, h, r.lower, r.upper,
                                quantile(Normal(),q), V)
    end
    y = [row.value(x,t,params) for row in rows]
    gradients = [isempty(row.states) ? Float64[] : row.gradient(x,t,params) for row in rows]
    function covariance(i, j)
        a, b = rows[i].states, rows[j].states
        (isempty(a) || isempty(b)) && return 0.0
        return dot(gradients[i], V[a,b]*gradients[j])
    end
    m = length(y)
    moments = [y; [covariance(i,j) for j in 1:m for i in j:m]]
    margin(z...) = q - _target_mass(r,z...) + _exterior(r,z[1:m]...)
    # Supply the Hessian explicitly so exact second derivatives remain available
    # to Ipopt and MadNLP for models containing this multivariate operator.
    f(z) = margin(z...)
    function gradient!(g, z...)
        g .= ForwardDiff.gradient(f, collect(z))
        return nothing
    end
    function hessian!(H, z...)
        B = ForwardDiff.hessian(f, collect(z))
        for j in axes(B,2), i in j:size(B,1)
            H[i,j] = B[i,j]
        end
        return nothing
    end
    op = JuMP.add_nonlinear_operator(model, length(moments), margin, gradient!, hessian!;
                                    name=:target_margin)
    JuMP.@constraint(model, op(moments...) <= 0)
end
