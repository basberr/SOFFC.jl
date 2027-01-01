# Evaluate Gaussian probabilities for terminal target regions and update their
# local penalty models.

using SpecialFunctions: erfc

"""Closed one-dimensional target. One endpoint may be infinite."""
struct Interval
    lower::Float64
    upper::Float64
    function Interval(lower,upper)
        a,b = Float64(lower),Float64(upper)
        a < b && (isfinite(a) || isfinite(b)) || throw(ArgumentError("invalid interval"))
        new(a,b)
    end
end

function _point2(x)
    length(x)==2 && all(isfinite,x) || throw(ArgumentError("expected two finite coordinates"))
    SVector{2,Float64}(x)
end

"""Circular target in task coordinates, specified by its center and radius."""
struct Disk
    center::SVector{2,Float64}
    radius::Float64
    function Disk(center,radius)
        isfinite(radius) && radius > 0 || throw(ArgumentError("expected a positive finite radius"))
        new(_point2(center),radius)
    end
end

"""Axis-aligned Cartesian target specified by its lower and upper corners."""
struct Rectangle
    lower::SVector{2,Float64}
    upper::SVector{2,Float64}
    function Rectangle(lower,upper)
        a,b = _point2(lower),_point2(upper)
        all(a .< b) || throw(ArgumentError("expected lower < upper on each axis"))
        new(a,b)
    end
end

"""
    InRegion(map, region)

One terminal event for `solve_chance`. The user-defined function `map(x,t[,params])`
maps the terminal mean state to a scalar for an `Interval` or two coordinates
for a `Disk` or `Rectangle`. The probability applies to the whole region.
For a position function of state alone, use `InRegion((x, t) -> position(x), region)`.
"""
struct InRegion{F,R<:Union{Interval,Disk,Rectangle}}
    map::F
    region::R
end

function _coordinates(p,event,x,t,par)
    y = _event_value(event.map,x,t,par)
    v = y isa Number ? [y] : collect(y)
    m = event.region isa Interval ? 1 : 2
    v isa AbstractVector && length(v)==m ||
        throw(DimensionMismatch("terminal map must return $m coordinate(s)"))
    v
end

# Keep the host probability calculation and multiplier update in Float64
# to limit cancellation near the target probability. The inner solver
# receives penalty contributions in its own precision.
# Keep generated function and quadrature types out of the solver workspace.
mutable struct _TerminalRegion
    evaluate!::Function
    data::Vector{Float64}
    m::Int
    rule::Union{Interval,NamedTuple}
    q::Float64
    floor::Float64
    x::Vector{Float64}
    V::Matrix{Float64}
    anchor::Vector{Float64}
    g::Vector{Float64}
    W::Matrix{Float64}
    λ::Float64
end

# One-sided intervals use the analytical Gaussian quantile, including in
# native full KKT. Other shapes require one integrated probability.
function _terminal_event(p,event,q,floor; native=false)
    isnothing(event) && return nothing,nothing
    q isa _SigmaMargin && return event,nothing
    event isa InRegion || throw(ArgumentError("use chance_terminal=InRegion(map, region)"))
    q isa Real && .5 < q < 1 || throw(ArgumentError("expected one terminal probability in (0.5, 1)"))
    shape = event.region
    if shape isa Interval && !(isfinite(shape.lower) && isfinite(shape.upper))
        function side(x,t,par=nothing)
            y = only(_coordinates(p,event,x,t,par))
            isfinite(shape.lower) ? shape.lower-y : y-shape.upper
        end
        return side,nothing
    end
    # Native rows trace the map together with the scaled covariance variables.
    native && return nothing,event
    n = p.data.nx
    # Duration affects the endpoint map and its state Jacobian. Only the
    # state is random, so V always has n rows, even when z includes T.
    k = n + _free_time(p)
    z = Symbolics.variables(:endpoint,1:k)
    tf = _free_time(p) ? z[end] : p.data.T
    y = Num.(_coordinates(p,event,z[1:n],tf,_with_tf(p.data,p.data.params,tf)))
    J = Symbolics.jacobian(y,z)
    H = [Symbolics.hessian(c,z) for c in y]
    data = [y;vec(J);reduce(vcat,vec.(H))]
    evaluate! = _compile_expr(_emit_expr(:iip,data,z),:rgf)
    r = _TerminalRegion(evaluate!,zeros(length(data)),length(y),_rule(shape),q,floor,
                        zeros(k),zeros(n,n),zeros(k),zeros(k),zeros(k,k),0.)
    nothing,r
end

_normal_cdf(z) = erfc(-z/sqrt(2.))/2
# On the positive tail both ordinary CDFs can round to one.
_normal_mass(a,b) = a > 0 ? _normal_cdf(-a)-_normal_cdf(-b) : _normal_cdf(b)-_normal_cdf(a)
_normal_pdf(z) = exp(-z^2/2)/sqrt(2π)

_rule(i::Interval) = i
function _mass(i::Interval,y,C)
    σ = sqrt(only(C))
    a,b = (i.lower-only(y))/σ,(i.upper-only(y))/σ
    u,v = _normal_pdf(a),_normal_pdf(b)
    _normal_mass(a,b), [(u-v)/σ], fill((a*u-b*v)/(2σ^2),1,1)
end

# Gauss–Legendre nodes on [-1,1]. Geometry is fixed during optimization.
function _legendre(n)
    E = eigen(SymTridiagonal(zeros(n),[i/sqrt(4i^2-1) for i in 1:n-1]))
    zip(E.values,2 .* E.vectors[1,:].^2)
end
function _rule(d::Disk,n=20)
    m = 4n
    nodes = Tuple{SVector{2,Float64},Float64}[]
    for (t,w) in _legendre(n)
        r = d.radius*(1+t)/2
        for j in 1:m
            y = d.center + r*SVector(cospi(2j/m),sinpi(2j/m))
            push!(nodes,(y,w*d.radius*r*π/m))
        end
    end
    (;shape=d,nodes,axis=collect(_legendre(n)))
end
function _rule(r::Rectangle,n=20)
    a,c = (r.upper-r.lower)/2,(r.lower+r.upper)/2
    axis = _legendre(n)
    nodes = [(c+a.*SVector(x,y),prod(a)*u*v) for (x,u) in axis for (y,v) in axis]
    (;shape=r,nodes,axis=collect(axis))
end

# A grid fixed in task coordinates can miss a very narrow Gaussian. In
# that case integrate one standard normal and condition the other on it.
_box(d::Disk) = d.center,SVector(d.radius,d.radius)
_box(r::Rectangle) = (r.upper+r.lower)/2,(r.upper-r.lower)/2
_box(i::Interval) = [(i.upper+i.lower)/2],[(i.upper-i.lower)/2]
_primal_value(x) = x
_primal_value(x::ForwardDiff.Dual) = _primal_value(ForwardDiff.value(x))

function _conditional_mass(rule,μ,C)
    center,h = _box(rule.shape)
    d = center-μ
    L = cholesky(Symmetric(Matrix(C))).L
    a,b,c = L[1,1],L[2,1],L[2,2]
    T = eltype(C)
    lo,hi = max(T(-10.),(d[1]-h[1])/a),min(T(10.),(d[1]+h[1])/a)
    lo >= hi && return zero(T),zeros(T,2),zeros(T,2,2)
    # Differentiate only the true endpoints. Interior cuts cancel between
    # adjacent intervals and disk roots have singular derivatives at tangency.
    lower, upper = _primal_value(lo), _primal_value(hi)
    cuts = collect(range(lower,upper,length=1+ceil(Int,upper-lower)))
    # Split where a conditional normal crosses either edge. This resolves
    # nearly perfectly correlated coordinates without a dense 2D grid.
    disk = rule.shape isa Disk
    for k in (-10.,0.,10.)
        y = d[2]-k*c
        if disk
            A = a*a+b*b
            B = a*d[1]+b*y
            D = A*h[1]^2-(a*y-b*d[1])^2
            # At tangency a dual's partials can break a tie at zero.
            # Only take square roots of strictly positive primal values.
            _primal_value(D) > 0 || continue
            root = sqrt(D)
            roots = ((B-root)/A,(B+root)/A)
        else
            iszero(_primal_value(b)) && continue
            roots = ((y-h[2])/b,(y+h[2])/b)
        end
        for z in roots
            lower < _primal_value(z) < upper && push!(cuts,_primal_value(z))
        end
    end
    sort!(cuts)
    v = zero(SVector{6,T})
    for i in 2:length(cuts), (t,w) in rule.axis
        # A sine substitution smooths the square root at the disk rim.
        left = i == 2 ? lo : cuts[i-1]
        right = i == length(cuts) ? hi : cuts[i]
        half = (right-left)/2
        _primal_value(half) > 0 || continue
        z = left+half*(1+sinpi(t/2))
        height = if disk
            x = a*z-d[1]
            rad = (h[1]-x)*(h[1]+x)
            _primal_value(rad) > 0 ? sqrt(rad) : zero(rad)
        else
            h[2]
        end
        u,l = (d[2]-b*z+height)/c,(d[2]-b*z-height)/c
        p = _normal_mass(l,u)
        du,dl = _normal_pdf(u),_normal_pdf(l)
        v += w*half*(π/2)*cospi(t/2)*_normal_pdf(z) *
             SVector(p,z*p,dl-du,(z^2-1)*p,z*(dl-du),l*dl-u*du)
    end
    v[1], L' \ [v[2],v[3]], (L' \ [v[4] v[5];v[5] v[6]] / L)/2
end

# Differentiate the density at fixed integration points. For z=C⁻¹(y-μ)
# its derivatives are f z and f (zzᵀ-C⁻¹)/2.
function _mass(rule,μ,C)
    R = inv(SMatrix{2,2}(C))
    _,half = _box(rule.shape)
    maximum(half)*sqrt(tr(R)) > 5 && return _conditional_mass(rule,μ,C)
    scale = sqrt(det(R))/(2π)
    hit,g,H = zero(eltype(R)),zero(SVector{2,eltype(R)}),zero(R)
    for (y,w) in rule.nodes
        d = y-SVector{2}(μ)
        z = R*d
        f = w*scale*exp(-dot(z,d)/2)
        hit += f
        g += f*z
        H += f*(z*z')
    end
    hit,g,(H-hit*R)/2
end

# Derivatives of q - Pr[hit]. A nonlinear map changes both y and J V Jᵀ.
function _region_margin(r)
    (;x,V,m,data) = r
    n,k = size(V,1),length(x)
    r.evaluate!(data,x)
    y = view(data,1:m)
    J = reshape(view(data,m+1:m+m*k),m,k)
    H = reshape(view(data,m+m*k+1:length(data)),k,k,m)
    Jx = view(J,:,1:n)
    C = Symmetric(Jx*V*Jx' + r.floor*I)
    isposdef(C) || return nothing
    hit,dy,dC = _mass(r.rule,y,C)
    g = -J'*dy
    B = 2dC*Jx*V
    for i in 1:m
        mul!(g,view(H,:,1:n,i),view(B,i,:),-1.,1.)
    end
    isfinite(hit) && -1e-8 <= hit <= 1+1e-8 || return nothing
    hit = clamp(hit,0.,1.)
    (;hit,c=r.q-hit,g,W=Matrix(Symmetric(-J'*dC*J)),y,J)
end

# Scale the multiplier step by the mean diagonal of the first control
# weight so it follows a uniform change in objective units.
function _region_scale(e,z)
    if e isa Engine || e.prob isa SOOCProblem
        # The reduced open-loop workspace omits the feedback control weight.
        # Evaluate it at the first midpoint for consistent objective scaling.
        base = e isa Engine ? e : e.nominal
        code = _weight_code(e.prob,_coefficient_key(e))
        x = z[base.code.ox .+ (1:e.nx)]
        u = z[base.code.ou .+ (1:e.nu)]
        tf = base.oclk == 0 ? e.prob.data.T : z[base.code.otf+1]
        t = tf/e.M
        if e isa ReducedEngine
            x = (base.x0c + x)/2
            t /= 2
        end
        _,R,_ = _running_weights(code,x,u,t,_with_tf(e.prob.data,params(e),tf))
    else
        R = first(e.cache[].a.w.r.nodes).c.R
        e.nominal.oclk == 0 || (R = R / z[e.nominal.code.otf+1])
    end
    scale = tr(R)/e.nu
    isfinite(scale) && scale > 0 ? scale : 1.
end

function _region_update(r,step,scale,prior,tol,max_step; openloop=false)
    a = _region_margin(r)
    isnothing(a) && return nothing
    # A moving target can cross several standard deviations per second.
    # Limit the first dual step so its induced clock curvature step*(∂c/∂T)^2
    # stays on the control cost scale. Static maps keep the usual update.
    if length(r.x) > size(r.V,1) && iszero(r.λ) && !iszero(a.g[end])
        step = min(step,scale/a.g[end]^2)
    end
    # Shrink after an overshoot. Grow on slow progress only when the
    # improvement exceeds tolerance, so noise cannot drive up the step.
    if a.c*prior < 0 && abs(a.c) > max(tol,.8abs(prior))
        step *= .5
    elseif a.c*prior > 0 && .85abs(prior) < abs(a.c) < abs(prior)-tol
        step = min(2step,max_step)
    end
    # With no feedback gains, the covariance can be fixed. Near a boundary
    # the probability gradient can then move the mean across the whole region.
    # Limit the induced curvature step*g*g' to the local quadratic scale.
    if openloop && !iszero(a.g)
        step = min(step, (scale + 2norm(r.W)) / dot(a.g,a.g))
    end
    centering = a.hit < .5
    λ = max(0.,r.λ + (centering ? min(step,scale) : step)*a.c)
    W,g = λ*a.W,λ*a.g
    # Test the Gaussian probability and its derivatives even during centering.
    residual = abs(max(a.c,-r.λ/step))
    price = max(norm(W-r.W)/(scale+norm(W)),
                norm(g-_region_gradient(r))/(scale+norm(g)))
    if centering
        # Far from the target the probability gradient can vanish or reward
        # increasing variance. First minimize the expected squared distance
        # to the center in units of the target half-widths.
        center,h = _box(r.rule isa Interval ? r.rule : r.rule.shape)
        W = .5a.J'*Diagonal(λ ./ h.^2)*a.J
        g = λ*a.J'*((a.y-center)./h.^2)
    end
    (;a.hit,a.c,step,λ,W,g,residual,price)
end

# W acts on [x; T] in the local quadratic. Its state block prices V.
_region_weight(r) = view(r.W,axes(r.V)...)

# Match the mean and covariance derivatives of λ c with a quadratic at
# the last endpoint. Both covariance adjoints receive W.
function _region_cost!(r,x,V)
    copyto!(r.x,x)
    copyto!(r.V,V)
    d = x-r.anchor
    dot(r.g+r.W*d,d)+dot(_region_weight(r),V)
end
_region_gradient(r) = r.g+2r.W*(r.x-r.anchor)
