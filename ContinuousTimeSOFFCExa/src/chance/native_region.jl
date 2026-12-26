# Register the joint Gaussian terminal probability as one full KKT inequality.
# Symbolics differentiates the map to task moments. Only the two (interval)
# or five (planar) moment coordinates enter the numerical integration.

struct _NativeRegion
    rule::Union{Interval,NamedTuple}
    q::Float64
    m::Int
    stage::UnitRange{Int}
    cols::Vector{Int}
    moments!::Function
    jac!::Function
    curvature!::Function
end

function _native_region(e,event,q,floor,x,tf,p,V,w,par)
    y = Num.(_coordinates(e.prob,event,x,tf,p))
    m = length(y)
    # The clock is deterministic but can change the map and its state Jacobian.
    A = Symbolics.jacobian(y,x)
    C = A*V*A' + floor*I
    moments = [y;pack_vech(C)]
    used = Set(Symbolics.get_variables(moments))
    cols = findall(z -> Symbolics.value(z) in used,w)
    vars = w[cols]
    weights = _vars(:price,length(moments))
    J = Symbolics.jacobian(moments,vars)
    H = Symbolics.hessian(dot(weights,moments),vars)
    emit(args...) = _compile_expr(_emit_expr(:iip,args...),:rgf)
    offset = (e.M-1)*e.nnode
    _NativeRegion(_rule(event.region),q,m,offset+1:offset+e.nnode,offset .+ cols,
                  emit(moments,w,par),emit(vec(J),w,par),emit(pack_vech(H),w,par,weights))
end

# Outside a convex target, a separating half-space bounds the Gaussian hit
# probability by 1/2. Since q > 1/2, adding a cubic distance there preserves
# the feasible set and its derivatives, while giving a search direction even
# when the Gaussian tail underflows. Measure distance in target half-widths.
function _exterior_term(rule,μ)
    shape = rule isa Interval ? rule : rule.shape
    center,h = _box(shape)
    d = (μ-center) ./ h
    if shape isa Disk
        # Avoid differentiating the Euclidean norm at the disk center.
        radius2 = sum(abs2,d)
        radius2 <= 1 && return zero(eltype(d)),zero(d)
        radius = sqrt(radius2)
        return (radius-1)^3/3, ((radius-1)^2/radius) .* d ./ h
    end
    excess = max.(abs.(d) .- 1,0.)
    sum(excess.^3)/3, sign.(d) .* excess.^2 ./ h
end

function _margin_gradient(rule,m,z)
    μ = view(z,1:m)
    _,g,B = _mass(rule,μ,unpack_P(view(z,m+1:length(z)),m))
    _,outside = _exterior_term(rule,μ)
    # Each packed off-diagonal controls two symmetric entries.
    [outside-g;pack_vech(Diagonal(B)-2B)]
end

function _native_region_eval!(out,x,r::_NativeRegion,par,which,λ=1.)
    n,m = length(r.cols),r.m
    w = Vector{Float64}(view(x,r.stage))
    z = zeros(m+_np(m))
    r.moments!(z,w,par)
    C = unpack_P(view(z,m+1:length(z)),m)
    # Reject indefinite line-search trials just as the closed-loop domain
    # guard does. A finite constant violation would have no search direction.
    if !all(isfinite,z) || !isposdef(Symmetric(C))
        return fill!(out,which === :value ? Inf : 0.)
    end
    if which === :value || which === :hit
        μ = view(z,1:m)
        hit = first(_mass(r.rule,μ,C))
        # Only round the reported probability, keeping the NLP derivatives smooth.
        out[1] = which === :hit ? clamp(hit,0.,1.) : r.q - (hit - first(_exterior_term(r.rule,μ)))
        return out
    end
    J = zeros(length(z),n)
    r.jac!(vec(J),w,par)
    g = _margin_gradient(r.rule,m,z)
    if which === :jac
        out .= J' * g
    else
        # Hessian of the weighted margin: pull back the Hessian and include the
        # curvature of the projected mean and covariance, including mixed terms.
        H = ForwardDiff.jacobian(v -> _margin_gradient(r.rule,m,v),z)
        h = zeros(_np(n))
        r.curvature!(h,w,par,g)
        out .= λ .* (pack_vech(J'*H*J) .+ h)
    end
    out
end

function _add_region_constraint(core,v,r::_NativeRegion,par)
    T = eltype(par[])
    cols = r.cols
    i,j,_ = _vech_indices(length(cols))
    # Integrate in Float64 on the host even when the other rows run on a GPU.
    parameters() = Float64.(par[])
    core, row = ExaModels.add_con(core,1;lcon=T(-Inf),ucon=zero(T))
    core, _ = ExaModels.add_eval(core,(row,),(v,),
        (out,x) -> _native_region_eval!(out,x,r,parameters(),:value);
        jac! = (out,x) -> _native_region_eval!(out,x,r,parameters(),:jac),
        hess! = (out,x,y) -> _native_region_eval!(out,x,r,parameters(),:hess,only(y)),
        jac_structure! = (I,J) -> (append!(I,ones(Int,length(cols))),append!(J,cols)),
        hess_structure! = (I,J) -> (append!(I,cols[i]),append!(J,cols[j])),
        nnzj=length(cols),nnzh=length(i),adapt=Val(true))
    core
end
