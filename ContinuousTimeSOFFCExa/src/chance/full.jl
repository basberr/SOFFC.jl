# Compile full KKT chance events and register them as constraints or objective
# penalties.

# One scalar event, evaluated at successive full-KKT stages or only at T.
# Only initial events that depend on the duration need an NLP row.
struct _EventBlock
    stages::UnitRange{Int}
    value!::Function
    jac!::Function
    hess!::Function
    cols::Vector{Int}
    hrow::Vector{Int}
    hcol::Vector{Int}
end

function _event_block(e,stages,c,w,par,native,split)
    # Restrict the Hessian to variables used by the event.
    used = Set(Symbolics.get_variables(c))
    cols = findall(z -> Symbolics.value(z) in used,w)
    vars = w[cols]
    y = _vars(:weight,3)
    # Native rows use c. Coupled penalties differentiate A(c). Lagged
    # penalties differentiate A(g+d₀)+wᵥ d² with d₀ and wᵥ held constant.
    values = isnothing(split) ? [c] : split
    f = first(values)
    df = Symbolics.gradient(f,vars)
    H = y[1] .* Symbolics.sparsehessian(f,vars)
    if !native
        H = H + y[2] .* (df * transpose(df))
        df = y[1] .* df
    end
    if !isnothing(split)
        H = H + y[3] .* Symbolics.sparsehessian(last(values),vars)
        df = df + y[3] .* Symbolics.gradient(last(values),vars)
    end
    I,J,V = _lower_nz(sparse(H))
    cg = isnothing(e.backend) ? :rgf : :eval
    emit(args...) = _compile_expr(_emit_expr(:iip,args...),cg,_eltype(e))
    jac! = native ? emit(df,w,par) : emit(df,w,y,par)
    _EventBlock(stages,emit(values,w,par),jac!,emit(V,w,y,par),cols,cols[I],cols[J])
end

function _full_chance(e,native,tol;chance_path,chance_terminal,path_probability,
                      terminal_probability,variance_floor,penalty,lagged=false,region=nothing)
    d = e.prob.data
    np,n = e.npx,e.nx
    w,par = _vars(:w,e.nnode),_vars(:par,length(e.par[]))
    x = w[e.code.ox .+ (1:n)]
    p = isnothing(d.params) ? nothing : NamedTuple{keys(d.params)}(Tuple(par[3:2+_npar(d)]))
    # Restore physical units before taking directional variances.
    P = w[e.code.oP .+ (1:np)] .* par[end-2np+1:end-np]
    Σ = w[e.code.oS .+ (1:np)] .* par[end-np+1:end]
    V = unpack_P(P+Σ,n)
    blocks = _EventBlock[]
    ids,jrow,jcol,hrow,hcol = Int[],Int[],Int[],Int[],Int[]
    initial = Float64[]
    tf = e.oclk == 0 ? nothing : w[e.code.otf+1]
    t = isnothing(tf) ? par[2] : par[2]*tf
    p = _with_tf(d,p,tf)
    function add_block!(g,b,κ,stages)
        # Trial covariances can be indefinite during line search.
        variance = ifelse(b < 0,0.,b) + variance_floor
        c = g + κ*sqrt(variance)
        split = lagged ? [g,κ^2*variance] : nothing
        block = _event_block(e,stages,c,w,par,native,split)
        push!(blocks,block)
        for i in stages
            push!(initial,0.)
            push!(ids,length(initial))
            offset = (i-1)*e.nnode
            append!(jrow,fill(length(ids),length(block.cols)))
            append!(jcol,offset .+ block.cols)
            append!(hrow,offset .+ block.hrow)
            append!(hcol,offset .+ block.hcol)
        end
    end
    component = 0
    _foreach_chance_event(e.prob,x,t,p,chance_path,chance_terminal,
                           path_probability,terminal_probability) do g,a,κ,nodes
        if first(nodes) == 1
            component += 1
            if _initial_clock(g,a,par[2],tf)
                # Attach the initial event to the first stage's clock.
                fixed = Dict([x;par[2]] .=> [e.x0c;0.])
                g0 = Symbolics.substitute(g,fixed)
                a0 = [Symbolics.substitute(y,fixed) for y in a]
                add_block!(g0,dot(a0,d.P0*a0),κ,1:1)
            else
                z = zeros(e.nnode)
                z[e.code.ox .+ (1:n)] .= e.x0c
                z[e.code.oP .+ (1:np)] .= e.p0c
                isnothing(tf) || (z[e.code.otf+1] = d.T)
                b = dot(a,V*a)
                c = g + κ*sqrt(ifelse(b < 0,0.,b) + variance_floor)
                margin = _compile_expr(_emit_expr(:scalar,c,w,par),:rgf)(z,_at(e.par[],0))
                _check_initial_margin(margin,tol,component,path_probability)
                push!(initial,margin)
            end
        end
        add_block!(g,dot(a,V*a),κ,max(1,first(nodes)-1):e.M)
    end
    endpoint = if native && !isnothing(region)
        push!(initial,0.)
        push!(ids,length(initial))
        _native_region(e,region,terminal_probability,variance_floor,x,something(tf,d.T),p,V,w,par)
    elseif !isnothing(region)
        o = (e.M-1)*e.nnode
        ix = (o+e.code.ox) .+ (1:n)
        ip = (o+e.code.oP) .+ (1:np)
        iz = (o+e.code.oS) .+ (1:np)
        isnothing(tf) || (ix = [ix;o+e.code.otf+1])
        append!(jcol,ix,ip,iz)
        for (k,j) in enumerate(ix), i in view(ix,k:length(ix))
            push!(hrow,i)
            push!(hcol,j)
        end
        (;ix,ip,iz)
    end
    s = _chance_state(length(initial),variance_floor,penalty,lagged,region)
    copyto!(s.c,initial)
    (;s...,native,blocks,ids,jrow,jcol,hrow,hcol,endpoint,par=e.par,width=e.nnode,nvar=e.nvar,
      sync_device=Ref{Function}(Returns(nothing)),
      backend=native ? e.backend : nothing,values=zeros((lagged ? 2 : 1)*length(ids)),jac=zeros(length(jcol)))
end

@inline function _event_lane!(out,x,y,f,par,width,first_stage,nz,i)
    t = first_stage+i-1
    @inbounds begin
        v = view(x,(t-1)*width+1:t*width)
        r = view(out,(i-1)*nz+1:i*nz)
        if isnothing(y)
            f(r,v,_at(par,t))
        else
            f(r,v,view(y,i:i),_at(par,t))
        end
    end
    nothing
end

@kernel function _event_kernel!(out,@Const(x),y,f,par,width,start,nz)
    i = @index(Global)
    _event_lane!(out,x,y,f,par,width,start,nz,i)
end

function _event_eval!(out,x,s,which,y=nothing)
    start = row = 0
    for b in s.blocks
        m = length(b.stages)
        f = getfield(b,which)
        nz = which === :value! ? (s.lagged ? 2 : 1) : which === :jac! ? length(b.cols) : length(b.hrow)
        vals = view(out,start+1:start+m*nz)
        weights = isnothing(y) ? nothing : view(y,row+1:row+m)
        if isnothing(s.backend)
            for i in 1:m
                _event_lane!(vals,x,weights,f,s.par[],s.width,first(b.stages),nz,i)
            end
        elseif nz > 0
            _event_kernel!(s.backend)(vals,x,weights,f,s.par[],s.width,first(b.stages),nz;ndrange=m)
        end
        start += m*nz
        row += m
    end
    isnothing(s.backend) || KA.synchronize(s.backend)
    out
end

function _add_chance_constraints(core,v,s,host_eval)
    bounded = s.endpoint isa _NativeRegion
    n = length(s.ids) - bounded
    n == 0 && return _add_region_constraint(core,v,s.endpoint,s.par)
    T = eltype(s.par[])
    core, rows = ExaModels.add_con(core,n;lcon=T(-Inf),ucon=zero(T))
    core, _ = ExaModels.add_eval(core,(rows,),(v,),
        (out,x) -> _event_eval!(out,x,s,:value!);
        jac! = (out,x) -> _event_eval!(out,x,s,:jac!),
        hess! = (out,x,y) -> _event_eval!(out,x,s,:hess!,y),
        jac_structure! = (I,J) -> (append!(I,s.jrow),append!(J,s.jcol)),
        hess_structure! = (I,J) -> (append!(I,s.hrow),append!(J,s.hcol)),
        nnzj=length(s.jrow),nnzh=length(s.hrow),adapt=Val(host_eval))
    bounded ? _add_region_constraint(core,v,s.endpoint,s.par) : core
end

# For sweeps the moment equations must remain the only constraints reading
# P and Σ. Use the same margins in the objective and keep the original J.
function _full_penalty!(s,x)
    # The outer loop may call a freshly compiled device function on the host.
    Base.invokelatest(_event_eval!,s.values,x,s,:value!)
    cost = 0.
    for (j,i) in enumerate(s.ids)
        if s.lagged
            term = _lagged_step!(s,i,s.values[2j-1],sqrt(s.values[2j]))
        else
            _,term = _chance_step!(s,i,s.values[j])
        end
        cost += term
    end
    if !isnothing(s.region)
        (;ix,ip,iz) = s.endpoint
        np = length(ip)
        par = s.par[]
        V = x[ip].*par[end-2np+1:end-np] + x[iz].*par[end-np+1:end]
        cost += _region_cost!(s.region,view(x,ix),unpack_P(V,size(s.region.V,1)))
    end
    s.outer_cost[] = cost
end

# Packed off-diagonals contribute twice. Apply the physical scales of P and Σ.
function _region_covariance_gradient(s)
    B = _region_weight(s.region)
    v = pack_vech(2B-Diagonal(B))
    [v;v] .* s.par[][end-2length(v)+1:end]
end

function _penalty_derivative!(out,s,x,hessian)
    _full_penalty!(s,x)
    row = offset = 0
    for b in s.blocks
        nz = hessian ? length(b.hrow) : length(b.cols)
        f! = hessian ? b.hess! : b.jac!
        for t in b.stages
            row += 1
            i = s.ids[row]
            μ = s.μ[i]
            weights = SVector(μ,μ > 0 ? s.ρ[] : 0.,s.lagged ? s.λ[i]/(2s.anchor[i]) : 0.)
            f!(view(out,offset+1:offset+nz),view(x,(t-1)*s.width+1:t*s.width),
                    weights,_at(s.par[],t))
            offset += nz
        end
    end
    if !isnothing(s.region)
        W = s.region.W
        if hessian
            out[offset+1:end] .= 2 .* pack_vech(W)
        else
            out[offset+1:end] .= [_region_gradient(s.region); _region_covariance_gradient(s)]
        end
    end
    out
end

function _augmented_callbacks(cb,s,I,J)
    n = length(I)
    append!(I,s.hrow)
    append!(J,s.hcol)
    scratch = zeros(length(s.hrow))
    function obj(x)
        val = cb.obj(x)
        isfinite(val) ? typeof(val)(val + _full_penalty!(s,x)) : val
    end
    function grad(g,x)
        cb.grad(g,x)
        _penalty_derivative!(s.jac,s,x,false)
        for k in eachindex(s.jac)
            g[s.jcol[k]] += s.jac[k]
        end
        g
    end
    function obj_hess(out,x)
        cb.obj_hess(view(out,1:n),x)
        _penalty_derivative!(view(out,n+1:length(out)),s,x,true)
        out
    end
    function hvp(out,x,v)
        cb.hvp(out,x,v)
        _penalty_derivative!(scratch,s,x,true)
        for k in eachindex(scratch)
            i,j = s.hrow[k],s.hcol[k]
            out[i] += scratch[k]*v[j]
            i == j || (out[j] += scratch[k]*v[i])
        end
        out
    end
    merge(cb,(;obj,grad,obj_hess,hvp))
end

include("device_penalty.jl")
