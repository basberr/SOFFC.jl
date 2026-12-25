# Full KKT with a bounded terminal target. The outer loop integrates the
# probability on the host. A fixed quadratic approximation in x and a linear
# price on P + Σ are all that the inner solve needs.
@kernel function _region_terms!(cost,grad,hess,@Const(x),@Const(ids),@Const(anchor),
                               @Const(linear),@Const(W))
    i = @index(Global)
    @inbounds begin
        n = length(anchor)
        z = zero(eltype(x))
        d = x[ids[i]]
        if i <= n
            d -= anchor[i]
            for j in 1:n
                z += W[i,j]*(x[ids[j]]-anchor[j])
            end
            k = (i-1)*(2n-i+2)÷2
            for j in i:n
                hess[k+j-i+1] = 2W[j,i]
            end
        end
        cost[i] = (linear[i]+z)*d
        grad[i] = linear[i]+2z
    end
end

# One lane per stage of a scalar event. Each stage has its own output
# slice. Derivatives use the same generated functions as host penalties.
@kernel function _event_terms!(cost,grad,hess,values,@Const(x),@Const(params),ρ,
                               par,width,start,value!,jac!,hess!)
    i = @index(Global)
    @inbounds begin
        t = start+i-1
        v = view(x,(t-1)*width+1:t*width)
        p = _at(par,t)
        y = view(values,:,i)
        value!(y,v,p)
        λ = params[1,i]
        a = params[2,i]
        lagged = length(y) == 2
        w = lagged ? λ/(2a) : zero(λ)
        c = lagged ? y[1]+a : y[1]
        μ = max(zero(λ),λ+ρ*c)
        term = μ == 0 ? -λ^2/(2ρ) : c*(λ+ρ*c/2)
        cost[i] = lagged ? term+w*(y[2]-a^2) : term
        weights = SVector(μ,μ > 0 ? ρ : zero(ρ),w)
        isempty(grad) || jac!(view(grad,:,i),v,weights,p)
        isempty(hess) || hess!(view(hess,:,i),v,weights,p)
    end
end

# Entries are grouped by output coordinate, including duplicates shared
# by several events. For a Hessian product include both triangular halves.
function _penalty_add(b,rows,cols=nothing)
    src = collect(eachindex(rows))
    if !isnothing(cols)
        off = findall(rows .!= cols)
        rows,cols = [rows;cols[off]],[cols;rows[off]]
        append!(src,off)
    end
    order = sortperm(rows)
    dest = unique(rows[order])
    ptr = [searchsortedfirst.(Ref(rows[order]),dest);length(rows)+1]
    ids = _to_backend(b,dest)
    offsets = _to_backend(b,ptr)
    perm = _to_backend(b,src[order])
    input = isnothing(cols) ? nothing : _to_backend(b,cols[order])
    function add!(out,vals,v=nothing)
        _penalty_add!(b)(out,vals,v,ids,offsets,perm,input;ndrange=length(dest))
        KA.synchronize(b)
        out
    end
end

@kernel function _penalty_add!(out,@Const(vals),v,@Const(ids),@Const(ptr),@Const(perm),input)
    i = @index(Global)
    @inbounds begin
        z = zero(eltype(out))
        for k in ptr[i]:ptr[i+1]-1
            z += vals[perm[k]]*(isnothing(v) ? one(z) : v[input[k]])
        end
        out[ids[i]] += z
    end
end

function _device_augmented_callbacks(cb,s,I,J,b)
    n = length(I)
    append!(I,s.hrow)
    append!(J,s.hcol)
    T = eltype(s.par[])
    alloc(dims...) = KA.allocate(b,T,dims)
    r = s.region
    (;ix,ip,iz) = s.endpoint
    ids = _to_backend(b,[ix;ip;iz])
    anchor,W,linear = alloc(length(ix)),alloc(size(r.W)...),alloc(length(ids))
    cost = alloc(length(s.ids)+length(ids))
    grad,hess = alloc(length(s.jcol)),alloc(length(s.hrow))
    add_grad! = _penalty_add(b,s.jcol)
    add_hess! = _penalty_add(b,s.hrow,s.hcol)
    params = alloc(2,length(s.ids))
    blocks = []
    i = j = k = 0
    for block in s.blocks
        m = length(block.stages)
        d,h = length(block.cols),length(block.hrow)
        push!(blocks,(;block,params=view(params,:,i+1:i+m),cost=view(cost,i+1:i+m),
            values=alloc(s.lagged ? 2 : 1,m),grad=reshape(view(grad,j+1:j+d*m),d,m),
            hess=reshape(view(hess,k+1:k+h*m),h,m)))
        i,j,k = i+m,j+d*m,k+h*m
    end
    current = Ref(false)
    last = alloc(s.nvar)
    # Update coefficients once per outer iteration, including any scaling
    # of the two packed covariance vectors in the NLP.
    function sync!()
        B = _region_weight(r)
        v = pack_vech(2B-Diagonal(B))
        par = s.par[]
        copyto!(linear,T.([r.g;[v;v].*par[end-2length(v)+1:end]]))
        copyto!(anchor,T.(r.anchor))
        copyto!(W,T.(r.W))
        isempty(s.ids) || copyto!(params,T.(permutedims([s.λ[s.ids] s.anchor[s.ids]])))
        current[] = false
    end
    s.sync_device[] = sync!
    sync!()
    function evaluate!(x)
        current[] && mapreduce(==, &, x, last; init=true) && return
        for q in blocks
            a = q.block
            _event_terms!(b)(q.cost,q.grad,q.hess,q.values,x,q.params,T(s.ρ[]),s.par[],
                s.width,first(a.stages),a.value!,a.jac!,a.hess!;ndrange=length(a.stages))
        end
        _region_terms!(b)(view(cost,i+1:length(cost)),view(grad,j+1:length(grad)),
            view(hess,k+1:length(hess)),x,ids,anchor,linear,W;ndrange=length(ids))
        copyto!(last,x)
        current[] = true
    end
    function obj(x)
        val = cb.obj(x)
        isfinite(val) || return val
        evaluate!(x)
        val+sum(cost)
    end
    function obj_hess(out,x)
        cb.obj_hess(view(out,1:n),x)
        evaluate!(x)
        copyto!(view(out,n+1:length(out)),hess)
        KA.synchronize(b)
        out
    end
    merge(cb,(;obj,obj_hess,
        grad=(out,x)->(cb.grad(out,x);evaluate!(x);add_grad!(out,grad)),
        hvp=(out,x,v)->(cb.hvp(out,x,v);evaluate!(x);add_hess!(out,hess,v))))
end
