# Evaluate the midpoint constraints and nominal objective using the sparse
# maps in mean.jl. Stochastic problems extend the objective with a moment
# rollout and its adjoint, keeping the same constraint callbacks.
function oracle(e)
    T = CT._eltype(e)
    c, n, m, M = e.code, e.nnode, e.nrow, e.M
    o = c.obj
    A, a, C, d = maps(e)
    w, g = similar(a), similar(a)
    block(t) = (t-1)*n+1:t*n
    rows(t) = (t-1)*m+1:t*m
    # Hold parameters, scales and boundaries fixed for the duration of a run.
    mid(t) = CT._at(e.par[],t-0.5)
    # phi kernels include dt*running_cost. Zero only dt, retaining t_N.
    final() = Base.setindex(CT._at(e.par[],M),zero(T),1)
    function gather!(v)
        copyto!(w,a)
        mul!(w,A,v,one(T),one(T))
    end
    stencil_idx(idx,stride) = [Int(i)+(t-1)*stride for t in 1:M for i in idx]
    jr,jc = stencil_idx(c.jrow,m),stencil_idx(c.jcol,n)
    hr,hc = stencil_idx(c.hrow,n),stencil_idx(c.hcol,n)
    At = sparse(transpose(A))
    J = stencil(At,jr,jc; C)
    H = stencil(At,hr,hc)
    O = stencil(At,vcat(stencil_idx(o.l_hrow,n), M*n .+ o.phi_hrow),
                  vcat(stencil_idx(o.l_hcol,n), M*n .+ o.phi_hcol))
    chunk(v,t,k) = view(v,(t-1)*k+1:t*k)
    function res!(out,v)
        gather!(v)
        for t in 1:M
            c.res!(view(out,rows(t)),view(w,block(t)),mid(t))
        end
        out .+= d
        mul!(out,C,v,one(T),one(T))
    end
    function jac!(out,v)
        gather!(v)
        k = length(c.jrow)
        for t in 1:M
            c.jac!(chunk(J.raw,t,k),view(w,block(t)),mid(t))
        end
        J.scatter!(out)
    end
    function hess!(out,v,y)
        gather!(v)
        k = length(c.hrow)
        for t in 1:M
            c.hess!(chunk(H.raw,t,k),view(w,block(t)),view(y,rows(t)),mid(t))
        end
        H.scatter!(out)
    end
    function obj(v)
        gather!(v)
        sum(o.l_val(view(w,block(t)),mid(t)) for t in 1:M) + o.phi_val(view(w,block(M+1)),final())
    end
    function grad!(out,v)
        gather!(v)
        fill!(g,0)
        for t in 1:M
            o.l_grad!(view(g,block(t)),view(w,block(t)),mid(t))
        end
        o.phi_grad!(view(g,block(M+1)),view(w,block(M+1)),final())
        mul!(out,transpose(A),g)
    end
    function objh!(out,v)
        gather!(v)
        k = length(o.l_hrow)
        for t in 1:M
            o.l_hess!(chunk(O.raw,t,k),view(w,block(t)),mid(t))
        end
        o.phi_hess!(view(O.raw,M*k+1:M*k+length(o.phi_hrow)),view(w,block(M+1)),final())
        O.scatter!(out)
    end
    function sync!()
        if local_midpoint(e)
            d[1:e.nx] .= .-e.x0c
        else
            a[1:e.nx] .= 0.5 .* e.x0c
            d[1:e.nx] .= -1.5 .* e.x0c
        end
    end
    (;J,H,O,res! = Callback(T,res!),jac! = Callback(T,jac!),hess! = Callback(T,hess!),
        obj=Callback(T,obj),grad! = Callback(T,grad!),objh! = Callback(T,objh!),sync!)
end

# Sparse Hessian coordinates follow the same column order as pack_curvature!.
function append_triangle!(O,ids)
    for j in eachindex(ids), i in j:lastindex(ids)
        push!(O.I,ids[i])
        push!(O.J,ids[j])
    end
    O
end

function control_pattern(nominal,e,HL)
    O = (;I=copy(nominal.I),J=copy(nominal.J))
    for i in 1:e.M
        append_triangle!(O,ranges(e,i)[2])
    end
    offset = e.nvar
    for H in HL
        append_triangle!(O,offset+1:offset+size(H,1))
        offset += size(H,1)
    end
    O
end

function pack_curvature!(out,j,blocks)
    for H in blocks, col in axes(H,2), row in col:size(H,1)
        j += 1
        out[j] = H[row,col]
    end
    j
end

# All stochastic models cache a rollout at one point. The reverse pass
# also fills the local curvature blocks, so a Hessian request may need it
# even when MadNLP has only asked for the objective at this point.
function moment_callbacks(e,nominal,x0,forward!,pullback!; initial=nothing,HL=())
    T = CT._eltype(e)
    Hu = [zeros(T,e.nu,e.nu) for _ in 1:e.M]
    O = control_pattern(nominal.O,e,HL)
    last = copy(x0)
    cost = Ref(something(initial,Inf))
    gradbuf = similar(x0)
    gradient_ready = Ref(false)
    function invalidate!()
        last[1] = NaN
        gradient_ready[] = false
    end
    isnothing(initial) && invalidate!()
    function update!(v)
        if last != v
            invalidate!()
            cost[] = forward!(v,Hu)
            copyto!(last,v)
        end
        cost[]
    end
    obj(v) = nominal.obj(v)+update!(v)
    function grad!(out,v)
        isfinite(update!(v)) || return fill!(out,NaN)
        nominal.grad!(out,v)
        gradient_ready[] = false
        pullback!(out,Hu)
        gradient_ready[] = true
        out
    end
    function ensure_gradient!(v)
        isfinite(update!(v)) || return false
        gradient_ready[] || grad!(gradbuf,v)
        true
    end
    function objh!(out,v)
        ensure_gradient!(v) || return fill!(out,NaN)
        j = length(nominal.O.I)
        nominal.objh!(view(out,1:j),v)
        j = pack_curvature!(out,j,Hu)
        pack_curvature!(out,j,HL)
        out
    end
    cb = merge(nominal,(;obj=Callback(T,obj),grad! = Callback(T,grad!),objh! = Callback(T,objh!),O))
    (;cb,update!,invalidate!,ensure_gradient!)
end

function build_oracle(e,k,nominal,meta,counts,w,initial,policy=nothing)
    forward!(v,Hu) = isnothing(policy) ? refresh!(w,e,k,v) : policy_solve!(policy,w,e,k,v,Hu)
    pullback!(out,Hu) = isnothing(policy) ? workspace_gradient!(out,e,k,w,Hu) : policy_gradient!(out,e,w,policy)
    # With multiplicative noise the initial Riccati pass still needs policy iteration.
    cached = isnothing(policy) ? initial : nothing
    (;cb,update!,invalidate!,ensure_gradient!) =
        moment_callbacks(e,nominal,meta.x0,forward!,pullback!;initial=cached)

    # Return independent snapshots so later solver calls cannot mutate them.
    function evaluate(v)
        cost = update!(v)
        isfinite(cost) || return nothing  # the workspace can contain an incomplete rollout
        r = w.r
        allP = copy.(r.allP)
        P = allP[r.grid.edge]
        k.openloop && return (;cost,P,allP)
        allS = copy.(r.allS)
        k.covariance && return (;cost,P,allP,allS,policy_snapshot(w,k)...)
        (;cost,P,S=allS[r.grid.edge],allP,allS)
    end
    (;e,cb,meta,evaluate,nominal,counts,w,k,invalidate!,policy,ensure_gradient!)
end
