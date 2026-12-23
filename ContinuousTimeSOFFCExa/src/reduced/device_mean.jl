# The same affine maps as on CPU give w = A*v + a, the residual
# correction C*v + d, and the gradient A'*g. Store each by output row
# so neighbouring intervals never need to write the same element.
@kernel function _affine!(out,@Const(x),@Const(ptr),@Const(col),@Const(val),offset,add)
    i = @index(Global)
    @inbounds begin
        r = isnothing(offset) ? zero(eltype(out)) : offset[i]
        for j in ptr[i]:ptr[i+1]-1
            r += val[j]*x[col[j]]
        end
        out[i] = add ? out[i]+r : r
    end
end

@kernel function _product!(out,@Const(x),@Const(ptr),@Const(col),@Const(raw),@Const(src),@Const(weight))
    i = @index(Global)
    r = zero(eltype(out))
    @inbounds for j in ptr[i]:ptr[i+1]-1
        r += weight[j]*raw[src[j]]*x[col[j]]
    end
    @inbounds out[i] = r
end

@kernel function _scatter!(out,@Const(raw),@Const(src),@Const(weight))
    i = @index(Global)
    @inbounds out[i] = weight[i]*raw[src[i]]
end

# Generated functions see midpoint time on each interval. The extra
# block is the true endpoint, with dt=0 to suppress the running cost.
@kernel function _stage_values!(out,@Const(w),running,terminal,par,n,M)
    i = @index(Global)
    @inbounds begin
        v = view(w,(i-1)*n+1:i*n)
        if i <= M
            out[i] = running(v,CT._at(par,i-one(eltype(w))/2))
        else
            out[i] = terminal(v,Base.setindex(CT._at(par,M),zero(eltype(w)),1))
        end
    end
end

@kernel function _stage_rows!(out,@Const(w),y,running,terminal,par,n,m,M,k,q)
    i = @index(Global)
    @inbounds begin
        v = view(w,(i-1)*n+1:i*n)
        if !isnothing(terminal) && i > M
            terminal(view(out,M*k+1:M*k+q),v,Base.setindex(CT._at(par,M),zero(eltype(w)),1))
        else
            z = view(out,(i-1)*k+1:i*k)
            p = CT._at(par,i-one(eltype(w))/2)
            if isnothing(y)
                running(z,v,p)
            else
                running(z,v,view(y,(i-1)*m+1:i*m),p)
            end
        end
    end
end

function device_oracle(e,A,At,a,C,d,J,H,O,sync_host!)
    b,T = e.backend,CT._eltype(e)
    c,n,m,M = e.code,e.nnode,e.nrow,e.M
    o = c.obj
    upload(x) = CT._to_backend(b,x)
    rows(B) = (upload(B.colptr),upload(B.rowval),upload(B.nzval))
    gather,correct,pullback = rows(At),rows(sparse(transpose(C))),rows(A)
    a_dev,d_dev = upload(a),upload(d)
    w,g,values = similar(a_dev),similar(a_dev),similar(a_dev,M+1)
    function sync!()
        sync_host!()
        copyto!(a_dev,a)
        copyto!(d_dev,d)
    end
    function device_stencil(s)
        raw,src,weight = upload(s.raw),upload(s.src),upload(s.weight)
        function scatter!(out)
            isempty(src) || _scatter!(b)(out,raw,src,weight;ndrange=length(src))
            out
        end
        (;s.I,s.J,s.pattern!,raw,scatter!)
    end
    jac,hess,cost = map(device_stencil,(J,H,O))
    # ExaModels can otherwise copy the derivative to the host for products.
    # Group the same stencil by output row, preserving repeated coordinates.
    function product(s,raw,nrow;transposed=false,symmetric=false)
        row,col = transposed ? (s.J,s.I) : (s.I,s.J)
        src,weight = s.src,s.weight
        if symmetric
            off = findall(row .!= col)
            row,col = vcat(row,col[off]),vcat(col,row[off])
            src,weight = vcat(src,src[off]),vcat(weight,weight[off])
        end
        order = sortperm(row)
        ptr = upload(searchsortedfirst.(Ref(row[order]),1:nrow+1))
        cols,idx,weights = upload(col[order]),upload(src[order]),upload(weight[order])
        function apply!(out,x)
            _product!(b)(out,x,ptr,cols,raw,idx,weights;ndrange=nrow)
            out
        end
    end
    Jv! = product(J,jac.raw,e.ncon)
    Jtv! = product(J,jac.raw,e.nvar;transposed=true)
    Hv! = product(H,hess.raw,e.nvar;symmetric=true)
    Ov! = product(O,cost.raw,e.nvar;symmetric=true)
    gather!(v) = _affine!(b)(w,v,gather...,a_dev,false;ndrange=length(w))
    function stages!(out,v,f,k;terminal=nothing,q=0,y=nothing)
        gather!(v)
        _stage_rows!(b)(out,w,y,f,terminal,e.par[],n,m,M,k,q;ndrange=M+!isnothing(terminal))
    end
    function res!(out,v)
        stages!(out,v,c.res!,m)
        _affine!(b)(out,v,correct...,d_dev,true;ndrange=length(out))
        out
    end
    jacobian!(v) = stages!(jac.raw,v,c.jac!,length(c.jrow))
    constraints!(v,y) = stages!(hess.raw,v,c.hess!,length(c.hrow);y)
    objective!(v) = stages!(cost.raw,v,o.l_hess!,length(o.l_hrow);
                            terminal=o.phi_hess!,q=length(o.phi_hrow))
    jvp!(out,v,x) = (jacobian!(v); Jv!(out,x))
    vjp!(out,v,x) = (jacobian!(v); Jtv!(out,x))
    hvp!(out,v,y,x) = (constraints!(v,y); Hv!(out,x))
    objhvp!(out,v,x) = (objective!(v); Ov!(out,x))
    function jac!(out,v)
        jacobian!(v)
        jac.scatter!(out)
    end
    function hess!(out,v,y)
        constraints!(v,y)
        hess.scatter!(out)
    end
    function obj(v)
        gather!(v)
        _stage_values!(b)(values,w,o.l_val,o.phi_val,e.par[],n,M;ndrange=M+1)
        sum(values)
    end
    function grad!(out,v)
        fill!(g,zero(T))
        stages!(g,v,o.l_grad!,n;terminal=o.phi_grad!,q=n)
        _affine!(b)(out,g,pullback...,nothing,false;ndrange=length(out))
        out
    end
    function objh!(out,v)
        objective!(v)
        cost.scatter!(out)
    end
    (;J=jac,H=hess,O=cost,res! = Callback(T,res!),jac! = Callback(T,jac!),
        hess! = Callback(T,hess!),obj=Callback(T,obj),grad! = Callback(T,grad!),
        objh! = Callback(T,objh!),jvp!,vjp!,hvp!,objhvp!,sync!)
end
