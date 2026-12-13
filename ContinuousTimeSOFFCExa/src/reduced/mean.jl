# Sparse pullback of the existing deterministic engine to midpoint states.
# The final temporary block reads the true endpoint for the terminal cost.
# A free clock makes h*xdot bilinear. Average endpoints in that case
# so the midpoint pullback remains linear even with a descriptor lift.
local_midpoint(e) = e.code.nxd == e.nx && e.oclk == 0
clock(e,i) = i == 0 ? e.oclk+1 : (i-1)*e.nnode+e.code.otf+1

function maps(e)
    c, n, m = e.code, e.nnode, e.nrow
    lifted = local_midpoint(e)
    a, d = zeros((e.M+1)*n), zeros(e.ncon)
    A, C = (Int[],Int[],Float64[]), (Int[],Int[],Float64[])
    entry!(T,i,j,w) = (push!(T[1],i); push!(T[2],j); push!(T[3],w))
    for t in 1:e.M, i in 1:n
        j, r = (t-1)*n+i, (t-1)*m+i
        if i > e.nx
            entry!(A,j,j,1)
            continue
        end
        # With a drift lift, x_mid = x_right - h*xdot/2 on the dynamics
        # manifold. This keeps nonlinear terms local to one stage.
        if lifted
            entry!(A,j,j,1)
            entry!(A,j,j+c.oxd,-e.dtau/2)
            entry!(C,r,j+c.oxd,e.dtau/2)
            if t == 1
                d[r] = -e.x0c[i]
            else
                entry!(C,r,j-n,-1)
            end
        else
            # The generated residual already contains x_mid. Add
            # x_right - x_left - x_mid to get the midpoint defect.
            entry!(A,j,j,0.5)
            entry!(C,r,j,0.5)
            if t == 1
                a[j], d[r] = 0.5 * e.x0c[i], -1.5 * e.x0c[i]
            else
                entry!(A,j,j-n,0.5)
                entry!(C,r,j-n,-1.5)
            end
        end
    end
    if e.oclk != 0
        # The local kernel contributes tf_i in the last collocation row.
        for t in 1:e.M
            entry!(C,(t-1)*m+c.nPS,clock(e,t-1),-1)
        end
    end
    for i in 1:n
        entry!(A,e.M*n+i,(e.M-1)*n+i,1)
    end
    sparse(A...,length(a),e.nvar), a, sparse(C...,e.ncon,e.nvar), d
end

# Compile the sparse chain rule once. ExaModels accepts repeated coordinates.
# A local off-diagonal Hessian entry represents both symmetric positions.
function stencil(At, rows, cols; C=nothing)
    I, J, src, weight = Int[], Int[], Int[], Float64[]
    function emit(i,j,k,w)
        push!(I,i); push!(J,j); push!(src,k); push!(weight,w)
    end
    for k in eachindex(rows)
        r, s = rows[k], cols[k]
        for q in nzrange(At,s)
            j, a = At.rowval[q], At.nzval[q]
            if C !== nothing
                emit(r,j,k,a)
            else
                for p in nzrange(At,r)
                    i = At.rowval[p]
                    r == s && i < j && continue
                    emit(max(i,j),min(i,j),k,a*At.nzval[p]*(i == j && r != s ? 2 : 1))
                end
            end
        end
    end
    if C !== nothing
        for (i,j,w) in zip(findnz(C)...)
            emit(i,j,length(rows)+1,w)
        end
    end
    raw = ones(length(rows)+1)
    function scatter!(out)
        @inbounds for k in eachindex(src)
            out[k] = weight[k]*raw[src[k]]
        end
        out
    end
    (; I, J, raw, scatter!, pattern! = (i,j) -> (append!(i,I); append!(j,J)))
end

function oracle(e)
    c, n, m, M = e.code, e.nnode, e.nrow, e.M
    o = c.obj
    A, a, C, d = maps(e)
    w, g = similar(a), similar(a)
    block(t) = (t-1)*n+1:t*n
    rows(t) = (t-1)*m+1:t*m
    # Hold parameters, scales and boundaries fixed for the duration of a run.
    mid(t) = CT._at(e.par[],t-0.5)
    # phi kernels include dt*running_cost. Zero only dt, retaining t_N.
    final() = Base.setindex(CT._at(e.par[],M),0.0,1)
    function gather!(v)
        copyto!(w,a)
        mul!(w,A,v,1.0,1.0)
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
        mul!(out,C,v,1.0,1.0)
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
    # Erase each generated function type before nesting these callbacks in
    # the stochastic oracle and the SR1 solver. Otherwise Julia specializes
    # every enclosing closure and NamedTuple merge on the full plant trace.
    (;J,H,O,res! = Callback(res!),jac! = Callback(jac!),hess! = Callback(hess!),
        obj=Callback(obj),grad! = Callback(grad!),objh! = Callback(objh!),sync!)
end

# Keep the generated plant types out of the MadNLP specialization. Like
# _cpu_callbacks, dispatch once per vector operation and reuse view descriptors.
struct Callback
    f::Function
    slots::NTuple{3,Base.RefValue{CT._OracleView{Float64}}}
    value::Base.RefValue{Float64}
end
Callback(f::Callback) = f
Callback(f) = Callback(f,ntuple(_->Ref{CT._OracleView{Float64}}(),3),Ref(0.))
function invoke_callback!(f::F,o,x,y) where F
    if y === nothing
        f(CT._cpu_unwrap(o),CT._cpu_unwrap(x))
    else
        f(CT._cpu_unwrap(o),CT._cpu_unwrap(x),CT._cpu_unwrap(y))
    end
    nothing
end
function (cb::Callback)(o,x,y=nothing)
    a,b,c = cb.slots
    invoke_callback!(cb.f,CT._cpu_arg(a,o),CT._cpu_arg(b,x),CT._cpu_arg(c,y))
    o
end
function value!(f::F,v,x) where F
    v[] = f(CT._cpu_unwrap(x))
    nothing
end
function (cb::Callback)(x)
    value!(cb.f,cb.value,CT._cpu_arg(cb.slots[2],x))
    cb.value[]
end

function model(e, cb, meta)
    core = Exa.ExaCore(Float64; concrete=Val(true))
    nv = length(meta.x0)
    core, v = Exa.add_var(core,nv; start=meta.x0,lvar=meta.lvar,uvar=meta.uvar)
    core, r = Exa.add_con(core,e.ncon; lcon=0.0,ucon=0.0)
    core, _ = Exa.add_eval(core,(r,),(v,),Callback(cb.res!); (jac!)=Callback(cb.jac!),
        (jac_structure!)=cb.J.pattern!, (hess!)=Callback(cb.hess!), (hess_structure!)=cb.H.pattern!,
        nnzj=length(cb.J.I),nnzh=length(cb.H.I))
    cost = Exa.ScalarNonlinearOracle(; nvar=nv, f=Callback(cb.obj), (grad!)=Callback(cb.grad!),
        (hess!)=Callback(cb.objh!), nnzh=length(cb.O.I), hess_rows=cb.O.I, hess_cols=cb.O.J)
    Exa.ExaModel(Exa.objective(core,cost))
end
