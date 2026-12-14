function regulator_sample!(S,f,U,r,j,remaining)
    remaining == r.dt[j] && return copyto!(S,r.allS[j])
    c = r.nodes[j].c
    refresh_flow!(f,remaining,c.Ac',c.L,c.Qc)
    step!(S,U,f,r.allS[j+1])
end

# Public sign: u = ubar - K*xhat. Start from the Riccati solution at the
# physical midpoint, including a half flow for odd subdivision counts.
function riccati_gains(w,k;noise=k.noise)
    r = w.r
    maps = noise ? cov_stage(first(r.nodes).c,k).maps : nothing
    noise && adjoints!(w)
    m,n = size(r.nodes[1].c.B')
    L = zeros(m,n,length(r.grid.edge)-1)
    f,U,S = flow_storage(n),lu_storage(n),zeros(n,n)
    for i in axes(L,3)
        a,b = r.grid.edge[i],r.grid.edge[i+1]
        mid = (a+b)÷2
        c = r.nodes[mid].c
        regulator_sample!(S,f,U,r,mid,isodd(a+b) ? r.dt[mid]/2 : r.dt[mid])
        rhs = c.B'*S+c.N'
        R = c.R
        if noise
            # Freeze the process-noise price at the additive-noise adjoint.
            # Factor Sigma out of the continuous gain stationarity equation.
            noise_maps!(maps,k,c,r.z[i],first(w.chunk))
            W = w.lp[mid]
            R = copy(c.R)
            for (gx,gu) in zip(maps.gx,maps.gu)
                t = gu'*W
                mul!(R,t,gu,1.,1.)
                mul!(rhs,t,gx,1.,1.)
            end
        end
        L[:,:,i] = R \ rhs
    end
    L
end

# The regulator cost can be nearly stationary while the estimate covariance
# has a fast transient. Resolve its closed-loop modes on the initial policy.
function refine_covariance_grid!(counts,w,k,h,L_guess,L_lb,L_ub)
    r = w.r
    L = isnothing(L_guess) ? riccati_gains(w,k) : L_guess
    for i in eachindex(counts)
        c = r.nodes[r.grid.edge[i]].c
        K = clamp.(view(L,:,:,i),something(L_lb,-Inf),something(L_ub,Inf))
        rate = maximum(abs,eigvals!(c.A-c.B*K))
        counts[i] = max(counts[i],ceil(Int,min(32,h*rate)))
    end
end

# Lyapunov is the same Hamiltonian graph with a zero quadratic coefficient.
# Its Padé step preserves a constant-coefficient equilibrium exactly. The
# two stage contributions to the innovation also capture rotation of the
# observed directions when the initial estimate is rank deficient.
function estimate_step(F,Y,B,h)
    n = size(Y,1)
    f,U = flow_storage(n),lu_storage(n)
    refresh_flow!(f,h,F,zeros(n,n),B)
    Ynext = step!(similar(Y),U,f,Y)
    (;U,f,Y,Ynext)
end

# Allocate the rollout and predictor tapes once. Each interval owns its
# frozen coefficients. Only states, flows and factors vary by substep.
function cov_stage(c,k)
    n,m = size(c.B)
    nw = size(c.G,2)
    maps = k.noise ? (;gx=[zeros(n,n) for _ in 1:nw],
        gu=[zeros(n,m) for _ in 1:nw],hx=[similar(c.C) for _ in axes(c.H,2)],
        closed=[zeros(n,n) for _ in 1:nw],offset=8+Int(k.cross)) : nothing
    (;F=zeros(n,n),QK=zeros(n,n),K=zeros(m,n),maps)
end

function noise_maps!(maps,k,c,z,work)
    z[end-length(c.G)+1:end] .= vec(c.G)
    fill!(work.raw,0.)
    k.values!(view(work.raw,k.idx),z)
    i = maps.offset
    for blocks in (maps.gx,maps.gu,maps.hx), D in blocks
        i += 1
        copyto!(D,work.blocks[i])
        blocks === maps.hx || ldiv!(c.fac,D)
    end
    nothing
end

function refresh_cov_stage!(stage,c,K,k,z,work)
    copyto!(stage.K,K)
    mul!(copyto!(stage.F,c.A),c.B,K,-1.,1.)
    mul!(work.BT,c.R,K)
    mul!(copyto!(stage.QK,c.Q),K',work.BT,1.,1.)
    if k.cross
        mul!(stage.QK,c.N,K,-1.,1.)
        mul!(stage.QK,K',c.N',-1.,1.)
    end
    maps = stage.maps
    if !isnothing(maps)
        noise_maps!(maps,k,c,z,work)
        for j in eachindex(maps.gx)
            mul!(copyto!(maps.closed[j],maps.gx[j]),maps.gu[j],K,-1.,1.)
        end
    end
end

function cov_storage(c,P,S,X,Y,h,Pnext,Ynext)
    n = size(P,1)
    est = (;U=lu_storage(n),f=flow_storage(n),Y=S,Ynext)
    (;P,X,Y,h,wc=similar(c.WC),D=similar(P),f=flow_storage(n),U=lu_storage(n),
        Pnext,Z=similar(P),est)
end

function cov_pair(c,stage,P,S,h,Pnext,Snext)
    pred = isnothing(stage.maps) ? nothing :
        cov_storage(c,P,S,P,S,h/2,similar(P),similar(S))
    X,Y = isnothing(pred) ? (P,S) : (pred.Pnext,pred.est.Ynext)
    step = cov_storage(c,P,S,X,Y,h,Pnext,Snext)
    (;pred,step)
end

function cov_workspace(c)
    n,m = size(c.B)
    ny = size(c.C,1)
    (;zero=zeros(n,n),noise=zeros(n,n),obs=zeros(ny,ny),sensor=zeros(ny,n),
      gain=zeros(m,m),gain_tmp=zeros(n,m),
      scratch=[zeros(n,n) for _ in 1:12],bars=[zeros(n,n) for _ in 1:8])
end

# Test a scratch copy with a roundoff allowance. Reject unusable trial
# points in the line search without clipping or changing the adjoint.
function valid_covariance!(buffer,X)
    scale = maximum(abs,X)
    isfinite(scale) || return false
    copyto!(buffer,X)
    for i in axes(buffer,1)
        buffer[i,i] += 64eps(Float64)*size(X,1)*max(1.,scale)
    end
    _,info = LinearAlgebra.LAPACK.potrf!('U',buffer)
    iszero(info)
end

function cov_step!(t,c,stage,ws)
    (;P,X,Y,h,wc,D,f,U,Z,est) = t
    maps = stage.maps
    G2,H2 = ws.noise,ws.obs
    T,B = ws.scratch
    copyto!(G2,c.V)
    copyto!(wc,c.WC)
    if !isnothing(maps)
        for (A,Bc) in zip(maps.gx,maps.closed)
            mul!(G2,mul!(T,A,X),A',1.,1.)
            mul!(G2,mul!(T,Bc,Y),Bc',1.,1.)
        end
        mul!(H2,c.H,c.H')
        T .= X .+ Y
        for H in maps.hx
            mul!(H2,mul!(ws.sensor,H,T),H',1.,1.)
        end
        fac = cholesky!(Symmetric(H2);check=false)
        issuccess(fac) || return false
        ldiv!(fac,copyto!(wc,c.C))
    end
    sym!(mul!(D,c.C',wc))
    refresh_flow!(f,h,c.A,D,G2)
    step!(t.Pnext,U,f,P)
    valid_covariance!(T,t.Pnext) || return false
    Z .= (P .+ t.Pnext)./2
    mul!(B,mul!(T,Z,D),Z)
    refresh_flow!(est.f,h,stage.F,ws.zero,B)
    step!(est.Ynext,est.U,est.f,est.Y)
    valid_covariance!(T,est.Ynext)
end

# Add alpha * kron(Y,R) directly into the gain block. All noise
# channels sharing Y are combined in the small control matrix first.
function gain_block!(H,Y,R,alpha)
    m = size(R,1)
    @inbounds for j in axes(Y,2), b in axes(R,2), i in axes(Y,1)
        y = alpha*Y[i,j]
        for a in axes(R,1)
            H[(i-1)*m+a,(j-1)*m+b] += y*R[a,b]
        end
    end
    H
end

# Reverse one frozen step into separate state and noise-evaluation adjoints.
function cov_reverse!(work,c,K,maps,step,barP,barS,dK,HK,ws,offset)
    (;P,X,Y,h,wc,D,f,U,Z,est) = step
    b = work.blocks
    A,B,G,C,H = b[2],b[3],b[4],b[5],b[6]
    dP,dS,dX,dY = ntuple(i->ws.bars[offset+i],4)
    dF,dB,dZ,dD,dG2,T,V = ws.scratch
    congruence!(dS,est.U,barS)
    graph_add!(work,fill!(dF,0.),fill!(T,0.),fill!(dB,0.),est.f,est.Y,dS,h)
    sym!(dB)
    A .+= dF
    mul!(B,dF,K',-1.,1.)
    mul!(dK,c.B',dF,-1.,1.)
    mul!(T,mul!(V,dB,Z),D)
    dZ .= (T .+ T')./2
    T .= barP .+ dZ
    congruence!(dP,U,T)
    mul!(dD,mul!(T,Z,dB),Z)
    graph_add!(work,A,dD,fill!(dG2,0.),f,P,dP,h)
    sym!(dG2)
    work.adj[3] .+= dG2
    sym!(dD)
    mul!(ws.sensor,wc,dD)
    dH2 = mul!(ws.obs,ws.sensor,wc',-1.,0.)
    mul!(H,dH2,c.H,2.,1.)
    mul!(G,dG2,c.G,2.,1.)
    C .+= 2 .* ws.sensor
    fill!(dX,0.)
    fill!(dY,0.)
    if !isnothing(maps)
        o = maps.offset
        nw = length(maps.gx)
        fill!(ws.gain,0.)
        for j in 1:nw
            gx,gu,gc = maps.gx[j],maps.gu[j],maps.closed[j]
            mul!(T,dG2,gx)
            mul!(dX,gx',T,1.,1.)
            mul!(b[o+j],T,X,2.,1.)
            mul!(T,dG2,gc)
            mul!(dY,gc',T,1.,1.)
            mul!(V,T,Y,2.,0.)
            mul!(dK,gu',V,-1.,1.)
            mul!(ws.gain,gu',mul!(ws.gain_tmp,dG2,gu),1.,1.)
            b[o+j] .+= V
            mul!(b[o+nw+j],V,K',-1.,1.)
        end
        gain_block!(HK,Y,ws.gain,2.)
        V .= X .+ Y
        for (j,hx) in enumerate(maps.hx)
            mul!(ws.sensor,dH2,hx)
            mul!(T,hx',ws.sensor)
            dX .+= T
            dY .+= T
            mul!(b[o+2nw+j],ws.sensor,V,2.,1.)
        end
    end
    dP .+= dZ
    (sym!(dP),dS,sym!(dX),sym!(dY))
end

# Contract the raw coefficient Jacobian only after reversing all mass solves.
function cov_pullback!(out,k,c,z,maps,work)
    b = work.blocks
    nz = work.nz
    k.jac!(nz,z)
    function reverse_mass!(i,Y)
        ldiv!(c.fac',b[i])
        mul!(b[1],b[i],Y',-1.,1.)
    end
    if k.noise
        for j in eachindex(maps.gx)
            reverse_mass!(maps.offset+j,maps.gx[j])
            reverse_mass!(maps.offset+length(maps.gx)+j,maps.gu[j])
        end
        # The independent input gs in d(G_rhs - M*gs)/dx also depends on z.
        for i in eachindex(nz)
            col = k.cols[i]-k.nv
            col>0 && (b[4][col] += nz[i]*work.raw[k.idx[k.rows[i]]])
        end
    end
    reverse_mass!(2,c.A)
    reverse_mass!(3,c.B)
    reverse_mass!(4,c.G)
    fill!(out,0.)
    for i in eachindex(nz)
        col = k.cols[i]
        col<=k.nv && (out[col] += nz[i]*work.raw[k.idx[k.rows[i]]])
    end
end

function cov_forward!(e,k,w,v,L,Σ,tape,ws)
    r = w.r
    copyto!(r.terminal,1,v,first(first(ranges(e,e.M))),e.nx)
    r.weight isa AbstractMatrix || r.weight.values!(vec(r.allS[end]),r.terminal)
    cost = 0.
    work = first(w.chunk)
    for i in 1:e.M
        refresh_stage!(r.z[i],e,v,i)
        a,b = r.grid.edge[i],r.grid.edge[i+1]
        node = r.nodes[a]
        refresh_node!(node,work,k,r.z[i],r.dt[a];regulator=false)
        c = node.c
        stage = tape[a].stage
        refresh_cov_stage!(stage,c,view(L,:,:,i),k,r.z[i],work)
        for j in a:b-1
            (;pred,step) = tape[j].pair
            isnothing(pred) || cov_step!(pred,c,stage,ws) || return Inf
            cov_step!(step,c,stage,ws) || return Inf
            cost += step.h*(dot(c.Q,step.Z)+(dot(stage.QK,Σ[j])+dot(stage.QK,Σ[j+1]))/2)
        end
    end
    cost + dot(r.allS[end],r.allP[end])+dot(r.allS[end],Σ[end])
end

function cov_gradient!(out,e,k,w,Σ,tape,HL,Hu,ws)
    r = w.r
    ix = first(ranges(e,e.M))
    p,s,pp,ss,Y = ntuple(i->ws.scratch[i+7],5)
    if !(r.weight isa AbstractMatrix)
        p .= r.allP[end] .+ Σ[end]
        terminal_pullback!(view(out,ix),r,p)
    end
    copyto!(p,r.allS[end])
    copyto!(s,r.allS[end])
    work = first(w.chunk)
    dL = reshape(view(out,e.nvar+1:length(out)),e.nu,e.nx,e.M)
    for i in e.M:-1:1
        fill!(work.raw,0.)
        fill!(work.adj[3],0.)
        b = work.blocks
        dK = view(dL,:,:,i)
        fill!(dK,0.)
        fill!(HL[i],0.)
        a,t = r.grid.edge[i],r.grid.edge[i+1]
        c = r.nodes[a].c
        for j in t-1:-1:a
            (;stage,pair) = tape[j]
            (;K,QK,maps) = stage
            h = r.dt[j]
            Z = pair.step.Z
            Y .= (Σ[j] .+ Σ[j+1])./2
            b[7] .+= h.*(Z .+ Y)
            mul!(b[8],mul!(work.BT,K,Y),K',h,1.)
            k.cross && mul!(b[9],Y,K',-2h,1.)
            mul!(work.BT,c.R,K)
            work.BT .-= c.N'
            mul!(dK,work.BT,Y,2h,1.)
            pp .= (h/2).*c.Q
            ss .= (h/2).*QK
            p .+= pp
            s .+= ss
            # A perturbation of the gain moves the next estimate by
            # -h B dK xhat. Retain its quadratic downstream cost alongside
            # the running effort and the two noise-map contributions.
            mul!(ws.gain,c.B',mul!(ws.gain_tmp,s,c.B),h,0.)
            ws.gain .+= c.R
            gain_block!(HL[i],Y,ws.gain,2h)
            dp,ds,x,y = cov_reverse!(work,c,K,maps,pair.step,p,s,dK,HL[i],ws,0)
            p .= dp .+ pp
            s .= ds .+ ss
            if !isnothing(pair.pred)
                u,v,dx,dy = cov_reverse!(work,c,K,maps,pair.pred,x,y,dK,HL[i],ws,4)
                p .+= u .+ dx
                s .+= v .+ dy
            end
        end
        cov_pullback!(w.grads[i],k,c,r.z[i],tape[a].stage.maps,work)
        control_curvature!(Hu[i],work,k,c,r.z[i])
        H = HL[i]
        shift = max(1e-12,1e-7*maximum(abs,H))
        for j in axes(H,1)
            H[j,j] += shift
        end
    end
    scatter_gradient!(out,e,w.grads)
end

function covariance_oracle(e,k,nominal,base,counts,w,L_guess,L_lb,L_ub)
    n,m,M = e.nx,e.nu,e.M
    L = isnothing(L_guess) ? riccati_gains(w,k) : copy(L_guess)
    lo = repeat(vec(something(L_lb,fill(-Inf,m,n))),M)
    hi = repeat(vec(something(L_ub,fill(Inf,m,n))),M)
    all(lo .<= hi) || throw(ArgumentError("inconsistent gain bounds"))
    meta = (;x0=[base.x0;clamp.(vec(L),lo,hi)],lvar=[base.lvar;lo],uvar=[base.uvar;hi])
    # Nominal stencils have zero columns in the gain block.
    meanpart(v) = view(v,1:e.nvar)
    gains(v) = reshape(view(v,e.nvar+1:length(v)),m,n,M)
    function nominal_grad!(out,v)
        fill!(out,0.)
        nominal.grad!(meanpart(out),meanpart(v))
        out
    end
    nom = merge(nominal,(;grad! = Callback(nominal_grad!)))
    r = w.r
    Σ = [zeros(n,n) for _ in r.allP]
    c = r.nodes[1].c
    ws = cov_workspace(c)
    stages = [cov_stage(c,k) for _ in 1:M]
    tape = [(;stage=stages[i],pair=cov_pair(c,stages[i],r.allP[j],Σ[j],r.dt[j],
                    r.allP[j+1],Σ[j+1])) for i in 1:M for j in r.grid.edge[i]:r.grid.edge[i+1]-1]
    gradbuf = similar(meta.x0)
    last,prev = fill(NaN,length(meta.x0)),fill(NaN,length(meta.x0))
    cost = Ref(0.)
    function update!(v)
        if last != v
            last[1] = NaN
            cost[] = try
                cov_forward!(e,k,w,v,gains(v),Σ,tape,ws)
            catch err
                err isa Union{SingularException,PosDefException} || rethrow()
                Inf
            end
            copyto!(last,v)
        end
        cost[]
    end
    function evaluate(v)
        val = update!(v)
        isfinite(val) || error("invalid covariance rollout at solution")
        allP,allΣ = copy.(r.allP),copy.(Σ)
        (;cost=val,P=allP[r.grid.edge],Σ=allΣ[r.grid.edge],L=copy(gains(v)),allP,allΣ)
    end
    Hu = [zeros(m,m) for _ in 1:M]
    HL = [zeros(n*m,n*m) for _ in 1:M]
    function grad!(out,v)
        isfinite(update!(v)) || return fill!(out,NaN)
        nominal_grad!(out,v)
        prev[1] = NaN
        cov_gradient!(out,e,k,w,Σ,tape,HL,Hu,ws)
        copyto!(prev,v)
        out
    end
    O = (;I=copy(nom.O.I),J=copy(nom.O.J))
    for i in 1:M
        _,iu,_ = ranges(e,i)
        for j in iu, row in j:iu[end]
            push!(O.I,row)
            push!(O.J,j)
        end
    end
    for i in 1:M, j in 1:m*n, row in j:m*n
        off = e.nvar+(i-1)*m*n
        push!(O.I,off+row)
        push!(O.J,off+j)
    end
    function objh!(out,v)
        prev == v || grad!(gradbuf,v)
        j = length(nom.O.I)
        nom.objh!(view(out,1:j),meanpart(v))
        for H in Hu, col in 1:m, row in col:m
            j += 1
            out[j] = H[row,col]
        end
        for H in HL, col in 1:m*n, row in col:m*n
            j += 1
            out[j] = H[row,col]
        end
        out
    end
    cb = merge(nom,(;obj=Callback(v->nom.obj(meanpart(v))+update!(v)),O,
        grad! = Callback(grad!),objh! = Callback(objh!),
        res! = Callback((o,v)->nom.res!(o,meanpart(v))),
        jac! = Callback((o,v)->nom.jac!(o,meanpart(v))),
        hess! = Callback((o,v,y)->nom.hess!(o,meanpart(v),y))))
    invalidate!() = (last[1] = prev[1] = NaN)
    (;e,cb,meta,evaluate,nominal=nom,counts,w,k,invalidate!)
end
