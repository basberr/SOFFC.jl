function regulator_sample!(S,f,U,r,j,remaining)
    remaining == r.dt[j] && return copyto!(S,r.allS[j])
    c = r.nodes[j].c
    refresh_flow!(f,remaining,c.Ac',c.L,c.Qc)
    step!(S,U,f,step_weight(r,j))
end

# Public sign: u = ubar - K*xhat. Start from the Riccati solution at the
# physical midpoint, including a half flow for odd subdivision counts.
function riccati_gains(w,k;noise=k.noise)
    r = w.r
    maps = noise ? noise_storage(first(r.nodes).c,k) : nothing
    noise && adjoints!(w)
    T = eltype(r.P[1])
    m,n = size(r.nodes[1].c.B')
    L = zeros(T,m,n,length(r.grid.edge)-1)
    f,U,S = flow_storage(n,T),lu_storage(n,T),zeros(T,n,n)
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
            ΩP = w.lp[mid]
            R = copy(c.R)
            for (gx,gu) in zip(maps.gx,maps.gu)
                t = gu'*ΩP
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

# Lyapunov propagation is a Riccati flow with zero quadratic term.
function estimate_step!(est,F,B,h,zero_block)
    refresh_flow!(est.f,h,F,zero_block,B)
    step!(est.Ynext,est.U,est.f,est.Y)
end

# Only explicit gains need the closed-loop noise maps Gx - Gu*K.
function noise_storage(c,k)
    T = eltype(c.B)
    n,m = size(c.B)
    channels = axes(c.G,2)
    (;gx=[zeros(T,n,n) for _ in channels],gu=[zeros(T,n,m) for _ in channels],
      hx=[similar(c.C) for _ in axes(c.H,2)],offset=8+Int(k.cross))
end

function cov_stage(c,k)
    T = eltype(c.B)
    n,m = size(c.B)
    maps = k.noise ? (;noise_storage(c,k)...,closed=[zeros(T,n,n) for _ in axes(c.G,2)]) : nothing
    (;F=zeros(T,n,n),QK=zeros(T,n,n),K=zeros(T,m,n),maps)
end

function noise_maps!(maps,k,c,z,work)
    z[end-length(c.G)+1:end] .= vec(c.G)
    fill!(work.raw,0.)
    k.values!(view(work.raw,k.idx),z)
    i = maps.offset
    for blocks in (maps.gx,maps.gu,maps.hx), D in blocks
        i += 1
        copyto!(D,work.blocks[i])
        blocks === maps.hx || mass_solve!(c.fac,D,work)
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

# X and Y hold the P and Σ used to evaluate the noise. The full step
# reads the predictor here while P and est.Y keep the original inputs.
function cov_storage(c,P,S,X,Y,h,Pnext,Ynext)
    T = eltype(P)
    n = size(P,1)
    est = (;U=lu_storage(n,T),f=flow_storage(n,T),Y=S,Ynext)
    (;P,X,Y,h,wc=similar(c.WC),D=similar(P),f=flow_storage(n,T),U=lu_storage(n,T),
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
    T = eltype(c.B)
    n,m = size(c.B)
    ny = size(c.C,1)
    (;zero=zeros(T,n,n),noise=zeros(T,n,n),obs=zeros(T,ny,ny),sensor=zeros(T,ny,n),
      gain=zeros(T,m,m),gain_tmp=zeros(T,n,m),
      scratch=[zeros(T,n,n) for _ in 1:12],bars=[zeros(T,n,n) for _ in 1:8])
end

# Test a scratch copy with a roundoff allowance. Reject unusable trial
# points in the line search without clipping or changing the adjoint.
function valid_covariance!(buffer,X)
    scale = maximum(abs,X)
    isfinite(scale) || return false
    copyto!(buffer,X)
    for i in axes(buffer,1)
        buffer[i,i] += 64eps(eltype(X))*size(X,1)*max(1.,scale)
    end
    _,info = LinearAlgebra.LAPACK.potrf!('U',buffer)
    iszero(info)
end

function cov_step!(t,c,stage,ws)
    (;P,X,Y,h,wc,D,f,U,Z,est) = t
    maps = stage.maps
    W,sensorCov = ws.noise,ws.obs
    T,innovation = ws.scratch
    copyto!(W,c.V)
    copyto!(wc,c.WC)
    if !isnothing(maps)
        for (A,Bc) in zip(maps.gx,maps.closed)
            mul!(W,mul!(T,A,X),A',1.,1.)
            mul!(W,mul!(T,Bc,Y),Bc',1.,1.)
        end
        mul!(sensorCov,c.H,c.H')
        T .= X .+ Y
        for H in maps.hx
            mul!(sensorCov,mul!(ws.sensor,H,T),H',1.,1.)
        end
        fac = cholesky!(Symmetric(sensorCov);check=false)
        issuccess(fac) || return false
        ldiv!(fac,copyto!(wc,c.C))
    end
    sym!(mul!(D,c.C',wc))
    refresh_flow!(f,h,c.A,D,W)
    step!(t.Pnext,U,f,P)
    valid_covariance!(T,t.Pnext) || return false
    # The estimate step has drift A − B L and source P̄ D P̄, with Z = P̄.
    Z .= (P .+ t.Pnext)./2
    # This step's observation covariance includes the noise correction.
    innovation!(innovation,(;c.C,WC=wc,D),Z,T)
    estimate_step!(est,stage.F,innovation,h,ws.zero)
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
function cov_reverse!(work,c,K,maps,step,ΛP,ΛΣ,dK,HK,ws,offset)
    (;P,X,Y,h,wc,D,f,U,Z,est) = step
    b = work.blocks
    A,B,G,C,H = b[2],b[3],b[4],b[5],b[6]
    dP,dΣ,dX,dY = ntuple(i->ws.bars[offset+i],4)
    dF,dB,dZ,dD,ΓW,T,V = ws.scratch
    congruence!(dΣ,est.U,ΛΣ)
    graph_add!(work,fill!(dF,0.),fill!(T,0.),fill!(dB,0.),est.f,est.Y,dΣ,h)
    sym!(dB)
    A .+= dF
    mul!(B,dF,K',-1.,1.)
    mul!(dK,c.B',dF,-1.,1.)
    observation_source!(T,(;c.C,WC=wc,D),Z,dB,V)
    dZ .= (T .+ T')./2
    T .= ΛP .+ dZ
    congruence!(dP,U,T)
    mul!(dD,mul!(T,Z,dB),Z)
    graph_add!(work,A,dD,fill!(ΓW,0.),f,P,dP,h)
    sym!(ΓW)
    work.adj[3] .+= ΓW
    sym!(dD)
    mul!(ws.sensor,wc,dD)
    ΓY = mul!(ws.obs,ws.sensor,wc',-1.,0.)
    mul!(H,ΓY,c.H,2.,1.)
    mul!(G,ΓW,c.G,2.,1.)
    C .+= 2 .* ws.sensor
    fill!(dX,0.)
    fill!(dY,0.)
    if !isnothing(maps)
        o = maps.offset
        nw = length(maps.gx)
        fill!(ws.gain,0.)
        for j in 1:nw
            gx,gu,gc = maps.gx[j],maps.gu[j],maps.closed[j]
            mul!(T,ΓW,gx)
            mul!(dX,gx',T,1.,1.)
            mul!(b[o+j],T,X,2.,1.)
            mul!(T,ΓW,gc)
            mul!(dY,gc',T,1.,1.)
            mul!(V,T,Y,2.,0.)
            mul!(dK,gu',V,-1.,1.)
            mul!(ws.gain,gu',mul!(ws.gain_tmp,ΓW,gu),1.,1.)
            b[o+j] .+= V
            mul!(b[o+nw+j],V,K',-1.,1.)
        end
        gain_block!(HK,Y,ws.gain,2.)
        V .= X .+ Y
        for (j,hx) in enumerate(maps.hx)
            mul!(ws.sensor,ΓY,hx)
            mul!(T,hx',ws.sensor)
            dX .+= T
            dY .+= T
            mul!(b[o+2nw+j],ws.sensor,V,2.,1.)
        end
    end
    dP .+= dZ
    (sym!(dP),dΣ,sym!(dX),sym!(dY))
end

# Contract the raw coefficient Jacobian only after reversing all mass solves.
function cov_pullback!(out,k,c,z,maps,work,channels=nothing)
    b = work.blocks
    nz = work.nz
    k.jac!(nz,z)
    reverse_mass!(i,Y) = mass_pullback!(work,c.fac,b[i],Y)
    if k.noise
        nw = length(maps.gx)
        if isnothing(channels)
            for j in eachindex(maps.gx)
                reverse_mass!(maps.offset+j,maps.gx[j])
                reverse_mass!(maps.offset+nw+j,maps.gu[j])
            end
        else
            for (j,hasx,hasu) in channels
                hasx && reverse_mass!(maps.offset+j,maps.gx[j])
                hasu && reverse_mass!(maps.offset+nw+j,maps.gu[j])
            end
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
    contract_jacobian!(out,work,k)
end

function cov_forward!(e,k,w,v,L,Σ,tape,ws)
    r = w.r
    refresh_terminal!(r,e,v)
    cost = 0.
    work = first(w.chunk)
    for i in 1:e.M
        steps = interval_steps(r,i)
        c = refresh_interval!(r,e,k,v,i,work;regulator=false)
        stage = tape[first(steps)].stage
        refresh_cov_stage!(stage,c,view(L,:,:,i),k,r.z[i],work)
        for j in steps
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
    ΛP, ΛΣ, halfWP, halfWΣ, Σ̄ = ntuple(i->ws.scratch[i+7],5)
    if !(r.weight isa AbstractMatrix)
        ΛP .= r.allP[end] .+ Σ[end]
        terminal_pullback!(out,e,r,ΛP)
    end
    copyto!(ΛP,r.allS[end])
    copyto!(ΛΣ,r.allS[end])
    work = first(w.chunk)
    dL = reshape(view(out,e.nvar+1:length(out)),e.nu,e.nx,e.M)
    for i in e.M:-1:1
        fill!(work.raw,0.)
        fill!(work.adj[3],0.)
        b = work.blocks
        dK = view(dL,:,:,i)
        fill!(dK,0.)
        fill!(HL[i],0.)
        steps = interval_steps(r,i)
        c = r.nodes[first(steps)].c
        for j in reverse(steps)
            (;stage,pair) = tape[j]
            (;K,QK,maps) = stage
            h = r.dt[j]
            P̄ = pair.step.Z
            Σ̄ .= (Σ[j] .+ Σ[j+1])./2
            b[7] .+= h.*(P̄ .+ Σ̄)
            mul!(b[8],mul!(work.BT,K,Σ̄),K',h,1.)
            k.cross && mul!(b[9],Σ̄,K',-2h,1.)
            mul!(work.BT,c.R,K)
            work.BT .-= c.N'
            mul!(dK,work.BT,Σ̄,2h,1.)
            halfWP .= (h/2).*c.Q
            halfWΣ .= (h/2).*QK
            # A node penalty depends on the sum of the two covariances.
            if hasproperty(w,:chance)
                ΛP .+= w.chance.prices[j+1]
                ΛΣ .+= w.chance.prices[j+1]
            end
            ΛP .+= halfWP
            ΛΣ .+= halfWΣ
            # A perturbation of the gain moves the next estimate by
            # -h B dK xhat. Retain its quadratic downstream cost alongside
            # the running effort and the two noise-map contributions.
            mul!(ws.gain,c.B',mul!(ws.gain_tmp,ΛΣ,c.B),h,0.)
            ws.gain .+= c.R
            gain_block!(HL[i],Σ̄,ws.gain,2h)
            dp,dΣ,x,y = cov_reverse!(work,c,K,maps,pair.step,ΛP,ΛΣ,dK,HL[i],ws,0)
            ΛP .= dp .+ halfWP
            ΛΣ .= dΣ .+ halfWΣ
            if !isnothing(pair.pred)
                u,v,dx,dy = cov_reverse!(work,c,K,maps,pair.pred,x,y,dK,HL[i],ws,4)
                ΛP .+= u .+ dx
                ΛΣ .+= v .+ dy
            end
        end
        cov_pullback!(w.grads[i],k,c,r.z[i],tape[first(steps)].stage.maps,work)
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
    T = CT._eltype(e)
    n,m,M = e.nx,e.nu,e.M
    L = isnothing(L_guess) ? riccati_gains(w,k) : copy(L_guess)
    lo = repeat(vec(something(L_lb,fill(-Inf,m,n))),M)
    hi = repeat(vec(something(L_ub,fill(Inf,m,n))),M)
    all(lo .<= hi) || throw(ArgumentError("inconsistent gain bounds"))
    meta = (;x0=T[base.x0;clamp.(vec(L),lo,hi)],lvar=T[base.lvar;lo],uvar=T[base.uvar;hi])
    # Nominal stencils have zero columns in the gain block.
    meanpart(v) = view(v,1:e.nvar)
    function nominal_grad!(out,v)
        fill!(out,0.)
        nominal.grad!(meanpart(out),meanpart(v))
        out
    end
    nom = merge(nominal,(;
        obj=Callback(T,v->nominal.obj(meanpart(v))),
        grad! = Callback(T,nominal_grad!),
        objh! = Callback(T,(o,v)->nominal.objh!(o,meanpart(v))),
        res! = Callback(T,(o,v)->nominal.res!(o,meanpart(v))),
        jac! = Callback(T,(o,v)->nominal.jac!(o,meanpart(v))),
        hess! = Callback(T,(o,v,y)->nominal.hess!(o,meanpart(v),y))))
    covariance_oracle(e,k,nom,meta,counts,w)
end

function covariance_oracle(e,k,nom,meta,counts,w)
    T = CT._eltype(e)
    n,m,M = e.nx,e.nu,e.M
    gains(v) = reshape(view(v,e.nvar+1:length(v)),m,n,M)
    r = w.r
    Σ = [zeros(T,n,n) for _ in r.allP]
    c = r.nodes[1].c
    ws = cov_workspace(c)
    stages = [cov_stage(c,k) for _ in 1:M]
    tape = [(;stage=stages[i],pair=cov_pair(c,stages[i],r.allP[j],Σ[j],r.dt[j],
                    r.allP[j+1],Σ[j+1])) for i in 1:M for j in interval_steps(r,i)]
    HL = [zeros(T,n*m,n*m) for _ in 1:M]
    function forward!(v,Hu)
        try
            cost = cov_forward!(e,k,w,v,gains(v),Σ,tape,ws)
            hasproperty(w,:chance) && isfinite(cost) ?
                explicit_penalty!(w,e,v,Σ,cost) : cost
        catch err
            err isa Union{SingularException,PosDefException} || rethrow()
            Inf
        end
    end
    function pullback!(out,Hu)
        cov_gradient!(out,e,k,w,Σ,tape,HL,Hu,ws)
        hasproperty(w,:chance) && add_mean_gradient!(out,e,w.chance,r.allP,Σ)
        out
    end
    (;cb,update!,invalidate!) = moment_callbacks(e,nom,meta.x0,forward!,pullback!;HL)
    function evaluate(v)
        cost = update!(v)
        isfinite(cost) || return nothing
        allP,allΣ = copy.(r.allP),copy.(Σ)
        (;cost,P=allP[r.grid.edge],Σ=allΣ[r.grid.edge],L=copy(gains(v)),allP,allΣ)
    end
    (;e,cb,meta,evaluate,nominal=nom,counts,w,k,invalidate!)
end
