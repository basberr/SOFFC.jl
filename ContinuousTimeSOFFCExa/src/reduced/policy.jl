# Unbounded feedback. Freeze the multiplicative noise and its shadow
# prices, then solve the ordinary pair of continuous Riccati equations.
function policy_storage(w,e,k)
    k.noise || return nothing
    r = w.r
    stages = [policy_stage(r.nodes[a].c,k) for a in r.grid.edge[1:end-1]]
    # Nominal data are frozen per control interval. Effective noise and
    # quadratic weights can vary rapidly across its Riccati substeps.
    for i in 1:e.M
        a = r.grid.edge[i]
        (;fac,A,B,C,G,H) = r.nodes[a].c
        for j in a+1:r.grid.edge[i+1]-1
            node = deepcopy(r.nodes[a])
            c = merge(node.c,(;fac,A,B,C,G,H))
            r.nodes[j] = (;c,node.fp,node.fs)
        end
    end
    steps = [policy_step(r.nodes[j].c) for j in eachindex(r.nodes)]
    scratch = [(zeros(k.nv),zeros(e.nu,e.nu)) for _ in w.chunk]
    (;stages,steps,scratch,failed=zeros(Bool,length(w.chunk)),terminal=zeros(e.nx,e.nx),
        correction=zeros(length(steps)),errors=zeros(length(steps)),stats=Ref((0,0.)))
end

function policy_shifts(c)
    n,m = size(c.B)
    ny = size(c.C,1)
    (zeros(n,n),zeros(ny,ny),zeros(n,n),zeros(m,m),zeros(n,m))
end

function policy_step(c)
    n,m = size(c.B)
    (;delta=policy_shifts(c),target=policy_shifts(c),fac=zeros(m,m),K=zeros(m,n))
end

function policy_stage(c,k)
    n,m = size(c.B)
    ny = size(c.C,1)
    maps = cov_stage(c,k).maps
    # Structural zeros can be skipped even in the derivative. Never infer
    # sparsity from zero values at a particular control.
    active(i) = searchsortedlast(k.idx,k.edges[i+1]) > searchsortedlast(k.idx,k.edges[i])
    offset = maps.offset
    nw = length(maps.gu)
    channels = [(j,active(offset+j),active(offset+nw+j)) for j in 1:nw
        if active(offset+j) || active(offset+nw+j)]
    sensors = [j for j in eachindex(maps.hx) if active(offset+2nw+j)]
    (;maps,channels,sensors,base=policy_shifts(c),
        T=zeros(n,n),U=zeros(n,m),X=zeros(n,m),price=zeros(ny,ny),sensor=zeros(ny,n))
end

# Catch numerical failures inside the worker so the caller can retry
# from zero shifts. Each chunk has its own scratch and failure flag.
function policy_chunks!(f,policy,w)
    Threads.@threads for t in eachindex(w.chunk)
        policy.failed[t] = false
        try
            f(t,w.chunk[t])
        catch err
            err isa Union{SingularException,PosDefException} || rethrow()
            policy.failed[t] = true
        end
    end
    !any(policy.failed)
end

function policy_setup!(policy,w,k,e,x)
    r = w.r
    copyto!(r.terminal,1,x,first(first(ranges(e,e.M))),e.nx)
    r.weight isa AbstractMatrix || r.weight.values!(vec(r.allS[end]),r.terminal)
    policy_chunks!(policy,w) do t,work
        for i in t:length(w.chunk):e.M
            a = r.grid.edge[i]
            s = policy.stages[i]
            refresh_stage!(r.z[i],e,x,i)
            refresh_node!(r.nodes[a],work,k,r.z[i],r.dt[a];regulator=false)
            c = r.nodes[a].c
            k.cross || fill!(c.N,0.)
            noise_maps!(s.maps,k,c,r.z[i],work)
            V,W,Q,R,N = s.base
            copyto!(V,c.V)
            mul!(W,c.H,c.H')
            copyto!(Q,c.Q)
            copyto!(R,c.R)
            copyto!(N,c.N)
        end
    end
end

function policy_update!(node,s,step,h,work)
    c = node.c
    V,W,Q,R,N = s.base
    dV,dW,dQ,dR,dN = step.delta
    c.V .= V .+ dV
    work.sensor .= W .+ dW
    c.Q .= Q .+ dQ
    c.R .= R .+ dR
    c.N .= N .+ dN
    ldiv!(cholesky!(Symmetric(work.sensor)),copyto!(c.WC,c.C))
    mul!(c.D,c.C',c.WC)
    F = cholesky!(Symmetric(copyto!(step.fac,c.R)))
    ldiv!(F,transpose!(work.BT,c.B))
    transpose!(c.BR,work.BT)
    mul!(c.L,c.BR,c.B')
    ldiv!(F,transpose!(step.K,c.N))
    mul!(copyto!(c.Ac,c.A),c.B,step.K,-1.,1.)
    mul!(copyto!(c.Qc,c.Q),c.N,step.K,-1.,1.)
    refresh_flow!(node.fp,h,c.A,c.D,c.V)
    refresh_flow!(node.fs,h,c.Ac',c.L,c.Qc)
end

# Only the propagation and its adjoint need chronological order. Each
# substep owns its two Padé flows and reads the frozen interval data.
function policy_flows!(policy,w)
    r = w.r
    policy_chunks!(policy,w) do t,work
        for j in t:length(w.chunk):length(r.nodes)
            i = searchsortedlast(r.grid.edge,j)
            policy_update!(r.nodes[j],policy.stages[i],policy.steps[j],r.dt[j],work)
        end
    end
end

function policy_target!(s,step,c,work,h)
    a,d,v,l,q = work.adj
    V,W,Q,R,N = step.target
    X,T,U,K = s.X,s.T,s.U,step.K
    # q/h, X/h and r/h are the state, state-control and control
    # covariance blocks. v/h and price/h value the two noise sources.
    r = work.blocks[8]
    mul!(r,mul!(work.BT,c.BR',l),c.BR,-1.,0.)
    mul!(work.BT,c.B',work.crossA)
    mul!(work.BT,c.N',work.crossQ,1.,1.)
    ldiv!(Cholesky(step.fac,'U',0),work.BT)
    mul!(X,work.crossQ,K',-1.,0.)
    X .-= work.BT'
    X .*= 0.5
    mul!(r,work.BT,K',1.,1.)
    sym!(r)
    mul!(s.price,mul!(work.blocks[5],c.WC,d),c.WC',-1.,0.)
    foreach(D->fill!(D,0.),step.target)
    for (j,hasx,hasu) in s.channels
        gx,gu = s.maps.gx[j],s.maps.gu[j]
        if hasx
            mul!(T,gx,q)
            hasu && mul!(T,gu,X',1.,1.)
            mul!(V,T,gx',1.,1.)
            mul!(Q,gx',mul!(T,v,gx),1.,1.)
        end
        if hasu
            mul!(U,gu,r)
            hasx && mul!(U,gx,X,1.,1.)
            mul!(V,U,gu',1.,1.)
            mul!(U,v,gu)
            mul!(R,gu',U,1.,1.)
            hasx && mul!(N,gx',U,1.,1.)
        end
    end
    for j in s.sensors
        hx = s.maps.hx[j]
        mul!(W,mul!(s.sensor,hx,q),hx',1.,1.)
        mul!(Q,hx',mul!(s.sensor,s.price,hx),1.,1.)
    end
    for D in step.target
        D ./= h
        D === N || sym!(D)
    end
    # Subtract the pairing counted in both the noise and weight shifts.
    dot(v,step.delta[1])+dot(s.price,step.delta[2])
end

function policy_pullback!(out,Hu,s,step,k,c,z,work,h)
    a,d,v,l,q = work.adj
    b = work.blocks
    T,U,X = s.T,s.U,s.X
    copyto!(b[2],a)
    mul!(b[3],l,c.BR,2.,0.)
    mul!(b[3],work.crossA,step.K',-1.,1.)
    mul!(b[4],v,c.G,2.,0.)
    mul!(b[5],c.WC,d,2.,0.)
    mul!(b[6],s.price,c.H,2.,0.)
    copyto!(b[7],q)
    k.cross && (b[9] .= 2 .* X)
    o = s.maps.offset
    nw = length(s.maps.gx)
    for (j,hasx,hasu) in s.channels
        gx,gu = s.maps.gx[j],s.maps.gu[j]
        if hasx
            mul!(T,gx,q)
            hasu && mul!(T,gu,X',1.,1.)
            mul!(b[o+j],v,T,2/h,0.)
        end
        if hasu
            mul!(U,gu,b[8])
            hasx && mul!(U,gx,X,1.,1.)
            mul!(b[o+nw+j],v,U,2/h,0.)
        end
    end
    for j in s.sensors
        mul!(b[o+2nw+j],s.price,mul!(s.sensor,s.maps.hx[j],q),2/h,0.)
    end
    cov_pullback!(out,k,c,z,s.maps,work,s.channels)
    control_curvature!(Hu,work,k,c,z)
end

function policy_solve!(policy,w,e,k,v,Hu)
    # Reuse the last converged shifts for nearby steps. An unsuccessful
    # trial must not poison subsequent line search evaluations.
    for attempt in 1:2
        val = try
            policy_iterate!(policy,w,e,k,v,Hu)
        catch err
            err isa Union{SingularException,PosDefException} || rethrow()
            Inf
        end
        isfinite(val) && return val
        for step in policy.steps, D in step.delta
            fill!(D,0.)
        end
    end
    Inf
end

# Each interval reads only its own part of the forward and reverse tapes.
# Reduce in interval order so thread scheduling cannot affect convergence.
function policy_weights!(policy,w,k,Hu,tol)
    r = w.r
    Threads.@threads for t in eachindex(w.chunk)
        work = w.chunk[t]
        grad,H = policy.scratch[t]
        for i in t:length(w.chunk):length(policy.stages)
            s = policy.stages[i]
            fill!(w.grads[i],0.)
            fill!(Hu[i],0.)
            for j in r.grid.edge[i]:r.grid.edge[i+1]-1
                step = policy.steps[j]
                c,h = r.nodes[j].c,r.dt[j]
                fill!(work.raw,0.)
                foreach(A->fill!(A,0.),work.adj)
                fill!(work.crossA,0.)
                fill!(work.crossQ,0.)
                add_weights!(work,w,j)
                policy.correction[j] = policy_target!(s,step,c,work,h)
                err = 0.
                for (D,E) in zip(step.delta,step.target)
                    num = 0.
                    for l in eachindex(D)
                        num = max(num,abs(D[l]-E[l]))
                    end
                    err = max(err,num/max(1e-4,maximum(abs,E)))
                end
                policy.errors[j] = err
                if err < tol
                    policy_pullback!(grad,H,s,step,k,c,r.z[i],work,h)
                    w.grads[i] .+= grad
                    Hu[i] .+= H
                end
            end
        end
    end
    maximum(policy.errors)
end

function policy_iterate!(policy,w,e,k,v,Hu)
    r = w.r
    policy_setup!(policy,w,k,e,v) || return Inf
    tol = 1e-10
    for iter in 1:80
        policy_flows!(policy,w) || return Inf
        value = propagate!(w)
        isfinite(value) || return Inf
        b = adjoints!(w)
        err = policy_weights!(policy,w,k,Hu,tol)
        policy.stats[] = (iter,err)
        isfinite(err) || return Inf
        if err < tol
            policy.terminal .= b .+ r.P[end]
            return value-sum(policy.correction)
        end
        for step in policy.steps, (D,E) in zip(step.delta,step.target)
            copyto!(D,E)
        end
    end
    Inf
end

function policy_gradient!(out,e,w,policy)
    r = w.r
    if !(r.weight isa AbstractMatrix)
        terminal_pullback!(view(out,first(ranges(e,e.M))),r,policy.terminal)
    end
    scatter_gradient!(out,e,w.grads)
end

# The adjoint of a regulator impulse equals the covariance of the estimate.
# In the discrete objective the innovation enters half on either side of
# the regulator flow, so restore the right half to get each node value.
function estimate_snapshot(w)
    r = w.r
    adjoints!(w)
    Σ = [zero(r.P[1]) for _ in r.allP]
    for j in eachindex(r.dt)
        Z = (r.allP[j]+r.allP[j+1])/2
        Σ[j+1] .= w.ls[j] + (r.dt[j]/2)*(Z*r.nodes[j].c.D*Z)
        sym!(Σ[j+1])
    end
    Σ
end

function policy_snapshot(w,k)
    allΣ = estimate_snapshot(w)
    L = riccati_gains(w,k;noise=false)
    (;L,Σ=allΣ[w.r.grid.edge],allΣ)
end
