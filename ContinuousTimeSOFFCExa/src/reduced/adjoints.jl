# Retain the reference left/right solve order. The secant history is
# sensitive to roundoff from equivalent transposed solves.
function congruence!(W,F,L)
    ldiv!(F,copyto!(W,L))
    sym!(rdiv!(W,F'))
end

function filter_adjoint!(w)
    r = w.r
    P,S = r.allP,r.allS
    X,Y,T,Z,a = w.seq
    copyto!(a,S[end])
    for i in reverse(eachindex(r.nodes))
        X .= (P[i].+P[i+1])./2
        Y .= (S[i].+S[i+1])./2
        c = r.nodes[i].c
        mul!(T,c.D,X)
        mul!(Z,T,Y)
        T .= (r.dt[i]/2).*(c.Q .+ Z .+ Z')
        a .+= T
        congruence!(w.lp[i],r.U[i],a)
        a .= w.lp[i] .+ T
    end
end

function regulator_adjoint!(w)
    r = w.r
    P = r.allP
    t = first(w.chunk)
    X,T,Z,b = t.x,t.tmp,t.y,w.seq[6]
    fill!(b,0.)
    for j in eachindex(r.nodes)
        X .= (P[j].+P[j+1])./2
        mul!(T,X,r.nodes[j].c.D)
        mul!(Z,T,X)
        Z .*= r.dt[j]/2
        b .+= Z
        congruence!(w.ls[j],r.V[j],b)
        b .= w.ls[j] .+ Z
    end
end

function adjoints!(w)
    riccati_pair!(filter_adjoint!,regulator_adjoint!,w)
    w.seq[6]
end

# Compute each flow's three graph derivatives using the Padé stages. add_weights!
# combines the two drift contributions, transposing the one for S.
function graph_add!(work,a,d,q,f,X,W,h)
    Z,Δ,G = work.Z,work.delta,work.tmp
    n = size(X,1)
    E = f.E
    @views begin
        copyto!(Δ,E[:,1:n])
        mul!(Δ,E[:,n+1:end],X,1.,1.)
        Δ[n+1:end,:] .-= X
        for i in 1:n
            Δ[i,i] -= 1
        end
        Z .= Δ./2
        Z[n+1:end,:] .+= X
        for i in 1:n
            Z[i,i] += 1
        end
    end
    mul!(Z,f.T,Δ,-1/12,1.)
    Δ ./= sqrt(12.)
    for B in (Z,Δ)
        u,v = view(B,1:n,:),view(B,n+1:2n,:)
        mul!(G,u,W)
        mul!(a,G,v',2h,1.)
        mul!(q,G,u',h,1.)
        if !isnothing(d)
            mul!(G,v,W)
            mul!(d,G,v',-h,1.)
        end
    end
    nothing
end

function add_weights!(work,w,i)
    r = w.r
    P,S = r.allP,r.allS
    X,Y,T = work.x,work.y,work.tmp
    a,d,v,l,q = work.adj
    node,h = r.nodes[i],r.dt[i]
    foreach(B->fill!(B,0.),work.weights)
    ap,dp,vp,as,ls,qs = work.weights
    graph_add!(work,ap,dp,vp,node.fp,P[i],w.lp[i],h)
    graph_add!(work,as,ls,qs,node.fs,S[i+1],w.ls[i],h)
    X .= (P[i].+P[i+1])./2
    Y .= (S[i].+S[i+1])./2
    a .+= ap .+ as'
    if length(work.blocks) > 8
        # a includes the shifted regulator drift A-B R⁻¹ Nᵀ.
        work.crossA .+= as'
        work.crossQ .+= qs
    end
    ap .= h.*X
    mul!(T,ap,Y)
    mul!(Y,T,X)
    d .+= sym!(dp) .+ Y
    v .+= sym!(vp)
    l .+= sym!(ls)
    q .+= sym!(qs) .+ ap
    nothing
end

function descriptor_vjp!(g,Hu,work,k,c,z)
    a,d,v,l,q = work.adj
    jm,ja,jb,jg,jc,jh,jq,jr = work.blocks
    ldiv!(c.fac',copyto!(ja,a))
    mul!(jb,l,c.BR,2.,0.)
    if k.cross
        K = c.R \ c.N'
        jb .-= work.crossA*K'
    end
    ldiv!(c.fac',jb)
    mul!(jg,v,c.G,2.,0.)
    ldiv!(c.fac',jg)
    mul!(jm,ja,c.A')
    mul!(work.tmp,jb,c.B')
    jm .+= work.tmp
    mul!(work.tmp,jg,c.G')
    jm .= .-(jm .+ work.tmp)
    mul!(jc,c.WC,d,2.,0.)
    mul!(work.sensor,jc,c.WC')
    mul!(jh,work.sensor,c.H,-1.,0.)
    mul!(work.BT,c.BR',l)
    mul!(jr,work.BT,c.BR,-1.,0.)
    if k.cross
        # Reverse the two shifts Ac=A-B*K, Qc=Q-N*K, K=R\N'.
        U = c.R \ (c.B'*work.crossA + c.N'*work.crossQ)
        work.blocks[9] .= -work.crossQ*K' - U'
        jr .+= U*K'
    end
    copyto!(jq,q)
    coefficient_pullback!(g,Hu,work,k,c,z)
end

function coefficient_pullback!(g,Hu,work,k,c,z)
    k.jac!(work.nz,z)
    contract_jacobian!(g,work,k)
    control_curvature!(Hu,work,k,c,z)
end

function contract_jacobian!(g,work,k)
    nz = work.nz
    fill!(g,0.)
    for i in eachindex(nz)
        row = k.idx[k.rows[i]]
        col = k.cols[i]
        col <= k.nv && (g[col] += nz[i]*work.raw[row])
    end
end

# Reuse the raw coefficient adjoints after all descriptor solves have
# been reversed. The first term differentiates G*G' with respect to G.
# The second contracts the Hessians of the raw coefficients with their
# adjoints. Sensitivity of the adjoints across stages is left to SR1.
function control_curvature!(Hu,work,k,c,z)
    J,nz,v = work.noise,work.nz,work.adj[3]
    n,m = size(J,1),size(J,2)
    fill!(J,0.)
    for i in eachindex(nz)
        row = k.idx[k.rows[i]]
        col = k.cols[i]
        if k.edges[4] < row <= k.edges[5] && n < col <= n+m
            channel,r = divrem(row-k.edges[4]-1,n)
            J[r+1,col-n,channel+1] = nz[i]
        end
    end
    fill!(Hu,0.)
    if !iszero(J)
        W = work.tmp
        ldiv!(c.fac',copyto!(W,v))
        rdiv!(W,c.fac)
        for D in eachslice(J;dims=3)
            mul!(work.tmpG,W,D)
            mul!(Hu,D',work.tmpG,2.,1.)
        end
    end
    if !isnothing(k.hess!)
        k.hess!(work.hu,z)
        for t in eachindex(k.curvature)
            row,i,j = k.curvature[t]
            value = work.raw[row]*work.hu[t]
            Hu[i,j] += value
            i == j || (Hu[j,i] += value)
        end
    end
    nothing
end

function workspace_gradient!(out,e,k,w,Hu)
    r = w.r
    b = k.openloop ? openloop_adjoint!(w) : adjoints!(w)
    if !(r.weight isa AbstractMatrix)
        ix = first(ranges(e,e.M))
        indices = e.oclk == 0 ? ix : [ix;clock(e,e.M)]
        k.openloop || (b .+= r.P[end])
        terminal_pullback!(view(out,indices),r,b)
    end
    Threads.@threads for t in eachindex(w.chunk)
        work = w.chunk[t]
        for i in t:length(w.chunk):e.M
            start = r.grid.edge[i]
            steps = start:r.grid.edge[i+1]-1
            if k.openloop
                openloop_pullback!(w.grads[i],Hu[i],work,k,w,steps,r.z[i])
            else
                foreach(A->fill!(A,0.),work.adj)
                if k.cross
                    fill!(work.crossA,0.)
                    fill!(work.crossQ,0.)
                end
                for j in steps
                    add_weights!(work,w,j)
                end
                descriptor_vjp!(w.grads[i],Hu[i],work,k,r.nodes[start].c,r.z[i])
            end
        end
    end
    scatter_gradient!(out,e,w.grads)
end

function scatter_gradient!(out,e,gs)
    n,m = e.nx,e.nu
    for i in 1:e.M
        ix,iu,id = ranges(e,i)
        g = gs[i]
        for j in 1:m
            out[iu[j]] += g[n+j]
        end
        for j in 1:n
            if !local_midpoint(e)
                out[ix[j]] += g[j]/2
                i > 1 && (out[ix[j]-e.nnode] += g[j]/2)
                isempty(id) || (out[id[j]] += g[n+m+j])
            else
                out[ix[j]] += g[j]
                out[id[j]] += g[n+m+j] - (e.dtau/2)*g[j]
            end
        end
        e.oclk == 0 || (out[clock(e,i)] += g[end])
    end
    out
end
