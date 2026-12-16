struct RiccatiTangent
    flow::MomentFlow
    J::Matrix{Float64}       # U⁻¹ E12
    L::Matrix{Float64}       # adjoint pulled back through U
    dx::Matrix{Float64}
    source::Matrix{Float64}
    mixed::Matrix{Float64}   # derivative of the running adjoint source in z
end
RiccatiTangent(n,p) = RiccatiTangent(MomentFlow(n,p),ntuple(_->zeros(n,n),4)...,zeros(n*n,p))

struct FeedbackStep
    fp::RiccatiTangent
    fs::RiccatiTangent
    X::Matrix{Float64}
    Y::Matrix{Float64}
    D::Matrix{Float64}
    h::Float64
end
FeedbackStep(n,p,h) = FeedbackStep(RiccatiTangent(n,p),RiccatiTangent(n,p),
                                   zeros(n,n),zeros(n,n),zeros(n,n),h)

function feedback_work(a,cols)
    k,n,m = a.k,a.e.nx,a.e.nu
    g,y,b = k.sizes[4][2],k.sizes[5][1],k.sizes[6][2]
    p = length(cols)
    # Pairs for M, G, B, optional N, observations and observation noise.
    rows = n*(n+g+m+(k.cross ? m : 0)+y+b)
    (;coeff=coefficient_work(a,cols),tall=ntuple(_->zeros(2n,n),8),
      filter=zeros(2n,2n,p),regulator=zeros(2n,2n,p),WT=zeros(2n,2n),
      tape=ntuple(_->zeros(5n*n,p),2),pairs=ntuple(_->zeros(rows,p),2),
      small=ntuple(_->zeros(n,n),5),H=zeros(p,p),
      R=lu_storage(m),sensor=lu_storage(y),control=ntuple(_->zeros(n,m),3),
      cross=k.cross ? ntuple(_->zeros(n,m),4) : nothing,
      observation=ntuple(_->zeros(y,n),3),noise=ntuple(_->zeros(n,b),2),
      dVh=zeros(y,y),wG=zeros(n,g),dD=zeros(n,n),dL=zeros(n,n))
end

# Form both Hamiltonian tangents and contract the second variations of the
# mass, control and sensor solves. For Y=A⁻¹B the mixed derivative includes
# -A⁻¹(dA_i*dY_j + dA_j*dY_i). Collect one orientation, then symmetrize.
function hamiltonian_tangents!(o,H,t,k,c,u)
    n,h = size(c.A,1),o.h
    _,d,v,l,_ = t.adj
    _,ja,jb,jg = t.blocks
    A,B = u.pairs
    copyto!(u.R.factors,c.R)
    mul!(u.sensor.factors,c.H,c.H')
    R,sensor = factor!(u.R),factor!(u.sensor)
    rhsB,dBR,wB = u.control
    rhsC,dWC,wC = u.observation
    obs,wH = u.noise
    dVh,dD,dL = u.dVh,u.dD,u.dL
    if k.cross
        NR,rhsN,dNR,wN = u.cross
        rdiv!(copyto!(NR,c.N),R)
    end
    for j in axes(H,1)
        M,dA,dB,dG,dC,dH,dQ,dR = coefficient_direction!(u.coeff,t,j)
        if !iszero(M)
            mul!(dA,M,c.A,-1.,1.)
            mul!(dB,M,c.B,-1.,1.)
            mul!(dG,M,c.G,-1.,1.)
        end
        ldiv!(c.fac,dA)
        ldiv!(c.fac,dB)
        ldiv!(c.fac,dG)
        mass,tmp,dAc,dQc,W = u.small
        mul!(mass,ja,dA',-1.,0.)
        mul!(mass,jb,dB',-1.,1.)
        mul!(mass,jg,dG',-1.,1.)
        # Differentiate C'*(H*H')⁻¹*C and the regulator terms involving R⁻¹.
        mul!(dVh,dH,c.H')
        copyto!(rhsC,dC)
        mul!(rhsC,dVh,c.WC,-1.,1.)
        mul!(rhsC,dVh',c.WC,-1.,1.)
        ldiv!(sensor,copyto!(dWC,rhsC))
        mul!(dD,dC',c.WC)
        mul!(dD,c.C',dWC,1.,1.)
        mul!(obs,c.WC',dH)
        copyto!(rhsB,dB)
        mul!(rhsB,c.BR,dR,-1.,1.)
        mul!(dL,rhsB,c.BR')
        mul!(dL,c.BR,dB',1.,1.)
        rdiv!(copyto!(dBR,rhsB),R)
        mul!(wB,l,dBR)
        copyto!(dAc,dA)
        copyto!(dQc,dQ)
        off = (j-1)*size(A,1)
        if k.cross
            dN = u.coeff.blocks[9]
            copyto!(rhsN,dN)
            mul!(rhsN,NR,dR,-1.,1.)
            rdiv!(copyto!(dNR,rhsN),R)
            mul!(dAc,dB,NR',-1.,1.)
            mul!(dAc,c.BR,rhsN',-1.,1.)
            mul!(dQc,dN,NR',-1.,1.)
            mul!(dQc,NR,rhsN',-1.,1.)
            mul!(wB,t.crossA,dNR,-1.,1.)
            copyto!(A,off+1,rhsN,1,length(rhsN))
            mul!(wN,t.crossQ,dNR,-1.,0.)
            copyto!(B,off+1,wN,1,length(rhsN))
            off += length(rhsN)
        end
        mul!(u.wG,v,dG)
        mul!(wC,dWC,d)
        mul!(wH,d,obs,-1.,0.)
        for (dir,weight) in ((M,mass),(dG,u.wG),(rhsB,wB),(rhsC,wC),(obs,wH))
            copyto!(A,off+1,dir,1,length(dir))
            copyto!(B,off+1,weight,1,length(dir))
            off += length(dir)
        end
        @views begin
            fp,fs = u.filter[:,:,j],u.regulator[:,:,j]
            fp[1:n,1:n] .= (-h).*dA'
            fp[1:n,n+1:end] .= h.*dD
            mul!(tmp,dG,c.G')
            fp[n+1:end,1:n] .= h.*(tmp.+tmp')
            fp[n+1:end,n+1:end] .= h.*dA
            fs[1:n,1:n] .= (-h).*dAc
            fs[1:n,n+1:end] .= h.*dL
            fs[n+1:end,1:n] .= h.*dQc
            fs[n+1:end,n+1:end] .= h.*dAc'
            # The running innovation term is h*tr(Y*X*D*X).
            mul!(W,dD,o.X)
            mul!(tmp,W,o.Y)
            sp = reshape(o.fp.mixed[:,j],n,n)
            sp .= (h/2).*(dQ.+tmp.+tmp')
            mul!(reshape(o.fs.mixed[:,j],n,n),o.X,W,h/2,0.)
        end
    end
    mul!(u.H,A',B)
    H .+= u.H .+ u.H'
end

# With Z=[I;X], W=(E-I)Z and U=I+W_top, the two implicit equations are
# (I-T/2+T²/12) W = T Z and Y U = X + W_bottom. Differentiate both using
# their existing LU factors. K and UL weight their second variations.
function graph_blocks!(b,H,flow,fac,X,Y,L,u,directions)
    n = size(X,1)
    E,T = flow.E,flow.T
    V,W,K,TK,dW,Z,tmp,tmp2 = u.tall
    U,UL,s,dY,work = u.small
    R,S = u.tape
    J,F = b.J,b.flow.F
    i1,i2 = 1:n,n+1:2n
    @views begin
        copyto!(b.L,L)
        copyto!(U,E[i1,i1])
        mul!(U,E[i1,i2],X,1.,1.)
        mul!(UL,U,L)
        copyto!(J,E[i1,i2])
        ldiv!(fac,J)
        fill!(F,0.)
        fill!(Z,0.)
        copyto!(Z[i2,:],X)
        for j in 1:n
            F[j,j] = Z[j,j] = 1.
        end
        ldiv!(fac',F)
        mul!(W,E,Z)
        W .-= Z
        V .= Z .+ 0.5.*W
        mul!(V,T,W,-1/12,1.)
        mul!(K[i1,:],Y,UL,-1.,0.)
        copyto!(K[i2,:],UL)
        ldiv!(flow.den',K)
        mul!(TK,T',K)
        for j in axes(H,1)
            dT = directions[:,:,j]
            mul!(tmp,dT,W)
            mul!(dW,dT,V)
            mul!(dW,T,tmp,-1/12,1.)
            ldiv!(flow.den,dW)
            dU = dW[i1,:]
            copyto!(dY,dW[i2,:])
            mul!(dY,Y,dU,-1.,1.)
            rdiv!(dY,fac)
            b.flow.B[:,j] .= vec(dY)
            copyto!(work,dU)
            ldiv!(fac,work)
            mul!(s,work,L)
            C = reshape(b.flow.C[:,j],n,n)
            C .= .-s.-s'
            tmp2 .= 0.5.*dW .- (1/12).*tmp
            mul!(tmp2,T,dW,-1/12,1.)
            mul!(u.WT,K,tmp2')
            mul!(u.WT,TK,dW',-1/12,1.)
            mul!(s,UL,dU',-1.,0.)
            R[1:4n*n,j] .= vec(dT)
            R[4n*n+1:end,j] .= vec(dY)
            S[1:4n*n,j] .= vec(u.WT)
            S[4n*n+1:end,j] .= vec(s)
        end
    end
    mul!(u.H,R',S)
    H .+= u.H .+ u.H'
end

function feedback_step!(o,H,i,t,k,w,u)
    r = w.r
    node = r.nodes[i]
    P,Pn = r.allP[i],r.allP[i+1]
    S,Sn = r.allS[i],r.allS[i+1]
    o.X .= (P.+Pn)./2
    o.Y .= (S.+Sn)./2
    copyto!(o.D,node.c.D)
    feedback_weights!(t,w,i:i)
    descriptor_vjp!(t,k,node.c)
    hamiltonian_tangents!(o,H,t,k,node.c,u)
    graph_blocks!(o.fp,H,node.fp,r.U[i],P,Pn,w.lp[i],u,u.filter)
    graph_blocks!(o.fs,H,node.fs,r.V[i],Sn,S,w.ls[i],u,u.regulator)
end

function tangent_step!(b,X,dz,W)
    f = b.flow
    mul!(W,f.F,X)
    mul!(b.dx,W,f.F')
    mul!(vec(b.dx),f.B,dz,1.,1.)
end

function tangent_adjoint!(b,stage,X,T,tmp,W)
    f = b.flow
    T .+= b.source
    mul!(stage.dg,f.B',vec(T),1.,1.)
    mul!(stage.dg,f.C',vec(X),1.,1.)
    mul!(W,f.F',T)
    mul!(T,W,f.F)
    T .+= b.source
    mul!(W,b.J,X)
    mul!(tmp,W,b.L)
    T .-= tmp .+ tmp'
    mul!(vec(T),f.C,stage.dz,1.,1.)
end

function feedback_coupling!(nk)
    steps = nk.feedback
    N = length(steps)
    W,T,tmp,Z,terminal = nk.scratch
    fill!(terminal,0.)
    for i in 1:N
        b = nk.blocks[nk.parent[i]]
        tangent_step!(steps[i].fp,i==1 ? terminal : steps[i-1].fp.dx,b.dz,W)
    end
    variable = !isempty(nk.terminal)
    variable && mul!(vec(terminal),nk.terminal,nk.blocks[end].dz)
    for i in N:-1:1
        b = nk.blocks[nk.parent[i]]
        tangent_step!(steps[i].fs,i==N ? terminal : steps[i+1].fs.dx,b.dz,W)
    end
    # Differentiate the two adjoint sources at the averaged moments.
    zeroP = fill!(T,0.)
    for i in 1:N
        o,b = steps[i],nk.blocks[nk.parent[i]]
        dx = i==1 ? zeroP : steps[i-1].fp.dx
        dy = i==N ? terminal : steps[i+1].fs.dx
        Z .= 0.5.*(dx.+o.fp.dx)
        tmp .= 0.5.*(dy.+o.fs.dx)
        mul!(b.dg,o.fp.mixed',vec(Z),2.,1.)
        mul!(b.dg,o.fs.mixed',vec(tmp),2.,1.)
        mul!(W,Z,o.Y)
        mul!(W,o.X,tmp,1.,1.)
        mul!(tmp,o.D,W)
        o.fp.source .= (o.h/2).*(tmp.+tmp')
        mul!(W,Z,o.D)
        mul!(tmp,W,o.X)
        o.fs.source .= (o.h/2).*(tmp.+tmp')
        mul!(vec(o.fp.source),o.fp.mixed,b.dz,1.,1.)
        mul!(vec(o.fs.source),o.fs.mixed,b.dz,1.,1.)
    end
    copyto!(T,terminal)
    fill!(Z,0.)
    for i in N:-1:1
        tangent_adjoint!(steps[i].fp,nk.blocks[nk.parent[i]],
                         i==1 ? Z : steps[i-1].fp.dx,T,tmp,W)
    end
    fill!(T,0.)
    for i in 1:N
        tangent_adjoint!(steps[i].fs,nk.blocks[nk.parent[i]],
                         i==N ? terminal : steps[i+1].fs.dx,T,tmp,W)
    end
    if variable
        T .+= steps[end].fp.dx
        mul!(nk.blocks[end].dg,nk.terminal',vec(T))
    end
end
