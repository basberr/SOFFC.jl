# Differentiate the filter and regulator Riccati steps to apply the exact reduced
# Hessian for :cost_to_go.

struct RiccatiTangent{R}
    flow::MomentFlow{R}
    J::Matrix{R}       # U⁻¹ r(Θ)₁₂
    L::Matrix{R}       # adjoint pulled back through U
    dx::Matrix{R}
    source::Matrix{R}
    mixed::Matrix{R}   # derivative of the running adjoint source in z
end
RiccatiTangent(n,p,R) = RiccatiTangent(MomentFlow(n,p,R),ntuple(_->zeros(R,n,n),4)...,zeros(R,n*n,p))

struct FeedbackStep{R}
    fp::RiccatiTangent{R}
    fs::RiccatiTangent{R}
    X::Matrix{R}       # P̄
    Y::Matrix{R}       # S̄
    D::Matrix{R}
    h::R
end
FeedbackStep(n,p,h::R) where R = FeedbackStep(RiccatiTangent(n,p,R),RiccatiTangent(n,p,R),
                                   zeros(R,n,n),zeros(R,n,n),zeros(R,n,n),h)

function feedback_work(a,cols)
    R = CT._eltype(a.e)
    k,n,m = a.k,a.e.nx,a.e.nu
    g,y,b = k.sizes[4][2],k.sizes[5][1],k.sizes[6][2]
    p = length(cols)
    # Pairs for M, G, B, optional Nc, observations and observation noise.
    rows = n*(n+g+m+(k.cross ? m : 0)+y+b)
    (;coeff=coefficient_work(a,cols),tall=ntuple(_->zeros(R,2n,n),8),
      filter=zeros(R,2n,2n,p),regulator=zeros(R,2n,2n,p),WT=zeros(R,2n,2n),
      tape=ntuple(_->zeros(R,5n*n,p),2),pairs=ntuple(_->zeros(R,rows,p),2),
      small=ntuple(_->zeros(R,n,n),5),H=zeros(R,p,p),
      R=lu_storage(m,R),sensor=lu_storage(y,R),control=ntuple(_->zeros(R,n,m),3),
      cross=k.cross ? ntuple(_->zeros(R,n,m),4) : nothing,
      observation=ntuple(_->zeros(R,y,n),3),noise=ntuple(_->zeros(R,n,b),2),
      dVh=zeros(R,y,y),wG=zeros(R,n,g),dD=zeros(R,n,n),dL=zeros(R,n,n))
end

# Form both Hamiltonian tangents and contract the second variations of the
# mass, control and sensor solves. For Y=A⁻¹B the mixed derivative includes
# -A⁻¹(dA_i*dY_j + dA_j*dY_i). Collect one orientation, then symmetrize.
function hamiltonian_tangents!(o,H,t,k,c,u)
    n,h = size(c.A,1),o.h
    _, ΓD, ΓW, ΓDu, _ = t.adj
    _,ja,jb,jg = t.blocks
    A,B = u.pairs
    copyto!(u.R.factors,c.R)
    mul!(u.sensor.factors,c.H,c.H')
    R,sensor = factor!(u.R),factor!(u.sensor)
    rhsB,dBR,wB = u.control
    rhsC,dWC,wC = u.observation
    obs,wH = u.noise
    dVh,dD,dDu = u.dVh,u.dD,u.dL
    if k.cross
        NR,rhsN,dNR,wN = u.cross
        rdiv!(copyto!(NR,c.N),R)
    end
    for j in axes(H,1)
        M,dA,dB,dG,dC,dH,dQ,dR = coefficient_direction!(u.coeff,t,j)
        if !iszero(M)
            mul!(dA,M,c.A,-1,1)
            mul!(dB,M,c.B,-1,1)
            mul!(dG,M,c.G,-1,1)
        end
        mass_solve!(c.fac,dA,t)
        mass_solve!(c.fac,dB,t)
        mass_solve!(c.fac,dG,t)
        mass,tmp,dAc,dQc,W = u.small
        mul!(mass,ja,dA',-1,0)
        mul!(mass,jb,dB',-1,1)
        mul!(mass,jg,dG',-1,1)
        # Differentiate C'*(H*H')⁻¹*C and the regulator terms involving R⁻¹.
        mul!(dVh,dH,c.H')
        copyto!(rhsC,dC)
        mul!(rhsC,dVh,c.WC,-1,1)
        mul!(rhsC,dVh',c.WC,-1,1)
        ldiv!(sensor,copyto!(dWC,rhsC))
        mul!(dD,dC',c.WC)
        mul!(dD,c.C',dWC,1,1)
        mul!(obs,c.WC',dH)
        copyto!(rhsB,dB)
        mul!(rhsB,c.BR,dR,-1,1)
        mul!(dDu,rhsB,c.BR')
        mul!(dDu,c.BR,dB',1,1)
        rdiv!(copyto!(dBR,rhsB),R)
        mul!(wB,ΓDu,dBR)
        copyto!(dAc,dA)
        copyto!(dQc,dQ)
        off = (j-1)*size(A,1)
        if k.cross
            dNc = u.coeff.blocks[9]
            copyto!(rhsN,dNc)
            mul!(rhsN,NR,dR,-1,1)
            rdiv!(copyto!(dNR,rhsN),R)
            mul!(dAc,dB,NR',-1,1)
            mul!(dAc,c.BR,rhsN',-1,1)
            mul!(dQc,dNc,NR',-1,1)
            mul!(dQc,NR,rhsN',-1,1)
            mul!(wB,t.crossA,dNR,-1,1)
            copyto!(A,off+1,rhsN,1,length(rhsN))
            mul!(wN,t.crossQ,dNR,-1,0)
            copyto!(B,off+1,wN,1,length(rhsN))
            off += length(rhsN)
        end
        mul!(u.wG,ΓW,dG)
        mul!(wC,dWC,ΓD)
        mul!(wH,ΓD,obs,-1,0)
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
            fs[1:n,n+1:end] .= h.*dDu
            fs[n+1:end,1:n] .= h.*dQc
            fs[n+1:end,n+1:end] .= h.*dAc'
            # Differentiate h tr(S̄ P̄ D P̄) at fixed P̄ and S̄.
            mul!(W,dD,o.X)
            mul!(tmp,W,o.Y)
            sp = reshape(o.fp.mixed[:,j],n,n)
            sp .= (h/2).*(dQ.+tmp.+tmp')
            mul!(reshape(o.fs.mixed[:,j],n,n),o.X,W,h/2,0)
        end
    end
    mul!(u.H,A',B)
    H .+= u.H .+ u.H'
end

# Differentiate (I − Θ/2 + Θ²/12) Δ = Θ Z₀ and Xout * U = Xin + Δ_bottom
# with the existing LU factors. K and UΩ weight their second variations.
function graph_blocks!(b, H, flow, fac, Xin, Xout, Ω, u, directions)
    n = size(Xin, 1)
    pade, Θ = flow.E, flow.T
    twelfth = inv(eltype(Θ)(12))
    Z, Δ, K, ΘtK, dΔ, Z0, tmp, tmp2 = u.tall
    U, UΩ, s, dXout, work = u.small
    R, S = u.tape
    J, F = b.J, b.flow.F
    i1, i2 = 1:n, n+1:2n
    @views begin
        copyto!(b.L, Ω)
        copyto!(U, pade[i1, i1])
        mul!(U, pade[i1, i2], Xin, 1, 1)
        mul!(UΩ, U, Ω)
        copyto!(J, pade[i1, i2])
        ldiv!(fac, J)
        fill!(F, 0.)
        fill!(Z0, 0.)
        copyto!(Z0[i2, :], Xin)
        for j in 1:n
            F[j, j] = Z0[j, j] = 1.
        end
        ldiv!(fac', F)
        mul!(Δ, pade, Z0)
        Δ .-= Z0
        Z .= Z0 .+ Δ ./ 2
        mul!(Z, Θ, Δ, -twelfth, 1)
        mul!(K[i1, :], Xout, UΩ, -1, 0)
        copyto!(K[i2, :], UΩ)
        ldiv!(flow.den', K)
        mul!(ΘtK, Θ', K)
        for j in axes(H, 1)
            dΘ = directions[:, :, j]
            # B dΔ = dΘ Z − Θ dΘ Δ / 12 at fixed Xin, B = I − Θ/2 + Θ²/12.
            mul!(tmp, dΘ, Δ)
            mul!(dΔ, dΘ, Z)
            mul!(dΔ, Θ, tmp, -twelfth, 1)
            ldiv!(flow.den, dΔ)
            # dXout U = dV − Xout dU.
            dU = dΔ[i1, :]
            copyto!(dXout, dΔ[i2, :])
            mul!(dXout, Xout, dU, -1, 1)
            rdiv!(dXout, fac)
            b.flow.B[:, j] .= vec(dXout)
            copyto!(work, dU)
            ldiv!(fac, work)
            mul!(s, work, Ω)
            C = reshape(b.flow.C[:, j], n, n)
            C .= .-s.-s'
            tmp2 .= dΔ ./ 2 .- twelfth .* tmp
            mul!(tmp2, Θ, dΔ, -twelfth, 1)
            mul!(u.WT, K, tmp2')
            mul!(u.WT, ΘtK, dΔ', -twelfth, 1)
            mul!(s, UΩ, dU', -1, 0)
            R[1:4n*n, j] .= vec(dΘ)
            R[4n*n+1:end, j] .= vec(dXout)
            S[1:4n*n, j] .= vec(u.WT)
            S[4n*n+1:end, j] .= vec(s)
        end
    end
    mul!(u.H, R', S)
    H .+= u.H .+ u.H'
end

function feedback_step!(o,H,i,t,k,w,u)
    r = w.r
    node = r.nodes[i]
    P,Pn = r.allP[i],r.allP[i+1]
    S,Sn = r.allS[i],r.allS[i+1]
    P̄, S̄ = o.X, o.Y
    P̄ .= (P.+Pn)./2
    S̄ .= (S.+Sn)./2
    copyto!(o.D,node.c.D)
    feedback_weights!(t,w,i:i)
    descriptor_vjp!(t,k,node.c)
    hamiltonian_tangents!(o,H,t,k,node.c,u)
    ΩP, ΩS = w.lp[i], w.ls[i]
    graph_blocks!(o.fp,H,node.fp,r.U[i],P,Pn,ΩP,u,u.filter)
    graph_blocks!(o.fs,H,node.fs,r.V[i],Sn,S,ΩS,u,u.regulator)
end

function tangent_step!(b,X,dz,W)
    f = b.flow
    mul!(W,f.F,X)
    mul!(b.dx,W,f.F')
    mul!(vec(b.dx),f.B,dz,1,1)
end

# X is dXin and T carries dΛ. Differentiate Ω = U⁻¹ Λ U⁻ᵀ using b.L = Ω.
function tangent_adjoint!(b,stage,X,T,tmp,W)
    f = b.flow
    T .+= b.source
    mul!(stage.dg,f.B',vec(T),1,1)
    mul!(stage.dg,f.C',vec(X),1,1)
    mul!(W,f.F',T)
    mul!(T,W,f.F)
    T .+= b.source
    mul!(W,b.J,X)
    mul!(tmp,W,b.L)
    T .-= tmp .+ tmp'
    mul!(vec(T),f.C,stage.dz,1,1)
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
        mul!(b.dg,o.fp.mixed',vec(Z),2,1)
        mul!(b.dg,o.fs.mixed',vec(tmp),2,1)
        mul!(W,Z,o.Y)
        mul!(W,o.X,tmp,1,1)
        mul!(tmp,o.D,W)
        o.fp.source .= (o.h/2).*(tmp.+tmp')
        mul!(W,Z,o.D)
        mul!(tmp,W,o.X)
        o.fs.source .= (o.h/2).*(tmp.+tmp')
        mul!(vec(o.fp.source),o.fp.mixed,b.dz,1,1)
        mul!(vec(o.fs.source),o.fs.mixed,b.dz,1,1)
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
