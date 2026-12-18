# Only the generated sparse coefficient Jacobians see dual numbers.
# All matrix factorizations and products stay in Float64.
const FD = CT.ForwardDiff
const Direction = FD.Dual{Nothing,Float64,1}

function coefficient_work(a,cols)
    k = a.k
    raw = zeros(k.edges[end])
    blocks = [reshape(view(raw,k.edges[t]+1:k.edges[t+1]),k.sizes[t]) for t in eachindex(k.sizes)]
    ids = [findall(==(c),k.cols) for c in cols]
    (;raw,blocks,ids,rows=k.idx[k.rows],out=Vector{Direction}(undef,length(k.rows)),
      z=Vector{Direction}(undef,length(first(a.w.r.z))),adjoint=similar(raw))
end

function coefficient_direction!(u,t,j)
    fill!(u.raw,0.)
    for l in u.ids[j]
        u.raw[u.rows[l]] = t.nz[l]
    end
    u.blocks
end

# Contract the second derivative of each raw coefficient with its adjoint.
function coefficient_hessian!(H,cols,k,u,z)
    u.z .= FD.Dual{Nothing}.(z,0.)
    for (j,col) in enumerate(cols)
        u.z[col] = FD.Dual{Nothing}(z[col],1.)
        k.jac!(u.out,u.z)
        for l in eachindex(cols), m in u.ids[l]
            H[l,j] += FD.partials(u.out[m])[1]*u.adjoint[u.rows[m]]
        end
        u.z[col] = FD.Dual{Nothing}(z[col],0.)
    end
end

function terminal_block!(b,J,r,weight)
    z = FD.Dual{Nothing}.(r.terminal,0.)
    nz = similar(z,length(r.terminal_nz))
    fill!(J,0.)
    fill!(b.D,0.)
    for j in eachindex(b.dg)
        z[j] = FD.Dual{Nothing}(r.terminal[j],1.)
        r.weight.jac!(nz,z)
        for l in eachindex(nz)
            row,c = r.weight.rows[l],r.weight.cols[l]
            j == 1 && (J[row,c] += FD.value(nz[l]))
            b.D[c,j] += FD.partials(nz[l])[1]*weight[row]
        end
        z[j] = FD.Dual{Nothing}(r.terminal[j],0.)
    end
    sym!(b.D)
end

function open_work(a,cols)
    n,g = a.e.nx,a.k.sizes[4][2]
    p = length(cols)
    (;coeff=coefficient_work(a,cols),fac=lu_storage(n),mats=ntuple(_->zeros(n,n),9),
      wide=ntuple(_->zeros(n,n+g),6),narrow=ntuple(_->zeros(n,g),4),
      tape=ntuple(_->zeros(n*(3n+2g),p),2),H=zeros(p,p))
end

# For scaled A=h*M⁻¹J and G=√h*M⁻¹G_rhs, block elimination of the Padé
# denominator gives R=I-A/2+A²/12 and [F-I U]=R⁻¹[A G]. With V=AU/√12,
# the open-loop step is F X Fᵀ + U Uᵀ + V Vᵀ. Here U and V are local
# diffusion factors. One n-by-n LU suffices.
function open_step!(f,H,i,t,k,w,u)
    r = w.r
    c = r.nodes[i].c
    n = size(c.A,1)
    X,h = r.allP[i],r.dt[i]
    rt,sc = sqrt(h),1/sqrt(12.)
    q = u.coeff
    openloop_weights!(t,w,i:i)
    A,ΛP,ΛF,FX,Wr,dR,tmp,da,Rgrad = u.mats
    Z,K,dZ,dAG,Wag,WZ = u.wide
    V,Wv,dV,lv = u.narrow
    a1,a2 = u.tape
    A .= h.*c.A
    # ΛP includes the half-cost at each adjacent step. w.lp stores ΩP.
    if i == length(r.nodes)
        copyto!(ΛP,r.allS[end])
    else
        ΛP .= w.lp[i+1] .+ (r.dt[i+1]/2).*r.nodes[i+1].c.Q
    end
    ΛP .+= (h/2).*c.Q
    R = u.fac.factors
    mul!(R,A,A)
    R .= R./12 .- 0.5.*A
    for j in 1:n
        R[j,j] += 1
    end
    fac = factor!(u.fac)
    F = f.F
    U = view(Z,:,n+1:size(Z,2))
    @views Z[:,1:n] .= A
    U .= rt.*c.G
    ldiv!(fac,Z)
    copyto!(F,view(Z,:,1:n))
    for j in 1:n
        F[j,j] += 1
    end
    mul!(V,A,U,sc,0.)
    mul!(FX,F,X)
    mul!(ΛF,ΛP,F)
    # K and Wr are the adjoints of the right-hand side and denominator
    # of R*Z=[A G]. Wag weights the descriptor solve in the same units.
    mul!(Wv,ΛP,V,2.,0.)
    @views begin
        mul!(K[:,1:n],ΛP,FX,2.,0.)
        mul!(K[:,n+1:end],ΛP,U,2.,0.)
        mul!(K[:,n+1:end],A',Wv,sc,1.)
        Wag[:,1:n] .= t.blocks[2]./h
        Wag[:,n+1:end] .= t.blocks[4]./rt
    end
    ldiv!(fac',K)
    mul!(Wr,K,Z',-1.,0.)
    dA = view(dAG,:,1:n)
    dG = view(dAG,:,n+1:size(dAG,2))
    dF = view(dZ,:,1:n)
    dU = view(dZ,:,n+1:size(dZ,2))
    for j in eachindex(q.ids)
        M,J,_,G,_,_,Q = coefficient_direction!(q,t,j)
        dA .= h.*J
        dG .= rt.*G
        mul!(dA,M,A,-1.,1.)
        mul!(dG,M,c.G,-rt,1.)
        ldiv!(c.fac,dAG)
        mul!(dR,A,dA)
        mul!(dR,dA,A,1.,1.)
        dR .= dR./12 .- 0.5.*dA
        copyto!(dZ,dAG)
        mul!(dZ,dR,Z,-1.,1.)
        ldiv!(fac,dZ)
        mul!(dV,A,dU,sc,0.)
        mul!(dV,dA,U,sc,1.)
        mul!(tmp,dF,FX')
        mul!(tmp,dU,U',1.,1.)
        mul!(tmp,dV,V',1.,1.)
        B = reshape(view(f.B,:,j),n,n)
        B .= tmp .+ tmp'
        mul!(tmp,dF',ΛF)
        C = reshape(view(f.C,:,j),n,n)
        C .= tmp .+ tmp'
        # The trapezoid weight acts on both the incoming and outgoing P.
        if !iszero(Q)
            mul!(tmp,Q,F)
            mul!(C,F',tmp,h/2,1.)
            C .+= (h/2).*Q
        end
        # The second variation pairs each tangent with its adjoint variation.
        # Pack them as columns for a single matrix product over all directions.
        mul!(tmp,dF,X)
        mul!(view(WZ,:,1:n),ΛP,tmp)
        mul!(view(WZ,:,n+1:size(WZ,2)),ΛP,dU)
        mul!(lv,ΛP,dV)
        mul!(WZ,dR',K,-1.,1.)
        mul!(Rgrad,Wr,dA',1/12,0.)
        mul!(Rgrad,Wv,dU',sc,1.)
        mul!(da,Wag,dAG',-1.,0.)
        off = (j-1)*size(a1,1)
        for (v,wgt) in ((dZ,WZ),(dV,lv),(dA,Rgrad),(M,da))
            copyto!(a1,off+1,v,1,length(v))
            copyto!(a2,off+1,wgt,1,length(v))
            off += length(v)
        end
    end
    mul!(u.H,a1',a2)
    for j in eachindex(q.ids), l in q.ids[j]
        row = q.rows[l]-k.edges[7]
        if 1 <= row <= n*n
            @views u.H[j,:] .+= ((h/2)*t.nz[l]).*f.B[row,:]
        end
    end
    H .+= u.H .+ u.H'
end
