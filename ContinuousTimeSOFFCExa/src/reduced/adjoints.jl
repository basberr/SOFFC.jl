# Differentiate the moment cost through the filter and regulator recursions and
# accumulate gradients in the mean variables.

# Ω = U⁻¹ Λ U⁻ᵀ using the factors from the forward evaluation.
function congruence!(Ω, U, Λ)
    ldiv!(U, copyto!(Ω, Λ))
    sym!(rdiv!(Ω, U'))
end

# D P S = Cᵀ ((WC P) S), with WC = (H Hᵀ)⁻¹ C.
function observation_source!(out,c,P,S,tmp)
    y = size(c.C,1)
    if 2y <= size(P,1)
        X,Y = view(tmp,1:y,:),view(tmp,y+1:2y,:)
        mul!(X,c.WC,P)
        mul!(Y,X,S)
        mul!(out,c.C',Y)
    else
        mul!(tmp,c.D,P)
        mul!(out,tmp,S)
    end
end

# Each midpoint contributes half its cost weight to each endpoint.
# Add the output half before transferring Λ, then the input half after.
function filter_adjoint!(w)
    r = w.r
    P, S = r.allP, r.allS
    P̄, S̄, halfWP, tmp, ΛP = w.seq
    UP, ΩP = r.U, w.lp
    copyto!(ΛP, S[end])
    for i in reverse(eachindex(r.nodes))
        P̄ .= (P[i] .+ P[i+1]) ./ 2
        S̄ .= (S[i] .+ step_weight(r,i)) ./ 2
        c = r.nodes[i].c
        # Wᴾ/2 = h (Q + D P̄ S̄ + S̄ P̄ D) / 2.
        observation_source!(tmp,c,P̄,S̄,halfWP)
        halfWP .= (r.dt[i]/2) .* (c.Q .+ tmp .+ tmp')
        hasproperty(r,:prices) && (ΛP .+= r.prices[i+1])
        ΛP .+= halfWP
        congruence!(ΩP[i], UP[i], ΛP)
        ΛP .= ΩP[i] .+ halfWP
    end
end

function regulator_adjoint!(w,Σ=get(w,:estimate,nothing))
    r = w.r
    P = r.allP
    t = first(w.chunk)
    P̄, tmp, halfWS, ΛS = t.x, t.tmp, t.y, w.seq[6]
    US, ΩS = r.V, w.ls
    fill!(ΛS, 0.)
    for j in eachindex(r.nodes)
        P̄ .= (P[j] .+ P[j+1]) ./ 2
        # Wˢ/2 = h P̄ D P̄ / 2.
        innovation!(halfWS,r.nodes[j].c,P̄,tmp)
        halfWS .*= r.dt[j]/2
        ΛS .+= halfWS
        congruence!(ΩS[j], US[j], ΛS)
        ΛS .= ΩS[j] .+ halfWS
        # After the right half of the innovation, the node adjoint is
        # the covariance of the estimate. Save it when the caller needs it.
        isnothing(Σ) || sym!(copyto!(Σ[j+1],ΛS))
    end
end

function adjoints!(w)
    riccati_pair!(filter_adjoint!,regulator_adjoint!,w)
    w.seq[6]
end

# Δ = Z₁ − Z₀, Z = (Z₀ + Z₁)/2 − ΘΔ/12. Each stack [M1; M2] below
# contributes to the gradients of the drift A, source W and weight D.
function graph_add!(work, ΓA, ΓD, ΓW, f, Xin, Ω, h)
    Z, Δ, tmp = work.Z, work.delta, work.tmp
    n = size(Xin, 1)
    Θ, pade = f.T, f.E
    @views begin
        copyto!(Δ, pade[:, 1:n])
        mul!(Δ, pade[:, n+1:end], Xin, 1, 1)
        Δ[n+1:end, :] .-= Xin
        for i in 1:n
            Δ[i, i] -= 1
        end
        Z .= Δ ./ 2
        Z[n+1:end, :] .+= Xin
        for i in 1:n
            Z[i, i] += 1
        end
    end
    mul!(Z, Θ, Δ, -inv(eltype(Θ)(12)), 1)
    # Sum over [M1; M2] = Z and Δ/√12, scaling Δ in place.
    Δ ./= sqrt(eltype(Δ)(12))
    for B in (Z, Δ)
        M1, M2 = view(B, 1:n, :), view(B, n+1:2n, :)
        mul!(tmp, M1, Ω)
        mul!(ΓA, tmp, M2', 2h, 1)
        mul!(ΓW, tmp, M1', h, 1)
        if !isnothing(ΓD)
            mul!(tmp, M2, Ω)
            mul!(ΓD, tmp, M2', -h, 1)
        end
    end
    nothing
end

function add_weights!(work, w, i)
    r = w.r
    P, S = r.allP, r.allS
    P̄, S̄, tmp = work.x, work.y, work.tmp
    ΓA, ΓD, ΓW, ΓDu, ΓQ = work.adj
    node, h = r.nodes[i], r.dt[i]
    foreach(B->fill!(B, 0.), work.weights)
    ΓAp, ΓDp, ΓWp, ΓAs, ΓDs, ΓWs = work.weights
    ΩP, ΩS = w.lp[i], w.ls[i]
    graph_add!(work, ΓAp, ΓDp, ΓWp, node.fp, P[i], ΩP, h)
    graph_add!(work, ΓAs, ΓDs, ΓWs, node.fs, step_weight(r,i), ΩS, h)
    P̄ .= (P[i] .+ P[i+1]) ./ 2
    S̄ .= (S[i] .+ step_weight(r,i)) ./ 2
    # The regulator slots are Aᵀ, Q, Du, so transpose its drift weight.
    ΓA .+= ΓAp .+ ΓAs'
    if length(work.blocks) > 8
        # The regulator uses the shifted drift A − B R⁻¹ Ncᵀ.
        work.crossA .+= ΓAs'
        work.crossQ .+= ΓWs
    end
    # Reuse ΓAp for hP̄ and overwrite S̄ only after its last read.
    # The direct terms are hP̄ on Q and hP̄ S̄ P̄ on D.
    directQ, directD = ΓAp, S̄
    directQ .= h .* P̄
    mul!(tmp, directQ, S̄)
    mul!(directD, tmp, P̄)
    ΓD .+= sym!(ΓDp) .+ directD
    ΓW .+= sym!(ΓWp)
    ΓDu .+= sym!(ΓDs)
    ΓQ .+= sym!(ΓWs) .+ directQ
    nothing
end

function feedback_weights!(work,w,steps)
    foreach(A->fill!(A,0.),work.adj)
    if length(work.blocks) > 8
        fill!(work.crossA,0.)
        fill!(work.crossQ,0.)
    end
    for j in steps
        add_weights!(work,w,j)
    end
end

function descriptor_vjp!(work, k, c)
    ΓA, ΓD, ΓW, ΓDu, ΓQ = work.adj
    jm, ja, jb, jg, jc, jh, jq, jr = work.blocks
    ZB, ZC, Nc = c.BR, c.WC, c.N
    fill!(jm,0.)
    mass_pullback!(work,c.fac,copyto!(ja,ΓA),c.A)
    mul!(jb, ΓDu, ZB, 2, 0)
    if k.cross
        Z = c.R \ Nc'
        jb .-= work.crossA*Z'
    end
    mass_pullback!(work,c.fac,jb,c.B)
    mul!(jg, ΓW, c.G, 2, 0)
    mass_pullback!(work,c.fac,jg,c.G)
    mul!(jc, ZC, ΓD, 2, 0)
    mul!(work.sensor, jc, ZC')
    mul!(jh, work.sensor, c.H, -1, 0)
    mul!(work.BT, ZB', ΓDu)
    mul!(jr, work.BT, ZB, -1, 0)
    if k.cross
        # Reverse the two shifts Ac=A-B*Z, Qc=Q-Nc*Z, Z=R\Nc'.
        U = c.R \ (c.B'*work.crossA + Nc'*work.crossQ)
        work.blocks[9] .= -work.crossQ*Z' - U'
        jr .+= U*Z'
    end
    copyto!(jq, ΓQ)
    nothing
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

# Local control curvature combines the second variation of G*G' with
# the coefficient Hessians weighted by their adjoints.
function control_curvature!(Hu,work,k,c,z)
    J,nz,ΓW = work.noise,work.nz,work.adj[3]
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
        massWeight = work.tmp
        mass_solve!(c.fac',copyto!(massWeight,ΓW),work)
        mass_solve!(c.fac',massWeight',work)
        for D in eachslice(J;dims=3)
            mul!(work.tmpG,massWeight,D)
            mul!(Hu,D',work.tmpG,2,1)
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
    # ΓQf = P_N from the terminal trace, plus ΛS_N when S_N = Qf.
    if hasproperty(w,:estimate)
        # The chance objective already ran the regulator adjoint at this point.
        filter_adjoint!(w)
        ΓQf = copyto!(w.seq[6],w.estimate[end])
    else
        ΓQf = k.openloop ? openloop_adjoint!(w) : adjoints!(w)
    end
    if !(r.weight isa AbstractMatrix)
        k.openloop || (ΓQf .+= r.P[end])
        terminal_pullback!(out,e,r,ΓQf)
    end
    Threads.@threads for t in eachindex(w.chunk)
        work = w.chunk[t]
        for i in t:length(w.chunk):e.M
            steps = interval_steps(r,i)
            c,z = r.nodes[first(steps)].c,r.z[i]
            if k.openloop
                openloop_weights!(work,w,steps)
            else
                feedback_weights!(work,w,steps)
                descriptor_vjp!(work,k,c)
            end
            k.jac!(work.nz,z)
            contract_jacobian!(w.grads[i],work,k)
            control_curvature!(Hu[i],work,k,c,z)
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
                left = left_column(e,i,j)
                left == 0 || (out[left] += g[j]/2)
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
