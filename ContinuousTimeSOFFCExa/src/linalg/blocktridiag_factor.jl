# Factor the block-tridiagonal KKT system and compute its inertia, with a sparse
# fallback for failed pivots.

# Reuse LAPACK work buffers across stages and thread chunks.
for (T, routine) in ((Float32, :ssytrf_), (Float64, :dsytrf_))
    @eval function _sytrf!(A::AbstractMatrix{$T}, ipiv::AbstractVector{LinearAlgebra.BlasInt},
                           work::Vector{$T}, n=size(A,1), lwork=length(work))
        info = Ref{LinearAlgebra.BlasInt}(0)
        ccall((LinearAlgebra.BLAS.@blasfunc($routine), LinearAlgebra.LAPACK.liblapack), Cvoid,
            (Ref{UInt8}, Ref{LinearAlgebra.BlasInt}, Ptr{$T}, Ref{LinearAlgebra.BlasInt},
             Ptr{LinearAlgebra.BlasInt}, Ptr{$T}, Ref{LinearAlgebra.BlasInt},
             Ref{LinearAlgebra.BlasInt}, Clong),
            UInt8('L'), n, A, max(n,stride(A,2)), ipiv, work, lwork, info, 1)
        return Int(info[])
    end
end

function _sytrf_lwork(::Type{T}, n) where T
    n == 0 && return 1
    work = zeros(T,1)
    _sytrf!(zeros(T,1,1), zeros(LinearAlgebra.BlasInt,1), work, n, -1)
    max(1,Int(work[1]))
end

# Numerical inertia (positive, zero, negative) of a lower Bunch-Kaufman factor.
# A rank-deficient block can have a nonzero last pivot after rounding.
function _bk_inertia(A::AbstractMatrix, ipiv::AbstractVector{LinearAlgebra.BlasInt},
    rtol::Float64=max(1e-14,4.0eps(eltype(A))))
    n = size(A, 1)
    n == 0 && return (0, 0, 0)
    max_d = 0.0
    k = 1
    @inbounds while k <= n
        if ipiv[k] > 0
            max_d = max(max_d, abs(A[k, k]))
            k += 1
        else
            max_d = max(max_d, abs(A[k, k]), abs(A[k+1, k+1]), abs(A[k+1, k]))
            k += 2
        end
    end
    max_d == 0.0 && return (0, n, 0)
    # Scale down for tiny-scaled problems, but never scale up past rtol so huge
    # barrier diagonals (~1e12 near active bounds) do not mask O(1) pivots.
    tol = rtol * min(1.0, max_d)
    np = 0; nz = 0; nn = 0
    k = 1
    @inbounds while k <= n
        if ipiv[k] > 0
            d = A[k, k]
            if d > tol
                np += 1
            elseif d < -tol
                nn += 1
            else
                nz += 1
            end
            k += 1
        else
            a = Float64(A[k, k]); c = Float64(A[k+1, k+1]); b = Float64(A[k+1, k])
            det2 = a * c - b * b
            if det2 < -tol * tol
                np += 1; nn += 1
            else
                tr2 = a + c
                disc = sqrt(max(0.0, (a - c)^2 + 4.0 * b * b))
                l1 = 0.5 * (tr2 + disc); l2 = 0.5 * (tr2 - disc)
                for l in (l1, l2)
                    if l > tol; np += 1 elseif l < -tol; nn += 1 else nz += 1 end
                end
            end
            k += 2
        end
    end
    return (np, nz, nn)
end

# Shared sequential Bunch-Kaufman forward block-tridiagonal factorisation for
# both condensed (sw = B.swB, off = 0) and uncondensed (sw = B.swF, off = nI).
# Expects sw.Mmat[:,:,b] to already hold the stage-b diagonal block.
# Returns (np, n0, nn) on success, or nothing if any stage pivot is singular.
function _sweep_factor!(sw::_BTSweep, ev::Matrix, M::Int, nc::Int)
    Mmat, ipiv, Y, work, off = sw.Mmat, sw.ipiv, sw.Y, sw.work, sw.off
    np = 0; n0 = 0; nn = 0
    for b in 1:M
        Mb = view(Mmat, :, :, b)
        if b > 1
            Yp = view(Y, :, :, b - 1)
            @inbounds for j in 1:nc, i in j:nc
                Mb[off+nc+i, off+nc+j] -= ev[i, b-1] * Yp[off+i, j]
            end
        end
        info = _sytrf!(Mb, view(ipiv, :, b), work)
        info != 0 && return nothing
        p, z, ng = _bk_inertia(Mb, view(ipiv, :, b))
        z > 0 && return nothing
        np += p; n0 += z; nn += ng
        if b < M
            Yb = view(Y, :, :, b)
            fill!(Yb, 0.0)
            @inbounds for j in 1:nc
                Yb[off+j, j] = ev[j, b]
            end
            LinearAlgebra.LAPACK.sytrs!('L', Mb, view(ipiv, :, b), Yb)
            all(isfinite, Yb) || return nothing
        end
    end
    return (np, n0, nn)
end

# Lazy sparse direct fallback when a stage pivot fails (even if K_y is invertible)
function _activate_fallback!(B::AbstractBlockTridiagSolver)
    if B.fallback === nothing
        T, o = _solver_and_options(:auto, Dict{Symbol,Any}())
        B.fallback = _make_linear_solver(T, B.csc; opt=o, logger=MadNLP.MadNLPLogger())
    end
    MadNLP.factorize!(B.fallback)
    B.in_pos, B.in_zero, B.in_neg = MadNLP.inertia(B.fallback)
    B.use_fallback = true
    B.nfallback += 1
    return B
end

# Level 1 via block-triangular defining-row elimination (when n_w > 0 and K_rr == 0).
# Returns true if all stages succeeded; false falls back to dense Bunch-Kaufman on K_II.
function _factor_level1_def!(B::BlockTridiagSolver{T}, def::_BTDef) where T
    nz = B.csc.nzval
    mp, l1 = B.map, B.l1
    nu, nw, nC, nIB = def.nu, def.nw, def.nC, B.nIB
    ch, MB, posBB, bcols = B.ch, B.swB.Mmat, mp.posBB, mp.bcols
    in_I, ok_I = l1.in_I, l1.ok_I
    @batch per=thread for c in 1:B.nch
        V = def.V_ch[c]
        KCC = def.KCC_ch[c]
        wku = def.work_u[c]
        for b in ch[c]:ch[c+1]-1
            # 1. Require K_rr == 0 (no dual regularization on defining rows)
            ok = true
            @inbounds for q in def.posKrr[b]
                if nz[q] != 0.0
                    ok = false; break
                end
            end
            if !ok
                ok_I[b] = false; continue
            end
            # 2. Factor diagonal blocks of J_ww (with growth guard: if a pivot is
            #    tiny relative to the stage block, fall back to dense Bunch-Kaufman
            #    so S = -J_ww^-1 J_wC cannot cause catastrophic cancellation in K_CC)
            Jd = view(def.Jdiag, :, b)
            Jp = view(def.Jpiv, :, b)
            fill!(Jd, 0.0)
            @inbounds for (q, fidx) in def.posJdiag[b]; Jd[fidx] += nz[q]; end
            max_j = 0.0
            @inbounds for idx in eachindex(Jd); max_j = max(max_j, abs(Jd[idx])); end
            @inbounds for (q, _, _) in def.posJlow[b]; max_j = max(max_j, abs(nz[q])); end
            @inbounds for (q, _, _) in def.posJwC[b]; max_j = max(max_j, abs(nz[q])); end
            @inbounds for (q, _, _) in def.posHww[b]; max_j = max(max_j, abs(nz[q])); end
            pivot_tol = max(1e-6,32.0eps(T))
            j_tol = pivot_tol * max_j
            if max_j == 0.0
                ok_I[b] = false; continue
            end
            @inbounds for k in 1:def.nblk
                s, e = def.blk_start[k], def.blk_end[k]
                sz = e - s + 1
                if sz == 1
                    if abs(Jd[def.blk_off[k] + 1]) <= j_tol
                        ok = false; break
                    end
                else
                    if !_lu_small!(Jd, def.blk_off[k], Jp, s - 1, sz, pivot_tol)
                        ok = false; break
                    end
                end
            end
            if !ok
                ok_I[b] = false; continue
            end
            # 3. Solve J_ww * S_b = -J_wC and guard relative Frobenius amplification ||S_b||_F^2 / ||J_wC||_F^2
            Sb = view(def.S, :, :, b)
            fill!(Sb, 0.0)
            norm2_JwC = 0.0
            @inbounds for (q, rw, cC) in def.posJwC[b]
                v = nz[q]
                Sb[rw, cC] -= v
                norm2_JwC += v * v
            end
            _jww_solve_N_mat!(def, b, nz, Sb)
            norm2_S = 0.0
            @inbounds for idx in eachindex(Sb); v = Sb[idx]; norm2_S += v * v; end
            if !isfinite(norm2_S) || norm2_S > 1e6 * max(1.0, norm2_JwC)
                ok_I[b] = false; continue
            end
            # 4. Form V = 0.5 * H_ww * S_b + K_Cw'
            fill!(V, 0.0)
            @inbounds for (q, cC, rw) in def.posKCw[b]; V[rw, cC] += nz[q]; end
            @inbounds for (q, r, col) in def.posHww[b]
                v = 0.5 * nz[q]
                if r == col
                    for j in 1:nC; V[r, j] += v * Sb[r, j]; end
                else
                    for j in 1:nC
                        V[r, j] += v * Sb[col, j]
                        V[col, j] += v * Sb[r, j]
                    end
                end
            end
            # 5. Form K_CC = [K_uu K_uB; K_uB' 0] + S_b' V + V' S_b (lower triangle)
            fill!(KCC, 0.0)
            @inbounds for (q, r, col) in def.posKuu[b]; KCC[r, col] += nz[q]; end
            @inbounds for (q, ru, cB) in def.posKuB[b]; KCC[nu + cB, ru] += nz[q]; end
            BLAS.syr2k!('L', 'T', one(T), Sb, V, one(T), KCC)
            # 6. Condense u (size nu) onto B_cols
            pu = 0; ngu = 0
            if nu > 0
                Kuub = view(def.Kuu, :, :, b)
                @inbounds for j in 1:nu, i in j:nu
                    Kuub[i, j] = KCC[i, j]
                end
                info = _sytrf!(Kuub, view(def.ipiv_u, :, b), wku)
                if info != 0
                    ok_I[b] = false; continue
                end
                pu, zu, ngu = _bk_inertia(Kuub, view(def.ipiv_u, :, b))
                if zu > 0
                    ok_I[b] = false; continue
                end
                if nIB > 0
                    KuBb = view(def.KuB, :, :, b)
                    WuBb = view(def.WuB, :, :, b)
                    @inbounds for j in 1:nIB, i in 1:nu
                        KuBb[i, j] = KCC[nu + j, i]
                    end
                    copyto!(WuBb, KuBb)
                    LinearAlgebra.LAPACK.sytrs!('L', Kuub, view(def.ipiv_u, :, b), WuBb)
                    BLAS.gemm!('T', 'N', -one(T), KuBb, WuBb, one(T), view(KCC, nu+1:nC, nu+1:nC))
                end
            end
            # 7. Scatter K_BB + Schur update into B.swB.Mmat[:,:,b]
            KbBB = view(MB, :, :, b)
            fill!(KbBB, 0.0)
            @inbounds for (q, r, col) in posBB[b]; KbBB[r, col] += nz[q]; end
            @inbounds for j in 1:nIB
                bj = bcols[j]
                for i in j:nIB
                    KbBB[bcols[i], bj] += KCC[nu + i, nu + j]
                end
            end
            in_I[1, b] = nw + pu; in_I[2, b] = 0; in_I[3, b] = nw + ngu
            ok_I[b] = true
        end
    end
    return all(ok_I)
end

function MadNLP.factorize!(B::BlockTridiagSolver{T}) where T
    nz = B.csc.nzval
    M, nc, nI, nIB = B.M, B.nc, B.nI, B.nIB
    mp, l1, ev = B.map, B.l1, B.ev
    B.use_fallback = false
    B.use_def = false

    # Read actual inter-stage coupling entries E_b (supports arbitrary nlp_scaling)
    @inbounds for b in 1:M-1, j in 1:nc
        q = mp.posE[j, b]
        ev[j, b] = q > 0 ? nz[q] : 0.0
    end

    # Level 1: try structured defining-row elimination first (when n_w > 0);
    # otherwise (or on fallback) run parallel dense Bunch-Kaufman on K_II.
    condensed = false
    if B.def !== nothing
        if _factor_level1_def!(B, B.def)
            B.use_def = true
            condensed = true
        end
    end
    if !condensed && nI > 0
        ch = B.ch
        KII, ipivI, KIB, WIB, MB = l1.KII, l1.ipivI, l1.KIB, l1.WIB, B.swB.Mmat
        posII, posIB, posBB, bcols = mp.posII, mp.posIB, mp.posBB, mp.bcols
        workI, schurI, in_I, ok_I = l1.workI, l1.schurI, l1.in_I, l1.ok_I
        @batch per=thread for c in 1:B.nch
            wk = workI[c]
            sc = schurI[c]
            for b in ch[c]:ch[c+1]-1
                KbII = view(KII, :, :, b)
                KbIB = view(KIB, :, :, b)
                WbIB = view(WIB, :, :, b)
                KbBB = view(MB, :, :, b)
                fill!(KbII, 0.0); fill!(KbIB, 0.0); fill!(KbBB, 0.0)
                @inbounds for (q, r, col) in posII[b]; KbII[r, col] += nz[q]; end
                @inbounds for (q, r, col) in posIB[b]; KbIB[r, col] += nz[q]; end
                @inbounds for (q, r, col) in posBB[b]; KbBB[r, col] += nz[q]; end
                info = _sytrf!(KbII, view(ipivI, :, b), wk)
                if info != 0
                    ok_I[b] = false
                    continue
                end
                p, z, ng = _bk_inertia(KbII, view(ipivI, :, b))
                if z > 0
                    ok_I[b] = false
                    continue
                end
                in_I[1, b] = p; in_I[2, b] = z; in_I[3, b] = ng
                if nIB > 0
                    copyto!(WbIB, KbIB)
                    LinearAlgebra.LAPACK.sytrs!('L', KbII, view(ipivI, :, b), WbIB)
                    BLAS.gemm!('T', 'N', -one(T), KbIB, WbIB, zero(T), sc)
                    @inbounds for j in 1:nIB
                        bj = bcols[j]
                        for i in j:nIB
                            KbBB[bcols[i], bj] += sc[i, j]
                        end
                    end
                end
                ok_I[b] = true
            end
        end
        condensed = all(ok_I)
    elseif nI == 0
        MB, posBB = B.swB.Mmat, mp.posBB
        for b in 1:M
            KbBB = view(MB, :, :, b)
            fill!(KbBB, 0.0)
            @inbounds for (q, r, col) in posBB[b]; KbBB[r, col] += nz[q]; end
        end
        condensed = true
    end

    B.condensed = condensed
    np = 0; n0 = 0; nn = 0
    if condensed
        if nI > 0
            @inbounds for b in 1:M
                np += l1.in_I[1, b]; n0 += l1.in_I[2, b]; nn += l1.in_I[3, b]
            end
        end
        res = _sweep_factor!(B.swB, ev, M, nc)
        res === nothing && return _activate_fallback!(B)
        np += res[1]; n0 += res[2]; nn += res[3]
    else
        swF = B.swF
        if swF === nothing
            swF = _BTSweep(eltype(B.csc),B.nb, nc, M, nI)
            B.swF = swF
        end
        for b in 1:M
            Mb = view(swF.Mmat, :, :, b)
            fill!(Mb, 0.0)
            @inbounds for (q, r, col) in mp.posII[b]; Mb[r, col] += nz[q]; end
            @inbounds for (q, r, col) in mp.posIB_full[b]; Mb[nI+col, r] += nz[q]; end
            @inbounds for (q, r, col) in mp.posBB[b]; Mb[nI+r, nI+col] += nz[q]; end
        end
        res = _sweep_factor!(swF, ev, M, nc)
        res === nothing && return _activate_fallback!(B)
        np, n0, nn = res
    end

    # Optional global border (nG > 0)
    if B.nG > 0
        bd = B.border
        fill!(bd.CG, 0.0); fill!(bd.SG, 0.0)
        @inbounds for (q, r, col) in mp.posGG; bd.SG[r, col] += nz[q]; end
        @inbounds for b in 1:M
            for (q, g, li) in mp.posGI[b]; bd.CG[mp.idxI[li, b], g] += nz[q]; end
            for (q, g, lb) in mp.posGB[b]; bd.CG[mp.idxB[lb, b], g] += nz[q]; end
        end
        copyto!(bd.VG, bd.CG)
        for g in 1:B.nG
            _solve_tridiag!(B, view(bd.VG, :, g))
        end
        BLAS.gemm!('T', 'N', -one(T), bd.CG, bd.VG, one(T), bd.SG)
        info = _sytrf!(bd.SG, bd.ipivG, bd.workG)
        info != 0 && return _activate_fallback!(B)
        p, z, ng = _bk_inertia(bd.SG, bd.ipivG)
        z > 0 && return _activate_fallback!(B)
        np += p; n0 += z; nn += ng
    end

    B.in_pos = np; B.in_zero = n0; B.in_neg = nn
    return B
end
