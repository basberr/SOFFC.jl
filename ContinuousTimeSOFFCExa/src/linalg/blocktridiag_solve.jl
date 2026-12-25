# Shared sequential forward + backward sweep for sw.r (already populated).
function _sweep_solve!(sw::_BTSweep, ev::Matrix, tmp_x::Vector, M::Int, nc::Int)
    Mmat, ipiv, Y, r, off = sw.Mmat, sw.ipiv, sw.Y, sw.r, sw.off
    for b in 1:M
        rb = view(r, :, b)
        if b > 1
            @inbounds for j in 1:nc
                rb[off+nc+j] -= ev[j, b-1] * r[off+j, b-1]
            end
        end
        LinearAlgebra.LAPACK.sytrs!('L', view(Mmat, :, :, b), view(ipiv, :, b), rb)
    end
    for b in M-1:-1:1
        @inbounds for j in 1:nc
            tmp_x[j] = r[off+nc+j, b+1]
        end
        BLAS.gemv!('N', -one(eltype(ev)), view(Y, :, :, b), tmp_x, one(eltype(ev)), view(r, :, b))
    end
    return nothing
end

# Subtract symmetric lower-triangular sparse block H_ww * v from tw in place.
@inline function _sub_sym_hww!(tw::AbstractVector,
    posHww_b::Vector{NTuple{3,Int}}, nz::AbstractVector, v::AbstractVector)
    @inbounds for (q, r, col) in posHww_b
        if r == col
            tw[r] -= nz[q] * v[r]
        else
            tw[r] -= nz[q] * v[col]
            tw[col] -= nz[q] * v[r]
        end
    end
    return nothing
end

function _solve_def_step1!(B::BlockTridiagSolver{T}, def::_BTDef, x::AbstractVector,
    b::Int, c::Int) where T
    nz = B.csc.nzval
    nu, nw, nC, nB, nIB = def.nu, def.nw, def.nC, B.nB, B.nIB
    idxB, bcols = B.map.idxB, B.map.bcols
    rb = view(B.swB.r, :, b)
    dw = view(def.dw, :, b)
    rw = view(def.rw, :, b)
    tw = def.tmp_w[c]
    tC = def.tmp_C[c]
    tb = B.l1.tmpIB[c]
    @inbounds for l in 1:nB; rb[l] = x[idxB[l, b]]; end
    @inbounds for k in 1:nu; tC[k] = x[def.idx_u[k, b]]; end
    @inbounds for k in nu+1:nC; tC[k] = 0.0; end
    @inbounds for k in 1:nw
        rw[k] = x[def.idx_w[k, b]]
        dw[k] = x[def.idx_r[k, b]]
    end
    _jww_solve_N_vec!(def, b, nz, dw)
    copyto!(tw, rw)
    _sub_sym_hww!(tw, def.posHww[b], nz, dw)
    BLAS.gemv!('T', one(T), view(def.S, :, :, b), tw, one(T), tC)
    @inbounds for (q, cC, rwi) in def.posKCw[b]
        tC[cC] -= nz[q] * dw[rwi]
    end
    @inbounds for k in 1:nu; def.ru[k, b] = tC[k]; end
    @inbounds for j in 1:nIB; rb[bcols[j]] += tC[nu + j]; end
    if nu > 0 && nIB > 0
        BLAS.gemv!('T', -one(T), view(def.WuB, :, :, b), view(def.ru, :, b), zero(T), tb)
        @inbounds for j in 1:nIB; rb[bcols[j]] += tb[j]; end
    end
    return nothing
end

function _solve_def_step4!(B::BlockTridiagSolver{T}, def::_BTDef, x::AbstractVector,
    b::Int, c::Int) where T
    nz = B.csc.nzval
    nu, nw, nC, nB, nIB = def.nu, def.nw, def.nC, B.nB, B.nIB
    idxB, bcols = B.map.idxB, B.map.bcols
    rb = view(B.swB.r, :, b)
    dw = view(def.dw, :, b)
    rw = view(def.rw, :, b)
    tw = def.tmp_w[c]
    tC = def.tmp_C[c]
    tb = B.l1.tmpIB[c]
    if nu > 0
        xu = view(tC, 1:nu)
        copyto!(xu, view(def.ru, :, b))
        if nIB > 0
            @inbounds for j in 1:nIB; tb[j] = rb[bcols[j]]; end
            BLAS.gemv!('N', -one(T), view(def.KuB, :, :, b), tb, one(T), xu)
        end
        LinearAlgebra.LAPACK.sytrs!('L', view(def.Kuu, :, :, b), view(def.ipiv_u, :, b), xu)
    end
    @inbounds for j in 1:nIB; tC[nu + j] = rb[bcols[j]]; end
    # x_w = d_w + S * x_C
    BLAS.gemv!('N', one(T), view(def.S, :, :, b), tC, one(T), dw)
    # x_lam = J_ww^-T (r_w - H_ww * x_w - K_Cw' * x_C)
    copyto!(tw, rw)
    _sub_sym_hww!(tw, def.posHww[b], nz, dw)
    @inbounds for (q, cC, rwi) in def.posKCw[b]
        tw[rwi] -= nz[q] * tC[cC]
    end
    _jww_solve_T_vec!(def, b, nz, tw)
    @inbounds for k in 1:nu; x[def.idx_u[k, b]] = tC[k]; end
    @inbounds for k in 1:nw
        x[def.idx_w[k, b]] = dw[k]
        x[def.idx_r[k, b]] = tw[k]
    end
    @inbounds for l in 1:nB; x[idxB[l, b]] = rb[l]; end
    return nothing
end

@inline function _solve_l1_step1!(B::BlockTridiagSolver{T}, x::AbstractVector,
    b::Int, c::Int) where T
    nI, nB, nIB = B.nI, B.nB, B.nIB
    idxI, idxB, bcols = B.map.idxI, B.map.idxB, B.map.bcols
    ri = view(B.l1.rI, :, b)
    rb = view(B.swB.r, :, b)
    @inbounds for l in 1:nI; ri[l] = x[idxI[l, b]]; end
    @inbounds for l in 1:nB; rb[l] = x[idxB[l, b]]; end
    if nIB > 0
        tb = B.l1.tmpIB[c]
        BLAS.gemv!('T', -one(T), view(B.l1.WIB, :, :, b), ri, zero(T), tb)
        @inbounds for j in 1:nIB; rb[bcols[j]] += tb[j]; end
    end
    return nothing
end

@inline function _solve_l1_step4!(B::BlockTridiagSolver{T}, x::AbstractVector,
    b::Int, c::Int) where T
    nI, nB, nIB = B.nI, B.nB, B.nIB
    idxI, idxB, bcols = B.map.idxI, B.map.idxB, B.map.bcols
    l1 = B.l1
    ri = view(l1.rI, :, b)
    rb = view(B.swB.r, :, b)
    if nIB > 0
        tb = l1.tmpIB[c]
        @inbounds for j in 1:nIB; tb[j] = rb[bcols[j]]; end
        BLAS.gemv!('N', -one(T), view(l1.KIB, :, :, b), tb, one(T), ri)
    end
    LinearAlgebra.LAPACK.sytrs!('L', view(l1.KII, :, :, b), view(l1.ipivI, :, b), ri)
    @inbounds for l in 1:nI; x[idxI[l, b]] = ri[l]; end
    @inbounds for l in 1:nB; x[idxB[l, b]] = rb[l]; end
    return nothing
end

function _solve_tridiag!(B::BlockTridiagSolver, x::AbstractVector)
    M, nc, nI, nB = B.M, B.nc, B.nI, B.nB
    idxI, idxB = B.map.idxI, B.map.idxB

    if B.use_def
        def = B.def::_BTDef
        par_def = B.nch > 1 && def.nw >= 16
        if par_def
            ch = B.ch
            @batch per=thread for c in 1:B.nch
                for b in ch[c]:ch[c+1]-1
                    _solve_def_step1!(B, def, x, b, c)
                end
            end
        else
            for b in 1:M
                _solve_def_step1!(B, def, x, b, 1)
            end
        end
        _sweep_solve!(B.swB, B.ev, B.tmp_x, M, nc)
        if par_def
            ch = B.ch
            @batch per=thread for c in 1:B.nch
                for b in ch[c]:ch[c+1]-1
                    _solve_def_step4!(B, def, x, b, c)
                end
            end
        else
            for b in 1:M
                _solve_def_step4!(B, def, x, b, 1)
            end
        end
    elseif B.condensed
        rB = B.swB.r
        # Avoid thread-barrier overhead on tiny interiors (e.g. nI = 6 controls only)
        par_l1 = B.nch > 1 && nI >= 16
        if nI > 0
            if par_l1
                ch = B.ch
                @batch per=thread for c in 1:B.nch
                    for b in ch[c]:ch[c+1]-1
                        _solve_l1_step1!(B, x, b, c)
                    end
                end
            else
                for b in 1:M
                    _solve_l1_step1!(B, x, b, 1)
                end
            end
        else
            @inbounds for b in 1:M, l in 1:nB
                rB[l, b] = x[idxB[l, b]]
            end
        end
        _sweep_solve!(B.swB, B.ev, B.tmp_x, M, nc)
        if nI > 0
            if par_l1
                ch = B.ch
                @batch per=thread for c in 1:B.nch
                    for b in ch[c]:ch[c+1]-1
                        _solve_l1_step4!(B, x, b, c)
                    end
                end
            else
                for b in 1:M
                    _solve_l1_step4!(B, x, b, 1)
                end
            end
        else
            @inbounds for b in 1:M, l in 1:nB
                x[idxB[l, b]] = rB[l, b]
            end
        end
    else
        swF = B.swF::_BTSweep
        rF = swF.r
        @inbounds for b in 1:M
            for l in 1:nI; rF[l, b] = x[idxI[l, b]]; end
            for l in 1:nB; rF[nI+l, b] = x[idxB[l, b]]; end
        end
        _sweep_solve!(swF, B.ev, B.tmp_x, M, nc)
        @inbounds for b in 1:M
            for l in 1:nI; x[idxI[l, b]] = rF[l, b]; end
            for l in 1:nB; x[idxB[l, b]] = rF[nI+l, b]; end
        end
    end
    return x
end

# Componentwise mixed backward error for a symmetric lower-triangular CSC matrix K:
#   max_i |b_i - (K x)_i| / max(|b_i| + (|K| |x|)_i, 1e-6 * ||b||_inf).
# Zero allocations; scale-invariant across active barrier diagonals (~1e12) and nlp_scaling.
function _sym_csc_berr(K::SparseMatrixCSC{T,Int32},
    x::AbstractVector, rhs::Vector{T},
    res::Vector{T}, scl::Vector{T}) where T
    n = size(K, 1)
    colptr = K.colptr
    rowval = K.rowval
    nzval = K.nzval
    bnorm = 0.0
    @inbounds for i in 1:n
        bi = rhs[i]
        res[i] = bi
        abi = abs(bi)
        scl[i] = abi
        bnorm = max(bnorm, abi)
    end
    @inbounds for j in 1:n
        xj = x[j]
        axj = abs(xj)
        for p in colptr[j]:colptr[j+1]-1
            i = rowval[p]
            v = nzval[p]
            av = abs(v)
            res[i] -= v * xj
            scl[i] += av * axj
            if i != j
                res[j] -= v * x[i]
                scl[j] += av * abs(x[i])
            end
        end
    end
    floor_s = 1e-6 * bnorm
    berr = 0.0
    @inbounds for i in 1:n
        r = abs(res[i])
        s = max(scl[i], floor_s)
        if !isfinite(r) || !isfinite(s)
            return Inf
        elseif s > 0.0
            berr = max(berr, r / s)
        elseif r > 0.0
            return Inf
        end
    end
    return berr
end

function _solve_fallback!(B::AbstractBlockTridiagSolver{T}, x::AbstractVector) where T
    if x isa Vector{T}
        return MadNLP.solve_linear_system!(B.fallback, x)
    end
    v = Vector{T}(x)
    MadNLP.solve_linear_system!(B.fallback, v)
    copyto!(x, v)
    return x
end

function MadNLP.solve_linear_system!(B::BlockTridiagSolver{T}, x::AbstractVector) where T
    B.use_fallback && return _solve_fallback!(B, x)
    check_res = isfinite(B.opt.residual_tol) && B.opt.residual_tol > 0.0
    check_res && copyto!(B.rhs_buf, x)
    if B.nG == 0
        _solve_tridiag!(B, x)
    else
        bd = B.border
        tg = bd.tmp_g
        @inbounds for g in 1:B.nG; tg[g] = x[B.map.idxG[g]]; end
        _solve_tridiag!(B, x)
        BLAS.gemv!('T', -one(T), bd.CG, x, one(T), tg)
        LinearAlgebra.LAPACK.sytrs!('L', bd.SG, bd.ipivG, tg)
        BLAS.gemv!('N', -one(T), bd.VG, tg, one(T), x)
        @inbounds for g in 1:B.nG; x[B.map.idxG[g]] = tg[g]; end
    end
    if check_res && _sym_csc_berr(B.csc, x, B.rhs_buf, B.res_buf, B.abs_buf) > max(B.opt.residual_tol, 32eps(eltype(B.csc)))
        _activate_fallback!(B)
        copyto!(x, B.rhs_buf)
        return _solve_fallback!(B, x)
    end
    return x
end
