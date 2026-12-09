# =============================================================================
# sweeps_inner_def.jl --- block-triangular defining-row elimination for Level 1
# =============================================================================
#
# When a stage interior I_b contains n_w > 0 defining equality rows (descriptor
# form M(x) xdot = f_rhs, lifted helpers w - psi(...) = 0) with zero dual
# diagonal K_{rr} = 0, I_b splits into (u, w, lam_w) and the defining Jacobian
# J_ww (n_w x n_w) is block lower-triangular with small diagonal blocks (1x1 or
# n_lift x n_lift).
#
# Eliminating (w, lam_w) in closed form via J_ww^-1 reduces the n_I x n_I
# interior block to a tiny n_u x n_u dense block (e.g. 6x6 on planar_arm
# descriptor instead of 94x94) with exact closed-form Sylvester inertia
# (n_w, 0, n_w) for the (w, lam_w) block.  If K_{rr} != 0 (e.g. dual
# regularization during restoration) or J_ww is singular, factorize! falls back
# transparently to dense Bunch-Kaufman on K_{I_b, I_b}.
# =============================================================================

# Pure-Julia zero-allocation partial-pivoting LU for small k x k blocks (k >= 2).
# Stores L (unit diagonal implicit) and U in place in A (flat column-major slice
# of length k*k starting at offset off0), and pivot indices in piv[p0+1:p0+k].
function _lu_small!(A::AbstractVector{Float64}, off0::Int, piv::AbstractVector{Int},
    p0::Int, k::Int, rtol::Float64=1e-14)
    max_a = 0.0
    @inbounds for idx in off0+1:off0+k*k
        max_a = max(max_a, abs(A[idx]))
    end
    max_a == 0.0 && return false
    tol = rtol * min(1.0, max_a)
    @inbounds for j in 1:k
        # Partial pivoting in column j
        colj = off0 + (j - 1) * k
        p = j
        best = abs(A[colj + j])
        for i in j+1:k
            v = abs(A[colj + i])
            if v > best
                best = v; p = i
            end
        end
        best <= tol && return false
        piv[p0 + j] = p
        if p != j
            for c in 1:k
                colc = off0 + (c - 1) * k
                A[colc + j], A[colc + p] = A[colc + p], A[colc + j]
            end
        end
        inv_d = 1.0 / A[colj + j]
        for i in j+1:k
            lij = A[colj + i] * inv_d
            A[colj + i] = lij
            for c in j+1:k
                colc = off0 + (c - 1) * k
                A[colc + i] -= lij * A[colc + j]
            end
        end
    end
    return true
end

# Solve A * X[r0+1:r0+k, :] = X[r0+1:r0+k, :] in place using _lu_small! factors.
function _lu_solve_N_mat!(A::AbstractVector{Float64}, off0::Int, piv::AbstractVector{Int},
    p0::Int, k::Int, X::AbstractMatrix{Float64}, r0::Int)
    ncols = size(X, 2)
    @inbounds for j in 1:k
        p = piv[p0 + j]
        if p != j
            rj = r0 + j; rp = r0 + p
            for c in 1:ncols
                X[rj, c], X[rp, c] = X[rp, c], X[rj, c]
            end
        end
    end
    @inbounds for c in 1:ncols
        for j in 1:k-1
            xj = X[r0 + j, c]
            xj == 0.0 && continue
            colj = off0 + (j - 1) * k
            for i in j+1:k
                X[r0 + i, c] -= A[colj + i] * xj
            end
        end
        for j in k:-1:1
            colj = off0 + (j - 1) * k
            xj = X[r0 + j, c] / A[colj + j]
            X[r0 + j, c] = xj
            xj == 0.0 && continue
            for i in 1:j-1
                X[r0 + i, c] -= A[colj + i] * xj
            end
        end
    end
    return nothing
end

# Solve A * v[r0+1:r0+k] = v[r0+1:r0+k] in place.
function _lu_solve_N_vec!(A::AbstractVector{Float64}, off0::Int, piv::AbstractVector{Int},
    p0::Int, k::Int, v::AbstractVector{Float64}, r0::Int)
    @inbounds for j in 1:k
        p = piv[p0 + j]
        if p != j
            v[r0 + j], v[r0 + p] = v[r0 + p], v[r0 + j]
        end
    end
    @inbounds for j in 1:k-1
        vj = v[r0 + j]
        colj = off0 + (j - 1) * k
        for i in j+1:k
            v[r0 + i] -= A[colj + i] * vj
        end
    end
    @inbounds for j in k:-1:1
        colj = off0 + (j - 1) * k
        vj = v[r0 + j] / A[colj + j]
        v[r0 + j] = vj
        for i in 1:j-1
            v[r0 + i] -= A[colj + i] * vj
        end
    end
    return nothing
end

# Solve A' * v[r0+1:r0+k] = v[r0+1:r0+k] in place (A' = U' L' P).
function _lu_solve_T_vec!(A::AbstractVector{Float64}, off0::Int, piv::AbstractVector{Int},
    p0::Int, k::Int, v::AbstractVector{Float64}, r0::Int)
    # 1. U' z = v (forward substitution)
    @inbounds for j in 1:k
        colj = off0 + (j - 1) * k
        s = v[r0 + j]
        for i in 1:j-1
            s -= A[colj + i] * v[r0 + i]
        end
        v[r0 + j] = s / A[colj + j]
    end
    # 2. L' w = z (backward substitution, unit diagonal)
    @inbounds for j in k-1:-1:1
        colj = off0 + (j - 1) * k
        s = v[r0 + j]
        for i in j+1:k
            s -= A[colj + i] * v[r0 + i]
        end
        v[r0 + j] = s
    end
    # 3. Apply P' (reverse row swaps)
    @inbounds for j in k:-1:1
        p = piv[p0 + j]
        if p != j
            v[r0 + j], v[r0 + p] = v[r0 + p], v[r0 + j]
        end
    end
    return nothing
end

# Defining-row elimination workspaces for Level 1 (when n_w > 0)
struct _BTDef
    nu::Int
    nw::Int
    nC::Int                                     # nu + nIB
    nblk::Int
    blk_start::Vector{Int}
    blk_end::Vector{Int}
    blk_off::Vector{Int}                        # flat offset in Jdiag[:, b] for each block
    idx_u::Matrix{Int}                          # (nu, M)
    idx_w::Matrix{Int}                          # (nw, M)
    idx_r::Matrix{Int}                          # (nw, M)
    posJdiag::Vector{Vector{NTuple{2,Int}}}     # (q, flat_idx) per stage
    posJlow::Vector{Vector{NTuple{3,Int}}}      # (q, r_w, c_w) strictly below diag blocks
    posJwC::Vector{Vector{NTuple{3,Int}}}       # (q, r_w, c_C)
    posHww::Vector{Vector{NTuple{3,Int}}}       # (q, r_w, c_w) lower tri
    posKCw::Vector{Vector{NTuple{3,Int}}}       # (q, c_C, r_w)
    posKuu::Vector{Vector{NTuple{3,Int}}}       # (q, r_u, c_u) lower tri
    posKuB::Vector{Vector{NTuple{3,Int}}}       # (q, r_u, c_IB)
    posKrr::Vector{Vector{Int}}                 # q indices in K_{rr} (must be 0)
    # Per-stage factor storage
    Jdiag::Matrix{Float64}                      # (diag_len, M)
    Jpiv::Matrix{Int}                           # (nw, M)
    S::Array{Float64,3}                         # (nw, nC, M) = -J_ww^-1 J_wC
    Kuu::Array{Float64,3}                       # (nu, nu, M)
    ipiv_u::Matrix{LinearAlgebra.BlasInt}       # (nu, M)
    KuB::Array{Float64,3}                       # (nu, nIB, M)
    WuB::Array{Float64,3}                       # (nu, nIB, M)
    # Per-chunk scratch
    V_ch::Vector{Matrix{Float64}}               # (nw, nC)
    KCC_ch::Vector{Matrix{Float64}}             # (nC, nC)
    work_u::Vector{Vector{Float64}}             # dsytrf_ workspace for nu
    tmp_w::Vector{Vector{Float64}}              # (nw,)
    tmp_C::Vector{Vector{Float64}}              # (nC,)
    # Per-stage solve scratch
    dw::Matrix{Float64}                         # (nw, M)
    ru::Matrix{Float64}                         # (nu, M)
    rw::Matrix{Float64}                         # (nw, M)
end

# Try to detect block-lower-triangular defining-row structure inside I_b.
# Returns `_BTDef` if valid (nw > 0 and J_ww has nonzero diagonal on all 1..nw),
# else `nothing` (falls back to dense Bunch-Kaufman on K_II).
function _build_btdef(M::Int, nI::Int, nIB::Int, nchunks::Int,
    idxI::Matrix{Int}, is_row::BitVector,
    posII::Vector{Vector{NTuple{3,Int}}}, posIB::Vector{Vector{NTuple{3,Int}}})
    nI == 0 && return nothing
    iv_loc = [l for l in 1:nI if !is_row[idxI[l, 1]]]
    ir_loc = [l for l in 1:nI if is_row[idxI[l, 1]]]
    nw = length(ir_loc)
    nu = length(iv_loc) - nw
    (nw == 0 || nu < 0) && return nothing

    # Verify uniform primal/row interior pattern across all stages
    for b in 2:M
        for l in iv_loc; is_row[idxI[l, b]] && return nothing; end
        for l in ir_loc; !is_row[idxI[l, b]] && return nothing; end
    end

    # Map local interior index 1..nI -> role (1 = u, 2 = w, 3 = r) and sub-index
    role = zeros(Int8, nI)
    sub = zeros(Int, nI)
    for (k, l) in enumerate(iv_loc)
        if k <= nu
            role[l] = 1; sub[l] = k
        else
            role[l] = 2; sub[l] = k - nu
        end
    end
    for (k, l) in enumerate(ir_loc)
        role[l] = 3; sub[l] = k
    end

    # Check J_ww diagonal coverage and collect upper-triangular spans (c > r)
    has_diag = falses(nw)
    upper_end = collect(1:nw)   # row r couples up to column upper_end[r]
    for b in 1:M, (_, ri, ci) in posII[b]
        rr, rc = role[ri], role[ci]
        if rr == 3 && rc == 2
            rw, cw = sub[ri], sub[ci]
            rw == cw && (has_diag[rw] = true)
            cw > upper_end[rw] && (upper_end[rw] = cw)
        elseif rr == 2 && rc == 3
            rw, cw = sub[ci], sub[ri]
            rw == cw && (has_diag[rw] = true)
            cw > upper_end[rw] && (upper_end[rw] = cw)
        end
    end
    all(has_diag) || return nothing

    # Merge overlapping [r, upper_end[r]] intervals into contiguous diagonal blocks
    blk_start = Int[]; blk_end = Int[]
    cur_s = 1; cur_e = upper_end[1]
    for r in 2:nw
        if r > cur_e
            push!(blk_start, cur_s); push!(blk_end, cur_e)
            cur_s = r; cur_e = upper_end[r]
        else
            cur_e = max(cur_e, upper_end[r])
        end
    end
    push!(blk_start, cur_s); push!(blk_end, cur_e)
    nblk = length(blk_start)

    blk_of = zeros(Int, nw)
    blk_off = zeros(Int, nblk)
    off = 0
    for k in 1:nblk
        blk_off[k] = off
        s, e = blk_start[k], blk_end[k]
        for r in s:e; blk_of[r] = k; end
        sz = e - s + 1
        off += sz * sz
    end
    diag_len = off

    # Partition CSC entries per stage
    nC = nu + nIB
    posJdiag = [NTuple{2,Int}[] for _ in 1:M]
    posJlow  = [NTuple{3,Int}[] for _ in 1:M]
    posJwC   = [NTuple{3,Int}[] for _ in 1:M]
    posHww   = [NTuple{3,Int}[] for _ in 1:M]
    posKCw   = [NTuple{3,Int}[] for _ in 1:M]
    posKuu   = [NTuple{3,Int}[] for _ in 1:M]
    posKuB   = [NTuple{3,Int}[] for _ in 1:M]
    posKrr   = [Int[] for _ in 1:M]

    for b in 1:M
        for (q, ri, ci) in posII[b]
            rr, rc = role[ri], role[ci]
            sr, sc = sub[ri], sub[ci]
            if rr == 1 && rc == 1
                r, c = sr >= sc ? (sr, sc) : (sc, sr)
                push!(posKuu[b], (q, r, c))
            elseif rr == 2 && rc == 2
                r, c = sr >= sc ? (sr, sc) : (sc, sr)
                push!(posHww[b], (q, r, c))
            elseif rr == 3 && rc == 3
                push!(posKrr[b], q)
            elseif rr == 2 && rc == 1
                push!(posKCw[b], (q, sc, sr))
            elseif rr == 1 && rc == 2
                push!(posKCw[b], (q, sr, sc))
            elseif rr == 3 && rc == 1
                push!(posJwC[b], (q, sr, sc))
            elseif rr == 1 && rc == 3
                push!(posJwC[b], (q, sc, sr))
            elseif (rr == 3 && rc == 2) || (rr == 2 && rc == 3)
                rw, cw = rr == 3 ? (sr, sc) : (sc, sr)
                bk = blk_of[rw]
                if bk == blk_of[cw]
                    s = blk_start[bk]; sz = blk_end[bk] - s + 1
                    fidx = blk_off[bk] + (cw - s) * sz + (rw - s + 1)
                    push!(posJdiag[b], (q, fidx))
                else
                    push!(posJlow[b], (q, rw, cw))
                end
            end
        end
        sort!(posJlow[b]; by = t -> t[2])
        for (q, ri, cb) in posIB[b]
            rr, sr = role[ri], sub[ri]
            if rr == 1
                push!(posKuB[b], (q, sr, cb))
            elseif rr == 2
                push!(posKCw[b], (q, nu + cb, sr))
            else
                push!(posJwC[b], (q, sr, nu + cb))
            end
        end
    end

    idx_u = Matrix{Int}(undef, nu, M)
    idx_w = Matrix{Int}(undef, nw, M)
    idx_r = Matrix{Int}(undef, nw, M)
    for b in 1:M
        for k in 1:nu; idx_u[k, b] = idxI[iv_loc[k], b]; end
        for k in 1:nw; idx_w[k, b] = idxI[iv_loc[nu + k], b]; end
        for k in 1:nw; idx_r[k, b] = idxI[ir_loc[k], b]; end
    end

    lw_u = _dsytrf_lwork(nu)
    return _BTDef(
        nu, nw, nC, nblk, blk_start, blk_end, blk_off,
        idx_u, idx_w, idx_r,
        posJdiag, posJlow, posJwC, posHww, posKCw, posKuu, posKuB, posKrr,
        zeros(diag_len, M), zeros(Int, nw, M),
        zeros(nw, nC, M),
        zeros(nu, nu, M), zeros(LinearAlgebra.BlasInt, nu, M),
        zeros(nu, nIB, M), zeros(nu, nIB, M),
        [zeros(nw, nC) for _ in 1:nchunks],
        [zeros(nC, nC) for _ in 1:nchunks],
        [zeros(lw_u) for _ in 1:nchunks],
        [zeros(nw) for _ in 1:nchunks],
        [zeros(nC) for _ in 1:nchunks],
        zeros(nw, M), zeros(nu, M), zeros(nw, M),
    )
end

# Forward block-lower-triangular solve J_ww * X = X in place (matrix RHS).
function _jww_solve_N_mat!(def::_BTDef, b::Int, nz::AbstractVector{Float64}, X::AbstractMatrix{Float64})
    Jdiag = view(def.Jdiag, :, b)
    Jpiv = view(def.Jpiv, :, b)
    jlow = def.posJlow[b]
    nlow = length(jlow)
    ncols = size(X, 2)
    ilow = 1
    @inbounds for k in 1:def.nblk
        s, e = def.blk_start[k], def.blk_end[k]
        while ilow <= nlow && jlow[ilow][2] <= e
            q, r, c = jlow[ilow]
            v = nz[q]
            if v != 0.0
                for col in 1:ncols
                    X[r, col] -= v * X[c, col]
                end
            end
            ilow += 1
        end
        sz = e - s + 1
        if sz == 1
            inv_d = 1.0 / Jdiag[def.blk_off[k] + 1]
            for col in 1:ncols
                X[s, col] *= inv_d
            end
        else
            _lu_solve_N_mat!(Jdiag, def.blk_off[k], Jpiv, s - 1, sz, X, s - 1)
        end
    end
    return nothing
end

# Forward block-lower-triangular solve J_ww * v = v in place (vector RHS).
function _jww_solve_N_vec!(def::_BTDef, b::Int, nz::AbstractVector{Float64}, v::AbstractVector{Float64})
    Jdiag = view(def.Jdiag, :, b)
    Jpiv = view(def.Jpiv, :, b)
    jlow = def.posJlow[b]
    nlow = length(jlow)
    ilow = 1
    @inbounds for k in 1:def.nblk
        s, e = def.blk_start[k], def.blk_end[k]
        while ilow <= nlow && jlow[ilow][2] <= e
            q, r, c = jlow[ilow]
            v[r] -= nz[q] * v[c]
            ilow += 1
        end
        sz = e - s + 1
        if sz == 1
            v[s] /= Jdiag[def.blk_off[k] + 1]
        else
            _lu_solve_N_vec!(Jdiag, def.blk_off[k], Jpiv, s - 1, sz, v, s - 1)
        end
    end
    return nothing
end

# Backward block-upper-triangular transpose solve J_ww' * v = v in place.
function _jww_solve_T_vec!(def::_BTDef, b::Int, nz::AbstractVector{Float64}, v::AbstractVector{Float64})
    Jdiag = view(def.Jdiag, :, b)
    Jpiv = view(def.Jpiv, :, b)
    jlow = def.posJlow[b]
    ilow = length(jlow)
    @inbounds for k in def.nblk:-1:1
        s, e = def.blk_start[k], def.blk_end[k]
        sz = e - s + 1
        if sz == 1
            v[s] /= Jdiag[def.blk_off[k] + 1]
        else
            _lu_solve_T_vec!(Jdiag, def.blk_off[k], Jpiv, s - 1, sz, v, s - 1)
        end
        while ilow >= 1 && jlow[ilow][2] >= s
            q, r, c = jlow[ilow]
            v[c] -= nz[q] * v[r]
            ilow -= 1
        end
    end
    return nothing
end
