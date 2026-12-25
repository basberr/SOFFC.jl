# =============================================================================
# linalg/lyapunov.jl --- one Lyapunov block
# =============================================================================
#
# X -> F X + X F' and its transpose, solved on the real Schur form F = Z T Z':
# back-substitution over T's diagonal blocks (1 x 1 or 2 x 2), whose small systems
# (<= 4 x 4) are inverted once per factorisation (`_small_invs!`, orientation-specific).
# Used by the sweeps, the coupled stage blocks and the moment Newton.
# =============================================================================

# Work buffers of one part (P or S), so the two sweeps can run on two threads.
struct _PartBuf{T}
    tv::Vector{T}
    W1::Matrix{T}
    W2::Matrix{T}
    res::Vector{T}             # KKT-length
    dx::Vector{T}              # KKT-length
    st::Vector{Int}; sz::Vector{Int}   # Schur blocks
end
_PartBuf(::Type{T}, np, nx, n) where {T} = _PartBuf{T}(zeros(T, np), zeros(T, nx, nx),
    zeros(T, nx, nx), zeros(T, n), zeros(T, n), zeros(Int, nx), zeros(Int, nx))
_PartBuf(np, nx, n) = _PartBuf(Float64, np, nx, n)

# The diagonal blocks of a real Schur form into st (start) and sz (size, 1 or 2);
# returns their number.
function _schur_blocks!(st, sz, T, n)
    q, i = 0, 1
    @inbounds while i <= n
        q += 1
        if i < n && T[i+1, i] != 0
            st[q] = i; sz[q] = 2; i += 2
        else
            st[q] = i; sz[q] = 1; i += 1
        end
    end
    q
end

# sum_{k = k0}^{k1} A[k, ca] B[k, cb]
@inline function _cdot(A, ca, B, cb, k0, k1)
    s = zero(eltype(A))
    @inbounds @simd for k in k0:k1
        s += A[k, ca] * B[k, cb]
    end
    s
end

# The system of one block pair, A Y + Y B = R with A (m x m) = T_II or T_II' and B
# (p x p) = T_JJ' or T_JJ (m, p in {1, 2}), in vec order (11, 21, 12, 22):
# I (x) A + B' (x) I, padded to 4 x 4 with the identity.  For m = 1, p = 2 the
# unknowns are (y11, y12).
@inline function _small_mat(A11::T, A21::T, A12::T, A22::T, B11::T, B21::T, B12::T, B22::T, m, p) where {T}
    z, o = zero(T), one(T)
    if m == 1 && p == 1
        SMatrix{4,4,T}(A11 + B11, z, z, z, z, o, z, z, z, z, o, z, z, z, z, o)
    elseif m == 2 && p == 1                   # (A + b I) y = r
        SMatrix{4,4,T}(A11 + B11, A21, z, z, A12, A22 + B11, z, z, z, z, o, z, z, z, z, o)
    elseif m == 1 && p == 2                   # (B' + a I) y' = r'
        SMatrix{4,4,T}(B11 + A11, B12, z, z, B21, B22 + A11, z, z, z, z, o, z, z, z, z, o)
    else
        SMatrix{4,4,T}(
            A11 + B11, A21, B12, z,
            A12, A22 + B11, z, B12,
            B21, z, A11 + B22, A21,
            z, B21, A12, A22 + B22)
    end
end

# The inverse of every block pair's system, k^2 entries for k = m p, in the order
# _lyap_tri! visits the pairs; Mi needs at most 2n(n+2) (all blocks 2 x 2).  Once
# per factorisation; false if a system is singular.
function _small_invs!(Mi, T, transposed::Bool, st, sz)
    n = size(T, 1)
    q = _schur_blocks!(st, sz, T, n)
    z = zero(eltype(T))
    pos, ok = 0, true
    @inbounds for Jb in (transposed ? (1:1:q) : (q:-1:1)), Ib in (transposed ? (1:1:Jb) : (q:-1:Jb))
        i0, m, j0, p = st[Ib], sz[Ib], st[Jb], sz[Jb]
        if !transposed      # A = T_II, B = T_JJ'
            A11 = T[i0, i0]; A21 = m == 2 ? T[i0+1, i0] : z
            A12 = m == 2 ? T[i0, i0+1] : z; A22 = m == 2 ? T[i0+1, i0+1] : z
            B11 = T[j0, j0]; B21 = p == 2 ? T[j0, j0+1] : z
            B12 = p == 2 ? T[j0+1, j0] : z; B22 = p == 2 ? T[j0+1, j0+1] : z
        else                # A = T_II', B = T_JJ
            A11 = T[i0, i0]; A21 = m == 2 ? T[i0, i0+1] : z
            A12 = m == 2 ? T[i0+1, i0] : z; A22 = m == 2 ? T[i0+1, i0+1] : z
            B11 = T[j0, j0]; B21 = p == 2 ? T[j0+1, j0] : z
            B12 = p == 2 ? T[j0, j0+1] : z; B22 = p == 2 ? T[j0+1, j0+1] : z
        end
        k = m * p
        Ai = inv(_small_mat(A11, A21, A12, A22, B11, B21, B12, B22, m, p))
        for c in 1:k, r in 1:k
            v = Ai[r, c]
            isfinite(v) || (ok = false)
            Mi[pos+r+k*(c-1)] = v
        end
        pos += k * k
    end
    ok
end

"""
    _lyap_tri!(X, T, Tt, Mi, transposed, st, sz)

In place, `X` symmetric: solve `T Y + Y T' = X` (`transposed = false`) or
`T' Y + Y T = X` (`true`), `T` quasi-upper-triangular (real Schur form), `Tt = T'`,
`Mi` the inverses from `_small_invs!`, `st`/`sz` length-n buffers.  Block
back-substitution over T's 1x1 / 2x2 diagonal blocks, one triangle of the
symmetric solution: O(n^3) with small constants (LAPACK's trsyl spends most of
its time in scaling and bookkeeping at n ~ 20).  Every sum runs down a column: a
row of T is a column of `Tt`, and a row of the solved part of Y is a column (Y is
symmetric, mirrored as it is solved).
"""
function _lyap_tri!(X, T, Tt, Mi, transposed::Bool, st, sz)
    n = size(T, 1)
    q = _schur_blocks!(st, sz, T, n)
    z = zero(eltype(X))
    pos = 0
    @inbounds if !transposed
        # Y_IJ = (C_IJ - sum_{K>I} T_IK Y_KJ - sum_{K>J} Y_IK T_JK') through
        # T_II Y + Y T_JJ'; lower block triangle, J and I from the end
        for Jb in q:-1:1, Ib in q:-1:Jb
            i0, m, j0, p = st[Ib], sz[Ib], st[Jb], sz[Jb]
            R1 = X[i0, j0] - _cdot(Tt, i0, X, j0, i0 + m, n) - _cdot(X, i0, Tt, j0, j0 + p, n)
            R2 = m == 2 ? X[i0+1, j0] - _cdot(Tt, i0 + 1, X, j0, i0 + m, n) - _cdot(X, i0 + 1, Tt, j0, j0 + p, n) : z
            R3 = p == 2 ? X[i0, j0+1] - _cdot(Tt, i0, X, j0 + 1, i0 + m, n) - _cdot(X, i0, Tt, j0 + 1, j0 + p, n) : z
            R4 = m == 2 && p == 2 ?
                 X[i0+1, j0+1] - _cdot(Tt, i0 + 1, X, j0 + 1, i0 + m, n) - _cdot(X, i0 + 1, Tt, j0 + 1, j0 + p, n) : z
            pos = _small_apply!(X, Mi, pos, i0, j0, m, p, R1, R2, R3, R4)
        end
    else
        # Y_IJ = (C_IJ - sum_{K<I} T_KI' Y_KJ - sum_{K<J} Y_IK T_KJ) through
        # T_II' Y + Y T_JJ; upper block triangle, J and I from the start
        for Jb in 1:q, Ib in 1:Jb
            i0, m, j0, p = st[Ib], sz[Ib], st[Jb], sz[Jb]
            R1 = X[i0, j0] - _cdot(T, i0, X, j0, 1, i0 - 1) - _cdot(X, i0, T, j0, 1, j0 - 1)
            R2 = m == 2 ? X[i0+1, j0] - _cdot(T, i0 + 1, X, j0, 1, i0 - 1) - _cdot(X, i0 + 1, T, j0, 1, j0 - 1) : z
            R3 = p == 2 ? X[i0, j0+1] - _cdot(T, i0, X, j0 + 1, 1, i0 - 1) - _cdot(X, i0, T, j0 + 1, 1, j0 - 1) : z
            R4 = m == 2 && p == 2 ?
                 X[i0+1, j0+1] - _cdot(T, i0 + 1, X, j0 + 1, 1, i0 - 1) - _cdot(X, i0 + 1, T, j0 + 1, 1, j0 - 1) : z
            pos = _small_apply!(X, Mi, pos, i0, j0, m, p, R1, R2, R3, R4)
        end
    end
    X
end

# Y_IJ = (stored inverse) R_IJ, R in vec order (11, 21, 12, 22); written to both
# triangles.  Returns the next inverse's position.
@inline function _small_apply!(X, Mi, pos, i0, j0, m, p, R1, R2, R3, R4)
    @inbounds if m == 1 && p == 1
        v = Mi[pos+1] * R1
        X[i0, j0] = v; X[j0, i0] = v
        return pos + 1
    elseif m == 2 && p == 1
        y1 = Mi[pos+1] * R1 + Mi[pos+3] * R2; y2 = Mi[pos+2] * R1 + Mi[pos+4] * R2
        X[i0, j0] = y1; X[j0, i0] = y1; X[i0+1, j0] = y2; X[j0, i0+1] = y2
        return pos + 4
    elseif m == 1 && p == 2
        y1 = Mi[pos+1] * R1 + Mi[pos+3] * R3; y3 = Mi[pos+2] * R1 + Mi[pos+4] * R3
        X[i0, j0] = y1; X[j0, i0] = y1; X[i0, j0+1] = y3; X[j0+1, i0] = y3
        return pos + 4
    else
        y = SMatrix{4,4}(ntuple(k -> Mi[pos+k], Val(16))) * SVector(R1, R2, R3, R4)
        X[i0, j0] = y[1]; X[i0+1, j0] = y[2]; X[i0, j0+1] = y[3]; X[i0+1, j0+1] = y[4]
        X[j0, i0] = y[1]; X[j0, i0+1] = y[2]; X[j0+1, i0] = y[3]; X[j0+1, i0+1] = y[4]
        return pos + 16
    end
end

# x = L^-1 t (transposed = false): F X + X F' = R, R = sym(t);  y = L^-T t: halve the
# vech off-diagonals (vech is not an isometry), F' X + X F = Y, double them back.
function _lyap!(xout, Z, T, Tt, Mi, t, B::_PartBuf, pr, pc, transposed::Bool)
    W1, W2 = B.W1, B.W2
    @inbounds for k in eachindex(pr)
        r, c = pr[k], pc[k]
        v = (transposed && r != c) ? t[k] / 2 : t[k]
        W1[r, c] = v; W1[c, r] = v
    end
    mul!(W2, transpose(Z), W1); mul!(W1, W2, Z)          # C = Z' R Z
    _lyap_tri!(W1, T, Tt, Mi, transposed, B.st, B.sz)
    mul!(W2, Z, W1); mul!(W1, W2, transpose(Z))          # X = Z Y Z'
    @inbounds for k in eachindex(pr)
        r, c = pr[k], pc[k]
        xout[k] = (transposed && r != c) ? 2 * W1[r, c] : W1[r, c]
    end
    xout
end
