# =============================================================================
# sweeps_inner.jl --- pure-Julia 2-level block-tridiagonal LBL' solver for K_y
# =============================================================================
#
# Replaces MUMPS/MA27 on the deterministic-size KKT matrix K_y inside :sweeps
# (`sweep_inner = :blocktridiag`, the default when HSL is not loaded), and can
# also be used directly as a standalone MadNLP linear solver on `:det` problems
# (`linear_solver = :sweeps` or `:blocktridiag`).
#
# Uses no external C/Fortran sparse solver in the normal path: only LAPACK
# `dsytrf_` / `LAPACK.sytrs!` (Bunch-Kaufman symmetric indefinite LBL') and
# BLAS `gemm!` / `gemv!`, with Polyester threading across stages.  If a stage
# pivot fails (even when the full matrix is invertible), a lazy sparse fallback
# (MA97 with HSL, else MUMPS) handles that factorisation and solve cleanly.
#
# Structure of K_y:
#   Each stage b in 1..M splits into:
#     - Interior I_b: controls u_b, lifted helpers, gains L_b, defining rows
#                     (100% stage-local; zero coupling to b +/- 1)
#     - Boundary B_b: coupled (var, row) pairs (x_b, lambda_{x,b}, plus tf_b and
#                     its clock row when free_tf is active), size nB = 2*nc
#   Stage b couples to stage b+1 ONLY via a diagonal block E_b = diag(e_{1:nc,b})
#   between B_b[1:nc] and B_{b+1}[nc+1:2nc] (e = -1 unscaled; arbitrary scalars
#   under MadNLP's nlp_scaling = true).
#   Any global variables/rows form a tiny border of size nG (typically 0).
#
# Level 1 (parallel across b = 1..M):
#   Factor K_{I_b,I_b} via Bunch-Kaufman, solve W_b = K_{I_b,I_b}^-1 K_{I_b,B_b}
#   ONLY on the `nIB` structurally nonzero boundary columns `bcols`, and condense
#   onto B_b: Ktilde_b = K_{B_b,B_b} - K_{I_b,B_b}' W_b.
#   (If any stage has a singular K_{I_b,I_b} -- e.g. H_uu = 0 -- Level 1 is
#   skipped for that factorisation and Level 2 runs on the full stage block.)
#
# Level 2 (sequential forward sweep b = 1..M on 2*nc x 2*nc):
#   M_b = Ktilde_b - [0 0; 0 E_{b-1} Y_{b-1}[1:nc, :]] where M_b Y_b = [E_b; 0].
#   Factor M_b via Bunch-Kaufman.  By Sylvester's law of inertia:
#     inertia(K_y) = sum_b inertia(K_{I_b,I_b}) + sum_b inertia(M_b) + inertia(S_G).
# =============================================================================

# Low-level LAPACK dsytrf_ wrapper using a preallocated work array (zero alloc,
# safe inside Polyester threads).  For sytrs!, stdlib LAPACK.sytrs! is already
# allocation-free.
function _dsytrf!(A::AbstractMatrix{Float64}, ipiv::AbstractVector{LinearAlgebra.BlasInt},
    work::Vector{Float64})
    n = LinearAlgebra.BlasInt(size(A, 1))
    lda = LinearAlgebra.BlasInt(stride(A, 2))
    lwork = LinearAlgebra.BlasInt(length(work))
    info = Ref{LinearAlgebra.BlasInt}(0)
    ccall((LinearAlgebra.BLAS.@blasfunc(dsytrf_), LinearAlgebra.LAPACK.liblapack), Cvoid,
        (Ref{UInt8}, Ref{LinearAlgebra.BlasInt}, Ptr{Float64}, Ref{LinearAlgebra.BlasInt},
         Ptr{LinearAlgebra.BlasInt}, Ptr{Float64}, Ref{LinearAlgebra.BlasInt},
         Ref{LinearAlgebra.BlasInt}, Clong),
        UInt8('L'), n, A, lda, ipiv, work, lwork, info, 1)
    return Int(info[])
end

function _dsytrf_lwork(n::Int)
    n == 0 && return 1
    A = zeros(1, 1)
    ipiv = zeros(LinearAlgebra.BlasInt, 1)
    work = zeros(1)
    info = Ref{LinearAlgebra.BlasInt}(0)
    nn = LinearAlgebra.BlasInt(n)
    lwork = LinearAlgebra.BlasInt(-1)
    ccall((LinearAlgebra.BLAS.@blasfunc(dsytrf_), LinearAlgebra.LAPACK.liblapack), Cvoid,
        (Ref{UInt8}, Ref{LinearAlgebra.BlasInt}, Ptr{Float64}, Ref{LinearAlgebra.BlasInt},
         Ptr{LinearAlgebra.BlasInt}, Ptr{Float64}, Ref{LinearAlgebra.BlasInt},
         Ref{LinearAlgebra.BlasInt}, Clong),
        UInt8('L'), nn, A, max(nn, LinearAlgebra.BlasInt(1)), ipiv, work, lwork, info, 1)
    return max(1, Int(work[1]))
end

# Exact inertia (n_pos, n_zero, n_neg) of a Bunch-Kaufman LBL' factor (uplo = 'L'),
# using a scale-invariant relative tolerance based on the largest pivot magnitude.
function _bk_inertia(A::AbstractMatrix{Float64}, ipiv::AbstractVector{LinearAlgebra.BlasInt},
    rtol::Float64=1e-14)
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
            a = A[k, k]; c = A[k+1, k+1]; b = A[k+1, k]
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

Base.@kwdef mutable struct BlockTridiagOptions <: MadNLP.AbstractOptions
    sweep_layout::Union{Nothing,SweepLayout} = nothing
    sweep_threads::Int = 0
    residual_tol::Float64 = 1e-9
end

# Static index maps and CSC gather positions for BlockTridiagSolver
struct _BTMap
    idxI::Matrix{Int}                           # (nI, M)
    idxB::Matrix{Int}                           # (nB, M) [1:nc = vars, nc+1:2nc = rows]
    idxG::Vector{Int}                           # (nG,)
    bcols::Vector{Int}                          # (nIB,) nonzero boundary columns of K_IB
    posII::Vector{Vector{NTuple{3,Int}}}        # (k_nz, local_i, local_j) lower tri
    posIB::Vector{Vector{NTuple{3,Int}}}        # (k_nz, local_i, compressed_j in 1..nIB)
    posIB_full::Vector{Vector{NTuple{3,Int}}}   # (k_nz, local_i, local_j in 1..nB)
    posBB::Vector{Vector{NTuple{3,Int}}}        # (k_nz, local_i, local_j) lower tri
    posE::Matrix{Int}                           # (nc, M-1) CSC index of E_b[j,j] (0 if absent)
    posGI::Vector{Vector{NTuple{3,Int}}}        # (k_nz, g, local_i)
    posGB::Vector{Vector{NTuple{3,Int}}}        # (k_nz, g, local_j)
    posGG::Vector{NTuple{3,Int}}                # (k_nz, g1, g2) lower tri
end

# Level 1 (parallel per-stage interior condensation) workspaces
struct _BTLevel1
    KII::Array{Float64,3}                       # (nI, nI, M)
    ipivI::Matrix{LinearAlgebra.BlasInt}        # (nI, M)
    KIB::Array{Float64,3}                       # (nI, nIB, M)
    WIB::Array{Float64,3}                       # (nI, nIB, M) = K_II^-1 K_IB
    workI::Vector{Vector{Float64}}              # per-chunk dsytrf_ workspace for nI
    schurI::Vector{Matrix{Float64}}             # per-chunk (nIB, nIB) Schur scratch
    tmpIB::Vector{Vector{Float64}}              # per-chunk (nIB,) solve scratch
    rI::Matrix{Float64}                         # (nI, M)
    in_I::Matrix{Int}                           # (3, M) per-stage inertia
    ok_I::Vector{Bool}                          # (M,)
end

# Reusable block-tridiagonal sweep storage (shared by condensed nB and uncondensed nb)
struct _BTSweep
    Mmat::Array{Float64,3}                      # (ns, ns, M)
    ipiv::Matrix{LinearAlgebra.BlasInt}         # (ns, M)
    Y::Array{Float64,3}                         # (ns, nc, max(M-1, 0))
    work::Vector{Float64}                       # dsytrf_ workspace for ns
    r::Matrix{Float64}                          # (ns, M)
    off::Int                                    # offset of B_b inside stage block (0 or nI)
end

function _BTSweep(ns::Int, nc::Int, M::Int, off::Int)
    _BTSweep(
        zeros(ns, ns, M),
        zeros(LinearAlgebra.BlasInt, ns, M),
        zeros(ns, nc, max(M - 1, 0)),
        zeros(_dsytrf_lwork(ns)),
        zeros(ns, M),
        off,
    )
end

# Optional global border (nG > 0) workspaces
struct _BTBorder
    CG::Matrix{Float64}                         # (nKy, nG)
    VG::Matrix{Float64}                         # (nKy, nG)
    SG::Matrix{Float64}                         # (nG, nG)
    ipivG::Vector{LinearAlgebra.BlasInt}        # (nG,)
    workG::Vector{Float64}                      # dsytrf_ workspace for nG
    tmp_g::Vector{Float64}                      # (nG,)
end

mutable struct BlockTridiagSolver <: MadNLP.AbstractLinearSolver{Float64}
    csc::SparseMatrixCSC{Float64,Int32}
    opt::BlockTridiagOptions
    M::Int
    nc::Int                                     # inter-stage coupled pairs (nx, or nx+1 for free_tf)
    nI::Int                                     # interior size per stage
    nB::Int                                     # boundary size per stage (= 2*nc)
    nIB::Int                                    # structurally nonzero columns of K_IB (<= nB)
    nb::Int                                     # full stage size (= nI + nB)
    nG::Int                                     # global border size (0 in standard problems)
    nch::Int                                    # thread chunks for Level 1
    ch::Vector{Int}                             # stage chunk boundaries 1..M+1
    map::_BTMap
    l1::_BTLevel1
    swB::_BTSweep                               # condensed boundary sweep (nB x nB, off = 0)
    swF::Union{Nothing,_BTSweep}                # lazy uncondensed sweep (nb x nb, off = nI)
    def::Union{Nothing,_BTDef}                  # optional block-triangular defining-row eliminator
    border::_BTBorder
    ev::Matrix{Float64}                         # (nc, M-1) actual inter-stage coupling values
    tmp_x::Vector{Float64}                      # (nc,) backward-sweep scratch
    rhs_buf::Vector{Float64}                    # (nKy,) RHS copy for residual check / fallback retry
    res_buf::Vector{Float64}                    # (nKy,) residual scratch
    abs_buf::Vector{Float64}                    # (nKy,) componentwise scale scratch
    condensed::Bool
    use_def::Bool
    use_fallback::Bool
    fallback::Any                               # lazy sparse direct solver on stage pivot failure
    in_pos::Int
    in_zero::Int
    in_neg::Int
end

# Standalone MadNLP linear solver constructor (e.g. for :det problems)
function BlockTridiagSolver(csc::SparseMatrixCSC{Float64,Int32};
    opt::BlockTridiagOptions=BlockTridiagOptions(), logger=MadNLP.MadNLPLogger())
    L = opt.sweep_layout
    L === nothing && error("BlockTridiagSolver requires `sweep_layout` in options")
    nvar = L.nvar
    n = size(csc, 1)
    Yv = collect(1:nvar)
    Yc = collect(nvar+1:n)
    nch = _sweep_nthreads(opt)
    return BlockTridiagSolver(csc, Yv, Yc, L, nch; opt=opt)
end

function BlockTridiagSolver(Ky::SparseMatrixCSC{Float64,Int32}, S_Yv::Vector{Int},
    S_Yc::Vector{Int}, L::SweepLayout, nch::Int;
    opt::BlockTridiagOptions=BlockTridiagOptions(sweep_layout=L))
    M, nvar = L.M, L.nvar
    nnode, nrow = L.nnode, L.nrow
    nKy = size(Ky, 1)
    orig = vcat(S_Yv, S_Yc)

    stage_of = zeros(Int, nKy)
    is_row = falses(nKy)
    local_in_stage = zeros(Int, nKy)
    for (k, gidx) in enumerate(orig)
        if gidx <= nvar
            b, loc = fldmod1(gidx, nnode)
            if b <= M
                stage_of[k] = b; local_in_stage[k] = loc
            end
        else
            r = gidx - nvar
            b, loc = fldmod1(r, nrow)
            if b <= M
                stage_of[k] = b; is_row[k] = true; local_in_stage[k] = loc
            end
        end
    end

    # Auto-detect inter-stage coupled (var, row) pairs (e.g. x_b <-> x-row_{b+1},
    # and tf_b <-> clock-row_{b+1} when free_tf is active) by scanning Ky's off-stage entries.
    coupled_pairs = Tuple{Int,Int}[]
    seen_pairs = Set{Tuple{Int,Int}}()
    for j in 1:nKy
        bj = stage_of[j]
        bj == 0 && continue
        for q in Ky.colptr[j]:Ky.colptr[j+1]-1
            i = Ky.rowval[q]
            bi = stage_of[i]
            (bi == 0 || bi == bj) && continue
            if bi == bj + 1 && is_row[i] && !is_row[j]
                pair = (local_in_stage[j], local_in_stage[i])
                pair in seen_pairs || (push!(seen_pairs, pair); push!(coupled_pairs, pair))
            elseif bj == bi + 1 && is_row[j] && !is_row[i]
                pair = (local_in_stage[i], local_in_stage[j])
                pair in seen_pairs || (push!(seen_pairs, pair); push!(coupled_pairs, pair))
            else
                error("BlockTridiagSolver: unexpected inter-stage entry ($i,$j) stages ($bi,$bj)")
            end
        end
    end
    sort!(coupled_pairs)
    nc = length(coupled_pairs)
    cvar_pos = Dict{Int,Int}(p[1] => idx for (idx, p) in enumerate(coupled_pairs))
    crow_pos = Dict{Int,Int}(p[2] => idx for (idx, p) in enumerate(coupled_pairs))
    (length(cvar_pos) == nc && length(crow_pos) == nc) ||
        error("BlockTridiagSolver: non-1-to-1 inter-stage coupling")

    # Partition indices per stage into (I_b, B_b) and optional global border G
    I_lists = [Int[] for _ in 1:M]
    idxB = zeros(Int, 2 * nc, M)
    idxG = Int[]
    loc_kind = zeros(Int8, nKy)   # 1 = I_b, 2 = B_b, 3 = G
    loc_pos = zeros(Int, nKy)
    for k in 1:nKy
        b = stage_of[k]
        if b == 0
            push!(idxG, k); loc_kind[k] = 3; loc_pos[k] = length(idxG)
        elseif !is_row[k] && haskey(cvar_pos, local_in_stage[k])
            p = cvar_pos[local_in_stage[k]]
            idxB[p, b] = k; loc_kind[k] = 2; loc_pos[k] = p
        elseif is_row[k] && haskey(crow_pos, local_in_stage[k])
            p = crow_pos[local_in_stage[k]]
            idxB[nc + p, b] = k; loc_kind[k] = 2; loc_pos[k] = nc + p
        else
            push!(I_lists[b], k); loc_kind[k] = 1; loc_pos[k] = length(I_lists[b])
        end
    end

    nI = length(I_lists[1])
    nB = 2 * nc
    nb = nI + nB
    nG = length(idxG)
    all(v -> length(v) == nI, I_lists) || error("BlockTridiagSolver: non-uniform stage interior size")
    all(>(0), idxB) || error("BlockTridiagSolver: missing boundary entry in some stage")

    idxI = Matrix{Int}(undef, nI, M)
    for b in 1:M, l in 1:nI
        idxI[l, b] = I_lists[b][l]
    end

    posII = [NTuple{3,Int}[] for _ in 1:M]
    posIB_full = [NTuple{3,Int}[] for _ in 1:M]
    posBB = [NTuple{3,Int}[] for _ in 1:M]
    posE = zeros(Int, nc, max(M - 1, 0))
    posGI = [NTuple{3,Int}[] for _ in 1:M]
    posGB = [NTuple{3,Int}[] for _ in 1:M]
    posGG = NTuple{3,Int}[]

    # Scan lower-triangle CSC of Ky and bucket every entry
    for j in 1:nKy
        kj, pj, bj = loc_kind[j], loc_pos[j], stage_of[j]
        for q in Ky.colptr[j]:Ky.colptr[j+1]-1
            i = Ky.rowval[q]
            ki, pi, bi = loc_kind[i], loc_pos[i], stage_of[i]
            if ki == 3 && kj == 3
                r, c = pi >= pj ? (pi, pj) : (pj, pi)
                push!(posGG, (q, r, c))
            elseif ki == 3
                kj == 1 ? push!(posGI[bj], (q, pi, pj)) : push!(posGB[bj], (q, pi, pj))
            elseif kj == 3
                ki == 1 ? push!(posGI[bi], (q, pj, pi)) : push!(posGB[bi], (q, pj, pi))
            elseif bi == bj
                if ki == 1 && kj == 1
                    r, c = pi >= pj ? (pi, pj) : (pj, pi)
                    push!(posII[bi], (q, r, c))
                elseif ki == 2 && kj == 2
                    r, c = pi >= pj ? (pi, pj) : (pj, pi)
                    push!(posBB[bi], (q, r, c))
                elseif ki == 1 && kj == 2
                    push!(posIB_full[bi], (q, pi, pj))
                else
                    push!(posIB_full[bi], (q, pj, pi))
                end
            else
                if bi == bj + 1 && ki == 2 && kj == 2 && pi == nc + pj
                    posE[pj, bj] = q
                elseif bj == bi + 1 && ki == 2 && kj == 2 && pj == nc + pi
                    posE[pi, bi] = q
                else
                    error("BlockTridiagSolver: unexpected inter-stage entry ($i,$j) stages ($bi,$bj)")
                end
            end
        end
    end

    # Compress structurally nonzero boundary columns of K_IB
    bcol_set = BitSet()
    for b in 1:M, (_, _, col) in posIB_full[b]
        push!(bcol_set, col)
    end
    bcols = collect(bcol_set)
    nIB = length(bcols)
    bcol_map = zeros(Int, nB)
    for (ci, col) in enumerate(bcols)
        bcol_map[col] = ci
    end
    posIB = [[(q, r, bcol_map[col]) for (q, r, col) in posIB_full[b]] for b in 1:M]

    ch = _balanced(ones(Int, M), max(1, nch))
    nchunks = length(ch) - 1
    lwI = _dsytrf_lwork(nI)
    lwG = _dsytrf_lwork(nG)

    btmap = _BTMap(idxI, idxB, idxG, bcols, posII, posIB, posIB_full, posBB, posE, posGI, posGB, posGG)
    def = _build_btdef(M, nI, nIB, nchunks, idxI, is_row, posII, posIB)
    l1 = _BTLevel1(
        zeros(nI, nI, M), zeros(LinearAlgebra.BlasInt, nI, M),
        zeros(nI, nIB, M), zeros(nI, nIB, M),
        [zeros(lwI) for _ in 1:nchunks],
        [zeros(nIB, nIB) for _ in 1:nchunks],
        [zeros(nIB) for _ in 1:nchunks],
        zeros(nI, M), zeros(Int, 3, M), fill(true, M),
    )
    swB = _BTSweep(nB, nc, M, 0)
    border = _BTBorder(
        zeros(nKy, nG), zeros(nKy, nG), zeros(nG, nG),
        zeros(LinearAlgebra.BlasInt, nG), zeros(lwG), zeros(nG),
    )

    BlockTridiagSolver(
        Ky, opt, M, nc, nI, nB, nIB, nb, nG, nchunks, ch,
        btmap, l1, swB, nothing, def, border,
        zeros(nc, max(M - 1, 0)), zeros(nc),
        zeros(nKy), zeros(nKy), zeros(nKy),
        true, false, false, nothing,
        0, 0, 0,
    )
end

# Shared sequential Bunch-Kaufman forward block-tridiagonal factorisation for
# both condensed (sw = B.swB, off = 0) and uncondensed (sw = B.swF, off = nI).
# Expects sw.Mmat[:,:,b] to already hold the stage-b diagonal block.
# Returns (np, n0, nn) on success, or nothing if any stage pivot is singular.
function _sweep_factor!(sw::_BTSweep, ev::Matrix{Float64}, M::Int, nc::Int)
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
        info = _dsytrf!(Mb, view(ipiv, :, b), work)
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

# Shared sequential forward + backward sweep for sw.r (already populated).
function _sweep_solve!(sw::_BTSweep, ev::Matrix{Float64}, tmp_x::Vector{Float64}, M::Int, nc::Int)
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
        BLAS.gemv!('N', -1.0, view(Y, :, :, b), tmp_x, 1.0, view(r, :, b))
    end
    return nothing
end

# Lazy sparse direct fallback when a stage pivot fails (even if K_y is invertible)
function _activate_fallback!(B::BlockTridiagSolver)
    if B.fallback === nothing
        T, o = _solver_and_options(:auto, :ma97, Dict{Symbol,Any}())
        B.fallback = _make_linear_solver(T, B.csc; opt=o, logger=MadNLP.MadNLPLogger())
    end
    MadNLP.factorize!(B.fallback)
    B.in_pos, B.in_zero, B.in_neg = MadNLP.inertia(B.fallback)
    B.use_fallback = true
    return B
end

# Level 1 via block-triangular defining-row elimination (when n_w > 0 and K_rr == 0).
# Returns true if all stages succeeded; false falls back to dense Bunch-Kaufman on K_II.
function _factor_level1_def!(B::BlockTridiagSolver, def::_BTDef)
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
            j_tol = 1e-6 * max_j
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
                    if !_lu_small!(Jd, def.blk_off[k], Jp, s - 1, sz, 1e-6)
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
            BLAS.syr2k!('L', 'T', 1.0, Sb, V, 1.0, KCC)
            # 6. Condense u (size nu) onto B_cols
            pu = 0; ngu = 0
            if nu > 0
                Kuub = view(def.Kuu, :, :, b)
                @inbounds for j in 1:nu, i in j:nu
                    Kuub[i, j] = KCC[i, j]
                end
                info = _dsytrf!(Kuub, view(def.ipiv_u, :, b), wku)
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
                    BLAS.gemm!('T', 'N', -1.0, KuBb, WuBb, 1.0, view(KCC, nu+1:nC, nu+1:nC))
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

function MadNLP.factorize!(B::BlockTridiagSolver)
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
                info = _dsytrf!(KbII, view(ipivI, :, b), wk)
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
                    BLAS.gemm!('T', 'N', -1.0, KbIB, WbIB, 0.0, sc)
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
            swF = _BTSweep(B.nb, nc, M, nI)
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
        BLAS.gemm!('T', 'N', -1.0, bd.CG, bd.VG, 1.0, bd.SG)
        info = _dsytrf!(bd.SG, bd.ipivG, bd.workG)
        info != 0 && return _activate_fallback!(B)
        p, z, ng = _bk_inertia(bd.SG, bd.ipivG)
        z > 0 && return _activate_fallback!(B)
        np += p; n0 += z; nn += ng
    end

    B.in_pos = np; B.in_zero = n0; B.in_neg = nn
    return B
end

function _solve_def_step1!(B::BlockTridiagSolver, def::_BTDef, x::AbstractVector{Float64},
    b::Int, c::Int)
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
    @inbounds for (q, r, col) in def.posHww[b]
        if r == col
            tw[r] -= nz[q] * dw[r]
        else
            tw[r] -= nz[q] * dw[col]
            tw[col] -= nz[q] * dw[r]
        end
    end
    BLAS.gemv!('T', 1.0, view(def.S, :, :, b), tw, 1.0, tC)
    @inbounds for (q, cC, rwi) in def.posKCw[b]
        tC[cC] -= nz[q] * dw[rwi]
    end
    @inbounds for k in 1:nu; def.ru[k, b] = tC[k]; end
    @inbounds for j in 1:nIB; rb[bcols[j]] += tC[nu + j]; end
    if nu > 0 && nIB > 0
        BLAS.gemv!('T', -1.0, view(def.WuB, :, :, b), view(def.ru, :, b), 0.0, tb)
        @inbounds for j in 1:nIB; rb[bcols[j]] += tb[j]; end
    end
    return nothing
end

function _solve_def_step4!(B::BlockTridiagSolver, def::_BTDef, x::AbstractVector{Float64},
    b::Int, c::Int)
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
            BLAS.gemv!('N', -1.0, view(def.KuB, :, :, b), tb, 1.0, xu)
        end
        LinearAlgebra.LAPACK.sytrs!('L', view(def.Kuu, :, :, b), view(def.ipiv_u, :, b), xu)
    end
    @inbounds for j in 1:nIB; tC[nu + j] = rb[bcols[j]]; end
    # x_w = d_w + S * x_C
    BLAS.gemv!('N', 1.0, view(def.S, :, :, b), tC, 1.0, dw)
    # x_lam = J_ww^-T (r_w - H_ww * x_w - K_Cw' * x_C)
    copyto!(tw, rw)
    @inbounds for (q, r, col) in def.posHww[b]
        if r == col
            tw[r] -= nz[q] * dw[r]
        else
            tw[r] -= nz[q] * dw[col]
            tw[col] -= nz[q] * dw[r]
        end
    end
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

function _solve_tridiag!(B::BlockTridiagSolver, x::AbstractVector{Float64})
    M, nc, nI, nB, nIB = B.M, B.nc, B.nI, B.nB, B.nIB
    mp, l1 = B.map, B.l1
    idxI, idxB, bcols = mp.idxI, mp.idxB, mp.bcols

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
        rI, rB = l1.rI, B.swB.r
        # Avoid thread-barrier overhead on tiny interiors (e.g. nI = 6 controls only)
        par_l1 = B.nch > 1 && nI >= 16
        # Step 1: scatter + RHS condensation (nonzero K_IB columns only)
        if nI > 0
            WIB, tmpIB = l1.WIB, l1.tmpIB
            if par_l1
                ch = B.ch
                @batch per=thread for c in 1:B.nch
                    tb = tmpIB[c]
                    for b in ch[c]:ch[c+1]-1
                        ri = view(rI, :, b); rb = view(rB, :, b)
                        @inbounds for l in 1:nI; ri[l] = x[idxI[l, b]]; end
                        @inbounds for l in 1:nB; rb[l] = x[idxB[l, b]]; end
                        if nIB > 0
                            BLAS.gemv!('T', -1.0, view(WIB, :, :, b), ri, 0.0, tb)
                            @inbounds for j in 1:nIB; rb[bcols[j]] += tb[j]; end
                        end
                    end
                end
            else
                tb = tmpIB[1]
                for b in 1:M
                    ri = view(rI, :, b); rb = view(rB, :, b)
                    @inbounds for l in 1:nI; ri[l] = x[idxI[l, b]]; end
                    @inbounds for l in 1:nB; rb[l] = x[idxB[l, b]]; end
                    if nIB > 0
                        BLAS.gemv!('T', -1.0, view(WIB, :, :, b), ri, 0.0, tb)
                        @inbounds for j in 1:nIB; rb[bcols[j]] += tb[j]; end
                    end
                end
            end
        else
            @inbounds for b in 1:M, l in 1:nB
                rB[l, b] = x[idxB[l, b]]
            end
        end
        # Steps 2 & 3: sequential forward + backward sweep on B_b
        _sweep_solve!(B.swB, B.ev, B.tmp_x, M, nc)
        # Step 4: interior recovery + gather back into x
        if nI > 0
            KII, ipivI, KIB, tmpIB = l1.KII, l1.ipivI, l1.KIB, l1.tmpIB
            if par_l1
                ch = B.ch
                @batch per=thread for c in 1:B.nch
                    tb = tmpIB[c]
                    for b in ch[c]:ch[c+1]-1
                        ri = view(rI, :, b); rb = view(rB, :, b)
                        if nIB > 0
                            @inbounds for j in 1:nIB; tb[j] = rb[bcols[j]]; end
                            BLAS.gemv!('N', -1.0, view(KIB, :, :, b), tb, 1.0, ri)
                        end
                        LinearAlgebra.LAPACK.sytrs!('L', view(KII, :, :, b), view(ipivI, :, b), ri)
                        @inbounds for l in 1:nI; x[idxI[l, b]] = ri[l]; end
                        @inbounds for l in 1:nB; x[idxB[l, b]] = rb[l]; end
                    end
                end
            else
                tb = tmpIB[1]
                for b in 1:M
                    ri = view(rI, :, b); rb = view(rB, :, b)
                    if nIB > 0
                        @inbounds for j in 1:nIB; tb[j] = rb[bcols[j]]; end
                        BLAS.gemv!('N', -1.0, view(KIB, :, :, b), tb, 1.0, ri)
                    end
                    LinearAlgebra.LAPACK.sytrs!('L', view(KII, :, :, b), view(ipivI, :, b), ri)
                    @inbounds for l in 1:nI; x[idxI[l, b]] = ri[l]; end
                    @inbounds for l in 1:nB; x[idxB[l, b]] = rb[l]; end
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
function _sym_csc_berr(K::SparseMatrixCSC{Float64,Int32},
    x::AbstractVector{Float64}, rhs::Vector{Float64},
    res::Vector{Float64}, scl::Vector{Float64})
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

function _solve_fallback!(B::BlockTridiagSolver, x::AbstractVector{Float64})
    if x isa Vector{Float64}
        return MadNLP.solve_linear_system!(B.fallback, x)
    end
    v = Vector{Float64}(x)
    MadNLP.solve_linear_system!(B.fallback, v)
    copyto!(x, v)
    return x
end

function MadNLP.solve_linear_system!(B::BlockTridiagSolver, x::AbstractVector{Float64})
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
        BLAS.gemv!('T', -1.0, bd.CG, x, 1.0, tg)
        LinearAlgebra.LAPACK.sytrs!('L', bd.SG, bd.ipivG, tg)
        BLAS.gemv!('N', -1.0, bd.VG, tg, 1.0, x)
        @inbounds for g in 1:B.nG; x[B.map.idxG[g]] = tg[g]; end
    end
    if check_res && _sym_csc_berr(B.csc, x, B.rhs_buf, B.res_buf, B.abs_buf) > B.opt.residual_tol
        _activate_fallback!(B)
        copyto!(x, B.rhs_buf)
        return _solve_fallback!(B, x)
    end
    return x
end

MadNLP.default_options(::Type{BlockTridiagSolver}) = BlockTridiagOptions()
MadNLP.input_type(::Type{BlockTridiagSolver}) = :csc
MadNLP.is_supported(::Type{BlockTridiagSolver}, ::Type{Float64}) = true
if isdefined(MadNLP, :create_linear_solver)
    MadNLP.create_linear_solver(::Type{BlockTridiagSolver}, csc::SparseMatrixCSC; kwargs...) =
        BlockTridiagSolver(csc; kwargs...)
end
MadNLP.inertia(B::BlockTridiagSolver) = (B.in_pos, B.in_zero, B.in_neg)
MadNLP.is_inertia(::BlockTridiagSolver) = true
MadNLP.improve!(::BlockTridiagSolver) = false
MadNLP.introduce(::BlockTridiagSolver) = "BlockTridiag (pure-Julia LBL')"
