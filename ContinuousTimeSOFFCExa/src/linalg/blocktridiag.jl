# =============================================================================
# linalg/blocktridiag.jl --- pure-Julia 2-level block-tridiagonal LBL' solver for K_y
# =============================================================================
#
# Replaces MUMPS/MA27 on the deterministic-size KKT matrix K_y inside :sweeps
# (`sweep_inner = :blocktridiag`, selected by default), and can
# also be used directly as a standalone MadNLP linear solver on `:det` problems
# (`linear_solver = :sweeps` or `:blocktridiag`).
#
# Uses no external C/Fortran sparse solver in the normal path: only LAPACK
# `ssytrf_` or `dsytrf_` / `LAPACK.sytrs!` (Bunch-Kaufman symmetric indefinite LBL') and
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
struct _BTLevel1{T}
    KII::Array{T,3}                       # (nI, nI, M)
    ipivI::Matrix{LinearAlgebra.BlasInt}        # (nI, M)
    KIB::Array{T,3}                       # (nI, nIB, M)
    WIB::Array{T,3}                       # (nI, nIB, M) = K_II^-1 K_IB
    workI::Vector{Vector{T}}              # per-chunk sytrf workspace for nI
    schurI::Vector{Matrix{T}}             # per-chunk (nIB, nIB) Schur scratch
    tmpIB::Vector{Vector{T}}              # per-chunk (nIB,) solve scratch
    rI::Matrix{T}                         # (nI, M)
    in_I::Matrix{Int}                           # (3, M) per-stage inertia
    ok_I::Vector{Bool}                          # (M,)
end

# Reusable block-tridiagonal sweep storage (shared by condensed nB and uncondensed nb)
struct _BTSweep{T}
    Mmat::Array{T,3}                      # (ns, ns, M)
    ipiv::Matrix{LinearAlgebra.BlasInt}         # (ns, M)
    Y::Array{T,3}                         # (ns, nc, max(M-1, 0))
    work::Vector{T}                       # sytrf workspace for ns
    r::Matrix{T}                          # (ns, M)
    off::Int                                    # offset of B_b inside stage block (0 or nI)
end

function _BTSweep(::Type{T}, ns::Int, nc::Int, M::Int, off::Int) where T
    _BTSweep(
        zeros(T,ns, ns, M),
        zeros(LinearAlgebra.BlasInt, ns, M),
        zeros(T,ns, nc, max(M - 1, 0)),
        zeros(T,_sytrf_lwork(T,ns)),
        zeros(T,ns, M),
        off,
    )
end

# Optional global border (nG > 0) workspaces
struct _BTBorder{T}
    CG::Matrix{T}                         # (nKy, nG)
    VG::Matrix{T}                         # (nKy, nG)
    SG::Matrix{T}                         # (nG, nG)
    ipivG::Vector{LinearAlgebra.BlasInt}        # (nG,)
    workG::Vector{T}                      # sytrf workspace for nG
    tmp_g::Vector{T}                      # (nG,)
end

abstract type AbstractBlockTridiagSolver{T} <: MadNLP.AbstractLinearSolver{T} end

mutable struct BlockTridiagSolver{T} <: AbstractBlockTridiagSolver{T}
    csc::SparseMatrixCSC{T,Int32}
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
    l1::_BTLevel1{T}
    swB::_BTSweep{T}                               # condensed boundary sweep (nB x nB, off = 0)
    swF::Union{Nothing,_BTSweep{T}}                # lazy uncondensed sweep (nb x nb, off = nI)
    def::Union{Nothing,_BTDef{T}}                  # optional block-triangular defining-row eliminator
    border::_BTBorder{T}
    ev::Matrix{T}                         # (nc, M-1) actual inter-stage coupling values
    tmp_x::Vector{T}                      # (nc,) backward-sweep scratch
    rhs_buf::Vector{T}                    # (nKy,) RHS copy for residual check / fallback retry
    res_buf::Vector{T}                    # (nKy,) residual scratch
    abs_buf::Vector{T}                    # (nKy,) componentwise scale scratch
    condensed::Bool
    use_def::Bool
    use_fallback::Bool
    fallback::Any                               # lazy sparse direct solver on stage pivot failure
    nfallback::Int                              # count of inner sparse fallbacks (`sweep_stats`)
    in_pos::Int
    in_zero::Int
    in_neg::Int
end

# Standalone MadNLP linear solver constructor (e.g. for :det problems)
function BlockTridiagSolver(csc::SparseMatrixCSC{T,Int32};
    opt::BlockTridiagOptions=BlockTridiagOptions(), logger=MadNLP.MadNLPLogger()) where {T<:Union{Float32,Float64}}
    L = opt.sweep_layout
    L === nothing && error("BlockTridiagSolver requires `sweep_layout` in options")
    n = size(csc, 1)
    n == L.n || error("BlockTridiagSolver: the KKT matrix is $n but the layout expects " *
        "nvar + ncon = $(L.n) (inequality slacks, or fixed variables removed by MakeParameter?)")
    nvar = L.nvar
    Yv = collect(1:nvar)
    Yc = collect(nvar+1:n)
    nch = _sweep_nthreads(opt)
    return BlockTridiagSolver(csc, Yv, Yc, L, nch; opt=opt)
end

function BlockTridiagSolver(Ky::SparseMatrixCSC{T,Int32}, S_Yv::Vector{Int},
    S_Yc::Vector{Int}, L::SweepLayout, nch::Int;
    opt::BlockTridiagOptions=BlockTridiagOptions(sweep_layout=L)) where T
    # Interior state rows need variable-size stage blocks. Reserving one
    # global border column per node would destroy linear scaling in M.
    _has_interior(L.events, L.M) &&
        return ChainSolver(Ky, L; original=vcat(S_Yv, S_Yc))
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
    lwI = _sytrf_lwork(T,nI)
    lwG = _sytrf_lwork(T,nG)

    btmap = _BTMap(idxI, idxB, idxG, bcols, posII, posIB, posIB_full, posBB, posE, posGI, posGB, posGG)
    def = _build_btdef(T,M, nI, nIB, nchunks, idxI, is_row, posII, posIB)
    l1 = _BTLevel1(
        zeros(T,nI, nI, M), zeros(LinearAlgebra.BlasInt, nI, M),
        zeros(T,nI, nIB, M), zeros(T,nI, nIB, M),
        [zeros(T,lwI) for _ in 1:nchunks],
        [zeros(T,nIB, nIB) for _ in 1:nchunks],
        [zeros(T,nIB) for _ in 1:nchunks],
        zeros(T,nI, M), zeros(Int, 3, M), fill(true, M),
    )
    swB = _BTSweep(T,nB, nc, M, 0)
    border = _BTBorder(
        zeros(T,nKy, nG), zeros(T,nKy, nG), zeros(T,nG, nG),
        zeros(LinearAlgebra.BlasInt, nG), zeros(T,lwG), zeros(T,nG),
    )

    BlockTridiagSolver(
        Ky, opt, M, nc, nI, nB, nIB, nb, nG, nchunks, ch,
        btmap, l1, swB, nothing, def, border,
        zeros(T,nc, max(M - 1, 0)), zeros(T,nc),
        zeros(T,nKy), zeros(T,nKy), zeros(T,nKy),
        true, false, false, nothing, 0,
        0, 0, 0,
    )
end

MadNLP.default_options(::Type{BlockTridiagSolver}) = BlockTridiagOptions()
MadNLP.input_type(::Type{BlockTridiagSolver}) = :csc
MadNLP.is_supported(::Type{BlockTridiagSolver}, ::Type{T}) where {T<:Union{Float32,Float64}} = true
if isdefined(MadNLP, :create_linear_solver)
    MadNLP.create_linear_solver(::Type{BlockTridiagSolver}, csc::SparseMatrixCSC; kwargs...) =
        BlockTridiagSolver(csc; kwargs...)
end
MadNLP.inertia(B::AbstractBlockTridiagSolver) = (B.in_pos, B.in_zero, B.in_neg)
MadNLP.is_inertia(::AbstractBlockTridiagSolver) = true
MadNLP.improve!(::AbstractBlockTridiagSolver) = false
MadNLP.introduce(::BlockTridiagSolver) = "BlockTridiag (pure-Julia LBL')"
