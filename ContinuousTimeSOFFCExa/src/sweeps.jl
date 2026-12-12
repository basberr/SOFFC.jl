# The z variables and rows are the moment blocks, including the terminal
# cost-to-go or lifted observation inverse when present. The y block holds
# everything else. The constraint Jacobian has J_yz = 0, and J_zz is swept
# along time. Standard diagonal blocks act as X -> F X + X F'.
#
# The constraint preconditioner keeps the full Jacobian and the y Hessian.
# Applying its inverse takes a transposed sweep, a sparse solve for y, and
# a sweep. See docs/src/backends.md for the residual test and the fallback.

"""
    SweepLayout

Where the P/S blocks sit in MadNLP's KKT order: variables `1:nvar`, then rows
(`nvar + r`).  Built from an `Engine` by [`sweep_layout`](@ref).
"""
struct SweepLayout
    covariance::Bool
    n::Int                        # KKT size, nvar + ncon
    nvar::Int
    nx::Int
    np::Int
    M::Int
    nnode::Int
    nrow::Int
    gains::UnitRange{Int}         # gain variables relative to the stage's first column
    vP::Vector{UnitRange{Int}}    # P variables of block b (empty without P)
    rP::Vector{UnitRange{Int}}    # P rows of stage b
    vS::Vector{UnitRange{Int}}    # S variables of block b (empty without S)
    rS::Vector{UnitRange{Int}}    # S rows of stage b
    vT::UnitRange{Int}            # the tail s_N (empty without a tail)
    rT::UnitRange{Int}            # the tail rows
    coupled::Bool                 # noise_order = 1: the P rows also read Σ of their stage
    vW::Vector{UnitRange{Int}}    # noise_order = 1 with W lifted (H(x)): W variables of block b,
    rW::Vector{UnitRange{Int}}    # and its rows, which read P + Σ (empty otherwise)
end

"""
    sweep_layout(e::Engine) -> SweepLayout

The KKT index ranges of every P/S block, from the node layout.  Row order inside
a stage is [x | P | S | t_f | defining rows] (`build_node_code`).
"""
function sweep_layout(e::Engine)
    c = e.code
    nx, np, M, nnode, nrow, nvar = e.nx, e.npx, e.M, e.nnode, e.nrow, e.nvar
    oPr = nx                                  # first P row after the x rows
    oSr = nx + (e.hasP ? np : 0)
    vP = e.hasP ? [(b-1)*nnode+c.oP .+ (1:np) for b in 1:M] : UnitRange{Int}[]
    rP = e.hasP ? [nvar + (b-1)*nrow + oPr .+ (1:np) for b in 1:M] : UnitRange{Int}[]
    vS = e.hasW ? [(b-1)*nnode+c.oS .+ (1:np) for b in 1:M] : UnitRange{Int}[]
    rS = e.hasW ? [nvar + (b-1)*nrow + oSr .+ (1:np) for b in 1:M] : UnitRange{Int}[]
    vT = e.otail == 0 ? (1:0) : e.otail .+ (1:np)
    rT = e.otail == 0 ? (1:0) : nvar + e.rtail .+ (1:np)
    # noise_order = 1 with a state-dependent H: W̃ = E[H H']^-1 is lifted and its rows read
    # P + Σ, so W joins z (the third part of each stage block, sweeps_coupled.jl).  Its rows
    # come after the lifted and C rows among the defining rows, before R's.
    nw = _noise1(e.prob) && e.hasW ? c.nw2 : 0
    oWr = c.nflow - c.nr2 - c.nw2
    vW = nw > 0 ? [(b-1)*nnode+c.ow .+ (1:nw) for b in 1:M] : UnitRange{Int}[]
    rW = nw > 0 ? [nvar + (b-1)*nrow + oWr .+ (1:nw) for b in 1:M] : UnitRange{Int}[]
    gains = c.ou+e.nu+1:c.oxd
    SweepLayout(_covariance(e.prob), e.nvar + e.ncon, nvar, nx, np, M, nnode, nrow, gains,
        vP, rP, vS, rS, vT, rT, _noise1(e.prob), vW, rW)
end

# M's trial shifts of H_yy (`_factorize_inner!`): Ipopt's inertia-correction ladder
# (first_hessian_perturbation, then x perturb_inc_fact_first, or x perturb_inc_fact
# after a shift was needed, restarting at perturb_dec_fact of the last one, within
# [min_hessian_perturbation, max_hessian_perturbation]).
const _MREG_FIRST = 1e-4
const _MREG_INC_FIRST = 100.0
const _MREG_INC = 8.0
const _MREG_DEC = 1 / 3
const _MREG_MIN = 1e-20
const _MREG_MAX = 1e20

Base.@kwdef mutable struct SweepOptions <: MadNLP.AbstractOptions
    sweep_layout::Union{Nothing,SweepLayout} = nothing   # set by build_solver
    sweep_tol::Float64 = 1e-8            # relative residual, PCG's preconditioned norm
    sweep_rtol::Union{Nothing,Float64} = nothing # reduced KKT residual target, nothing uses sweep_tol
    sweep_maxit::Int = 500               # Krylov iterations per solve before the direct fallback
    sweep_inner::Any = :auto             # direct solver for the deterministic-size KKT, built at the
                                         # first factorisation: a linear_solver symbol, a solver type,
                                         # or :auto (:blocktridiag with a sparse fallback)
    sweep_inner_opts::Dict{Symbol,Any} = Dict{Symbol,Any}()   # its options, over the package's defaults
    sweep_fallback::Bool = true          # a direct solver on the full KKT when the Krylov solve fails
    sweep_fallback_solver::Any = :auto   # ... which one: a linear_solver symbol, a solver type, or :auto
                                         # (MA97 with a licensed HSL, MUMPS otherwise); created on first use
    sweep_fallback_order::Symbol = :structural  # ... its pivot order: :structural (kktorder.jl; MA97 only:
                                         # read from the block structure, so the analysis takes a
                                         # fraction of a second) or :solver (the solver's own, METIS)
    sweep_pairing::Any = nothing         # set by build_solver: the KKT's structural pairing (KKTPairing)
    sweep_check_inertia::Bool = false    # diagnostic: compare PCG's verdict with MUMPS's true inertia
    sweep_verbose::Bool = false          # diagnostic: one line per factorisation and per solve
    sweep_mreg::Union{Bool,Symbol} = :auto  # true shifts H_yy locally, false delegates to MadNLP
    sweep_gain_regularization::Float64 = 0.0    # Newton diagonal shift on the scaled gain columns
    sweep_reduced_regularization::Bool = true    # MadNLP's delta_w on the y variables only (the
                                         # reduced Hessian in y gets delta_w I), not on P/S;
                                         # false: MadNLP's own rule, on every variable
    sweep_threads::Int = 0               # threads of the solver's parallel loops; 0: all of Julia's
    sweep_pipeline::Bool = true          # :covariance: the P and Sigma sweeps of a J_zz solve pipelined
                                         # on two threads (bit-identical; false: one after the other)
end

# (row, column, position in the KKT's nzval) of every stored entry of K[rows, cols]
# (lower triangle: the caller asks only for blocks below the diagonal or for a
# principal block, whose lower triangle is stored).
function _entries(csc, rows, cols)
    inrow = falses(size(csc, 1))
    inrow[rows] .= true
    R, C, P = Int[], Int[], Int[]
    for c in cols, p in csc.colptr[c]:csc.colptr[c+1]-1
        r = Int(csc.rowval[p])
        inrow[r] && (push!(R, r); push!(C, c); push!(P, p))
    end
    R, C, P
end

# For each column in `cols`, the nzval positions of its entries whose row is in
# `rows`, CSC-style (ptr, pos).
function _colpos(csc, rows, cols)
    inrow = falses(size(csc, 1))
    inrow[rows] .= true
    ptr = Int32[1]; pos = Int32[]
    for c in cols
        for q in csc.colptr[c]:csc.colptr[c+1]-1
            inrow[csc.rowval[q]] && push!(pos, q)
        end
        push!(ptr, length(pos) + 1)
    end
    ptr, pos
end

function _findpos(csc, r, c)
    for p in csc.colptr[c]:csc.colptr[c+1]-1
        csc.rowval[p] == r && return p
    end
    0
end

"A lower-triangular CSC of K[I, I] (Int32, as MUMPS takes it) and its nzval map."
function _principal_lower(csc, I::Vector{Int})
    loc = zeros(Int, size(csc, 1))
    loc[I] .= 1:length(I)
    R, C, P = _entries(csc, I, I)
    Ri, Ci = loc[R], loc[C]
    # keep the lower triangle of the submatrix (I is sorted, so it is K's)
    keep = Ri .>= Ci
    Ri, Ci, P = Ri[keep], Ci[keep], P[keep]
    perm = sortperm(collect(zip(Ci, Ri)))
    Ri, Ci, P = Ri[perm], Ci[perm], P[perm]
    n = length(I)
    colptr = zeros(Int32, n + 1)
    colptr[1] = 1
    for c in Ci; colptr[c+1] += 1; end
    cumsum!(colptr, colptr)
    SparseMatrixCSC{eltype(csc),Int32}(n, n, colptr, Int32.(Ri), zeros(eltype(csc), length(P))), P
end

# A coupling block as (rows, columns, nzval positions, values), in KKT indices.
const _Coupling{T} = Tuple{Vector{Int},Vector{Int},Vector{Int},Vector{T}}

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

# One part of J_zz: the P blocks, or the S blocks with the tail.  J_zz is block diagonal
# between the two parts (under :covariance, the Σ rows also read P of their stage:
# `SweepSolver.cross`), and each part is block bidiagonal in time, swept stage by stage.
struct _LyapPart{T}
    v::Vector{UnitRange{Int}}; r::Vector{UnitRange{Int}}   # variables / rows of stage b
    ascending::Bool              # the forward sweep's stage order (S of :cost_to_go: M -> 1)
    tail::Bool                   # the tail s_N comes with this part
    # stage b's rows x the variables of the stage its forward sweep did just before
    # (b - 1 ascending, b + 1 or the tail descending); empty at the first stage
    c::Vector{_Coupling{T}}
    # the Lyapunov blocks: F read from n^2 entries, kept as its real Schur form T = Z' F Z
    # (T' too: the forward solves read its columns)
    posF::Array{Int,3}
    Z::Array{T,3}; T::Array{T,3}; Tt::Array{T,3}
    # the inverses of the small (<= 4 x 4) systems of T's block pairs, per stage, for the
    # forward (:, 1, b) and the transposed (:, 2, b) solve
    Mi::Array{T,3}
    # the F entries of the last Schur forms and their verdicts, per stage (NaN / false:
    # none yet), so that a retry with the same Jacobian keeps them
    Fv::Array{T,3}; Fok::Vector{Bool}
    buf::_PartBuf{T}
end

# x = J_part^-1 t at stage b's block (transposed: y = J_part^-T t); t is overwritten
@inline _lyap_stage!(x, p::_LyapPart, b, t, B::_PartBuf, pr, pc, transposed::Bool) =
    _lyap!(x, view(p.Z, :, :, b), view(p.T, :, :, b), view(p.Tt, :, :, b),
        view(p.Mi, :, transposed ? 2 : 1, b), t, B, pr, pc, transposed)

# Per-solver history, reset at the first Newton step of each solve. Until
# MadNLP enters its regular phase keep a definite preconditioner (this
# includes the initial least-squares solves).
Base.@kwdef mutable struct _SweepRegularization
    local_shift::Bool = true
    delegated::Bool = false
    stalled::Int = 0
    reference::Float64 = Inf
    trial::Bool = false                  # one early PCG retry per Newton step
end

# The counts of a SweepSolver, which `sweep_stats` reports
Base.@kwdef mutable struct _SweepCounts
    dual_init::Union{Nothing,NamedTuple} = nothing
    nsolve::Int = 0; nit::Int = 0         # KKT solves, PCG iterations
    maxit_seen::Int = 0; nfail::Int = 0   # the most in one solve; solves short of sweep_tol
    nfallback::Int = 0; ndirect::Int = 0  # fallbacks to the direct solver, its factorisations
    nnegcurv::Int = 0                     # negative curvature found (a wrong inertia)
    nmaxit::Int = 0                       # fallbacks after sweep_maxit iterations
    nmreg::Int = 0                        # factorisations where M shifted H_yy
    ndelegate::Int = 0                   # indefinite inner factorisations left to MadNLP
    nrecover::Int = 0                    # switches to local shifts after stalled Newton steps
    nretry::Int = 0                      # early PCG exits requesting regularisation
    nrestart::Int = 0                    # PCG restarts with a recomputed residual
    chk::Dict{Symbol,Int} = Dict{Symbol,Int}()    # sweep_check_inertia
end

"""
    SweepSolver

MadNLP linear solver for the SOFFC/SOOC KKT systems: P and S eliminated by
Lyapunov sweeps, projected PCG on the exact matrix (a factorisation with a dual
regularisation goes to the direct fallback), and `sweep_inner` on the
deterministic-size block (`:blocktridiag` by default).
`linear_solver = :sweeps`; see the header of `sweeps.jl`.
"""
mutable struct SweepSolver{T<:LinearAlgebra.BlasReal} <: MadNLP.AbstractLinearSolver{T}
    csc::SparseMatrixCSC{T,Int32}
    L::SweepLayout
    opt::SweepOptions
    logger::MadNLP.MadNLPLogger
    Zv::Vector{Int}; Zc::Vector{Int}; Yv::Vector{Int}; Yc::Vector{Int}; Iy::Vector{Int}
    # J_zy and the two parts of J_zz as column-wise nzval positions (CSC order, Int32):
    # products read MadNLP's matrix in place, contiguously
    zy_ptr::Vector{Int32}; zy_pos::Vector{Int32}
    # the two parts of J_zz, P (1) and S + tail (2)
    parts::NTuple{2,_LyapPart{T}}
    # :covariance: Σ rows of stage b x P vars of stage b, and the second part's right-hand side
    cross::Vector{_Coupling{T}}
    coupled_rhs::Vector{T}
    pr::Vector{Int}; pc::Vector{Int}          # vech pairs (r >= c)
    # the tail block (identity in practice), dense
    tail_p::Matrix{Int}; tail_lu::Any
    # the deterministic-size KKT and its direct solver, created by the first
    # factorisation: MUMPS's analysis reads the values, and an analysis on the zeros
    # MadNLP builds its KKT with delays many more pivots
    Ky::SparseMatrixCSC{T,Int32}; Ky_p::Vector{Int}; inner::Any
    inner_type::Any; inner_opt::Any
    # work
    w::NTuple{8,Vector{T}}
    wy::Vector{T}
    # the fallback: the direct solver on the full KKT (sweep_fallback_solver), created on first
    # use; `always_direct`: the P/S blocks failed the structural check, so it takes every
    # factorisation; `mode_direct`: it decides the current one
    full::Any; epoch::Int; full_epoch::Int; always_direct::Bool; mode_direct::Bool
    # projected PCG: in each variable column of the (row-sorted) KKT, W = K[vars, vars]
    # ends at wend[j] and J = K[rows, vars] follows; the row-diagonal positions (a
    # nonzero there is a dual regularisation); work
    wend::Vector{Int32}
    cdp::Vector{Int}; dualreg::Bool; rejected::Bool
    pw::NTuple{8,Vector{T}}
    # the products, threaded as gathers: W's strictly lower entries by row (row i left
    # of the diagonal) and J_zy by z row, their values copied at each factorisation;
    # loop chunks balanced by entries
    wu_ptr::Vector{Int32}; wu_col::Vector{Int32}; wu_pos::Vector{Int32}; wu_val::Vector{T}
    zr_ptr::Vector{Int32}; zr_col::Vector{Int32}; zr_pos::Vector{Int32}; zr_val::Vector{T}
    chW::Vector{Int}; chJ::Vector{Int}; chZY::Vector{Int}; chZr::Vector{Int}
    mreg::_SweepRegularization
    cnt::_SweepCounts                     # statistics (`sweep_stats`)
    # M's own shift of H_yy (`sweep_mreg`): the y variables' diagonal in Ky, and the
    # shift of this factorisation and of the last one that needed it
    kyd::Vector{Int}; dM::Float64; dM_last::Float64
    part::Vector{Float64}                 # per-chunk partial sums of the fused dot products
    # J by row (positions in the KKT, variable columns, chunks), for the threaded
    # residual of PCG's acceptance test; built at its first use
    jrows::Any
    # the row indexes of MadNLP's hess_com / jac_com for the threaded K x of its
    # iterative refinement (`_KMul`); built at its first use
    kmul::Any
    # the Schur work spaces of the factorisation, one per chunk of stages
    schurws::Vector{_SchurWork{T}}
    # _zpipe!: stages finished by the leading sweep
    pipe::Threads.Atomic{Int}
    cpl::Any                             # noise_order = 1: the stages' coupled blocks (_Coupled{T}), or nothing
end

function SweepSolver(csc::SparseMatrixCSC{T,Int32};
    opt::SweepOptions=SweepOptions(), logger=MadNLP.MadNLPLogger()) where {T<:LinearAlgebra.BlasReal}
    opt.sweep_mreg === :auto || opt.sweep_mreg isa Bool ||
        throw(ArgumentError("sweep_mreg must be :auto, true or false"))
    L = opt.sweep_layout
    L === nothing && error("linear_solver = :sweeps needs the KKT layout, which " *
                           "build_solver / solve set from the Engine; it cannot be " *
                           "passed to MadNLP directly.")
    isfinite(opt.sweep_gain_regularization) && opt.sweep_gain_regularization >= 0 ||
        throw(ArgumentError("sweep_gain_regularization must be finite and nonnegative"))
    size(csc, 1) == L.n || error("sweeps: the KKT matrix is $(size(csc, 1)) but the " *
        "layout expects nvar + ncon = $(L.n) (inequality slacks, or fixed variables " *
        "removed by MakeParameter?)")
    n, nvar, nx, np, M = L.n, L.nvar, L.nx, L.np, L.M
    Zv = sort!(vcat(collect.(L.vP)..., collect.(L.vS)..., collect.(L.vW)..., collect(L.vT)))
    Zc = sort!(vcat(collect.(L.rP)..., collect.(L.rS)..., collect.(L.rW)..., collect(L.rT)))
    length(Zv) == length(Zc) || error("sweeps: P/S block not square")
    inz = falses(n); inz[Zv] .= true; inz[Zc] .= true
    Yv = [i for i in 1:nvar if !inz[i]]
    Yc = [i for i in nvar+1:n if !inz[i]]
    Iy = vcat(Yv, Yc)

    # J_yz = 0 and J_zz block-bidiagonal, from the stored pattern
    Ryz, _, _ = _entries(csc, Yc, Zv)
    isempty(Ryz) || error("sweeps: $(length(Ryz)) entries of rows outside P/S read P or S")
    blockof = zeros(Int, n)          # the stage of a z index (M + 1 for the tail)
    kindof = zeros(Int8, n)          # 1 P var, 2 S var, 3 tail var, 4 P row, 5 S row, 6 tail row,
    for b in 1:M                     # 7 W var, 8 W row
        isempty(L.vW) || (blockof[L.vW[b]] .= b; kindof[L.vW[b]] .= 7;
                          blockof[L.rW[b]] .= b; kindof[L.rW[b]] .= 8)
        isempty(L.vP) || (blockof[L.vP[b]] .= b; kindof[L.vP[b]] .= 1;
                          blockof[L.rP[b]] .= b; kindof[L.rP[b]] .= 4)
        isempty(L.vS) || (blockof[L.vS[b]] .= b; kindof[L.vS[b]] .= 2;
                          blockof[L.rS[b]] .= b; kindof[L.rS[b]] .= 5)
    end
    blockof[L.vT] .= M + 1; kindof[L.vT] .= 3
    blockof[L.rT] .= M + 1; kindof[L.rT] .= 6
    all(issorted(view(csc.rowval, csc.colptr[j]:csc.colptr[j+1]-1)) for j in 1:n) ||
        error("sweeps: the KKT's row indices are not sorted within columns")
    all(csc.colptr[j] == csc.colptr[j+1] || csc.rowval[csc.colptr[j]] >= j for j in 1:n) ||
        error("sweeps: the KKT is not stored as its lower triangle")
    zz_r, zz_c, _ = _entries(csc, Zc, Zv)
    for (r, c) in zip(zz_r, zz_c)
        kr, kc, br, bc = kindof[r], kindof[c], blockof[r], blockof[c]
        ok = (kr == 4 && kc == 1 && (bc == br || bc == br - 1)) ||
             (kr == 5 && kc == 2 && (bc == br || bc == br + (L.covariance ? -1 : 1))) ||
             (L.covariance && kr == 5 && kc == 1 && bc == br) ||
             (L.coupled && kr == 4 && kc == 2 && bc == br) ||
             (L.coupled && (kr == 4 || kr == 5) && kc == 7 && bc == br) ||
             (L.coupled && kr == 8 && (kc == 1 || kc == 2 || kc == 7) && bc == br) ||
             (kr == 5 && kc == 3 && br == M) ||
             (kr == 6 && kc == 3)
        ok || error("sweeps: J_zz has an entry outside the block-bidiagonal pattern " *
                    "(row kind $kr of block $br, variable kind $kc of block $bc)")
    end
    zy_ptr, zy_pos = _colpos(csc, Zc, Yv)

    # couplings, per stage
    sub(rows, cols) = (rr = _entries(csc, rows, cols); (rr[1], rr[2], rr[3], zeros(T, length(rr[3]))))::_Coupling{T}
    empty4() = (Int[], Int[], Int[], T[])::_Coupling{T}
    cP = _Coupling{T}[b == 1 || isempty(L.vP) ? empty4() : sub(L.rP[b], L.vP[b-1]) for b in 1:M]
    # S rows of b x S vars of b-1 (:covariance) or of b+1 (the tail at b = M)
    cS = _Coupling{T}[isempty(L.vS) ? empty4() :
                   L.covariance ? (b > 1 ? sub(L.rS[b], L.vS[b-1]) : empty4()) :
                   b < M ? sub(L.rS[b], L.vS[b+1]) : (isempty(L.vT) ? empty4() : sub(L.rS[b], L.vT))
                   for b in 1:M]

    cross = L.covariance ? _Coupling{T}[sub(L.rS[b], L.vP[b]) for b in 1:M] : _Coupling{T}[]

    # positions of F's entries: F_ik = B[(i,k),(k,k)] (i != k), F_kk = B[(k,k),(k,k)]/2
    prs = [(r, c) for c in 1:nx for r in c:nx]
    kidx = zeros(Int, nx, nx)
    for (i, (r, c)) in enumerate(prs); kidx[r, c] = i; kidx[c, r] = i; end
    function fpos(rows, cols)
        P = zeros(Int, nx, nx)
        for k in 1:nx, i in 1:nx
            P[i, k] = _findpos(csc, rows[kidx[i, k]], cols[kidx[k, k]])
        end
        P
    end
    posFP = zeros(Int, nx, nx, isempty(L.vP) ? 0 : M)
    posFS = zeros(Int, nx, nx, isempty(L.vS) ? 0 : M)
    for b in 1:M
        isempty(L.vP) || (posFP[:, :, b] = fpos(L.rP[b], L.vP[b]))
        isempty(L.vS) || (posFS[:, :, b] = fpos(L.rS[b], L.vS[b]))
    end
    tail_p = zeros(Int, length(L.rT), length(L.vT))
    for (j, c) in enumerate(L.vT), (i, r) in enumerate(L.rT)
        tail_p[i, j] = _findpos(csc, r, c)
    end

    # the two parts
    function mkpart(v, r, asc, tail, c, posF)
        m = size(posF, 3)
        _LyapPart{T}(v, r, asc, tail, c, posF, zeros(T, nx, nx, m), zeros(T, nx, nx, m), zeros(T, nx, nx, m),
            zeros(T, 2nx * (nx + 2), 2, m), fill(T(NaN), nx, nx, m), fill(false, m), _PartBuf(T, np, nx, n))
    end
    parts = (mkpart(L.vP, L.rP, true, false, cP, posFP),
             mkpart(L.vS, L.rS, L.covariance, !isempty(L.vT), cS, posFS))

    # where W ends in each variable column, and the row diagonal
    wend = Int32[searchsortedlast(view(csc.rowval, csc.colptr[j]:csc.colptr[j+1]-1), nvar) +
                 csc.colptr[j] - 1 for j in 1:nvar]
    cdp = Int[]
    for j in nvar+1:n, q in csc.colptr[j]:csc.colptr[j+1]-1
        csc.rowval[q] == j ? push!(cdp, q) :
            error("sweeps: the KKT has an entry between two rows ($(csc.rowval[q]), $j)")
    end

    Ky, Ky_p = _principal_lower(csc, Iy)
    kyd = [_findpos(Ky, j, j) for j in eachindex(Yv)]
    all(>(0), kyd) || error("sweeps: a y variable has no diagonal entry in the KKT")
    itype, iopt = _inner_solver(opt, T)
    _fallback_solver(opt)   # validate sweep_fallback_solver eagerly at setup

    # the products' row indexes: W's strictly lower entries, and J_zy by z row
    cp, rv = csc.colptr, csc.rowval
    wu_ptr, wu_col, wu_pos = _by_row(nvar) do f
        for j in 1:nvar, q in cp[j]:wend[j]
            rv[q] > j && f(rv[q], j, q)
        end
    end
    zloc = zeros(Int, n); zloc[Zc] .= 1:length(Zc)
    zr_ptr, zr_col, zr_pos = _by_row(length(Zc)) do f
        for jj in eachindex(Yv), k in zy_ptr[jj]:zy_ptr[jj+1]-1
            q = zy_pos[k]
            f(zloc[rv[q]], Yv[jj], q)
        end
    end
    nch = _sweep_nthreads(opt)
    chW = _balanced([Int(wend[i] - cp[i] + 1 + wu_ptr[i+1] - wu_ptr[i]) + 1 for i in 1:nvar], nch)
    chJ = _balanced([Int(cp[j+1] - 1 - wend[j]) + 1 for j in 1:nvar], nch)
    chZY = _balanced([Int(zy_ptr[jj+1] - zy_ptr[jj]) + 1 for jj in eachindex(Yv)], nch)
    chZr = _balanced([Int(zr_ptr[t+1] - zr_ptr[t]) + 1 for t in eachindex(Zc)], nch)

    S = SweepSolver{T}(csc, L, opt, logger, Zv, Zc, Yv, Yc, Iy,
        zy_ptr, zy_pos, parts, cross, zeros(T, L.covariance ? n : 0),
        first.(prs), last.(prs), tail_p, nothing,
        Ky, Ky_p, nothing, itype, iopt,
        ntuple(_ -> zeros(T, n), 8), zeros(T, length(Iy)),
        nothing, 0, -1, false, false,
        wend, cdp, false, false,
        ntuple(_ -> zeros(T, n), 8),
        wu_ptr, wu_col, wu_pos, zeros(T, length(wu_pos)),
        zr_ptr, zr_col, zr_pos, zeros(T, length(zr_pos)),
        chW, chJ, chZY, chZr, _SweepRegularization(), _SweepCounts(),
        kyd, 0.0, 0.0,
        zeros(max(length(chW), length(chJ))), nothing, nothing,
        _SchurWork{T}[], Threads.Atomic{Int}(0), nothing)
    L.coupled && (S.cpl = _Coupled(S))
    S
end

# Sparse entries grouped by row (CSR from a column-ordered visit): `visit(f)` calls
# `f(row, col, pos)` for every entry, the same entries in the same order each time.
# Returns `ptr` (row r's entries are ptr[r]:ptr[r+1]-1) and their columns and
# positions, in visiting order within each row.  For the threaded gathers.
function _by_row(visit::F, nrows::Integer) where {F}
    cnt = zeros(Int32, nrows)
    visit((r, c, q) -> (cnt[r] += Int32(1); nothing))
    ptr = Vector{Int32}(undef, nrows + 1)
    ptr[1] = 1
    for r in 1:nrows; ptr[r+1] = ptr[r] + cnt[r]; end
    col = Vector{Int32}(undef, ptr[end] - 1)
    pos = similar(col)
    fill!(cnt, 0)
    visit() do r, c, q
        k = ptr[r] + cnt[r]
        cnt[r] += Int32(1)
        col[k] = c; pos[k] = q
        nothing
    end
    ptr, col, pos
end

# The deterministic-size KKT's solver: its type and options (the package's defaults
# for that solver, then sweep_inner_opts).
function _inner_solver(opt::SweepOptions, ::Type{T}=Float64) where {T}
    sel = opt.sweep_inner
    if sel === :auto || sel === nothing
        sel = T === Float64 ? :blocktridiag : _default_sparse_solver()
    elseif (sel === :blocktridiag || sel === BlockTridiagSolver) && T !== Float64
        throw(ArgumentError(
            "sweep_inner = :blocktridiag only supports Float64 (got $T); " *
            "use :auto, :mumps, or an HSL solver"))
    end
    _solver_and_options(sel, opt.sweep_inner_opts)
end
function _fallback_solver(opt::SweepOptions)
    sel = opt.sweep_fallback_solver
    (sel === :blocktridiag || sel === BlockTridiagSolver) && throw(ArgumentError(
        "sweep_fallback_solver = :blocktridiag is not supported on the full SOOC/SOFFC KKT " *
        "(use :auto, :mumps, or an HSL solver such as :ma97)"))
    _solver_and_options(sel, Dict{Symbol,Any}())
end

# A direct solver's type and options. `:auto` picks the default sparse solver.
# Apply the package's defaults, then `extra`.
function _solver_and_options(sel, extra::Dict{Symbol,Any})
    (sel === :auto || sel === nothing) && (sel = _default_sparse_solver())
    T = sel isa Symbol ? _ls(sel) : sel
    base = T === MadNLP.MumpsSolver ? copy(_MUMPS_DEFAULTS) :
           sel isa Symbol ? something(_solver_defaults(sel), Dict{Symbol,Any}()) : Dict{Symbol,Any}()
    o = MadNLP.default_options(T)
    MadNLP.set_options!(o, merge(base, extra))
    T, o
end

# The threads the parallel loops use: `sweep_threads`, or all of Julia's.
_sweep_nthreads(opt) = opt.sweep_threads > 0 ? clamp(opt.sweep_threads, 1, Threads.nthreads()) :
                       Threads.nthreads()

# Bounds b[1] = 1 <= ... <= b[nch+1] = n + 1 cutting 1:n into nch chunks of about
# equal work.
function _balanced(work::Vector{Int}, nch::Int)
    n = length(work)
    nch = clamp(nch, 1, max(n, 1))
    b = fill(n + 1, nch + 1); b[1] = 1
    tot = sum(work; init=0)
    acc, c = 0, 1
    for i in 1:n
        acc += work[i]
        while c < nch && acc * nch >= c * tot
            c += 1; b[c] = i + 1
        end
    end
    b
end
# f(lo, hi) on each chunk of b, one chunk per thread (Polyester: its threads spin
# between loops, so the short loops of a CG iteration do not wait for sleeping threads)
function _pfor(f::F, b::Vector{Int}) where {F}
    nch = length(b) - 1
    if nch == 1
        f(b[1], b[2] - 1)
    else
        @batch per=thread for c in 1:nch
            f(b[c], b[c+1] - 1)
        end
    end
    nothing
end
# The same, f returning a Float64 per chunk: their sum (partial sums in `part`, one
# slot per chunk, so a reduction rides along a parallel loop at no extra pass)
function _pfor_sum(f::F, b::Vector{Int}, part::Vector{Float64}) where {F}
    nch = length(b) - 1
    nch == 1 && return f(b[1], b[2] - 1)
    @batch per=thread for c in 1:nch
        part[c] = f(b[c], b[c+1] - 1)
    end
    s = 0.0
    @inbounds for c in 1:nch; s += part[c]; end
    s
end
# ... their maximum
function _pfor_max(f::F, b::Vector{Int}, part::Vector{Float64}) where {F}
    nch = length(b) - 1
    nch == 1 && return f(b[1], b[2] - 1)
    @batch per=thread for c in 1:nch
        part[c] = f(b[c], b[c+1] - 1)
    end
    m = 0.0
    @inbounds for c in 1:nch; m = max(m, part[c]); end
    m
end

function _full_solver!(S::SweepSolver)
    if S.full === nothing              # created on first use: the values are known by then
        T, fopt = _fallback_solver(S.opt)
        pr = S.opt.sweep_fallback_order === :structural ? S.opt.sweep_pairing : nothing
        t0 = time()
        S.full = _direct_solver(T, S.csc, fopt, S.logger, pr)
        _vlog(S, "direct solver $(T) created (order $(pr === nothing ? "solver's" : "structural")) in $(round(time() - t0, digits=2)) s")
    end
    if S.full_epoch != S.epoch
        t0 = time()
        MadNLP.factorize!(S.full)
        S.full_epoch = S.epoch
        _vlog(S, "direct factorisation in $(round(time() - t0, digits=2)) s")
    end
    S.full
end
_inertia_ok(S::SweepSolver, (p, z, _)) = z == 0 && p == S.L.nvar
# MadNLP hands its linear solver a default logger, so the diagnostics print directly
_vlog(S::SweepSolver, msg) = (S.opt.sweep_verbose && println("    [sweeps] ", msg); nothing)

# ---- the rest of MadNLP's linear-solver interface ----------------------------

MadNLP.is_inertia(::SweepSolver) = true
function MadNLP.inertia(S::SweepSolver)
    S.mode_direct && return MadNLP.inertia(S.full)
    p, z, ng = MadNLP.inertia(S.inner)
    nz = length(S.Zv)
    (p + nz, Int(z), ng + nz)
end
# MadNLP calls `improve!` when its iterative refinement did not converge on our solves:
# a more stable pivoting of whichever direct factorisation the solve used.
function MadNLP.improve!(S::SweepSolver)
    S.rejected && return false            # request regularisation
    S.mode_direct || S.always_direct ? MadNLP.improve!(_full_solver!(S)) : MadNLP.improve!(S.inner)
end
MadNLP.introduce(S::SweepSolver) = "sweeps (P/S by Lyapunov sweeps, projected PCG; deterministic part: " *
    (S.inner === nothing ? string(nameof(S.inner_type)) : MadNLP.introduce(S.inner)) * ")"
MadNLP.input_type(::Type{SweepSolver}) = :csc
MadNLP.default_options(::Type{SweepSolver}) = SweepOptions()
MadNLP.is_supported(::Type{SweepSolver}, ::Type{T}) where {T<:Union{Float32,Float64}} = true
if isdefined(MadNLP, :create_linear_solver)
    MadNLP.create_linear_solver(::Type{SweepSolver}, csc::SparseMatrixCSC; kwargs...) =
        SweepSolver(csc; kwargs...)
end

"""
    sweep_stats(engine_or_solver) -> NamedTuple

Krylov work of a `:sweeps` solve: the number of KKT solves, the iterations (total,
per solve, maximum), the solves that did not reach `sweep_tol`, the fallbacks to the
full-KKT direct solver (`maxit_fallbacks` of them after `sweep_maxit` iterations) and
the factorisations it made, the inner `:blocktridiag` sparse fallbacks
(`inner_fallbacks`), the negative-curvature detections (each one a wrong inertia,
sent back to MadNLP), the factorisations where the preconditioner shifted `H_yy` and
its last shift. Under `sweep_mreg=:auto`, `delegated` counts indefinite inner
factorisations passed to MadNLP, `recoveries` counts switches due to stalled steps
and `pcg_retries` counts early exits requesting another regularisation.
`pcg_restarts` counts residual replacements on the same KKT matrix.
With `sweep_check_inertia = true`, the report also compares inertia verdicts
with MUMPS. Returns `nothing` for any other linear solver and for an engine
that has not been solved yet. `dual_init` records the adjoint's acceptance,
stationarity norms before and after the correction (excluding bound terms),
and multiplier magnitude, or `nothing` when no adjoint was attempted.
"""
function sweep_stats(S::SweepSolver)
    c = S.cnt
    n_inner_fb = S.inner isa BlockTridiagSolver ? S.inner.nfallback : 0
    (; solves=c.nsolve, iterations=c.nit, per_solve=c.nsolve == 0 ? 0.0 : round(c.nit / c.nsolve; digits=1),
        max=c.maxit_seen, unconverged=c.nfail, fallbacks=c.nfallback, maxit_fallbacks=c.nmaxit,
        direct_factorizations=c.ndirect, inner_fallbacks=n_inner_fb,
        delegated=c.ndelegate, recoveries=c.nrecover, pcg_retries=c.nretry, pcg_restarts=c.nrestart,
        negative_curvature=c.nnegcurv, m_shifts=c.nmreg, m_shift_last=S.dM_last,
        inertia_check=isempty(c.chk) ? nothing : NamedTuple(c.chk), dual_init=c.dual_init)
end
_unwrap_ls(s) = isdefined(MadNLP, :LinearSolverBarrier) && s isa MadNLP.LinearSolverBarrier ? s.wrapped : s
sweep_stats(e::Engine) = (c = e.cache[];
    c === nothing || c.solver === nothing ? nothing : sweep_stats(_unwrap_ls(c.solver.kkt.linear_solver)))
sweep_stats(::Any) = nothing          # another linear solver
