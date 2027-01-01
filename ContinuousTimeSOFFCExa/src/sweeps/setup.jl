# Construct the sweep solver from the sparse KKT pattern and prepare index maps,
# work buffers and solver options.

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

# Only inequality rows can read moments outside J_zz. Pair by actual KKT
# row, since nominal and chance events can be mixed with equalities.
function _moment_slacks(csc, Yc, Zv, slacks)
    rows, moments, positions = _entries(csc, Yc, Zv)
    isempty(rows) && return NTuple{4,Int}[]
    r, s, p = _entries(csc, Yc, slacks)
    length(r) == length(slacks) && allunique(r) && allunique(s) ||
        error("sweeps: expected one independent slack per inequality")
    byrow = Dict(i => (j,q) for (i,j,q) in zip(r,s,p))
    map(rows,moments,positions) do row,z,q
        haskey(byrow,row) || error("sweeps: row $row reads moments without a slack")
        slack,d = byrow[row]
        (slack,z,q,d)
    end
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

    slack_map = _moment_slacks(csc, Yc, Zv, nvar-length(L.events.slacks)+1:nvar)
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
    pr, pc, kidx = _vech_indices(nx)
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
        zy_ptr, zy_pos, slack_map, parts, cross, zeros(T, L.covariance ? n : 0),
        pr, pc, tail_p, nothing,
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
