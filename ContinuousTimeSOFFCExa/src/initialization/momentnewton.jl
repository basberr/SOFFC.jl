# =============================================================================
# momentnewton.jl --- the moment rows re-solved along given (x, u, L)
# =============================================================================
#
# For given means and gains the moment rows determine the moments: Sigma's rows are
# linear in Sigma; with noise_order = 1 the P rows also read L and Sigma (and a lifted
# W reads P and Sigma), so P, Sigma and W are solved together by Newton.  The rows are
# block lower bidiagonal in time, so one forward sweep of stage-block solves is an exact
# Newton step.  Used by gain_start = :recursion (gainstart.jl), by the consistent start
# of noise_order = 1 (build_solver) and by the structural restoration (restoration.jl).

mutable struct _GainMap
    idx::Vector{UnitRange{Int}}                 # the gains of each stage
    jpos::Vector{Int}; jrow::Vector{Int}        # Jacobian entries in gain columns: position, row,
    jt::Vector{Int}; jl::Vector{Int}            # ... stage and local index
    ho::Vector{NTuple{4,Int}}                   # objective Hessian entries in a gain block
    hc::Vector{NTuple{4,Int}}                   # row Hessian entries in a gain block
    Ivech::Vector{Float64}
    # the re-solved rows' Jacobian in their variables (Sigma's rows in Sigma; with
    # noise_order = 1 the P, Sigma and W rows in P, Sigma, W): per stage, (position, local
    # row, local column) in the diagonal block (the stage's variables) and the coupling
    # (the stage before's)
    sdia::Vector{Vector{NTuple{3,Int}}}; soff::Vector{Vector{NTuple{3,Int}}}
    srows::Vector{Vector{Int}}; svars::Vector{Vector{Int}}
    newton::Bool                                # nonlinear rows: Newton, Jacobian per pass
    w::Vector{Float64}; g::Vector{Float64}; jv::Vector{Float64}
    hov::Vector{Float64}; hcv::Vector{Float64}
    G::Matrix{Float64}; H::Array{Float64,3}; Lnew::Matrix{Float64}
    D::Array{Float64,3}; piv::Matrix{LinearAlgebra.BlasInt}; ok::Vector{Bool}
    rhs::Vector{Float64}; dprev::Vector{Float64}
    ml::Any                                     # noise_order = 1: the stage blocks' Lyapunov +
                                                # Woodbury (+ W Schur) form (momentblocks.jl)
end

function _gain_map(e::Engine)
    c = e.code
    m = e.nu * e.nx
    idx = [(b-1)*e.nnode+c.ou+e.nu+1:(b-1)*e.nnode+c.oxd for b in 1:e.M]
    where_ = Dict{Int,Tuple{Int,Int}}()
    for (b, r) in enumerate(idx), (l, j) in enumerate(r)
        where_[j] = (b, l)
    end
    Ij, Jj = Int[], Int[]
    jac_structure!(Ij, Jj, e)
    jpos, jrow, jt, jl = Int[], Int[], Int[], Int[]
    for k in eachindex(Jj)
        h = get(where_, Jj[k], nothing)
        h === nothing && continue
        push!(jpos, k); push!(jrow, Ij[k]); push!(jt, h[1]); push!(jl, h[2])
    end
    function blockentries(Ih, Jh)
        out = NTuple{4,Int}[]
        for k in eachindex(Ih)
            a = get(where_, Ih[k], nothing); b = get(where_, Jh[k], nothing)
            (a === nothing || b === nothing || a[1] != b[1]) && continue
            push!(out, (k, a[1], a[2], b[2]))
        end
        out
    end
    Io, Jo = Int[], Int[]; obj_hess_structure!(Io, Jo, e)
    Ic, Jc = Int[], Int[]; hess_structure!(Ic, Jc, e)
    np = e.npx
    oSr = e.nx + (e.hasP ? np : 0)
    newton = _noise1(e.prob)
    # Sigma's rows alone; with noise_order = 1 the P rows read L and Sigma, and W's
    # defining rows (when lifted) read P and Sigma: all of them, in their variables
    lrows = collect(oSr+1:oSr+np)
    lvars = collect(c.oS+1:c.oS+np)
    if newton
        lrows = vcat(collect(e.nx+1:e.nx+np), lrows, collect(c.nflow-c.nr2-c.nw2+1:c.nflow-c.nr2))
        lvars = vcat(collect(c.oP+1:c.oP+np), lvars, collect(c.ow+1:c.ow+c.nw2))
    end
    nloc = length(lrows)
    srows = [(b-1)*e.nrow .+ lrows for b in 1:e.M]
    svars = [(b-1)*e.nnode .+ lvars for b in 1:e.M]
    rowof = Dict{Int,Tuple{Int,Int}}(); varof = Dict{Int,Tuple{Int,Int}}()
    for b in 1:e.M, l in 1:nloc
        rowof[srows[b][l]] = (b, l); varof[svars[b][l]] = (b, l)
    end
    sdia = [NTuple{3,Int}[] for _ in 1:e.M]; soff = [NTuple{3,Int}[] for _ in 1:e.M]
    for k in eachindex(Ij)
        r = get(rowof, Ij[k], nothing); r === nothing && continue
        q = get(varof, Jj[k], nothing); q === nothing && continue
        q[1] == r[1] ? push!(sdia[r[1]], (k, r[2], q[2])) :
        q[1] == r[1] - 1 ? push!(soff[r[1]], (k, r[2], q[2])) : error("unexpected moment coupling")
    end
    M = e.M
    _GainMap(idx, jpos, jrow, jt, jl, blockentries(Io, Jo), blockentries(Ic, Jc),
        pack_vech(Matrix{Float64}(LinearAlgebra.I, e.nx, e.nx)),
        sdia, soff, srows, svars, newton,
        zeros(e.nvar), zeros(e.nvar), zeros(length(Ij)), zeros(length(Io)), zeros(length(Ic)),
        zeros(m, M), zeros(m, m, M), zeros(m, M),
        zeros(nloc, nloc, M), zeros(LinearAlgebra.BlasInt, nloc, M), fill(true, M),
        zeros(nloc), zeros(nloc),
        newton && e.hasP && e.hasW ? _MomentLyap(e.nx, M, c.nw2) : nothing)
end

# Sigma re-solved along the point's gains (P, x, u kept), from the generated rows: they
# are linear in Sigma, so a forward sweep with their Jacobian blocks is exact; a second
# pass for rounding.  With noise_order = 1 the P rows read L and Sigma (and W, when
# lifted, reads P and Sigma), so P, Sigma and W are re-solved together (x, u kept): the
# P rows are Riccati rows, nonlinear, hence Newton, each pass a fresh Jacobian and one
# forward block sweep (the system is block lower bidiagonal in time, so the sweep is the
# exact Newton step), until the rows are at rounding.  Engine units, in place; `nothing`
# if a block is singular or Newton does not converge.  The diagonal blocks are factored
# on the solver's threads, the coupling to the previous stage applied from its sparse
# entries.
function _sigma_newton!(gm::_GainMap, e::Engine, w::Vector{Float64}; passes::Int=2)
    gm.newton && return _moment_newton!(gm, e, w)
    _factor_blocks!(gm, e, w) || return nothing
    for _ in 1:passes
        _sweep_blocks!(gm, _host_residual(w, e), w)
    end
    w
end

function _moment_newton!(gm::_GainMap, e::Engine, w::Vector{Float64};
    maxit::Int=8, tol::Float64=1e-13)
    for _ in 1:maxit
        r = _host_residual(w, e)
        _rows_absmax(r, gm.srows) <= tol && return w
        _factor_blocks!(gm, e, w) || return nothing
        _sweep_blocks!(gm, r, w)
        all(isfinite, w) || return nothing
    end
    _rows_absmax(_host_residual(w, e), gm.srows) <= sqrt(tol) ? w : nothing
end

# max |r[i]| over the re-solved rows of every stage
function _rows_absmax(r::Vector{Float64}, srows::Vector{Vector{Int}})
    m = 0.0
    @inbounds for rows in srows, i in rows
        m = max(m, abs(r[i]))
    end
    m
end

function _factor_blocks!(gm::_GainMap, e::Engine, w::Vector{Float64})
    jv, D, piv, ok = gm.jv, gm.D, gm.piv, gm.ok
    jacobian!(jv, w, e)
    gm.ml === nothing || return _factor_blocks_lyap!(gm, gm.ml::_MomentLyap, e)
    Threads.@threads :static for b in 1:e.M
        Db = view(D, :, :, b)
        fill!(Db, 0.0)
        @inbounds for (k, i, j) in gm.sdia[b]; Db[i, j] += jv[k]; end
        _, _, info = LinearAlgebra.LAPACK.getrf!(Db, view(gm.piv, :, b); check=false)
        ok[b] = info == 0
    end
    all(ok)
end

# The stage blocks of noise_order = 1 by their Lyapunov + Woodbury form (momentblocks.jl);
# a stage where that fails keeps the dense LU
function _factor_blocks_lyap!(gm::_GainMap, ml::_MomentLyap, e::Engine)
    jv, D, ok, M = gm.jv, gm.D, gm.ok, e.M
    nch = length(ml.work)
    bM = _balanced(ones(Int, M), nch)
    Threads.@threads :static for c in 1:length(bM)-1
        wk = ml.work[c]
        for b in bM[c]:bM[c+1]-1
            Db = view(D, :, :, b)
            fill!(Db, 0.0)
            @inbounds for (k, i, j) in gm.sdia[b]; Db[i, j] += jv[k]; end
            ml.dense[b] = !_moment_factor_stage!(ml, Db, b, wk)
            if ml.dense[b]
                _, _, info = LinearAlgebra.LAPACK.getrf!(Db, view(gm.piv, :, b); check=false)
                ok[b] = info == 0
            else
                ok[b] = true
            end
        end
    end
    ml.nrank = sum(b -> ml.dense[b] ? 0 : length(ml.R[b]), 1:M)
    ml.ndense += count(ml.dense)
    all(ok)
end

function _sweep_blocks!(gm::_GainMap, r, w::Vector{Float64})
    jv, D, piv, rhs, dprev = gm.jv, gm.D, gm.piv, gm.rhs, gm.dprev
    ml = gm.ml
    for b in eachindex(gm.srows)
        rb = gm.srows[b]
        @inbounds for k in eachindex(rb); rhs[k] = -r[rb[k]]; end
        if b > 1
            @inbounds for (k, i, j) in gm.soff[b]; rhs[i] -= jv[k] * dprev[j]; end
        end
        if ml !== nothing && !(ml::_MomentLyap).dense[b]
            _moment_solve_stage!(ml::_MomentLyap, view(D, :, :, b), b, rhs)
        else
            LinearAlgebra.LAPACK.getrs!('N', view(D, :, :, b), view(piv, :, b), rhs)
        end
        vb = gm.svars[b]
        @inbounds for k in eachindex(vb); w[vb[k]] += rhs[k]; dprev[k] = rhs[k]; end
    end
    w
end

# The multipliers of the moment rows at w (engine units, MadNLP's sign: L = f + y'c):
# J_zz' y = -∇_z f, by a backward sweep over the transposed stage blocks.  Every other
# row gets y = 0 (no other row reads a moment variable, nor a gain).  `nothing` if a
# block is singular.
function _moment_adjoint(gm::_GainMap, e::Engine, w::Vector{Float64})
    _factor_blocks!(gm, e, w) || return nothing
    jv, D, piv, M = gm.jv, gm.D, gm.piv, e.M
    g = zeros(e.nvar)
    obj_grad!(g, w, e)
    y = zeros(e.ncon)
    nloc = length(gm.srows[1])
    rhs, carry = zeros(nloc), zeros(nloc)
    ml = gm.ml
    tb = ml === nothing ? nothing : _TBuf(ml::_MomentLyap)
    for b in M:-1:1
        vb = gm.svars[b]
        @inbounds for k in 1:nloc; rhs[k] = -g[vb[k]] - carry[k]; end
        if ml !== nothing && !(ml::_MomentLyap).dense[b]
            _moment_solve_stage_t!(ml::_MomentLyap, view(D, :, :, b), b, rhs, tb)
        else
            LinearAlgebra.LAPACK.getrs!('T', view(D, :, :, b), view(piv, :, b), rhs)
        end
        all(isfinite, rhs) || return nothing
        rb = gm.srows[b]
        @inbounds for k in 1:nloc; y[rb[k]] = rhs[k]; end
        fill!(carry, 0.0)
        # stage b's rows read stage b-1's moments: their share of b-1's stationarity
        b > 1 && @inbounds for (k, i, j) in gm.soff[b]; carry[j] += jv[k] * rhs[i]; end
    end
    y
end
