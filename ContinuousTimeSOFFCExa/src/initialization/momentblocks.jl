# =============================================================================
# momentblocks.jl --- the stage blocks of the moment Newton (noise_order = 1)
# =============================================================================
#
# The moment Newton re-solves P and Σ per stage (momentnewton.jl), each pass a forward
# sweep through the stage Jacobians D_b (rows [P; Σ] x variables [P; Σ]).  A dense LU of
# D_b is O((2 np)^3), np = nx(nx+1)/2.  D_b has the structure that :sweeps' coupled mode
# exploits (sweeps/coupled.jl): Lyapunov blocks for P and Σ, the cross block Σ <- P, and
# a correction E with few nonzero rows (the noise the feedback causes).  So D_b is
# factored as two real Schur forms (O(nx^3)) plus Woodbury on E's r rows, and a solve is
# two Lyapunov solves, the cross product and O(r np).  A stage where E has more than np
# rows, or whose Woodbury system is singular, keeps the dense LU.
#
# A lifted W (H depending on x) borders D_b with its rows and variables (last in the
# block): a Schur complement S_W = D_W - V D^-1 U on its nw unknowns, as the sweeps do.
# =============================================================================

mutable struct _MomentLyap
    np::Int; nx::Int
    pr::Vector{Int}; pc::Vector{Int}; kidx::Matrix{Int}
    Z::Array{Float64,4}; T::Array{Float64,4}; Tt::Array{Float64,4}   # (nx, nx, part, stage)
    Mi::Array{Float64,3}                                             # (., part, stage)
    Mit::Array{Float64,3}                                            # ... transposed solves
    R::Vector{Vector{Int}}; V::Vector{Matrix{Float64}}; W::Vector{Matrix{Float64}}
    F::Vector{LU{Float64,Matrix{Float64},Vector{LinearAlgebra.BlasInt}}}
    dense::Vector{Bool}                          # stage factored by the dense LU instead
    # per chunk of stages: Schur work, Lyapunov buffers, F, local vectors, a row mark
    work::Vector{Tuple{_SchurWork,_PartBuf,Matrix{Float64},Vector{Float64},Vector{Float64},Vector{Int}}}
    t::Vector{Float64}; x::Vector{Float64}; w::Vector{Float64}
    nrank::Int; ndense::Int
    # the lifted W (nw = 0 without): Y = D^-1 U per stage, the LU of S_W, scratch
    nw::Int
    Y::Vector{Matrix{Float64}}
    SW::Vector{LU{Float64,Matrix{Float64},Vector{LinearAlgebra.BlasInt}}}
    ww::Vector{Float64}
end

function _MomentLyap(nx::Int, M::Int, nw::Int=0)
    np = nx * (nx + 1) ÷ 2
    prs = [(r, c) for c in 1:nx for r in c:nx]
    kidx = zeros(Int, nx, nx)
    for (i, (r, c)) in enumerate(prs); kidx[r, c] = i; kidx[c, r] = i; end
    nch = max(1, Threads.nthreads())
    emptyLU = lu!(zeros(0, 0))
    _MomentLyap(np, nx, first.(prs), last.(prs), kidx,
        zeros(nx, nx, 2, M), zeros(nx, nx, 2, M), zeros(nx, nx, 2, M), zeros(2nx * (nx + 2), 2, M),
        zeros(2nx * (nx + 2), 2, M),
        [Int[] for _ in 1:M], [zeros(0, 2np) for _ in 1:M], [zeros(2np, 0) for _ in 1:M],
        fill(emptyLU, M), fill(false, M),
        [(_SchurWork(nx), _PartBuf(np, nx, 0), zeros(nx, nx), zeros(2np), zeros(2np), zeros(Int, 2np))
         for _ in 1:nch],
        zeros(2np), zeros(2np), zeros(2np), 0, 0,
        nw, [zeros(2np, nw) for _ in 1:(nw > 0 ? M : 0)], fill(emptyLU, nw > 0 ? M : 0), zeros(nw))
end

# F of part q (1: P, 2: Σ) read off the dense block, as the sweeps read it
function _moment_F!(F, ml::_MomentLyap, Db, q)
    o, k_ = (q - 1) * ml.np, ml.kidx
    @inbounds for k in 1:ml.nx, i in 1:ml.nx
        v = Db[o+k_[i, k], o+k_[k, k]]
        F[i, k] = i == k ? v / 2 : v
    end
    F
end

# The Lyapunov entry (row (a, c), column (l, m)) of X -> F X + X F' (stageblocks.jl)
@inline _lyap_op(F, a, c, l, m) = _lyap_entry((i, k) -> (@inbounds F[i, k]), a, c, l, m)

# E's value at local (ρ, κ) of stage b (Fs: the two F of the stage)
@inline function _moment_dev(ml::_MomentLyap, Db, FP, FS, ρ, κ)
    np, pr, pc = ml.np, ml.pr, ml.pc
    v = Db[ρ, κ]
    if ρ <= np
        κ <= np ? v - _lyap_op(FP, pr[ρ], pc[ρ], pr[κ], pc[κ]) : v
    else
        κ <= np ? 0.0 : v - _lyap_op(FS, pr[ρ-np], pc[ρ-np], pr[κ-np], pc[κ-np])  # cross: D0's
    end
end

# x = D0_b^-1 t (local vectors of length 2np; t is overwritten)
function _moment_d0!(x, ml::_MomentLyap, Db, b, t, B::_PartBuf)
    np = ml.np
    xP, xS = view(x, 1:np), view(x, np+1:2np)
    tP, tS = view(t, 1:np), view(t, np+1:2np)
    _lyap!(xP, view(ml.Z, :, :, 1, b), view(ml.T, :, :, 1, b), view(ml.Tt, :, :, 1, b),
        view(ml.Mi, :, 1, b), tP, B, ml.pr, ml.pc, false)
    mul!(tS, view(Db, np+1:2np, 1:np), xP, -1, 1)
    _lyap!(xS, view(ml.Z, :, :, 2, b), view(ml.T, :, :, 2, b), view(ml.Tt, :, :, 2, b),
        view(ml.Mi, :, 2, b), tS, B, ml.pr, ml.pc, false)
    x
end

# Stage b's Schur forms and Woodbury terms from its dense block; false: use the dense LU
function _moment_factor_stage!(ml::_MomentLyap, Db, b, wk)
    ws, B, F, t, _, mark = wk
    np, nx = ml.np, ml.nx
    for q in 1:2
        _moment_F!(F, ml, Db, q)
        copyto!(ws.F, F)
        _schur!(ws, ws.F) || return false
        @inbounds for k in 1:nx, i in 1:nx
            ml.Z[i, k, q, b] = ws.vs[i, k]; ml.T[i, k, q, b] = ws.F[i, k]; ml.Tt[k, i, q, b] = ws.F[i, k]
        end
        _small_invs!(view(ml.Mi, :, q, b), view(ml.T, :, :, q, b), false, ws.st, ws.sz) || return false
        # (the transposed solves' own: _small_invs! is orientation-specific)
        _small_invs!(view(ml.Mit, :, q, b), view(ml.T, :, :, q, b), true, ws.st, ws.sz) || return false
    end
    FP = _moment_F!(zeros(nx, nx), ml, Db, 1)
    FS = _moment_F!(F, ml, Db, 2)
    sc = max(maximum(abs, FP), maximum(abs, FS))
    thr = 1e-14 * sc
    fill!(mark, 0)
    @inbounds for κ in 1:2np, ρ in 1:2np
        mark[ρ] == 0 && abs(_moment_dev(ml, Db, FP, FS, ρ, κ)) > thr && (mark[ρ] = 1)
    end
    R = ml.R[b]; empty!(R)
    @inbounds for i in 1:2np
        mark[i] > 0 && (push!(R, i); mark[i] = length(R))
    end
    r = length(R)
    r > np && return false
    if r > 0
        size(ml.V[b]) == (r, 2np) || (ml.V[b] = zeros(r, 2np); ml.W[b] = zeros(2np, r))
        V, W = ml.V[b], ml.W[b]
        @inbounds for κ in 1:2np, i in 1:r
            V[i, κ] = _moment_dev(ml, Db, FP, FS, R[i], κ)
        end
        @inbounds for i in 1:r
            fill!(t, 0.0); t[R[i]] = 1.0
            _moment_d0!(view(W, :, i), ml, Db, b, t, B)
        end
        C = V * W
        @inbounds for i in 1:r; C[i, i] += 1.0; end
        Fc = lu!(C; check=false)
        (issuccess(Fc) && all(isfinite, C) && all(isfinite, W)) || return false
        ml.F[b] = Fc
    end
    nw = ml.nw
    nw == 0 && return true
    # the lifted W: Y = D^-1 U, S_W = D_W - V Y
    Y, x, w = ml.Y[b], wk[5], zeros(np)
    n2 = 2np
    for j in 1:nw
        @inbounds for i in 1:n2; t[i] = Db[i, n2+j]; end
        _moment_dsolve!(x, ml, Db, b, t, B, w)
        @inbounds for i in 1:n2; Y[i, j] = x[i]; end
    end
    SW = Db[n2+1:n2+nw, n2+1:n2+nw] - view(Db, n2+1:n2+nw, 1:n2) * Y
    Fw = lu!(SW; check=false)
    (issuccess(Fw) && all(isfinite, SW) && all(isfinite, Y)) || return false
    ml.SW[b] = Fw
    true
end

# x = D_b^-1 t, D_b the stage's P/Σ block (D0 + E; t is overwritten, w: scratch >= r)
function _moment_dsolve!(x, ml::_MomentLyap, Db, b, t, B::_PartBuf, w)
    _moment_d0!(x, ml, Db, b, t, B)
    _woodbury!(x, ml.V[b], ml.W[b], ml.F[b], w, length(ml.R[b]))
end

# rhs <- D_b^-1 rhs by the structured factorisation of stage b (its W last, if lifted)
function _moment_solve_stage!(ml::_MomentLyap, Db, b, rhs)
    t, x, w, n2, nw = ml.t, ml.x, ml.w, 2ml.np, ml.nw
    copyto!(t, view(rhs, 1:n2))
    _moment_dsolve!(x, ml, Db, b, t, ml.work[1][2], w)
    if nw > 0
        ww = ml.ww
        @inbounds for j in 1:nw; ww[j] = rhs[n2+j]; end
        mul!(ww, view(Db, n2+1:n2+nw, 1:n2), x, -1, 1)
        ldiv!(ml.SW[b], ww)
        mul!(x, ml.Y[b], ww, -1, 1)
        @inbounds for j in 1:nw; rhs[n2+j] = ww[j]; end
    end
    copyto!(view(rhs, 1:n2), x)
    rhs
end

# t <- D0_b^-T t, D0 = [L_P 0; C L_Σ] (Lyapunov operators in vech coordinates, C the
# Σ <- P block); x: output, length 2np
function _moment_d0t!(x, ml::_MomentLyap, Db, b, t, B::_PartBuf)
    np = ml.np
    xP, xS = view(x, 1:np), view(x, np+1:2np)
    tP, tS = view(t, 1:np), view(t, np+1:2np)
    _lyap!(xS, view(ml.Z, :, :, 2, b), view(ml.T, :, :, 2, b), view(ml.Tt, :, :, 2, b),
        view(ml.Mit, :, 2, b), tS, B, ml.pr, ml.pc, true)
    mul!(tP, transpose(view(Db, np+1:2np, 1:np)), xS, -1, 1)
    _lyap!(xP, view(ml.Z, :, :, 1, b), view(ml.T, :, :, 1, b), view(ml.Tt, :, :, 1, b),
        view(ml.Mit, :, 1, b), tP, B, ml.pr, ml.pc, true)
    x
end

# x = D_b^-T t, D = D0 + E with E's rows R: D^-T = D0^-T - D0^-T V' (I + V W)^-T (D0^-T .)[R]
# (W = D0^-1 at the rows R, as _moment_factor_stage! made it); t is overwritten; w, t2,
# y: scratch (length >= r, 2np, 2np)
function _moment_dsolve_t!(x, ml::_MomentLyap, Db, b, t, B::_PartBuf, w, t2, y)
    _moment_d0t!(x, ml, Db, b, t, B)
    R = ml.R[b]; r = length(R)
    if r > 0
        s = _woodbury_t_coef!(w, x, R, ml.F[b])          # (stageblocks.jl)
        mul!(t2, transpose(view(ml.V[b], 1:r, :)), s)
        _moment_d0t!(y, ml, Db, b, t2, B)
        x .-= y
    end
    x
end

# the transposed stage solve's scratch, made once per adjoint
_TBuf(ml::_MomentLyap) = (t1=zeros(2ml.np), w=zeros(max(2ml.np, 1)), t2=zeros(2ml.np),
    x=zeros(2ml.np), y=zeros(2ml.np), c=zeros(ml.nw))

# rhs <- D_b^-T rhs, stage b's whole block (with its lifted W bordered last):
#   [D' Vw'; U' D_W'] [a; c] = [t1; t2]:  S_W' c = t2 - Y' t1,  a = D^-T (t1 - Vw' c)
function _moment_solve_stage_t!(ml::_MomentLyap, Db, b, rhs, tb=_TBuf(ml))
    np, nw = ml.np, ml.nw
    n2 = 2np
    t1, w, t2, x, c = tb.t1, tb.w, tb.t2, tb.x, tb.c
    copyto!(t1, view(rhs, 1:n2))
    B = ml.work[1][2]
    if nw > 0
        copyto!(c, view(rhs, n2+1:n2+nw))
        mul!(c, transpose(ml.Y[b]), t1, -1, 1)
        ldiv!(transpose(ml.SW[b]), c)
        mul!(t1, transpose(view(Db, n2+1:n2+nw, 1:n2)), c, -1, 1)
        @inbounds for j in 1:nw; rhs[n2+j] = c[j]; end
    end
    _moment_dsolve_t!(x, ml, Db, b, t1, B, w, t2, tb.y)
    copyto!(view(rhs, 1:n2), x)
    rhs
end
