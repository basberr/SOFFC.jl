# =============================================================================
# sweeps_coupled.jl --- :sweeps under first-order multiplicative noise (noise_order = 1)
# =============================================================================
#
# With noise_order = 1 the P rows of stage b also read Σ_b (the term
# sum_k (Gx_k + Gu_k L) Σ (.)' of E[G G']), and with a state-dependent G their P block
# carries sandwiches Gx_k P Gx_k' beyond the Lyapunov operator.  J_zz is still block
# lower bidiagonal in time (stage b reads P and Σ of stages b and b - 1), but its
# diagonal block is no longer the covariance sweeps' triangle:
#
#     D_b = [ Lyap(F_P) + E_PP    E_PΣ      ]     rows [P; Σ] x variables [P; Σ]
#           [ cross_b              Lyap(F_Σ) ]
#
# D0_b, D_b without E, is what the covariance sweeps solve (P, then Σ through the
# cross block).  E has few nonzero rows: the P entries the control-dependent noise
# reaches (typically the variances of the states the controls drive).  Woodbury, with E = U V (U the
# unit columns of E's r nonzero rows, V = E[those rows, :]):
#
#     D^-1 = D0^-1 - Z C^-1 V D0^-1,       Z  = D0^-1 U,   C = I + V Z   (r x r)
#     D^-T = D0^-T - Zt C^-T U' D0^-T,     Zt = D0^-T V'
#
# Z, Zt and C's LU are made per stage at each factorisation (2r Lyapunov pairs per
# stage, on the factorisation's threads); a solve is the covariance sweep, stage by
# stage, plus O(r np) per stage.  E is K's stored value minus the Lyapunov operator of
# the F the sweeps read off the block's diagonal-unknown columns, so D0 + E is J_zz's
# block exactly, whatever F is -- provided that operator stays on K's pattern, which
# the first factorisation checks.  The P and Σ sweeps are no longer independent, so the
# pipelined solve (_zpipe!) does not apply.
#
# A state-dependent H lifts W̃ = E[H H']^-1 (nw = ny(ny+1)/2 unknowns per node), whose
# rows vech(E W + W E - 2I) read P_b + Σ_b, and the P and Σ rows read W_b.  W then joins
# z as a third part of the stage, bordering D_b (rows [P; Σ; W] x variables [P; Σ; W]):
#
#     [ D_b   U_b  ]      U = J[PΣ rows, W],  V = J[W rows, PΣ],  D_W = J[W rows, W]
#     [ V_b   D_W  ]      S_W = D_W - V D^-1 U   (nw x nw, LU per stage)
#
# x_PΣ = D^-1 r_PΣ - Y x_W with Y = D^-1 U and S_W x_W = r_W - V D^-1 r_PΣ; transposed
# with Yt = D^-T V' and S_W'.  W rows read nothing of another stage, so the sweep's
# order is unchanged; a factorisation costs nw more D solves each way per stage.
# =============================================================================

mutable struct _Coupled{T}
    np::Int
    # per stage, the stored entries of D_b that E can hold (P rows x P and Σ variables,
    # Σ rows x Σ variables): local row (1:2np, [P; Σ]), local column, nzval position,
    # kind (1 PP, 2 ΣΣ, 3 PΣ)
    er::Vector{Vector{Int32}}; ec::Vector{Vector{Int32}}
    ep::Vector{Vector{Int}}; ek::Vector{Vector{Int8}}
    # this factorisation's Woodbury terms, per stage
    R::Vector{Vector{Int}}                  # E's nonzero local rows
    V::Vector{Matrix{T}}                    # E[R, :]                (r x 2np)
    Z::Vector{Matrix{T}}                    # D0^-1 U                (2np x r)
    Zt::Vector{Matrix{T}}                   # D0^-T V'               (2np x r)
    F::Vector{LU{T,Matrix{T},Vector{LinearAlgebra.BlasInt}}}   # LU of I + V Z
    # per chunk of stages: Lyapunov buffers, tP, tS, a row mark, a local vector, scratch
    fb::Vector{Tuple{_PartBuf{T},Vector{T},Vector{T},Vector{Int},Vector{T},Vector{T}}}
    tP::Vector{T}; tS::Vector{T}; loc::Vector{T}; w::Vector{T}
    # all of J_zz, for the refinement
    rank::Int                               # sum of r over the stages, last factorisation
    rmax::Int                               # a stage with more rows than this goes direct
    # the lifted W (nw = 0 without): per stage, the entries (local row, local col, nzval
    # position) of U (rows 1:2np, cols 1:nw), V (rows 1:nw, cols 1:2np) and D_W
    nw::Int
    ue::Vector{Tuple{Vector{Int32},Vector{Int32},Vector{Int}}}
    ve::Vector{Tuple{Vector{Int32},Vector{Int32},Vector{Int}}}
    de::Vector{Tuple{Vector{Int32},Vector{Int32},Vector{Int}}}
    Y::Vector{Matrix{T}}                    # D^-1 U                 (2np x nw)
    Yt::Vector{Matrix{T}}                   # D^-T V'                (2np x nw)
    SW::Vector{LU{T,Matrix{T},Vector{LinearAlgebra.BlasInt}}}   # LU of D_W - V Y
    ww::Vector{T}                           # solve scratch, nw
end

function _Coupled(S::SweepSolver{T}) where {T}
    L, csc, np, M = S.L, S.csc, S.L.np, S.L.M
    er = [Int32[] for _ in 1:M]; ec = [Int32[] for _ in 1:M]
    ep = [Int[] for _ in 1:M]; ek = [Int8[] for _ in 1:M]
    for b in 1:M
        rP, rS, vP, vS = L.rP[b], L.rS[b], L.vP[b], L.vS[b]
        R, C, P = _entries(csc, vcat(collect(rP), collect(rS)), vcat(collect(vP), collect(vS)))
        for (r, c, p) in zip(R, C, P)
            ρ = r in rP ? r - first(rP) + 1 : np + r - first(rS) + 1
            κ = c in vP ? c - first(vP) + 1 : np + c - first(vS) + 1
            kind = ρ <= np ? (κ <= np ? 1 : 3) : (κ <= np ? 0 : 2)
            kind == 0 && continue                       # the cross block: D0's
            push!(er[b], ρ); push!(ec[b], κ); push!(ep[b], p); push!(ek[b], kind)
        end
    end
    nw = isempty(L.vW) ? 0 : length(L.vW[1])
    tri() = (Int32[], Int32[], Int[])
    ue = [tri() for _ in 1:M]; ve = [tri() for _ in 1:M]; de = [tri() for _ in 1:M]
    if nw > 0
        for b in 1:M
            rP, rS, vP, vS, rW, vW = L.rP[b], L.rS[b], L.vP[b], L.vS[b], L.rW[b], L.vW[b]
            locr(r) = r in rP ? r - first(rP) + 1 : np + r - first(rS) + 1
            locv(c) = c in vP ? c - first(vP) + 1 : np + c - first(vS) + 1
            for (r, c, p) in zip(_entries(csc, vcat(collect(rP), collect(rS)), vW)...)
                push!(ue[b][1], locr(r)); push!(ue[b][2], c - first(vW) + 1); push!(ue[b][3], p)
            end
            for (r, c, p) in zip(_entries(csc, rW, vcat(collect(vP), collect(vS)))...)
                push!(ve[b][1], r - first(rW) + 1); push!(ve[b][2], locv(c)); push!(ve[b][3], p)
            end
            for (r, c, p) in zip(_entries(csc, rW, vW)...)
                push!(de[b][1], r - first(rW) + 1); push!(de[b][2], c - first(vW) + 1); push!(de[b][3], p)
            end
        end
    end
    emptyLU = lu!(zeros(T, 0, 0))
    _Coupled{T}(np, er, ec, ep, ek, [Int[] for _ in 1:M], [zeros(T, 0, 2np) for _ in 1:M],
        [zeros(T, 2np, 0) for _ in 1:M], [zeros(T, 2np, 0) for _ in 1:M], fill(emptyLU, M),
        Tuple{_PartBuf{T},Vector{T},Vector{T},Vector{Int},Vector{T},Vector{T}}[],
        zeros(T, np), zeros(T, np), zeros(T, 2np), zeros(T, 2np), 0, np,
        nw, ue, ve, de, [zeros(T, 2np, nw) for _ in 1:(nw > 0 ? M : 0)],
        [zeros(T, 2np, nw) for _ in 1:(nw > 0 ? M : 0)], fill(emptyLU, nw > 0 ? M : 0), zeros(T, nw))
end

# E's value at entry k of stage b
@inline function _coupled_dev(S::SweepSolver, cp::_Coupled, b, k, nz)
    ρ, κ, kind = cp.er[b][k], cp.ec[b][k], cp.ek[b][k]
    v = nz[cp.ep[b][k]]
    kind == 3 && return v
    np, pr, pc = cp.np, S.pr, S.pc
    ρ > np && (ρ -= np; κ -= np)
    # F read as the sweeps read it (F_kk = Fv_kk / 2: the stored diagonal-unknown entry)
    Fv = S.parts[kind].Fv
    v - _lyap_entry((i, k) -> (@inbounds i == k ? Fv[i, k, b] / 2 : Fv[i, k, b]),
        pr[ρ], pc[ρ], pr[κ], pc[κ])
end

# x[vP[b], vS[b]] = D0_b^-1 [tP; tS] (tS is overwritten)
function _d0!(x, S::SweepSolver, b, tP, tS, B::_PartBuf)
    L, (pP, pS) = S.L, S.parts
    _lyap_stage!(view(x, L.vP[b]), pP, b, tP, B, S.pr, S.pc, false)
    _sub_coupling!(tS, S.cross[b], x, first(L.rS[b]) - 1)
    _lyap_stage!(view(x, L.vS[b]), pS, b, tS, B, S.pr, S.pc, false)
    x
end
# y[rP[b], rS[b]] = D0_b^-T [dP; dS] (dP is overwritten)
function _d0t!(y, S::SweepSolver, b, dP, dS, B::_PartBuf)
    L, (pP, pS) = S.L, S.parts
    _lyap_stage!(view(y, L.rS[b]), pS, b, dS, B, S.pr, S.pc, true)
    _sub_coupling_t!(dP, S.cross[b], y, first(L.vP[b]) - 1)
    _lyap_stage!(view(y, L.rP[b]), pP, b, dP, B, S.pr, S.pc, true)
    y
end

# loc <- D_b^-1 loc and D_b^-T loc given D0's solve in loc: the Woodbury correction
# (stageblocks.jl); the transposed one with the stored Zt = D0^-T V'
@inline _wood!(loc, cp::_Coupled, b, w) = _woodbury!(loc, cp.V[b], cp.Z[b], cp.F[b], w, length(cp.R[b]))
@inline function _woodt!(loc, cp::_Coupled, b, w)
    nr = length(cp.R[b])
    nr == 0 && return loc
    s = _woodbury_t_coef!(w, loc, cp.R[b], cp.F[b])
    mul!(loc, view(cp.Zt[b], :, 1:nr), s, -1.0, 1.0)
end

# loc = D_b^-1 loc (transposed: D_b^-T), D_b the stage's P/Σ block (D0 + E); x is
# KKT-length scratch, tP and tS are overwritten
function _dloc!(loc, S::SweepSolver, cp::_Coupled, b, B::_PartBuf, x, tP, tS, w, transposed::Bool)
    np, L = cp.np, S.L
    @inbounds for j in 1:np; tP[j] = loc[j]; tS[j] = loc[np+j]; end
    if transposed
        _d0t!(x, S, b, tP, tS, B)
        rP, rS = L.rP[b], L.rS[b]
        @inbounds for j in 1:np; loc[j] = x[rP[j]]; loc[np+j] = x[rS[j]]; end
        _woodt!(loc, cp, b, w)
    else
        _d0!(x, S, b, tP, tS, B)
        vP, vS = L.vP[b], L.vS[b]
        @inbounds for j in 1:np; loc[j] = x[vP[j]]; loc[np+j] = x[vS[j]]; end
        _wood!(loc, cp, b, w)
    end
    loc
end

# Stage b's Woodbury terms (and, with a lifted W, its Schur complement); false if E has
# more than rmax rows or a small system is singular.
function _coupled_stage!(S::SweepSolver, cp::_Coupled, b, B::_PartBuf, tP, tS, mark, loc, w)
    np, L, nz = cp.np, S.L, S.csc.nzval
    sc, FvP, FvS = 0.0, S.parts[1].Fv, S.parts[2].Fv
    @inbounds for k in 1:S.L.nx, i in 1:S.L.nx
        sc = max(sc, abs(FvP[i, k, b]), abs(FvS[i, k, b]))
    end
    thr = 1e-14 * sc                     # rounding: the Lyapunov entries agree to ~1e-16
    fill!(mark, 0)
    @inbounds for k in eachindex(cp.ep[b])
        abs(_coupled_dev(S, cp, b, k, nz)) > thr && (mark[cp.er[b][k]] = 1)
    end
    R = cp.R[b]; empty!(R)
    @inbounds for i in 1:2np
        mark[i] > 0 && (push!(R, i); mark[i] = length(R))
    end
    r = length(R)
    r > cp.rmax && return false
    x, y = B.dx, B.res                   # KKT-length scratch
    if r > 0
        T = eltype(S.csc)
        size(cp.V[b]) == (r, 2np) || (cp.V[b] = zeros(T, r, 2np); cp.Z[b] = zeros(T, 2np, r); cp.Zt[b] = zeros(T, 2np, r))
        V, Z, Zt = cp.V[b], cp.Z[b], cp.Zt[b]
        fill!(V, 0.0)
        @inbounds for k in eachindex(cp.ep[b])
            i = mark[cp.er[b][k]]
            i > 0 && (V[i, cp.ec[b][k]] += _coupled_dev(S, cp, b, k, nz))
        end
        vP, vS, rP, rS = L.vP[b], L.vS[b], L.rP[b], L.rS[b]
        @inbounds for i in 1:r
            fill!(tP, 0.0); fill!(tS, 0.0)
            R[i] <= np ? (tP[R[i]] = 1.0) : (tS[R[i]-np] = 1.0)
            _d0!(x, S, b, tP, tS, B)
            for j in 1:np; Z[j, i] = x[vP[j]]; Z[np+j, i] = x[vS[j]]; end
            for j in 1:np; tP[j] = V[i, j]; tS[j] = V[i, np+j]; end
            _d0t!(y, S, b, tP, tS, B)
            for j in 1:np; Zt[j, i] = y[rP[j]]; Zt[np+j, i] = y[rS[j]]; end
        end
        C = V * Z
        @inbounds for i in 1:r; C[i, i] += 1.0; end
        Fc = lu!(C; check=false)
        (issuccess(Fc) && all(isfinite, C) && all(isfinite, Z) && all(isfinite, Zt)) || return false
        cp.F[b] = Fc
    end
    nw = cp.nw
    nw == 0 && return true
    # the lifted W: Y = D^-1 U, Yt = D^-T V', S_W = D_W - V Y
    Y, Yt = cp.Y[b], cp.Yt[b]
    (ur, uc, up), (vr, vc, vp), (dr, dc, dp) = cp.ue[b], cp.ve[b], cp.de[b]
    fill!(Y, 0.0); fill!(Yt, 0.0)
    @inbounds for k in eachindex(up); Y[ur[k], uc[k]] += nz[up[k]]; end
    @inbounds for k in eachindex(vp); Yt[vc[k], vr[k]] += nz[vp[k]]; end
    for j in 1:nw
        _dloc!(view(Y, :, j), S, cp, b, B, x, tP, tS, w, false)
        _dloc!(view(Yt, :, j), S, cp, b, B, x, tP, tS, w, true)
    end
    SW = zeros(eltype(S.csc), nw, nw)
    @inbounds for k in eachindex(dp); SW[dr[k], dc[k]] += nz[dp[k]]; end
    @inbounds for k in eachindex(vp), j in 1:nw
        SW[vr[k], j] -= nz[vp[k]] * Y[vc[k], j]
    end
    Fw = lu!(SW; check=false)
    (issuccess(Fw) && all(isfinite, SW) && all(isfinite, Y) && all(isfinite, Yt)) || return false
    cp.SW[b] = Fw
    true
end

"The Woodbury terms of every stage, on the factorisation's chunks of stages `bM`."
function _coupled_factor!(S::SweepSolver{T}, bM::Vector{Int}) where {T}
    cp, L = S.cpl::_Coupled{T}, S.L
    nch = length(bM) - 1
    np = cp.np
    length(cp.fb) == nch || (cp.fb = [(_PartBuf(T, np, L.nx, L.n), zeros(T, np), zeros(T, np),
                                          zeros(Int, 2np), zeros(T, 2np), zeros(T, 2np)) for _ in 1:nch])
    ok = fill(true, L.M)
    fb = cp.fb
    # (Threads, not Polyester: once per factorisation, and @batch cannot lift this body)
    Threads.@threads :static for c in 1:nch
        wk = fb[c]
        for b in bM[c]:bM[c+1]-1
            ok[b] = _coupled_stage!(S, cp, b, wk[1], wk[2], wk[3], wk[4], wk[5], wk[6])
        end
    end
    cp.rank = sum(length, cp.R)
    all(ok)
end

# J_zz^-1 r (transposed = false, x on the z variables) or J_zz^-T r (x on the z rows):
# the covariance sweep stage by stage, each stage's block solved by Woodbury (and its W
# by the Schur complement).
function _zcoupled!(x, S::SweepSolver, r, transposed::Bool)
    cp, L, M = S.cpl::_Coupled, S.L, S.L.M
    np, nw, B, tP, tS, loc, w = cp.np, cp.nw, S.parts[1].buf, cp.tP, cp.tS, cp.loc, cp.w
    cP, cS = S.parts[1].c, S.parts[2].c
    ww = cp.ww
    if !transposed
        for b in 1:M
            rP, rS, vP, vS = L.rP[b], L.rS[b], L.vP[b], L.vS[b]
            copyto!(tP, view(r, rP)); b > 1 && _sub_coupling!(tP, cP[b], x, first(rP) - 1)
            copyto!(tS, view(r, rS)); _sub_coupling!(tS, cS[b], x, first(rS) - 1)
            _d0!(x, S, b, tP, tS, B)
            (length(cp.R[b]) == 0 && nw == 0) && continue
            @inbounds for j in 1:np; loc[j] = x[vP[j]]; loc[np+j] = x[vS[j]]; end
            _wood!(loc, cp, b, w)
            if nw > 0
                (vr, vc, vp), nz, rW, vW = cp.ve[b], S.csc.nzval, L.rW[b], L.vW[b]
                @inbounds for j in 1:nw; ww[j] = r[rW[j]]; end
                @inbounds for k in eachindex(vp); ww[vr[k]] -= nz[vp[k]] * loc[vc[k]]; end
                ldiv!(cp.SW[b], ww)
                @inbounds for j in 1:nw; x[vW[j]] = ww[j]; end
                mul!(loc, cp.Y[b], ww, -1.0, 1.0)
            end
            @inbounds for j in 1:np; x[vP[j]] = loc[j]; x[vS[j]] = loc[np+j]; end
        end
    else
        for b in M:-1:1
            rP, rS, vP, vS = L.rP[b], L.rS[b], L.vP[b], L.vS[b]
            copyto!(tP, view(r, vP)); b < M && _sub_coupling_t!(tP, cP[b+1], x, first(vP) - 1)
            copyto!(tS, view(r, vS)); b < M && _sub_coupling_t!(tS, cS[b+1], x, first(vS) - 1)
            _d0t!(x, S, b, tP, tS, B)
            (length(cp.R[b]) == 0 && nw == 0) && continue
            @inbounds for j in 1:np; loc[j] = x[rP[j]]; loc[np+j] = x[rS[j]]; end
            _woodt!(loc, cp, b, w)
            if nw > 0
                (ur, uc, up), nz, rW, vW = cp.ue[b], S.csc.nzval, L.rW[b], L.vW[b]
                @inbounds for j in 1:nw; ww[j] = r[vW[j]]; end
                @inbounds for k in eachindex(up); ww[uc[k]] -= nz[up[k]] * loc[ur[k]]; end
                ldiv!(transpose(cp.SW[b]), ww)
                @inbounds for j in 1:nw; x[rW[j]] = ww[j]; end
                mul!(loc, cp.Yt[b], ww, -1.0, 1.0)
            end
            @inbounds for j in 1:np; x[rP[j]] = loc[j]; x[rS[j]] = loc[np+j]; end
        end
    end
    x
end

# Once: the Lyapunov operator of the F the sweeps read stays on K's pattern (E is only
# read on stored entries).  For every structurally nonzero F_al and every m, the entry
# (row (a, m), column (l, m)) must be stored, in a few stages.
function _coupled_pattern_ok(S::SweepSolver)
    L, nx, csc = S.L, S.L.nx, S.csc
    kidx = zeros(Int, nx, nx)
    for (i, (r, c)) in enumerate(zip(S.pr, S.pc)); kidx[r, c] = i; kidx[c, r] = i; end
    for b in unique([1, max(1, L.M ÷ 2), L.M]),
        (posF, rows, vars) in ((S.parts[1].posF, L.rP[b], L.vP[b]), (S.parts[2].posF, L.rS[b], L.vS[b]))
        for l in 1:nx, a in 1:nx
            posF[a, l, b] == 0 && continue
            for m in 1:nx
                _findpos(csc, rows[kidx[a, m]], vars[kidx[l, m]]) > 0 || return false
            end
        end
    end
    true
end
