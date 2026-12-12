# =============================================================================
# sweeps_factor.jl --- the :sweeps factorisation
# =============================================================================
#
# `MadNLP.factorize!` for a SweepSolver: the Schur forms of the 2M Lyapunov blocks
# (kept when MadNLP's retry leaves the Jacobian unchanged), the one-time check that the
# P/S blocks are Lyapunov operators, the hand-over to the direct solver when a block is
# singular or the rows carry a diagonal, and the deterministic-size KKT with M's own
# shift of H_yy (`_factorize_inner!`).
# =============================================================================

# Stage b's Schur form and small inverses; false if a small system is singular.
# F is read from Jacobian entries only, and MadNLP's inertia-correction retries change
# only the Hessian diagonal (delta_w): when the n^2 entries are bit-identical to those
# of the last factorisation (`Fv`), the Schur form is kept, with its verdict (`Fok`).
function _schur_into!(p::_LyapPart{T}, nz, b, ws::_SchurWork{T}) where {T}
    Z, Tmat, Tt, Mi, posF, Fv, Fok = p.Z, p.T, p.Tt, p.Mi, p.posF, p.Fv, p.Fok
    nx = size(posF, 1)
    same = true
    @inbounds for k in 1:nx, i in 1:nx
        q = posF[i, k, b]
        v = q == 0 ? zero(T) : nz[q]
        v === Fv[i, k, b] || (same = false; Fv[i, k, b] = v)
    end
    same && return Fok[b]
    F = ws.F
    @inbounds for k in 1:nx, i in 1:nx
        F[i, k] = i == k ? Fv[i, k, b] / T(2) : Fv[i, k, b]
    end
    _schur!(ws, F) || (Fok[b] = false; return false)          # F becomes T, Z in ws.vs
    Zs = ws.vs
    @inbounds for k in 1:nx, i in 1:nx
        Z[i, k, b] = Zs[i, k]
        Tmat[i, k, b] = F[i, k]
        Tt[k, i, b] = F[i, k]
    end
    st, sz = ws.st, ws.sz
    ok = _small_invs!(view(Mi, :, 1, b), F, false, st, sz) &
         _small_invs!(view(Mi, :, 2, b), F, true, st, sz)
    Fok[b] = ok
    ok
end

# Is the diagonal block (rows, vars) exactly X -> F X + X F'?  Rebuilt from the F read
# off its diagonal-unknown columns and compared with every stored entry.
function _lyap_deviation(S::SweepSolver, rows, vars, posF, b)
    nx, nz = S.L.nx, S.csc.nzval
    F = zeros(nx, nx)
    for k in 1:nx, i in 1:nx
        p = posF[i, k, b]
        p == 0 && continue
        F[i, k] = i == k ? nz[p] / 2 : nz[p]
    end
    pr, pc = S.pr, S.pc
    np_ = length(pr)
    B = zeros(np_, np_)                          # the stored block
    r0 = first(rows) - 1
    for (jj, c) in enumerate(vars), q in S.csc.colptr[c]:S.csc.colptr[c+1]-1
        r = S.csc.rowval[q]
        r in rows && (B[r-r0, jj] = nz[q])
    end
    L = zeros(np_, np_)                          # the operator from F
    E = zeros(nx, nx)
    for (j, (l, m)) in enumerate(zip(pr, pc))
        fill!(E, 0.0); E[l, m] = 1; E[m, l] = 1
        Y = F * E + E * F'
        for (i, (a, c)) in enumerate(zip(pr, pc)); L[i, j] = Y[a, c]; end
    end
    norm(L - B) / max(norm(B), eps())
end

"Once, at the first factorisation: a few P/S blocks must be exact Lyapunov operators."
function _check_lyapunov!(S::SweepSolver)
    L, M = S.L, S.L.M
    worst = 0.0
    for b in unique([1, max(1, M ÷ 2), M])
        # noise_order = 1: the P block may carry more than the Lyapunov operator, which
        # the Woodbury terms take (sweeps_coupled.jl)
        (isempty(L.vP) || L.coupled) || (worst = max(worst, _lyap_deviation(S, L.rP[b], L.vP[b], S.parts[1].posF, b)))
        isempty(L.vS) || (worst = max(worst, _lyap_deviation(S, L.rS[b], L.vS[b], S.parts[2].posF, b)))
    end
    if L.coupled && !_coupled_pattern_ok(S)
        @warn "sweeps: the Lyapunov operator of the P/S blocks leaves the KKT's pattern " *
              "(noise_order = 1) -- the direct solver (sweep_fallback_solver) takes the full " *
              "KKT for every factorisation of this solver."
        S.always_direct = true
    end
    if worst > (eltype(S.csc) === Float64 ? 1e-10 : 1e-4)
        @warn "sweeps: the P/S blocks are not Lyapunov operators (relative deviation " *
              "$(round(worst; sigdigits=3))) -- the formulation or MadNLP's scaling changed; " *
              "the direct solver (sweep_fallback_solver) takes the full KKT for every " *
              "factorisation of this solver."
        S.always_direct = true
    end
    worst
end

function MadNLP.factorize!(S::SweepSolver)
    S.epoch += 1
    S.epoch == 1 && _check_lyapunov!(S)
    S.rejected = false
    if S.always_direct
        S.mode_direct = true
        S.cnt.ndirect += 1
        _full_solver!(S)
        _vlog(S, "factorisation $(S.epoch): direct (the P/S blocks cannot be swept)")
        return S
    end
    S.mode_direct = false
    nz = S.csc.nzval
    L = S.L
    @inbounds begin
        S.dualreg = false
        for q in S.cdp; nz[q] != 0 && (S.dualreg = true); end
    end
    if S.dualreg
        # rows with a diagonal leave projected CG's null-space setting: the direct
        # solver decides at once
        S.mode_direct = true
        S.cnt.ndirect += 1
        _full_solver!(S)
        S.opt.sweep_verbose && _vlog(S, "factorisation $(S.epoch): dual regularisation (largest row " *
            "diagonal $(maximum(q -> abs(nz[q]), S.cdp; init=0.0))), direct")
        return S
    end
    @inbounds begin
        for c in S.parts[1].c, k in eachindex(c[3]); c[4][k] = nz[c[3][k]]; end
        for c in S.cross, k in eachindex(c[3]); c[4][k] = nz[c[3][k]]; end
        for c in S.parts[2].c, k in eachindex(c[3]); c[4][k] = nz[c[3][k]]; end
        for k in eachindex(S.Ky_p); S.Ky.nzval[k] = nz[S.Ky_p[k]]; end
        for k in eachindex(S.wu_pos); S.wu_val[k] = nz[S.wu_pos[k]]; end
        for k in eachindex(S.zr_pos); S.zr_val[k] = nz[S.zr_pos[k]]; end
    end
    ok = fill(true, 2L.M)                 # Vector{Bool}: one byte per thread's write
    bM = _balanced(ones(Int, L.M), length(S.chW) - 1)    # the stages, on the solver's threads
    # one Schur work space per chunk of stages (made at the first factorisation)
    T = eltype(S.csc)
    length(S.schurws) == length(bM) - 1 || (S.schurws = [_SchurWork(T, L.nx) for _ in 1:length(bM)-1])
    sws, (pP, pS) = S.schurws, S.parts
    @batch per=thread for c in 1:length(bM)-1
        ws = sws[c]
        for b in bM[c]:bM[c+1]-1
            size(pP.posF, 3) > 0 && (ok[b] = _schur_into!(pP, nz, b, ws))
            size(pS.posF, 3) > 0 && (ok[L.M+b] = _schur_into!(pS, nz, b, ws))
        end
    end
    if !all(ok)
        # a singular Lyapunov block (lambda_i + lambda_j = 0 for two eigenvalues of F):
        # J_zz is singular and cannot be swept; the full KKT decides this factorisation
        S.mode_direct = true
        S.cnt.ndirect += 1
        _full_solver!(S)
        _vlog(S, "factorisation $(S.epoch): a singular Lyapunov block, direct")
        return S
    end
    if S.cpl !== nothing && !_coupled_factor!(S, bM)
        # a stage whose coupling has too many rows, or a singular Woodbury system
        S.mode_direct = true
        S.cnt.ndirect += 1
        _full_solver!(S)
        _vlog(S, "factorisation $(S.epoch): a coupled block not solvable by Woodbury, direct")
        return S
    end
    if !isempty(L.vT)
        Tm = T[p == 0 ? zero(T) : nz[p] for p in S.tail_p]
        S.tail_lu = lu(Tm)
    end
    try
        if S.inner === nothing
            if S.inner_type === BlockTridiagSolver
                opt_bt = S.inner_opt::BlockTridiagOptions
                nch = opt_bt.sweep_threads > 0 ?
                    clamp(opt_bt.sweep_threads, 1, Threads.nthreads()) : length(S.chW) - 1
                S.inner = BlockTridiagSolver(S.Ky, S.Yv, S.Yc, S.L, nch; opt=opt_bt)
            else
                S.inner = _make_linear_solver(S.inner_type, S.Ky; opt=S.inner_opt, logger=S.logger)
            end
        end
        _factorize_inner!(S)
    catch err
        err isa InterruptException && rethrow()
        # The deterministic-size factorisation failed -- e.g. MA27 doubling its
        # workspace on every delayed-pivot failure of a badly scaled matrix until the
        # size overflows Int32.  The full KKT decides this factorisation, and the inner
        # solver is rebuilt (its workspace reset) at the next one.
        S.inner = nothing
        S.dM = 0.0
        S.mode_direct = true
        S.cnt.ndirect += 1
        _full_solver!(S)
        _vlog(S, "factorisation $(S.epoch): the deterministic-size factorisation failed " *
                 "($(nameof(typeof(err)))), direct")
        return S
    end
    S.opt.sweep_verbose && _vlog(S, "factorisation $(S.epoch)" *
        (S.dualreg ? ", dual regularisation" : "") *
        (S.dM > 0 ? ", preconditioner shift delta_M = $(S.dM)" : "") *
        ", inner inertia $(MadNLP.inertia(S.inner)) for $(length(S.Yv)) + $(length(S.Yc))")
    S
end

# The deterministic-size KKT [H_yy J_yy'; J_yy 0] of M.  M is a constraint
# preconditioner: its Jacobian must be exact, its Hessian only positive definite on
# the null space.  When H_yy is not (inertia(inner) has too few positive
# eigenvalues, no zero one), M shifts it by its own dM I, raised along Ipopt's ladder of
# trial shifts (the _MREG_* constants) until it is.  K is
# untouched: PCG still runs on MadNLP's matrix, whose curvature test, not this
# proxy, then decides K's inertia (see the header).  A zero eigenvalue (J_yy rank
# deficient) is left to MadNLP's delta_c.
function _factorize_inner!(S::SweepSolver)
    S.dM = 0.0
    MadNLP.factorize!(S.inner)
    S.opt.sweep_mreg === false && return
    ny = length(S.Yv)
    p, z, _ = MadNLP.inertia(S.inner)
    (z == 0 && p < ny) || return
    if S.opt.sweep_mreg === :auto && !S.mreg.local_shift
        S.mreg.delegated = true
        S.cnt.ndelegate += 1
        return
    end
    nz, kyd = S.Ky.nzval, S.kyd
    base = nz[kyd]
    d = S.dM_last == 0 ? _MREG_FIRST : max(_MREG_MIN, _MREG_DEC * S.dM_last)
    while d <= _MREG_MAX
        @inbounds for k in eachindex(kyd); nz[kyd[k]] = base[k] + d; end
        MadNLP.factorize!(S.inner)
        S.cnt.nmreg += 1
        p, z, _ = MadNLP.inertia(S.inner)
        if z == 0 && p == ny
            S.dM = S.dM_last = d
            return
        end
        d *= S.dM_last == 0 ? _MREG_INC_FIRST : _MREG_INC
    end
    # no shift made M definite: leave the proxy wrong, MadNLP regularises K
    @inbounds for k in eachindex(kyd); nz[kyd[k]] = base[k]; end
    MadNLP.factorize!(S.inner)
    return
end
