# =============================================================================
# sweeps/solve.jl --- the J_zz solves, M^-1 and the solve
# =============================================================================
#
# The sweeps through one part of J_zz (`_sweep!`, `_sweep_t!`), the two parts together
# (sequential, two threads, or pipelined under :covariance), the preconditioner M^-1
# (`_precond!`), and `MadNLP.solve_linear_system!`: projected PCG, its failures (negative
# curvature, the iteration cap), and the direct fallback.
# =============================================================================

# t <- t - C x  for a coupling list (rows `r0+1:r0+np` local), x indexed by KKT
function _sub_coupling!(tv, c, x, r0)
    R, C, _, V = c
    @inbounds for k in eachindex(V)
        tv[R[k]-r0] -= V[k] * x[C[k]]
    end
    tv
end
# t <- t - C' y  (columns `c0+1:c0+np` local), y indexed by KKT
function _sub_coupling_t!(tv, c, y, c0)
    R, C, _, V = c
    @inbounds for k in eachindex(V)
        tv[C[k]-c0] -= V[k] * y[R[k]]
    end
    tv
end

# One part's J_zz solve, stage by stage: x = J_part^-1 r (`_sweep!`, in the part's
# order; stage b's rows read the stage before it in that order, `p.c[b]`) and
# y = J_part^-T d (`_sweep_t!`, the reverse order).  The tail (S of :cost_to_go) is
# solved first forward, last transposed.  For the pipelined covariance solve
# (_zpipe!): `pre(b)` is called before stage b reads its right-hand side, and `done`
# gets the number of stages finished after each one.
function _sweep!(x, S::SweepSolver, p::_LyapPart, r, B::_PartBuf; pre=nothing, done=nothing)
    L, tv, M = S.L, B.tv, length(p.v)
    M == 0 && return x
    p.tail && (x[L.vT] = S.tail_lu \ r[L.rT])
    for i in 1:M
        b = p.ascending ? i : M - i + 1
        pre === nothing || pre(b)
        copyto!(tv, view(r, p.r[b]))
        _sub_coupling!(tv, p.c[b], x, first(p.r[b]) - 1)
        _lyap_stage!(view(x, p.v[b]), p, b, tv, B, S.pr, S.pc, false)
        done === nothing || (done[] = i)
    end
    x
end
function _sweep_t!(y, S::SweepSolver, p::_LyapPart, d, B::_PartBuf; pre=nothing, done=nothing)
    L, tv, M = S.L, B.tv, length(p.v)
    M == 0 && return y
    for i in 1:M
        b = p.ascending ? M - i + 1 : i
        pre === nothing || pre(b)
        copyto!(tv, view(d, p.v[b]))
        nb = p.ascending ? b + 1 : b - 1           # the stage whose rows read stage b
        1 <= nb <= M && _sub_coupling_t!(tv, p.c[nb], y, first(p.v[b]) - 1)
        _lyap_stage!(view(y, p.r[b]), p, b, tv, B, S.pr, S.pc, true)
        done === nothing || (done[] = i)
    end
    if p.tail
        # Inside @batch a range slice of d can alias the caller's RHS.
        # PCG and multiplier initialization both reuse it after this solve.
        copyto!(tv, view(d, L.vT))
        _sub_coupling_t!(tv, p.c[M], y, first(L.vT) - 1)
        ldiv!(S.tail_lu', tv)
        copyto!(view(y, L.rT), tv)
    end
    y
end

# One part of J_zz^-1 (or J_zz^-T)
function _zpart!(x, S::SweepSolver, r, part::Int, transposed::Bool)
    p = S.parts[part]
    transposed ? _sweep_t!(x, S, p, r, p.buf) : _sweep!(x, S, p, r, p.buf)
end

function _zboth!(x, S::SweepSolver, r, transposed::Bool)
    hasP, hasS = !isempty(S.L.vP), !isempty(S.L.vS)
    S.cpl === nothing || return _zcoupled!(x, S, r, transposed)
    if S.L.covariance
        # Solve the two diagonal systems one after the other, with the off-diagonal
        # Jacobian applied once, to the second right-hand side.
        rhs = S.coupled_rhs
        S.opt.sweep_pipeline && Threads.nthreads() > 1 && isempty(S.L.vT) &&
            return _zpipe!(x, S, r, rhs, transposed)
        _zpart!(x, S, r, transposed ? 2 : 1, transposed)
        for b in 1:S.L.M
            indices = transposed ? S.L.vP[b] : S.L.rS[b]
            block = view(rhs, indices)
            copyto!(block, view(r, indices))
            if transposed
                _sub_coupling_t!(block, S.cross[b], x, first(indices)-1)
            else
                _sub_coupling!(block, S.cross[b], x, first(indices)-1)
            end
        end
        _zpart!(x, S, rhs, transposed ? 1 : 2, transposed)
    elseif hasP && hasS && Threads.nthreads() > 1          # independent: two threads
        @batch per=thread for part in 1:2
            _zpart!(x, S, r, part, transposed)
        end
    else
        hasP && _zpart!(x, S, r, 1, transposed)
        hasS && _zpart!(x, S, r, 2, transposed)
    end
    x
end
# Spin until the other sweep has finished k stages.
@inline function _await(c::Threads.Atomic{Int}, k::Int)
    n = 0
    while c[] < k
        n += 1
        n & 1023 == 0 ? yield() : ccall(:jl_cpu_pause, Cvoid, ())
    end
end

# The covariance J_zz solve with the P and Sigma sweeps pipelined: Sigma's rows of stage b
# read P of stage b only (S.cross[b]), so the second sweep follows the first one stage
# behind, on another thread, instead of waiting for all of it.  The same arithmetic as
# the sequential solve, in the same order: bit-identical.
function _zpipe!(x, S::SweepSolver, r, rhs, transposed::Bool)
    L, M, done = S.L, S.L.M, S.pipe
    pP, pS = S.parts
    done[] = 0
    if !transposed
        # P forward on a task; Sigma forward here, stage b once P's stage b is done
        t = Threads.@spawn try
            _sweep!(x, S, pP, r, pP.buf; done=done)
        finally
            done[] = typemax(Int)
        end
        _sweep!(x, S, pS, rhs, pS.buf; pre=function (b)
            _await(done, b)
            blk = view(rhs, L.rS[b])
            copyto!(blk, view(r, L.rS[b]))
            _sub_coupling!(blk, S.cross[b], x, first(L.rS[b]) - 1)
        end)
    else
        # Sigma backward (J') on a task; P backward here, stage b once Sigma's stage b is done
        t = Threads.@spawn try
            _sweep_t!(x, S, pS, r, pS.buf; done=done)
        finally
            done[] = typemax(Int)
        end
        _sweep_t!(x, S, pP, rhs, pP.buf; pre=function (b)
            _await(done, M - b + 1)
            blk = view(rhs, L.vP[b])
            copyto!(blk, view(r, L.vP[b]))
            _sub_coupling_t!(blk, S.cross[b], x, first(L.vP[b]) - 1)
        end)
    end
    wait(t)
    x
end

"x[z vars] = J_zz^-1 r[z rows]."
_zsolve!(x, S::SweepSolver, r) = _zboth!(x, S, r, false)
"y[z rows] = J_zz^-T d[z vars]."
_ztsolve!(y, S::SweepSolver, d) = _zboth!(y, S, d, true)

# The dual components of M^-1 rhs and the y step. Multiplier initialization
# needs just these two solves and can skip the forward moment sweep.
function _sweep_adjoint!(out, S::SweepSolver, rhs)
    # 1. multipliers of the P/S rows:  J_zz' lambda_z = d_z
    # For an inequality a*dy + b*dz + d*ds = r use ds = du - b*dz/d.
    # This triangular change T cancels b in J*T without changing J_zz.
    # Apply T' to the RHS here and T to the result after the forward sweep.
    # PCG still uses the original Hessian and Jacobian, including slack bounds.
    zrhs = rhs
    if !isempty(S.slack_map)
        zrhs = S.w[7]
        nz = S.csc.nzval
        @inbounds for z in S.Zv
            zrhs[z] = rhs[z]
        end
        @inbounds for (s,z,q,d) in S.slack_map
            zrhs[z] -= nz[q] / nz[d] * rhs[s]
        end
    end
    _ztsolve!(out, S, zrhs)
    # 2. the deterministic-size KKT, its dual right-hand side corrected by J_zy' lambda_z
    wy, Iy = S.wy, S.Iy
    @inbounds for k in eachindex(Iy); wy[k] = rhs[Iy[k]]; end
    # J_zy' lambda_z lands on the y variables, which are Iy[1:length(Yv)] = Yv in order
    nz, rv, zp, zq = S.csc.nzval, S.csc.rowval, S.zy_ptr, S.zy_pos
    _pfor(S.chZY) do lo, hi
        @inbounds for jj in lo:hi
            acc = 0.0
            for k in zp[jj]:zp[jj+1]-1
                q = zq[k]; acc += nz[q] * out[rv[q]]
            end
            wy[jj] -= acc
        end
    end
    MadNLP.solve_linear_system!(S.inner, wy)
    @inbounds for k in eachindex(Iy); out[Iy[k]] = wy[k]; end
    out
end

"out = M^-1 rhs (unscaled, KKT-indexed)."
function _precond!(out, S::SweepSolver, rhs)
    _sweep_adjoint!(out, S, rhs)
    # 3. the P/S variables:  J_zz dz = r_z - J_zy dy - D_z lambda_z (by z row; D_z, the
    #    rows' diagonal, is nonzero only under a dual regularisation (then the solve is
    #    direct, so 0 here in practice) and
    #    lambda_z, from step 1, is still in out)
    rz, Zc, rp, rc, rw = S.w[6], S.Zc, S.zr_ptr, S.zr_col, S.zr_val
    dreg, cdp, nvar, nz = S.dualreg, S.cdp, S.L.nvar, S.csc.nzval
    _pfor(S.chZr) do lo, hi
        @inbounds for t in lo:hi
            zc = Zc[t]
            acc = rhs[zc]
            dreg && (acc -= nz[cdp[zc-nvar]] * out[zc])
            for k in rp[t]:rp[t+1]-1
                acc -= rw[k] * out[rc[k]]
            end
            rz[zc] = acc
        end
    end
    _zsolve!(out, S, rz)
    @inbounds for (s,z,q,d) in S.slack_map
        out[s] -= nz[q] / nz[d] * out[z]
    end
    out
end

# y = K x for the lower-triangular CSC
function _symv!(y, csc, x)
    fill!(y, 0.0)
    cp, rv, nz = csc.colptr, csc.rowval, csc.nzval
    @inbounds for j in 1:size(csc, 2)
        xj = x[j]
        acc = 0.0
        for p in cp[j]:cp[j+1]-1
            i = rv[p]; v = nz[p]
            y[i] += v * xj
            i != j && (acc += v * x[i])
        end
        y[j] += acc
    end
    y
end

# ---- the solve ---------------------------------------------------------------

function MadNLP.solve_linear_system!(S::SweepSolver{T}, x::Vector{T}) where {T}
    # Reject refinement passes on an already rejected factorisation.
    S.rejected && (fill!(x, zero(T)); return x)
    S.mode_direct && return MadNLP.solve_linear_system!(S.full, x)
    rhs = S.opt.sweep_fallback ? copy(x) : x
    nit0 = S.cnt.nit
    status = _ppcg!(S, x)
    if S.opt.sweep_check_inertia && status in (:converged, :negcurv)
        inr = MadNLP.inertia(_full_solver!(S))
        ok = _inertia_ok(S, inr)
        key = status === :negcurv ? (ok ? :negcurv_false_alarm : :negcurv_true) :
                                    (ok ? :converged_inertia_ok : :converged_inertia_wrong)
        S.cnt.chk[key] = get(S.cnt.chk, key, 0) + 1
        inr[2] > 0 && (S.cnt.chk[:mumps_zero_eigenvalues] = get(S.cnt.chk, :mumps_zero_eigenvalues, 0) + 1)
    end
    if S.opt.sweep_verbose && status === :converged && S.opt.sweep_fallback
        # the reduced system's residual ratio, as MadNLP's refinement test reads it
        # on the full system (whose |b| and |x| it cannot see from here)
        Kx = S.w[8]
        _symv!(Kx, S.csc, x)
        nb, nx_ = _maxabs(rhs, length(rhs)), _maxabs(x, length(x))
        res = maximum(i -> abs(rhs[i] - Kx[i]), eachindex(rhs))
        _vlog(S, "solve $(S.cnt.nsolve): reduced |b| = $(nb), |x| = $(nx_), ratio = " *
                 "$(res / (min(nx_, 1e6 * nb) + nb))")
    end
    _vlog(S, "solve $(S.cnt.nsolve): PCG $(status), $(S.cnt.nit - nit0) iterations")
    # Only the Newton RHS can request a retry, never a refinement or SOC.
    status === :negcurv || (S.mreg.trial = false)
    status === :converged && return x
    if status === :retry
        S.cnt.nretry += 1
        S.mreg = _SweepRegularization(local_shift=false)
        S.rejected = true
        fill!(x, zero(T))
        return x
    end
    if status === :negcurv
        # the reduced Hessian of K is not positive definite: K's inertia is wrong
        S.rejected = true
        S.cnt.nnegcurv += 1
        fill!(x, 0.0)                     # fail the solve: MadNLP increases delta_w
        return x
    end
    S.opt.sweep_fallback || return x
    # The Krylov solve failed: the full KKT decides this factorisation, its later solves
    # included (MadNLP's refinement passes on the same matrix would fail the same way).
    S.cnt.nfallback += 1
    status === :maxit && (S.cnt.nmaxit += 1)
    S.mode_direct = true
    F = _full_solver!(S)
    _vlog(S, "fallback ($(status)) to the direct solver on the full KKT, inertia $(MadNLP.inertia(F))")
    if _inertia_ok(S, MadNLP.inertia(F))
        copyto!(x, rhs)
        return MadNLP.solve_linear_system!(F, x)
    end
    # wrong inertia: fail this solve and every later one on this matrix, MadNLP regularises
    S.rejected = true
    fill!(x, 0.0)
    x
end
