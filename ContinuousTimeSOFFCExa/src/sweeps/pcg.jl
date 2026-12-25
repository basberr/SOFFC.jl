# =============================================================================
# sweeps/pcg.jl --- projected PCG
# =============================================================================
#
# CG in the null space of the exact Jacobian, M doing the projection (Gould, Hribar and
# Nocedal 2001): the threaded products with W and J', and the stopping test on MadNLP's
# own residual ratio.
# =============================================================================

# out[1:nv] = W x[1:nv]  (W = the variable block of the lower-triangular KKT): row i
# is column i from the diagonal down, then the row's entries left of the diagonal.
# Returns x[1:nv]' out[1:nv] (PCG's curvature p'Wp), summed in the same pass.
function _Wmul!(out, S::SweepSolver, x)
    cp, rv, nz, we = S.csc.colptr, S.csc.rowval, S.csc.nzval, S.wend
    up, uc, uw = S.wu_ptr, S.wu_col, S.wu_val
    _pfor_sum(S.chW, S.part) do lo, hi
        s = 0.0
        @inbounds for i in lo:hi
            acc = 0.0
            for q in cp[i]:we[i]
                acc += nz[q] * x[rv[q]]
            end
            for k in up[i]:up[i+1]-1
                acc += uw[k] * x[uc[k]]
            end
            out[i] = acc
            s += x[i] * acc
        end
        s
    end
end
# r[1:nv] -= J' v[nv+1:n]  (J follows W in each variable column).  Returns
# r[1:nv]' v[1:nv] after the update (PCG's r'g when v = M^-1 [r; 0]), in the same pass.
function _Jt_sub!(r, S::SweepSolver, v)
    cp, rv, nz, we = S.csc.colptr, S.csc.rowval, S.csc.nzval, S.wend
    _pfor_sum(S.chJ, S.part) do lo, hi
        s = 0.0
        @inbounds for j in lo:hi
            acc = 0.0
            for q in we[j]+1:cp[j+1]-1
                acc += nz[q] * v[rv[q]]
            end
            rj = r[j] - acc
            r[j] = rj
            s += rj * v[j]
        end
        s
    end
end
function _maxabs(a, n)
    m = 0.0
    @inbounds for i in 1:n; m = max(m, abs(a[i])); end
    m
end

# The safety factor on MadNLP's acceptance (its refinement must pass on the first try),
# and the reduction of the preconditioned residual below which PCG stops anyway: at
# rounding level, MadNLP's refinement does better than more CG iterations.
const _RTOL_SAFETY = 0.5
const _PPCG_FLOOR = 1e-12
# Upper bound on the default reduced KKT residual target.
const _SWEEP_RTOL = 1e-12

function _ppcg_scale(S, x, ysum, nb)
    nv, n = S.L.nvar, S.L.n
    nx = max(_maxabs(x, nv), _maxabs(view(ysum, nv+1:n), n - nv))
    min(nx, 1e6 * nb) + nb
end

# Would MadNLP accept x = [x; -ysum] for K x = b at once?  Its residual ratio,
# |b - K x|_inf / (min(|x|_inf, 1e6 |b|_inf) + |b|_inf), estimated first from PCG's own
# residual (r is the variable part of K x - b; the row part J x - d is zero by
# construction) and, when the estimate passes, computed exactly with one product by K.
# MadNLP measures the ratio on its full system (bound duals included), whose |b| and |x|
# this reduced system does not see.
function _ppcg_accepts!(S::SweepSolver, b, x, r, ysum, nb, target)
    thr = _RTOL_SAFETY * target * _ppcg_scale(S, x, ysum, nb)
    isfinite(thr) && _maxabs(r, S.L.nvar) <= thr || return false
    max(_kres_norms(S, b, x, ysum)...) <= thr
end

# The projection subtracts J'λ from r. When both are large, the rounding
# error in the moment columns can dominate r'g, even reversing its sign.
# A small *relative* r'g can then coexist with a large KKT residual.
# Check the original equations before relying on the rounding floor.
function _ppcg_floor_status!(S::SweepSolver{T}, b, x, ysum, nb, target, ρ, restarted) where {T}
    _inertia_ok(S, MadNLP.inertia(S)) || return :breakdown
    den = _ppcg_scale(S, x, ysum, nb)
    resv, resr = _kres_norms(S, b, x, ysum)
    res = max(resv, resr)
    isfinite(res) && isfinite(den) || return :breakdown
    res <= _RTOL_SAFETY * target * den && return :converged
    # A null-space restart can repair stationarity, but Jp = 0 leaves
    # feasibility drift unchanged. MadNLP refines both blocks together.
    ρ >= 0 && resv <= sqrt(eps(T)) * den && return :converged
    restarted ? :breakdown : :restart
end

function _ppcg_residual!(r, S, x, b, ysum)
    _Wmul!(r, S, x)
    @inbounds for i in 1:S.L.nvar; r[i] -= b[i]; end
    _Jt_sub!(r, S, ysum)
end

# The row part of pr is zero throughout a Krylov solve.
function _ppcg_project!(S, pr, out, r, ysum)
    _precond!(out, S, pr)
    @inbounds for i in S.L.nvar+1:S.L.n; ysum[i] += out[i]; end
    _Jt_sub!(r, S, out)
end

# Infinity norms of the two blocks of b - K [x; -ysum], threaded:
# W x - J'ysum on the variables (the gathers of the
# products), J x (and the rows' diagonal) on the rows by a row index of J built at its
# first use (a one-thread product by K costs about as much as a preconditioner
# application).
function _kres_norms(S::SweepSolver, b, x, ysum)
    nv = S.L.nvar
    jr = S.jrows === nothing ? (S.jrows = _jrows(S)) : S.jrows
    t = S.w[8]
    _Wmul!(t, S, x)
    _Jt_sub!(t, S, ysum)
    resv = _pfor_max(S.chW, S.part) do lo, hi
        m = 0.0
        @inbounds for i in lo:hi; m = max(m, abs(b[i] - t[i])); end
        m
    end
    nz, cdp, dreg = S.csc.nzval, S.cdp, S.dualreg
    ptr, col, pos = jr.ptr, jr.col, jr.pos
    resr = _pfor_max(jr.ch, S.part) do lo, hi
        m = 0.0
        @inbounds for k in lo:hi
            acc = 0.0
            for p in ptr[k]:ptr[k+1]-1
                acc += nz[pos[p]] * x[col[p]]
            end
            dreg && (acc -= nz[cdp[k]] * ysum[nv+k])
            m = max(m, abs(b[nv+k] - acc))
        end
        m
    end
    resv, resr
end

function _jrows(S::SweepSolver)
    nv, n = S.L.nvar, S.L.n
    cp, rv, we = S.csc.colptr, S.csc.rowval, S.wend
    nr = n - nv
    ptr, col, pos = _by_row(nr) do f
        for j in 1:nv, q in we[j]+1:cp[j+1]-1
            f(rv[q] - nv, j, q)
        end
    end
    ch = _balanced([Int(ptr[k+1] - ptr[k]) + 1 for k in 1:nr], length(S.chW) - 1)
    (; ptr, col, pos, ch)
end

"""
    _ppcg!(S, b) -> status

Projected PCG (Gould, Hribar and Nocedal 2001, with residual update) on
`[W J'; J 0] [x; y] = [c; d]`, preconditioned by `M` (`_precond!`), whose Jacobian
is exact.  `b` holds `[c; d]` and receives `[x; y]`.  Returns `:converged`,
`:negcurv` (a direction with `p'Wp <= 0`: the reduced Hessian is not positive
definite), `:retry` (poor progress on a trial), `:maxit` or `:breakdown`
(invalid projection or loss of accuracy after a restart).
"""
function _ppcg!(S::SweepSolver{T}, b::Vector{T}) where {T}
    nv, n = S.L.nvar, S.L.n
    tol, maxit = S.opt.sweep_tol, S.opt.sweep_maxit
    ppcg_floor = T === Float64 ? _PPCG_FLOOR : 1e-5
    pr, out, x, r, p, Wp, ysum, _ = S.pw
    target = S.opt.sweep_rtol
    nb = target === nothing ? 0.0 : _maxabs(b, n)
    S.cnt.nsolve += 1
    # feasible start: [x0; y0] = M^-1 [c; d] satisfies J x0 = d, and its multipliers
    # are kept (ysum = -y0), so the residual starts as W x0 + J'y0 - c = (W - H_M) x0,
    # the curvature M dropped, without J'y0 in it (large near active bounds) only for
    # the projection below to take it out again
    _precond!(out, S, b)
    @inbounds for i in 1:nv; x[i] = out[i]; end
    @inbounds for i in nv+1:n; ysum[i] = -out[i]; end
    _ppcg_residual!(r, S, x, b, ysum)
    k = 0
    restarted = false
    status = :maxit
    if target !== nothing && _ppcg_accepts!(S, b, x, r, ysum, nb, target)
        status = :converged                          # M^-1 b is already the solution
    else
        # g = P r  (M^-1 [r; 0]), multipliers accumulated, residual updated
        @inbounds for i in 1:nv; pr[i] = r[i]; end
        @inbounds for i in nv+1:n; pr[i] = 0.0; end
        ρ = _ppcg_project!(S, pr, out, r, ysum)
        @inbounds for i in 1:nv; p[i] = -out[i]; end
        ρ0 = ρ
        if !(isfinite(ρ0) && ρ0 > 0)
            status = if ρ0 != 0
                :breakdown
            elseif target === nothing
                :converged
            else
                # No direction to restart from at the initial projection.
                _ppcg_floor_status!(S, b, x, ysum, nb, target, ρ0, true)
            end
        else
            while k < maxit
                κ = _Wmul!(Wp, S, p)                 # and kappa = p'Wp
                if !(κ > 0)
                    status = :negcurv
                    break
                end
                α = ρ / κ
                _pfor(S.chW) do lo, hi
                    @inbounds for i in lo:hi
                        x[i] += α * p[i]
                        r[i] += α * Wp[i]
                        pr[i] = r[i]
                    end
                end
                ρn = _ppcg_project!(S, pr, out, r, ysum)
                k += 1
                if !isfinite(ρn)
                    status = :breakdown
                    break
                end
                if target === nothing
                    if ρn < 0
                        status = :breakdown
                        break
                    end
                    if ρn <= tol^2 * ρ0
                        status = :converged
                        break
                    end
                elseif ρn <= ppcg_floor^2 * ρ0
                    decision = _ppcg_floor_status!(S, b, x, ysum, nb, target, ρn, restarted)
                    if decision !== :restart
                        status = decision
                        break
                    end
                    k == maxit && break
                    # Preserve feasibility and accumulated multipliers. Discard
                    # the damaged recurrence, including its initial norm.
                    restarted = true
                    S.cnt.nrestart += 1
                    _vlog(S, "restarting PCG at iteration $k: projected product $ρn, initial $ρ0")
                    _ppcg_residual!(r, S, x, b, ysum)
                    copyto!(pr, 1, r, 1, nv)
                    ρ = ρ0 = _ppcg_project!(S, pr, out, r, ysum)
                    if !(isfinite(ρ) && ρ > 0)
                        status = isfinite(ρ) && _ppcg_accepts!(S, b, x, r, ysum, nb, target) ?
                            :converged : :breakdown
                        break
                    end
                    @inbounds for i in 1:nv; p[i] = -out[i]; end
                    continue
                elseif _ppcg_accepts!(S, b, x, r, ysum, nb, target)
                    status = :converged
                    break
                end
                # A single early retry for a stalled Newton solve. The hard
                # limit and all convergence tests still apply to the retry.
                # ρ is the squared preconditioned norm, so 1e-4 tests 1%.
                if k == 64 && k < maxit && S.mreg.trial && ρn > 1e-4 * ρ0
                    status = :retry
                    break
                end
                β = ρn / ρ
                _pfor(S.chW) do lo, hi
                    @inbounds for i in lo:hi; p[i] = -out[i] + β * p[i]; end
                end
                ρ = ρn
            end
        end
    end
    S.cnt.nit += k
    S.cnt.maxit_seen = max(S.cnt.maxit_seen, k)
    status in (:maxit, :breakdown) && (S.cnt.nfail += 1)
    @inbounds for i in 1:nv; b[i] = x[i]; end
    @inbounds for i in nv+1:n; b[i] = -ysum[i]; end
    status
end
