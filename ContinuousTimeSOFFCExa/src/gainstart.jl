# =============================================================================
# gainstart.jl --- the start's gains from their own optimality (formulation = :covariance)
# =============================================================================
#
# `gain_start = :recursion` (the default under noise_order = 1, unless the gains are
# given).  The mean of the guess (x, u) is kept, and its gains are replaced by the best
# gains for that mean, at the point MadNLP will start from (its push off the bounds
# applied first, solver.jl).  This is policy iteration on
# the moments:
#
#   1. forward:  P, Σ (and W) re-solved from their own rows along the current gains
#                (the moment Newton of momentnewton.jl);
#   2. backward: the exact multipliers y of those rows, from the adjoint equations
#                ∇_z f + J_zz' y = 0 (z: the moment variables, x, u and the gains fixed).
#                J_zz is block lower bidiagonal in time, so this is one backward sweep
#                with the transposed stage blocks;
#   3. update:   every gain set to the solution of its own stationarity with those
#                multipliers, with Σ factored out (`_gain_target`).
#
# The gain stationarity is (D L + N) Σ = 0, with D = R + Σ_k Gu_k' S^P Gu_k and
# N = B' S^Σ + Σ_k Gu_k' S^P Gx_k, where S^P and S^Σ are the multipliers of the P and Σ
# rows.  Σ is a right factor, so the optimal gain does not depend on it.  At noise 0,
# D = R and the update is the Riccati gain.  The fixed point is the inner optimum: the
# same KKT point as :covariance at that mean.
#
# When the guess's gains have no valid moments, the recursion starts from a fraction of
# them (1/2, 1/4, 1/8), then from L = 0.  A pass whose gains leave the closed-loop
# domain, or raise the cost, is halved towards the previous gains.
# The result goes to the IPM as its start.  Statistics: `restoration_stats(engine).gain_start`.
# =============================================================================

# the last start's statistics, per engine (an Engine is immutable: keyed by its cache Ref)
const _GAIN_START = WeakKeyDict{Any,Any}()

# t <- D0_b^-T t, D0 = [L_P 0; C L_Σ] (Lyapunov operators in vech coordinates, C the
# Σ <- P block); x: output, length 2np
function _moment_d0t!(x, ml::_MomentLyap, Db, b, t, B::_PartBuf)
    np = ml.np
    xP, xS = view(x, 1:np), view(x, np+1:2np)
    tP, tS = view(t, 1:np), view(t, np+1:2np)
    _lyap!(xS, view(ml.Z, :, :, 2, b), view(ml.T, :, :, 2, b), view(ml.Tt, :, :, 2, b),
        view(ml.Mit, :, 2, b), tS, B, ml.pr, ml.pc, true)
    mul!(tP, transpose(view(Db, np+1:2np, 1:np)), xS, -1.0, 1.0)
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
        mul!(c, transpose(ml.Y[b]), t1, -1.0, 1.0)
        ldiv!(transpose(ml.SW[b]), c)
        mul!(t1, transpose(view(Db, n2+1:n2+nw, 1:n2)), c, -1.0, 1.0)
        @inbounds for j in 1:nw; rhs[n2+j] = c[j]; end
    end
    _moment_dsolve_t!(x, ml, Db, b, t1, B, w, t2, tb.y)
    copyto!(view(rhs, 1:n2), x)
    rhs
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

# the moments of w re-solved along its gains, and inside the closed-loop domain
function _moments_valid!(gm::_GainMap, e::Engine, w::Vector{Float64}, inside)
    _sigma_newton!(gm, e, w) === nothing && return false
    all(isfinite, w) || return false
    inside === nothing || inside(w)
end

"""
    _gain_recursion(e, v; gm, maxpass=50, tol=1e-9, halvings=8) -> (w or nothing, stats)

The start `v` (engine units) with its gains replaced by the best gains for its mean, and
its moments re-solved along them (gainstart.jl).  The first gains with valid moments
among the guess's scaled by `_START_SCALES` (1, 1/2, 1/4, 1/8, then 0: an open-loop
unstable plant over a long horizon can have no valid moments at L = 0 while a fraction
of the guess's gains still has) start it.  A pass's step is halved while it leaves the
closed-loop domain or raises the cost (policy iteration is monotone for linear rows; the
Riccati P rows and a lifted W make no such promise).  `nothing` if no start was found.
"""
const _START_SCALES = (1.0, 0.5, 0.25, 0.125, 0.0)
function _gain_recursion(e::Engine, v::Vector{Float64}; gm::_GainMap=_gain_map(e),
    maxpass::Int=50, tol::Float64=1e-9, halvings::Int=8, lb=nothing, ub=nothing)
    t0 = time()
    inside = _closed_loop_domain(e)
    gidx = reduce(vcat, collect.(gm.idx))
    w, scale = nothing, NaN
    for a in _START_SCALES
        c = copy(v); c[gidx] .*= a
        lb === nothing || (c[gidx] .= clamp.(c[gidx], lb[gidx], ub[gidx]))
        _moments_valid!(gm, e, c, inside) && (w = c; scale = a; break)
    end
    w === nothing && return nothing, (passes=0, converged=false, change=NaN, zero_start=true,
        start_scale=NaN, halved=0, time=time() - t0, why=:no_valid_start)
    J = obj_val(w, e)
    change, nhalf, why = Inf, 0, :maxpass
    pass = 0
    for p in 1:maxpass
        pass = p
        y = _moment_adjoint(gm, e, w)
        y === nothing && (why = :adjoint; pass -= 1; break)
        Lt = _gain_target(gm, e, w, y)
        Lt === nothing && (why = :gain_block; pass -= 1; break)
        Lold = w[gidx]
        Lnew = copy(vec(Lt))                 # stage b in column b: the order of gidx
        lb === nothing || (Lnew .= clamp.(Lnew, lb[gidx], ub[gidx]))
        change = maximum(abs, Lnew - Lold) / max(maximum(abs, Lnew), eps())
        α, cand, Jc, bad = 1.0, nothing, J, :domain
        for _ in 0:halvings
            c = copy(w); c[gidx] .= Lold .+ α .* (Lnew .- Lold)
            if _moments_valid!(gm, e, c, inside)
                Jc = obj_val(c, e)
                # descent, up to rounding (near the fixed point the cost is flat)
                Jc <= J + 1e-10 * abs(J) && (cand = c; break)
                bad = :no_descent
            end
            α /= 2; nhalf += 1
        end
        cand === nothing && (why = bad; pass -= 1; break)
        w, J = cand, Jc
        change <= tol && (why = :converged; break)
    end
    w, (passes=pass, converged=why === :converged, change=change, zero_start=scale == 0,
        start_scale=scale, halved=nhalf, time=time() - t0, why=why)
end

# MadNLP's initial push off the bounds (IPM/kernels.jl, `_initialize_variables!`), in place
function _madnlp_push!(v, lv, uv, bound_push, bound_fac)
    @inbounds for i in eachindex(v)
        l, u, x = lv[i], uv[i], v[i]
        v[i] = if isfinite(l) && isfinite(u)
            min(u - min(bound_push * max(1, abs(u)), bound_fac * (u - l)),
                max(l + min(bound_push * max(1, abs(l)), bound_fac * (u - l)), x))
        elseif isfinite(l)
            max(l + bound_push * max(1, abs(l)), x)
        elseif isfinite(u)
            min(u - bound_push * max(1, abs(u)), x)
        else
            x
        end
    end
    v
end

# :auto (the default) is :recursion under noise_order = 1 unless the gains are given (an
# explicit L_guess, or a noise-1 :covariance Solution as the guess: its gains are already
# optimal for that model), and :guess otherwise
function _gain_start_mode(gain_start::Symbol, prob, guess=nothing, L_guess=nothing)
    gain_start in (:auto, :guess, :recursion) || throw(ArgumentError(
        "gain_start = :$gain_start; use :auto, :guess or :recursion"))
    _covariance(prob) || return :guess
    gain_start === :auto || return gain_start
    _noise1(prob) || return :guess
    L_guess === nothing || return :guess
    guess isa Solution && _covariance(guess.engine.prob) && _noise1(guess.engine.prob) &&
        return :guess
    :recursion
end
