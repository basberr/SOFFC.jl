# =============================================================================
# gainstart.jl --- the start's gains from their own optimality (formulation = :covariance)
# =============================================================================
#
# `gain_start = :recursion` (the default under noise_order = 1, unless the gains are
# given).  The mean of the guess (x, u) is kept, and its gains are replaced by the best
# gains for that mean, at the point MadNLP will start from (its push off the bounds
# applied first, full/solver.jl).  This is policy iteration on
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

# Evaluate stationarity at Σ = I to fix the gain in every direction. The
# generated Hessians include all contributions from multiplicative noise.
# The gains solving their stationarity at Sigma~ = I, the multipliers y fixed: in
# gm.Lnew (stage b in column b), or `nothing` where a stage's gain block is not positive
# definite.  One Cholesky factorisation per stage, on the solver's threads.
function _gain_target(gm::_GainMap, e::Engine, v::Vector{Float64}, y::Vector{Float64})
    c, np, M = e.code, e.npx, e.M
    w, g, jv, G, H, Lnew, ok = gm.w, gm.g, gm.jv, gm.G, gm.H, gm.Lnew, gm.ok
    copyto!(w, v)
    for b in 1:M
        o = (b-1)*e.nnode + c.oS
        for k in 1:np; w[o+k] = gm.Ivech[k]; end
    end
    obj_grad!(g, w, e)
    for b in 1:M, (l, j) in enumerate(gm.idx[b]); G[l, b] = g[j]; end
    jacobian!(jv, w, e)
    @inbounds for k in eachindex(gm.jpos)
        G[gm.jl[k], gm.jt[k]] += jv[gm.jpos[k]] * y[gm.jrow[k]]
    end
    obj_hess!(gm.hov, w, e, 1.0)
    hessian!(gm.hcv, w, y, e)
    fill!(H, 0.0)
    @inbounds for (vals, ent) in ((gm.hov, gm.ho), (gm.hcv, gm.hc)), (k, b, a, d) in ent
        H[a, d, b] += vals[k]
        a == d || (H[d, a, b] += vals[k])
    end
    # (names of their own inside the threaded loop: see _stage_lin)
    Threads.@threads :static for b in 1:M
        Hb = view(H, :, :, b)
        Fb = cholesky!(Symmetric(Hb, :U); check=false)
        if issuccess(Fb)
            gb = view(G, :, b)
            ldiv!(Fb, gb)
            ib = gm.idx[b]
            @inbounds for l in eachindex(ib); Lnew[l, b] = w[ib[l]] - gb[l]; end
            ok[b] = true
        else
            ok[b] = false
        end
    end
    all(ok) ? Lnew : nothing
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
