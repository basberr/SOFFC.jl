# =============================================================================
# Start values, consistent with the lifting identities
# =============================================================================

"A starting value strictly inside `[lo, hi]`."
@inline function _interior(lo::Float64, hi::Float64)
    isfinite(lo) && isfinite(hi) && return 0.5 * (lo + hi)
    isfinite(lo) && return lo + one(lo)
    isfinite(hi) && return hi - one(hi)
    0.0
end

_weight_Q(prob, x, u, t=0.0, p=prob.data.params, code=_weight_code(prob)) =
    first(_running_weights(code, x, u, t, _pnum(prob.data, p)))
_weight_R(prob, x, u, t=0.0, p=prob.data.params) =
    _running_weights(_weight_code(prob), x, u, t, _pnum(prob.data, p))[2]

function _mass_drift(prob, x, u, t, p)
    # All lifts at this point have the same left-hand side. Factor a private
    # copy once, and use the identity operator for ordinary dynamics.
    F = if prob.mass_matrix === nothing
        I
    else
        M = Matrix(float.(_u1(prob, prob.mass_matrix, x, t, p)))
        isdiag(M) ? Diagonal(M) : lu!(M)
    end
    fr = collect(float.(_u2(prob, prob.f_rhs, x, u, t, p)))
    (F, F \ fr)
end

"""
    _lift_mean(prob, x, u, t, p) -> (mass factorization, xdot, A)

The mean channel's lifting identities, solved numerically at one point:
`M xdot = f_rhs` and `M A = df_rhs/dx - T` with `T[:, j] = (dM/dx_j) xdot`.
"""
function _lift_mean(prob::AbstractOptimalControlProblem, x, u, t, p, code=_lift_code(prob))
    p = _pnum(prob.data, p)
    F, xdot = _mass_drift(prob, x, u, t, p)
    J = zeros(length(x), length(x))
    code.drift!(J, x, u, t, _point_args(p), xdot)
    (F, xdot, F \ J)
end

"""
    _init_node(prob, x, u [, t, p]) -> (xdot, A, B, G, C, W, Ri, JG, Q, N)

The lifted quantities solved numerically at one point, so the lifted variables
start consistent with the stored `(x, u)` instead of violating their rows by O(1).
`JG`: with noise_order = 1 and a mass matrix, the noise Jacobians
`(dG/dx, dG/du)` of `G = M^-1 G_rhs`, as `nx x (nx + nu) x nw`; else `nothing`.
"""
function _init_node(prob::AbstractOptimalControlProblem, x, u,
    t=0.0, p=prob.data.params, code=_stage_code(prob))
    d = prob.data
    p = _pnum(d, p)
    nx, nu, ny = d.nx, d.nu, d.ny
    par = _point_args(p)
    F, xdot, A = _lift_mean(prob, x, u, t, p, code.lift)
    B = zeros(nx, nu)
    code.lift.input!(B, x, u, t, par)
    B = F \ B
    G = _hasP(prob) ?
        F \ Matrix(float.(_u2(prob, prob.G_rhs, x, u, t, p))) : zeros(nx, d.nw)
    JG = nothing
    if !isnothing(code.lift.noise!)
        rhs = zeros(nx, (nx+nu)*d.nw)
        code.lift.noise!(vec(rhs), x, u, t, par, vec(G))
        JG = reshape(F \ rhs, nx, nx+nu, d.nw)
    end
    C, W, Ri = zeros(ny, nx), zeros(ny, ny), zeros(nu, nu)
    Q = N = nothing
    if _hasW(prob)
        code.lift.observation!(C, x, t, par)
        Hm = prob.H === nothing ? Matrix{Float64}(I, ny, ny) :
             Matrix(float.(_u1(prob, prob.H, x, t, p)))
        HH = Hm * transpose(Hm)
        prob.H === nothing || _check_HHt_pd(HH, ny, t, p)
        Q, Rw, N = _running_weights(code.weights, x, u, t, p)
        W = inv(HH + _eps_shift(HH) * I)
        Ri = inv(Rw + _eps_shift(Rw) * I)
    end
    (; xdot, A, B, G, C, W, Ri, JG, Q, N)
end

# Deterministic stages only need the drift. Avoid building A and B
# at every node of the initial trajectory.
function _init_lifts!(v, o, c, prob::DetProblem, x, u, t, p, code=nothing)
    c.nxd == 0 && return v
    _, xdot = _mass_drift(prob, x, u, t, _pnum(prob.data, p))
    copyto!(v, o + c.oxd + 1, xdot, 1, c.nxd)
    v
end

_init_lifts!(v, o, c, prob, x, u, t, p, code=_stage_code(prob)) =
    _write_lifted!(v, o, c, _init_node(prob, x, u, t, p, code))

"""
    _write_lifted!(v, o, c, node)

Write the lifted quantities of `_init_node` into the node block at offset `o`,
in the layout `c` declares.
"""
function _write_lifted!(v, o, c, lifted)
    (; xdot, A, B, G, C, W, Ri, JG) = lifted
    if c.njg > 0
        nl = length(c.liftrows)
        for (q, (k, j)) in enumerate(c.jgcols), (kk, i) in enumerate(c.liftrows)
            v[o+c.ojg+(q-1)*nl+kk] = JG[i, j, k]
        end
    end
    for k in 1:c.nxd
        v[o+c.oxd+k] = xdot[k]
    end
    for (off, cols, X) in ((c.oa, c.colsA, A), (c.ob, c.colsB, B), (c.og, c.colsG, G))
        for (kk, i) in enumerate(c.liftrows), (m, j) in enumerate(cols)
            v[o+off+(kk-1)*length(cols)+m] = X[i, j]
        end
    end
    for (k2, ij) in enumerate(c.icC)
        v[o+c.oc+k2] = C[ij[1], ij[2]]
    end
    # Lifted inverses are carried as vech (they are symmetric).
    c.nw2 > 0 && (v[o+c.ow+1:o+c.ow+c.nw2] = pack_vech(W))
    c.nr2 > 0 && (v[o+c.oR+1:o+c.oR+c.nr2] = pack_vech(Ri))
    v
end

"""
    _spread(g, nrow, ncol, what) -> Matrix{Float64} or nothing

Accept a guess as a full `nrow x ncol` matrix, a length-`nrow` vector held for
every column, or a single number, and check its shape.
"""
function _spread(g, nrow::Int, ncol::Int, what::AbstractString)
    g === nothing && return nothing
    g isa Number && return fill(float(g), nrow, ncol)
    A = collect(float.(g))
    if ndims(A) == 1
        length(A) == nrow || error(
            "$what is a length-$(length(A)) vector; for one value per row it must " *
            "be length $nrow, or pass a $nrow x $ncol matrix.")
        return repeat(A, 1, ncol)
    end
    size(A) == (nrow, ncol) || error(
        "$what is $(size(A)), expected ($nrow, $ncol).  `x_guess`, `P_guess` and " *
        "`S_guess` are NODE-indexed (N columns); only `u_guess` is STAGE-indexed " *
        "(N-1 columns).")
    A
end

# Both discretizations need the same bounds and clamped start. Only the
# reduced nominal engine uses midpoint lifts, at its chosen final time.
function _initial_values(e::Engine, midpoint_tf; x_guess=nothing, u_guess=nothing, tf_guess=nothing,
    P_guess=nothing, S_guess=nothing, Σ_guess=nothing, L_guess=nothing,
    L_lb=nothing, L_ub=nothing)
    prob = e.prob
    d = prob.data
    c = e.code
    nx, nu, np, N, M = e.nx, e.nu, e.npx, d.N, e.M
    hasP, hasW = e.hasP, e.hasW

    scP = scales_P(e)
    scS = scales_S(e)
    # `p0`/`sT` physical here; divided by the scale below.  The initial condition
    # is the engine's current one (`update_boundary!`), not necessarily `d`'s.
    p0 = hasP ? e.p0c .* scP : Float64[]
    covform = _covariance(prob)
    gain_scale = covform ? _gain_column_scales(scS, nx) : nothing
    if !covform && any(!isnothing, (Σ_guess, L_guess, L_lb, L_ub))
        throw(ArgumentError("Σ and L inputs require formulation=:covariance"))
    end
    if covform
        S_guess === nothing || throw(ArgumentError("use Σ_guess for formulation=:covariance"))
        Σ_guess = _spread(Σ_guess, np, N, "Σ_guess")
        for v in (L_lb, L_ub)
            v === nothing || size(v) == (nu, nx) || throw(DimensionMismatch("gain bounds must be nu × nx"))
        end
        L_guess === nothing || size(L_guess) == (nu, nx, M) || throw(DimensionMismatch("L_guess must be nu × nx × (N-1)"))
        all(something(L_lb, -Inf) .<= something(L_ub, Inf)) || throw(ArgumentError("inconsistent gain bounds"))
    end
    stage = hasP ? _stage_code(prob, c.trace_key) : nothing
    sT = hasW && !covform ? pack_vech(_terminal_S(e, stage.weights)) : Float64[]
    # Σ is unboxed: its rows are linear Lyapunov steps with PSD forcing, so Σ is PSD
    # wherever they hold.
    Blb, Bub = _psd_box(nx)
    x_guess = _spread(x_guess, nx, N, "x_guess")
    u_guess = _spread(u_guess, nu, M, "u_guess")
    P_guess = hasP ? _spread(P_guess, np, N, "P_guess") : nothing
    S_guess = hasW && !covform ? _spread(S_guess, np, N, "S_guess") : nothing

    lv = fill(-Inf, e.nvar)
    uv = fill(Inf, e.nvar)
    sv = zeros(e.nvar)
    left = e.x0c
    tf = something(midpoint_tf, d.T)
    if e.oclk != 0 && !isnothing(tf_guess)
        isfinite(tf_guess) || throw(ArgumentError("tf_guess must be finite"))
        tf = clamp(tf_guess, d.Tmin, d.Tmax)
    end
    p = _with_tf(d, params(e), tf)
    for t in 1:M
        o = (t - 1) * e.nnode
        # The terminal box applies to block M (which holds x_N) only.
        xlb = t == M ? d.xf_lb : d.x_lb
        xub = t == M ? d.xf_ub : d.x_ub
        # x and u clamped into their boxes before linearising, so the lifted block
        # matches the values actually stored.
        xs = [min(max(x_guess === nothing ? e.x0c[k] : x_guess[k, t+1], xlb[k]), xub[k])
              for k in 1:nx]
        us = [u_guess === nothing ? _interior(d.u_lb[k], d.u_ub[k]) :
              min(max(u_guess[k, t], d.u_lb[k]), d.u_ub[k]) for k in 1:nu]
        ps = hasP ? [P_guess === nothing ? p0[k] : P_guess[k, t+1] for k in 1:np] : Float64[]
        ss = if covform
            Σ_guess === nothing ? zeros(np) : view(Σ_guess, :, t + 1)
        elseif hasW
            S_guess === nothing ? sT : view(S_guess, :, t)
        end

        for k in 1:nx
            lv[o+c.ox+k] = xlb[k]
            uv[o+c.ox+k] = xub[k]
            sv[o+c.ox+k] = xs[k]
        end
        if hasP
            for k in 1:np
                lv[o+c.oP+k] = Blb[k] / scP[k]
                uv[o+c.oP+k] = Bub[k] / scP[k]
                sv[o+c.oP+k] = ps[k] / scP[k]
            end
        end
        if hasW
            for k in 1:np
                lv[o+c.oS+k] = covform ? -Inf : Blb[k] / scS[k]
                uv[o+c.oS+k] = Bub[k] / scS[k]
                sv[o+c.oS+k] = ss[k] / scS[k]
            end
        end
        for k in 1:nu
            lv[o+c.ou+k] = d.u_lb[k]
            uv[o+c.ou+k] = d.u_ub[k]
            sv[o+c.ou+k] = us[k]
        end
        if covform
            gains = o+c.ou+nu+1:o+c.oxd
            # the gain variables hold -L (the public L has u = ū - L (x̂ - x̄)), so the
            # public bounds [L_lb, L_ub] become [-L_ub, -L_lb]
            L_ub === nothing || (lv[gains] .= vec(.-L_ub .* gain_scale))
            L_lb === nothing || (uv[gains] .= vec(.-L_lb .* gain_scale))
            start = L_guess === nothing ? 0.0 : vec(.-view(L_guess, :, :, t) .* gain_scale)
            sv[gains] .= clamp.(start, view(lv, gains), view(uv, gains))
        end
        if midpoint_tf !== nothing && c.nxd > 0
            _init_lifts!(sv, o, c, prob, (left + xs) / 2, us, (t - 0.5) * tf / M, p, stage)
        else
            _init_lifts!(sv, o, c, prob, xs, us, t * (tf/M), p, stage)
        end
        left = xs
        if c.ntf > 0
            lv[o+c.otf+1] = d.Tmin
            uv[o+c.otf+1] = d.Tmax
            sv[o+c.otf+1] = tf
        end
    end

    # The clock tf_0: same box and start as every per-node copy.
    if e.oclk != 0
        lv[e.oclk+1] = d.Tmin
        uv[e.oclk+1] = d.Tmax
        sv[e.oclk+1] = tf
    end

    # The tail starts consistent with its own row, at the x_N stored in block M,
    # unless the guess carries an N-th column of S.
    if c.tail !== nothing
        xN = left
        ot = M * e.nnode
        sN = S_guess !== nothing ? S_guess[:, N] : pack_vech(_qf_at(prob, xN, tf, p, stage.weights))
        for k in 1:np
            sv[ot+k] = sN[k] / scS[k]
            lv[ot+k] = Blb[k] / scS[k]
            uv[ot+k] = Bub[k] / scS[k]
        end
    end

    (; x0=sv, lvar=lv, uvar=uv)
end
