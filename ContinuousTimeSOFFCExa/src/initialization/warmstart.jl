# =============================================================================
# warmstart.jl --- complete_guess: the second moments that go with a mean guess
# =============================================================================

"""
    complete_guess(prob, x, u; tf=prob.data.T, rtol = 1e-11, maxit = 60, project = false) -> NamedTuple
    complete_guess(prob, u; ...)
    complete_guess(prob, sol; ...)

COMPLETE a partial guess: you supply the mean trajectory, this supplies the
second moments that go with it.

    :sooc    fills P by the Lyapunov step    Pdot = A P + P A' + G G'
    :soffc   fills P by the filter Riccati (with the innovation term -P V P) and
             S by the backward control Riccati; for `formulation = :covariance`,
             also recovers the Riccati gain L and propagates the estimate
             covariance Σ forward
    :det     nothing to complete; the guess comes back untouched

With three arguments `x` and `u` are used as given; with two (controls only) the
state is first rolled forward from `x0` by `_mean_roll`.  `x` and `u` may be
matrices, a single column or a number (see `_spread`). For a free horizon,
pass a finite duration as `tf`. The rollout and moment flows use the same
physical duration, clamped to `[Tmin, Tmax]`.

It integrates the SAME implicit-Euler step the constraints impose, linearised at
the node the flow rows read, so the guess is consistent with them:

    P_{t+1} = P_t     + dt * flowP(A(x_{t+1}, u_t), P_{t+1})     forward
    S_t     = S_{t+1} - dt * flowS(A(x_{t+1}, u_t), S_t)         backward

from S_N = Qpsi(x_N).

A step where Newton stalls falls back to the substepped continuous flow (with a
warning).  `project = true` projects each step onto the PSD cone.

Returns `(x, u, P, S)` for `:det`, `:sooc`, and `:soffc` (`:cost_to_go`), or
`(x, u, P, Σ, L)` for `:soffc` with `formulation = :covariance`; `solve(...; guess = ...)`
takes either directly. Free-horizon guesses also carry `tf`.
"""
function complete_guess(prob::AbstractOptimalControlProblem, x, u; tf=prob.data.T,
    rtol::Float64=1e-11, maxit::Int=60, safety::Float64=0.1, project::Bool=false)
    d = prob.data
    nx, nu, N = d.nx, d.nu, d.N
    M = N - 1
    X = _spread(x, nx, N, "x")
    U = _spread(u, nu, M, "u")
    duration = _initial_time(d, tf)
    clock = _free_time(d) ? (; tf=duration) : (;)
    _hasP(prob) || return (; x=X, u=U, P=zeros(0, 0), S=zeros(0, 0), clock...)
    stage = _stage_code(prob)
    dts = fill(duration / M, M)
    nodes = _covariance(prob) ? Vector{NamedTuple}(undef, M) : nothing
    P, S, fell_back = _complete_moments(prob, X, U, dts, d.params,
        Matrix(float.(d.P0)), duration; rtol, maxit, safety, project, stage, nodes)
    fell_back == 0 || @warn("complete_guess: Newton did not reach its tolerance on " *
                            "$fell_back step(s), which fell back to the " *
                            "substepped flow.  Check the residual at the guess.")
    if _covariance(prob)
        feedback = _feedback_roll(prob, X, U, P, S, dts, d.params; stage, nodes)
        return (; x=X, u=U, P, Σ=feedback.Σ, L=.-feedback.L, clock...)   # public sign: u = ū - L (x̂ - x̄)
    end
    (; x=copy(X), u=copy(U), P, S, clock...)
end

"""
    _complete_moments(prob, X, U, dts, p, P0, tN; rtol, maxit, safety, project)
        -> (P, S, fell_back)

The second moments that satisfy the flow rows at the mean trajectory `(X, U)`:
`P` forward from `P0` by the filter Riccati, `S` backward from `Qf(x_N)` (at time
`tN`) by the control Riccati.  Stage `t` takes the step `dts[t]`, its node at time
`t * dts[t]`, with parameters `p`.  `fell_back` counts the steps where Newton
stalled and the substepped flow was used.  What `complete_guess` and the
structural restoration (restoration.jl) share. When supplied, `nodes` retains
the physical coefficients for feedback and lift recovery on this trajectory.
"""
function _complete_moments(prob::AbstractOptimalControlProblem, X, U, dts, p, P0, tN;
    rtol::Float64=1e-11, maxit::Int=60, safety::Float64=0.1, project::Bool=false,
    lin=nothing, nodes=nothing, regulator=_hasW(prob),
    cross::Bool=regulator && _cross_terms(prob), stage=_stage_code(prob))
    d = prob.data
    nx, np, N = d.nx, _np(d.nx), d.N
    M = N - 1
    hasW = _hasW(prob)

    function _psd(A)
        project || return A
        F = eigen(Symmetric(A))
        F.vectors * Diagonal(max.(F.values, 0.0)) * transpose(F.vectors)
    end

    # One linearisation per stage, at the node the flow rows read.  The stages are
    # independent, so they run on all threads (the problem's functions are pure).
    if lin === nothing
        As, GGs, CWs, BRs, Qv = ntuple(_ -> Vector{Matrix{Float64}}(undef, M), 5)
    else
        (cross || nodes !== nothing) && error("physical stage coefficients required")
        As, GGs, CWs, BRs, Qv = lin.As, lin.GGs, lin.CWs, lin.BRs, lin.Qs
    end
    zz = zeros(nx, nx)
    # With a cross weight, use A − B R⁻¹ Nᵀ and Q − N R⁻¹ Nᵀ in the control Riccati.
    ARs = cross ? Vector{Matrix{Float64}}(undef, M) : As
    lin === nothing && Threads.@threads :dynamic for t in 1:M
        xt, ut = X[:, t+1], U[:, t]
        node = _init_node(prob, xt, ut, t * dts[t],
            _stage_params(prob.data, p, dts[t]), stage)
        nodes === nothing || (nodes[t] = node)
        As[t] = node.A
        GGs[t] = node.G * transpose(node.G)
        CWs[t] = hasW ? transpose(node.C) * node.W * node.C : zz
        if regulator
            Qv[t] = node.Q
            BRs[t] = node.B * node.Ri * transpose(node.B)
            if cross
                Nt = node.N
                if iszero(Nt)
                    ARs[t] = node.A
                else
                    RNt = node.Ri * transpose(Nt)
                    ARs[t] = node.A - node.B * RNt
                    Qv[t] = Qv[t] - Nt * RNt
                end
            end
        end
    end

    # P forward and S backward are independent recurrences: two tasks.
    P = Matrix{Float64}(undef, np, N)
    taskP = Threads.@spawn begin
        # (names of its own: a name shared with the enclosing function would be one
        # captured variable, raced on by the two recurrences)
        nf = 0
        WP = _RicWork(nx)
        Pt = Matrix{Float64}(P0)
        P[:, 1] = pack_vech(Pt)
        for t in 1:M
            A, GGt, CWC, dt = As[t], GGs[t], CWs[t], dts[t]
            if _riccati_step!(WP, Pt, dt, A, CWC, GGt; rtol=rtol, maxit=maxit)
                copyto!(Pt, WP.X)
            else
                Pp = copy(Pt)
                flowP(Z) = A * Z .+ Z * transpose(A) .- Z * CWC * Z .+ GGt
                Pt, _ = _flow_interval(flowP, Z -> 2opnorm(A, 1) +
                                                2opnorm(CWC, 1) * opnorm(Z, 1),
                    Pp, dt; safety=safety)
                nf += 1
            end
            project && (Pt = _psd(Pt))
            P[:, t+1] = pack_vech(Pt)
        end
        nf
    end

    S = Matrix{Float64}(undef, regulator ? np : 0, regulator ? N : 0)
    nfS = 0
    if regulator
        # The terminal weight at the trajectory's own x_N, which is what the tail asks.
        WS = _RicWork(nx)
        St = _qf_at(prob, X[:, N], tN, p, stage.weights)
        S[:, N] = pack_vech(St)
        for t in M:-1:1
            A, BRB, Qm, dt = ARs[t], BRs[t], Qv[t], dts[t]
            # S_t = S_{t+1} + dt*(A'S + S A - S BRB S + Q), coefficients at node t+1
            transpose!(WS.At, A)
            if _riccati_step!(WS, St, dt, WS.At, BRB, Qm; rtol=rtol, maxit=maxit)
                copyto!(St, WS.X)
            else
                Sn = copy(St)
                flowS(Z) = transpose(A) * Z .+ Z * A .- Z * BRB * Z .+ Qm
                St, _ = _flow_interval(flowS, Z -> 2opnorm(A, 1) +
                                                2opnorm(BRB, 1) * opnorm(Z, 1),
                    Sn, dt; safety=safety)
                nfS += 1
            end
            project && (St = _psd(St))
            S[:, t] = pack_vech(St)
        end
    end
    (P, S, fetch(taskP) + nfS)
end

"""
    _mean_roll(prob, U, dt; rtol, maxit, p, x0, midpoint=false) -> (X, nfell)

Roll the mean forward from `x0` under stage controls `U`. The Newton Jacobian
is `I - dt*A` at the right endpoint for implicit Euler or `I - dt*A/2` at
the midpoint for reduced KKT. `dt` is a number or one step per stage.
"""
function _mean_roll(prob, U, dt; rtol::Float64=1e-11, maxit::Int=30,
    p=prob.data.params, x0=prob.data.x0, lift=_lift_code(prob), midpoint=false)
    d = prob.data
    nx, N = d.nx, d.N
    X = Matrix{Float64}(undef, nx, N)
    X[:, 1] = collect(float.(x0))
    nfell = 0
    for t in 1:(N-1)
        h = dt isa Number ? Float64(dt) : Float64(dt[t])
        u, xp = U[:, t], X[:, t]
        z, ok = copy(xp), false
        # Differentiating the midpoint with respect to the right state gives I/2.
        time = midpoint ? (t - 0.5) * h : t * h
        step = midpoint ? h / 2 : h
        for _ in 1:maxit
            x = midpoint ? (xp + z) / 2 : z
            _, xd, A = _lift_mean(prob, x, u, time, _stage_params(d, p, h), lift)
            r = z .- h .* xd .- xp
            if norm(r, Inf) <= rtol * max(1.0, norm(z, Inf))
                ok = true
                break
            end
            z .-= (I - step .* A) \ r
            all(isfinite, z) || break
        end
        ok || (nfell += 1)
        X[:, t+1] = z
    end
    (X, nfell)
end

"""
    complete_guess(prob, u; ...)

CONTROLS ONLY: the state is rolled forward from `x0` under those controls, then
the second moments are filled as above.  The rolled state is not clamped to the
box.

    complete_guess(prob, 5.35)          # every actuator at 5.35
    complete_guess(prob, U)             # U :: nu x (N-1)
"""
function complete_guess(prob::AbstractOptimalControlProblem,
    u::Union{Number,AbstractVecOrMat}; tf=prob.data.T, rtol::Float64=1e-11, maxit::Int=60, kw...)
    d = prob.data
    U = _spread(u, d.nu, d.N - 1, "u")
    tf = _initial_time(d, tf)
    X, nfell = _mean_roll(prob, U, tf / (d.N-1); rtol)
    nfell == 0 || @warn("complete_guess: the state roll-out did not reach its " *
                        "tolerance on $nfell of $(d.N - 1) steps.  Check the " *
                        "residual at the guess.")
    complete_guess(prob, X, U; tf, rtol, maxit, kw...)
end

"From anything carrying `.x` and `.u` — a `Solution`, or a guess NamedTuple."
complete_guess(prob::AbstractOptimalControlProblem, sol; kw...) =
    complete_guess(prob, Array(sol.x), Array(sol.u); tf=hasproperty(sol,:tf) ? sol.tf : prob.data.T, kw...)

# Stage k pairs the right-endpoint P with the left-endpoint Riccati gain.
# Works in the NLP's sign, u = ū + L (x̂ - x̄) (closed loop A + B L): the public gain
# (`Solution.L`, `feedback_gain_cov`, `L_guess`) is its negative.
# lyap(D, V) solves D*Σ + Σ*D' + V = 0.
function _feedback_roll(prob, X, U, P, S, dts, p; L=nothing, nodes=nothing, cross::Bool=_cross_terms(prob),
    propagate_covariance::Bool=true, stage=_stage_code(prob))
    nx, nu, M = prob.data.nx, prob.data.nu, length(dts)
    gain = L === nothing ? zeros(nu, nx, M) : L
    Σ = propagate_covariance ? zeros(_np(nx), M + 1) : zeros(0, 0)
    prev = zeros(nx, nx)
    for k in 1:M
        h = dts[k]
        node = nodes === nothing ? _init_node(prob, X[:, k+1], U[:, k],
            k * h, _stage_params(prob.data, p, h), stage) : nodes[k]
        (; A, B, C, W, Ri) = node
        Lk = view(gain, :, :, k)
        if L === nothing
            # the Riccati gain -R^-1 (B'S + N'), N the cross weight
            Lk .= -Ri * B' * unpack_P(S[:, k], nx)
            if cross
                iszero(node.N) || (Lk .-= Ri * transpose(node.N))
            end
        end
        if propagate_covariance
            PCt = unpack_P(P[:, k+1], nx) * C'
            drift = h * (A + B * Lk) - 0.5I
            prev = lyap(drift, prev + h * PCt * W * PCt')
            Σ[:, k+1] = pack_vech(prev)
        end
    end
    (; Σ, L=gain)
end

"The former name of `complete_guess`, kept working."
const lqg_guess = complete_guess

"""
    _guess_from(engine, sol) -> NamedTuple

A `Solution` (or `(x=..., u=...[, P=..., S=...])`) as the four guess keywords,
with the node/stage indexing handled.  A different horizon or `nu` is an error;
`P`/`S` the target does not carry, or of the wrong shape, are skipped.
"""
function _guess_from(e::Engine, g; tf_guess=nothing)
    N = e.M + 1
    size(g.x) == (e.nx, N) || error(
        "guess has nx=$(size(g.x, 1)), N=$(size(g.x, 2)); this problem has " *
        "nx=$(e.nx), N=$N.  Re-solve the source problem at the same horizon.")
    nt = (x_guess=g.x,)
    if hasproperty(g, :u)
        size(g.u) == (e.nu, e.M) || error(
            "guess has u of size $(size(g.u)); this problem expects " *
            "($(e.nu), $(e.M)) (nu x (N-1), STAGE-indexed).")
        nt = merge(nt, (u_guess=g.u,))
    end
    e.hasP && hasproperty(g, :P) && size(g.P) == (e.npx, N) &&
        (nt = merge(nt, (P_guess=g.P,)))
    if _covariance(e.prob)
        if hasproperty(g, :Σ) && !isempty(g.Σ)
            nt = merge(nt, (Σ_guess=g.Σ,))
            return hasproperty(g, :L) ? merge(nt, (L_guess=g.L,)) : nt
        elseif hasproperty(g, :L) && !isempty(g.L)
            return merge(nt, (L_guess=g.L,))
        elseif hasproperty(g, :S) && !isempty(g.S) && hasproperty(g, :P) && !isempty(g.P)
            isnothing(tf_guess) && hasproperty(g, :tf) && (tf_guess = g.tf)
            h = _initial_time(e.prob.data, tf_guess) / e.M
            p = g isa Solution ? g.params : params(e)
            f = _feedback_roll(e.prob, g.x, g.u, g.P, g.S, fill(h, e.M), p;
                stage=_stage_code(e.prob, e.code.trace_key))
            return merge(nt, (Σ_guess=f.Σ, L_guess=.-f.L))   # public sign
        end
        return nt
    end
    e.hasW && hasproperty(g, :S) && size(g.S) == (e.npx, N) &&
        (nt = merge(nt, (S_guess=g.S,)))
    nt
end
