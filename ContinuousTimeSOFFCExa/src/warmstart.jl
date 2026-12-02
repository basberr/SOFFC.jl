# =============================================================================
# warmstart.jl --- complete_guess: the second moments that go with a mean guess
# =============================================================================

# Integrate dX/dt = F(X) over one interval of length `dt`, substepping by a bound
# on the local rate.  Riccati flows are stiff: explicit Euler at the collocation
# step and a fixed-point sweep on the implicit step both diverge.
function _flow_interval(F, rate, X0, dt::Float64; safety::Float64=0.1,
    maxsteps::Int=20_000)
    X, s, k = X0, 0.0, 0
    while s < dt && k < maxsteps
        ds = min(dt - s, safety / max(rate(X), 1e-12))
        Xn = X .+ ds .* F(X)
        X = (Xn .+ transpose(Xn)) ./ 2
        all(isfinite, X) || return (X, false)
        s += ds
        k += 1
    end
    (X, s >= dt)
end

"""
    _newton_riccati(res, jhat, X0; rtol, maxit) -> (X, converged)

Solve ONE implicit collocation step of a matrix Riccati flow, `X = Xref +- dt *
flow(X)`, by Newton.  The correction solves the Sylvester equation
`L D + D L' = -res`, `L = I/2 - Ahat`, with `Ahat = jhat(X)` the step's
closed-loop matrix; a backtracking line search on `norm(res)` keeps it stable.
"""
function _newton_riccati(res, jhat, X0; rtol::Float64=1e-11, maxit::Int=60)
    X = X0
    tol = rtol * max(1.0, norm(X0))
    nR = norm(res(X))
    for _ in 1:maxit
        nR <= tol && return (X, true)
        L = Matrix(0.5I, size(X)) .- jhat(X)
        D = try
            sylvester(L, Matrix(transpose(L)), res(X))
        catch
            return (X, false)
        end
        all(isfinite, D) || return (X, false)
        alpha, moved = 1.0, false
        for _ in 1:25
            Xn = X .+ alpha .* D
            Xn = (Xn .+ transpose(Xn)) ./ 2
            nn = norm(res(Xn))
            if isfinite(nn) && nn < nR
                X, nR, moved = Xn, nn, true
                break
            end
            alpha /= 2
        end
        moved || break
    end
    (X, nR <= tol)
end

# Steps on a kept form after the tolerance is met (see `_riccati_step!`): each one takes
# the P/S rows' residual down by about two orders, and two leave it below Newton's.
const _RIC_POLISH = 2
# Work space of `_riccati_step!`: one per recurrence (P, S), n x n each, and the real
# Schur form of the last `L` that was decomposed (`form`: there is one), kept from one
# step to the next within a stage.
struct _RicWork
    X::Matrix{Float64}; Xn::Matrix{Float64}; R::Matrix{Float64}; L::Matrix{Float64}
    D::Matrix{Float64}; t1::Matrix{Float64}; t2::Matrix{Float64}; At::Matrix{Float64}
    T::Matrix{Float64}; Tt::Matrix{Float64}; Q::Matrix{Float64}
    Mi::Vector{Float64}; st::Vector{Int}; sz::Vector{Int}
    sw::_SchurWork
    form::Base.RefValue{Bool}
    nschur::Base.RefValue{Int}            # Schur forms computed (diagnostics)
end
_RicWork(n::Int) = _RicWork((zeros(n, n) for _ in 1:11)..., zeros(2n * (n + 2)), zeros(Int, n),
    zeros(Int, n), _SchurWork(n), Ref(false), Ref(0))

# R = Z - Xref - dt * (A Z + Z A' - Z Mq Z + Cst); returns norm(R).
function _ric_res!(W::_RicWork, Z, Xref, dt, A, Mq, Cst)
    R, t1, t2 = W.R, W.t1, W.t2
    mul!(t1, A, Z)
    mul!(t2, Z, transpose(A))
    @inbounds @simd for i in eachindex(R); R[i] = t1[i] + t2[i] + Cst[i]; end
    mul!(t1, Z, Mq)
    mul!(t2, t1, Z)
    @inbounds @simd for i in eachindex(R); R[i] = Z[i] - Xref[i] - dt * (R[i] - t2[i]); end
    norm(R)
end

# The Schur form of L = I/2 - dt (A - X Mq) into the work space; false if it fails.
function _ric_form!(W::_RicWork, X, dt, A, Mq)
    L, T, Tt, Q = W.L, W.T, W.Tt, W.Q
    n = size(X, 1)
    mul!(L, X, Mq)
    @inbounds for j in 1:n, i in 1:n
        L[i, j] = (i == j ? 0.5 : 0.0) - dt * (A[i, j] - L[i, j])
    end
    W.form[] = false
    _schur!(W.sw, L) || return false
    copyto!(T, L)
    transpose!(Tt, L)
    copyto!(Q, W.sw.vs)
    _small_invs!(W.Mi, T, false, W.st, W.sz) || return false
    W.nschur[] += 1
    W.form[] = true
end

# D solves L D + D L' + R = 0 for the L of the kept Schur form (R symmetric).
function _ric_dir!(W::_RicWork)
    D, t1, T, Q = W.D, W.t1, W.T, W.Q
    mul!(t1, transpose(Q), W.R)
    mul!(D, t1, Q)
    n = size(D, 1)
    @inbounds for j in 1:n, i in j:n          # -Q'RQ, symmetric to the last bit
        m = -(D[i, j] + D[j, i]) / 2
        D[i, j] = m; D[j, i] = m
    end
    _lyap_tri!(D, T, W.Tt, W.Mi, false, W.st, W.sz)      # T Y + Y T' = -Q'RQ
    mul!(t1, Q, D)
    mul!(D, t1, transpose(Q))
    all(isfinite, D)
end

# Xn = sym(X + alpha D); its residual in W.R; returns the norm.
function _ric_try!(W::_RicWork, alpha, Xref, dt, A, Mq, Cst)
    X, Xn, D = W.X, W.Xn, W.D
    n = size(X, 1)
    @inbounds @simd for i in eachindex(Xn); Xn[i] = X[i] + alpha * D[i]; end
    @inbounds for j in 1:n, i in 1:j-1
        m = (Xn[i, j] + Xn[j, i]) / 2
        Xn[i, j] = m; Xn[j, i] = m
    end
    _ric_res!(W, Xn, Xref, dt, A, Mq, Cst)
end

"""
    _riccati_step!(W, Xref, dt, A, Mq, Cst; rtol, maxit) -> converged

`_newton_riccati` for the flow `Z -> A Z + Z A' - Z Mq Z + Cst`, in place: the step
`X = Xref + dt * flow(X)` from `X = Xref`, result in `W.X`.  Newton on the residual:
the correction solves the Sylvester equation `L D + D L' + res = 0`, `L = I/2 -
dt (A - X Mq)`, on the real Schur form of `L`.

The Schur form dominates a step's cost (the triangular solve on it is also O(n^3),
with a much smaller constant).  The first step of a stage is Newton's, on
the form of `L(Xref)`, with its backtracking; the following ones keep that form (a
chord iteration) as long as a full step with it halves the residual, and decompose `L`
afresh otherwise.  The form is NOT kept from one stage to the next: the implicit step
has several roots, and on a stiff step a first step on the previous stage's form can
land on another one.  If the kept-form iteration gives up, Newton with a form per
iteration and LAPACK's scaled triangular solve runs from the start.
"""
function _riccati_step!(W::_RicWork, Xref, dt::Float64, A, Mq, Cst; rtol::Float64=1e-11, maxit::Int=60)
    _riccati_kept!(W, Xref, dt, A, Mq, Cst; rtol=rtol, maxit=maxit) && return true
    W.form[] = false
    _riccati_newton!(W, Xref, dt, A, Mq, Cst; rtol=rtol, maxit=maxit)
end

function _riccati_kept!(W::_RicWork, Xref, dt::Float64, A, Mq, Cst; rtol::Float64=1e-11, maxit::Int=60)
    X, Xn = W.X, W.Xn
    copyto!(X, Xref)
    tol = rtol * max(1.0, norm(Xref))
    nR = _ric_res!(W, X, Xref, dt, A, Mq, Cst)
    # every stage starts with its own form: Newton's first step from Xref is what
    # picks the root next to it (see `_riccati_step!`)
    fresh = true
    it = 0
    while it < maxit
        if nR <= tol
            # steps on a kept form stop just under the tolerance, where Newton's last one
            # lands far below it: a few more, as long as each halves the residual
            if !fresh && W.form[]
                for _ in 1:_RIC_POLISH
                    _ric_dir!(W) || break
                    nn = _ric_try!(W, 1.0, Xref, dt, A, Mq, Cst)
                    (isfinite(nn) && nn <= 0.5 * nR) || break
                    copyto!(X, Xn)
                    nR = nn
                end
            end
            return true
        end
        if fresh
            _ric_form!(W, X, dt, A, Mq) || return false
        end
        if !_ric_dir!(W)
            fresh && return false
            fresh = true                          # a stale form gone bad: decompose
            continue
        end
        it += 1
        if !fresh
            # a kept form: the full step, if it halves the residual
            nn = _ric_try!(W, 1.0, Xref, dt, A, Mq, Cst)
            if isfinite(nn) && nn <= 0.5 * nR
                copyto!(X, Xn)
                nn > 0.05 * nR && (fresh = true)  # slow: Newton's own form next
                nR = nn
            else
                _ric_res!(W, X, Xref, dt, A, Mq, Cst)
                fresh = true
            end
            continue
        end
        # Newton's step, backtracking on the residual
        alpha, moved = 1.0, false
        for _ in 1:25
            nn = _ric_try!(W, alpha, Xref, dt, A, Mq, Cst)
            if isfinite(nn) && nn < nR
                copyto!(X, Xn)
                nR, moved = nn, true
                break
            end
            alpha /= 2
        end
        if !moved
            _ric_res!(W, X, Xref, dt, A, Mq, Cst)
            break
        end
        fresh = false
    end
    nR <= tol
end

# Newton on one implicit Riccati step with a Schur form per iteration and LAPACK's
# triangular Sylvester solve: `_newton_riccati` in place.  What `_riccati_step!` falls
# back to.
function _riccati_newton!(W::_RicWork, Xref, dt::Float64, A, Mq, Cst; rtol::Float64=1e-11, maxit::Int=60)
    X, Xn, R, L, D, t1 = W.X, W.Xn, W.R, W.L, W.D, W.t1
    n = size(X, 1)
    copyto!(X, Xref)
    tol = rtol * max(1.0, norm(Xref))
    nR = _ric_res!(W, X, Xref, dt, A, Mq, Cst)
    for _ in 1:maxit
        nR <= tol && return true
        mul!(L, X, Mq)                                # L = I/2 - dt (A - X Mq)
        @inbounds for j in 1:n, i in 1:n
            L[i, j] = (i == j ? 0.5 : 0.0) - dt * (A[i, j] - L[i, j])
        end
        ok = try
            _schur!(W.sw, L) || error("no Schur form")        # L = Q T Q', T in L
            T, Q = L, W.sw.vs
            mul!(t1, transpose(Q), R)
            mul!(D, t1, Q)
            @inbounds @simd for i in eachindex(D); D[i] = -D[i]; end
            _, scale = LAPACK.trsyl!('N', 'T', T, T, D)       # T Y + Y T' = scale * D
            mul!(t1, Q, D)
            mul!(D, t1, transpose(Q))
            rmul!(D, inv(scale))
            true
        catch err
            err isa InterruptException && rethrow()
            false
        end
        (ok && all(isfinite, D)) || return false
        alpha, moved = 1.0, false
        for _ in 1:25
            @inbounds @simd for i in eachindex(Xn); Xn[i] = X[i] + alpha * D[i]; end
            @inbounds for j in 1:n, i in 1:j-1
                m = (Xn[i, j] + Xn[j, i]) / 2
                Xn[i, j] = m; Xn[j, i] = m
            end
            # the residual of Xn lands in W.R; on a rejected trial it is recomputed below
            nn = _ric_res!(W, Xn, Xref, dt, A, Mq, Cst)
            if isfinite(nn) && nn < nR
                copyto!(X, Xn)
                nR, moved = nn, true
                break
            end
            alpha /= 2
        end
        if !moved
            _ric_res!(W, X, Xref, dt, A, Mq, Cst)
            break
        end
    end
    nR <= tol
end

"""
    complete_guess(prob, x, u; rtol = 1e-11, maxit = 60, project = false) -> NamedTuple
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
matrices, a single column or a number (see `_spread`).

It integrates the SAME implicit-Euler step the constraints impose, linearised at
the node the flow rows read, so the guess is consistent with them:

    P_{t+1} = P_t     + dt * flowP(A(x_{t+1}, u_t), P_{t+1})     forward
    S_t     = S_{t+1} - dt * flowS(A(x_{t+1}, u_t), S_t)         backward

from S_N = Qpsi(x_N).

A step where Newton stalls falls back to the substepped continuous flow (with a
warning).  `project = true` projects each step onto the PSD cone.

Returns `(x, u, P, S)` for `:det`, `:sooc`, and `:soffc` (`:cost_to_go`), or
`(x, u, P, Σ, L)` for `:soffc` with `formulation = :covariance`; `solve(...; guess = ...)`
takes either directly.
"""
function complete_guess(prob::AbstractOptimalControlProblem, x, u;
    rtol::Float64=1e-11, maxit::Int=60, safety::Float64=0.1, project::Bool=false)
    d = prob.data
    nx, nu, N = d.nx, d.nu, d.N
    M = N - 1
    X = _spread(x, nx, N, "x")
    U = _spread(u, nu, M, "u")
    _hasP(prob) || return (x=X, u=U, P=zeros(0, 0), S=zeros(0, 0))
    P, S, fell_back = _complete_moments(prob, X, U, fill(nominal_step(d), M), d.params,
        Matrix(float.(d.P0)), d.T; rtol=rtol, maxit=maxit, safety=safety, project=project)
    fell_back == 0 || @warn("complete_guess: Newton did not reach its tolerance on " *
                            "$fell_back step(s), which fell back to the " *
                            "substepped flow.  Check the residual at the guess.")
    if _covariance(prob)
        feedback = _feedback_roll(prob, X, U, P, S, fill(nominal_step(d), M), d.params)
        return (; x=X, u=U, P, Σ=feedback.Σ, L=.-feedback.L)   # public sign: u = ū - L (x̂ - x̄)
    end
    (x=copy(X), u=copy(U), P=P, S=S)
end

"""
    _complete_moments(prob, X, U, dts, p, P0, tN; rtol, maxit, safety, project)
        -> (P, S, fell_back)

The second moments that satisfy the flow rows at the mean trajectory `(X, U)`:
`P` forward from `P0` by the filter Riccati, `S` backward from `Qf(x_N)` (at time
`tN`) by the control Riccati.  Stage `t` takes the step `dts[t]`, its node at time
`t * dts[t]`, with parameters `p`.  `fell_back` counts the steps where Newton
stalled and the substepped flow was used.  What `complete_guess` and the
structural restoration (restoration.jl) share.
"""
function _complete_moments(prob::AbstractOptimalControlProblem, X, U, dts, p, P0, tN;
    rtol::Float64=1e-11, maxit::Int=60, safety::Float64=0.1, project::Bool=false,
    Qs::Union{Nothing,Vector{Matrix{Float64}}}=nothing, lin=nothing, regulator=_hasW(prob),
    cross::Bool=regulator)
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
    As = Vector{Matrix{Float64}}(undef, M)
    GGs = Vector{Matrix{Float64}}(undef, M)
    CWs = Vector{Matrix{Float64}}(undef, M)
    BRs = Vector{Matrix{Float64}}(undef, M)
    # `Qs` given: the state weights already known (`_stage_Q`, from the generated code)
    Qgiven = Qs !== nothing
    Qv = Qgiven ? Qs : Vector{Matrix{Float64}}(undef, M)
    zz = zeros(nx, nx)
    # `lin` given: the whole linearisation already known (`_stage_lin`)
    if lin !== nothing
        As, GGs, CWs, BRs = lin.As, lin.GGs, lin.CWs, lin.BRs
        regulator && (Qv = lin.Qs)
    end
    # With a cross weight N the control Riccati is the plain one in A - B R^-1 N' and
    # Q - N R^-1 N' (`cross`: look for N; where it is zero, A and Q are kept as they are).
    cross && (lin !== nothing || Qgiven) &&
        error("_complete_moments: a cross weight needs the native linearisation and Q from `l`")
    ARs = cross ? Vector{Matrix{Float64}}(undef, M) : As
    lin === nothing && Threads.@threads :dynamic for t in 1:M
        xt, ut = X[:, t+1], U[:, t]
        _, A, B, Gm, C0, W0, R0 = _init_node(prob, xt, ut, t * dts[t], _stage_params(prob.data, p, dts[t]))
        As[t] = A
        GGs[t] = Gm * transpose(Gm)
        CWs[t] = hasW ? transpose(C0) * W0 * C0 : zz
        if regulator
            Qgiven || (Qv[t] = _weight_Q(prob, xt, ut, t * dts[t], _stage_params(prob.data, p, dts[t])))
            BRs[t] = B * R0 * transpose(B)
            if cross
                Nt = _weight_N(prob, xt, ut, t * dts[t], _stage_params(prob.data, p, dts[t]))
                if iszero(Nt)
                    ARs[t] = A
                else
                    RNt = R0 * transpose(Nt)
                    ARs[t] = A - B * RNt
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
        St = Matrix{Float64}(_qf_at(prob, X[:, N], tN, p))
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
    _mean_roll(prob, U, dt; rtol, maxit, p, x0) -> (X, nfell)

Roll the mean state forward from `x0` under `U` with the same implicit step the
mean rows impose, `x_{t+1} - dt*f(x_{t+1}, u_t) - x_t = 0`, one small Newton
solve (Jacobian `I - dt*A`) per step.  `dt` is a number, or one step per stage.
"""
function _mean_roll(prob, U, dt; rtol::Float64=1e-11, maxit::Int=30,
    p=prob.data.params, x0=prob.data.x0)
    d = prob.data
    nx, N = d.nx, d.N
    X = Matrix{Float64}(undef, nx, N)
    X[:, 1] = collect(float.(x0))
    nfell = 0
    for t in 1:(N-1)
        h = dt isa Number ? Float64(dt) : Float64(dt[t])
        u, xp = U[:, t], X[:, t]
        z, ok = copy(xp), false
        for _ in 1:maxit
            _, xd, A = _lift_mean(prob, z, u, t * h, _stage_params(d, p, h))
            r = z .- h .* xd .- xp
            if norm(r, Inf) <= rtol * max(1.0, norm(z, Inf))
                ok = true
                break
            end
            z .-= (I - h .* A) \ r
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
    u::Union{Number,AbstractVecOrMat}; rtol::Float64=1e-11, maxit::Int=60, kw...)
    d = prob.data
    U = _spread(u, d.nu, d.N - 1, "u")
    X, nfell = _mean_roll(prob, U, nominal_step(d); rtol=rtol)
    nfell == 0 || @warn("complete_guess: the state roll-out did not reach its " *
                        "tolerance on $nfell of $(d.N - 1) steps.  Check the " *
                        "residual at the guess.")
    complete_guess(prob, X, U; rtol=rtol, maxit=maxit, kw...)
end

"From anything carrying `.x` and `.u` — a `Solution`, or a guess NamedTuple."
complete_guess(prob::AbstractOptimalControlProblem, sol; kw...) =
    complete_guess(prob, Array(sol.x), Array(sol.u); kw...)

# Stage k pairs the right-endpoint P with the left-endpoint Riccati gain.
# Works in the NLP's sign, u = ū + L (x̂ - x̄) (closed loop A + B L): the public gain
# (`Solution.L`, `feedback_gain_cov`, `L_guess`) is its negative.
# lyap(D, V) solves D*Σ + Σ*D' + V = 0.
function _feedback_roll(prob, X, U, P, S, dts, p; L=nothing, cross::Bool=true)
    nx, nu, M = prob.data.nx, prob.data.nu, length(dts)
    gain = L === nothing ? zeros(nu, nx, M) : L
    Σ = zeros(_np(nx), M + 1)
    prev = zeros(nx, nx)
    for k in 1:M
        h = dts[k]
        _, A, B, _, C, W, Ri = _init_node(prob, X[:, k+1], U[:, k],
            k * h, _stage_params(prob.data, p, h))
        Lk = view(gain, :, :, k)
        if L === nothing
            # the Riccati gain -R^-1 (B'S + N'), N the cross weight
            Lk .= -Ri * B' * unpack_P(S[:, k], nx)
            if cross
                Nk = _weight_N(prob, X[:, k+1], U[:, k], k * h, _stage_params(prob.data, p, h))
                iszero(Nk) || (Lk .-= Ri * transpose(Nk))
            end
        end
        PCt = unpack_P(P[:, k+1], nx) * C'
        drift = h * (A + B * Lk) - 0.5I
        prev = lyap(drift, prev + h * PCt * W * PCt')
        Σ[:, k+1] = pack_vech(prev)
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
function _guess_from(e::Engine, g)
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
            h = g isa Solution ? g.tf / e.M : nominal_step(e.prob.data)
            p = g isa Solution ? g.params : params(e)
            f = _feedback_roll(e.prob, g.x, g.u, g.P, g.S, fill(h, e.M), p)
            return merge(nt, (Σ_guess=f.Σ, L_guess=.-f.L))   # public sign
        end
        return nt
    end
    e.hasW && hasproperty(g, :S) && size(g.S) == (e.npx, N) &&
        (nt = merge(nt, (S_guess=g.S,)))
    nt
end
