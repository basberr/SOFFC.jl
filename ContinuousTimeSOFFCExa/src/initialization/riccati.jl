# Solve implicit Riccati steps for the initial guess with damped Newton iterations
# and Lyapunov solves.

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

# Steps on a kept form after the tolerance is met (see `_riccati_step!`): each one takes
# the P/S rows' residual down by about two orders, and two leave it below Newton's.
const _RIC_POLISH = 2
# Each recurrence keeps its own Schur factors within a stage.
struct _RicWork
    X::Matrix{Float64}; Xn::Matrix{Float64}; R::Matrix{Float64}; L::Matrix{Float64}
    D::Matrix{Float64}; t1::Matrix{Float64}; t2::Matrix{Float64}; At::Matrix{Float64}
    T::Matrix{Float64}; Tt::Matrix{Float64}; Q::Matrix{Float64}
    Mi::Vector{Float64}; st::Vector{Int}; sz::Vector{Int}
    sw::_SchurWork
end
_RicWork(n::Int) = _RicWork((zeros(n, n) for _ in 1:11)..., zeros(2n * (n + 2)), zeros(Int, n),
    zeros(Int, n), _SchurWork(n))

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

# L = I/2 - dt (A - X Mq) is overwritten with its real Schur form.
function _ric_schur!(W::_RicWork, X, dt, A, Mq)
    L = W.L
    n = size(X, 1)
    mul!(L, X, Mq)
    @inbounds for j in 1:n, i in 1:n
        L[i, j] = (i == j ? 0.5 : 0.0) - dt * (A[i, j] - L[i, j])
    end
    _schur!(W.sw, L)
end

function _ric_form!(W::_RicWork, X, dt, A, Mq)
    _ric_schur!(W, X, dt, A, Mq) || return false
    L, T, Tt, Q = W.L, W.T, W.Tt, W.Q
    copyto!(T, L)
    transpose!(Tt, L)
    copyto!(Q, W.sw.vs)
    _small_invs!(W.Mi, T, false, W.st, W.sz)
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

function _ric_backtrack!(W::_RicWork, nR, Xref, dt, A, Mq, Cst)
    alpha = 1.0
    for _ in 1:25
        nn = _ric_try!(W, alpha, Xref, dt, A, Mq, Cst)
        if isfinite(nn) && nn < nR
            copyto!(W.X, W.Xn)
            return nn
        end
        alpha /= 2
    end
    # Rejected trials overwrite W.R. Restore the residual at the current X.
    _ric_res!(W, W.X, Xref, dt, A, Mq, Cst)
    nothing
end

"""
    _riccati_step!(W, Xref, dt, A, Mq, Cst; rtol, maxit) -> converged

Newton for the flow `Z -> A Z + Z A' - Z Mq Z + Cst`, in place: the step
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
    _riccati_newton!(W, Xref, dt, A, Mq, Cst; rtol=rtol, maxit=maxit)
end

function _riccati_kept!(W::_RicWork, Xref, dt::Float64, A, Mq, Cst; rtol::Float64=1e-11, maxit::Int=60)
    X, Xn = W.X, W.Xn
    copyto!(X, Xref)
    tol = rtol * max(1.0, norm(Xref))
    nR = _ric_res!(W, X, Xref, dt, A, Mq, Cst)
    fresh = true
    it = 0
    while it < maxit
        if nR <= tol
            # steps on a kept form stop just under the tolerance, where Newton's last one
            # lands far below it: a few more, as long as each halves the residual
            if !fresh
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
        nn = _ric_backtrack!(W, nR, Xref, dt, A, Mq, Cst)
        isnothing(nn) && break
        nR = nn
        fresh = false
    end
    nR <= tol
end

# Newton on one implicit Riccati step with a Schur form per iteration and LAPACK's
# triangular Sylvester solve for the Newton correction.  What `_riccati_step!` falls
# back to.
function _riccati_newton!(W::_RicWork, Xref, dt::Float64, A, Mq, Cst; rtol::Float64=1e-11, maxit::Int=60)
    X, R, L, D, t1 = W.X, W.R, W.L, W.D, W.t1
    copyto!(X, Xref)
    tol = rtol * max(1.0, norm(Xref))
    nR = _ric_res!(W, X, Xref, dt, A, Mq, Cst)
    for _ in 1:maxit
        nR <= tol && return true
        ok = try
            _ric_schur!(W, X, dt, A, Mq) || return false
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
        nn = _ric_backtrack!(W, nR, Xref, dt, A, Mq, Cst)
        isnothing(nn) && break
        nR = nn
    end
    nR <= tol
end
