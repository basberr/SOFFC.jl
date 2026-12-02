# =============================================================================
# solution.jl --- what comes back: Solution, the accessors, the PSD report
# =============================================================================

"""
    Solution

What `solve` returns, already un-flattened out of the node blocks:

    x   nx x N          states, NODE-indexed; column 1 is `x0`
    u   nu x (N-1)      controls, STAGE-indexed: column t is the control at node t+1
    P   np x N          packed covariance (estimation error for SOFFC), initially P0
    S   np x N          vech of the cost-to-go, NODE-indexed (S_t ~ S(t_t), O(h));
                        column N is the terminal weight
    Σ   np x N      packed estimate covariance for formulation=:covariance
    L   nu x nx x (N-1) feedback gains for formulation=:covariance

`P` and `S` are empty (0 x 0) for the kinds that do not carry them. `tf` is the
horizon flown (solved for when free). `sol.stats` holds the raw MadNLP result and
its multipliers. For first-order covariance solves, the returned policy and
moments can include the initial-gain correction described in `solve`.
`sol.params` holds the declared parameter values at solve time.
"""
struct Solution{E}
    engine::E
    x::Matrix{Float64}
    u::Matrix{Float64}
    P::Matrix{Float64}
    S::Matrix{Float64}
    tf::Float64
    objective::Float64
    status::Symbol
    iter::Int
    time::Float64
    stats::Any
    params::NamedTuple
    Σ::Matrix{Float64}
    L::Array{Float64,3}
end

function Solution{E}(e::E, x, u, P, S, tf, objective, status, iter, time, stats, p;
    primal=nothing) where E
    Σ, L = zeros(0, 0), zeros(0, 0, 0)
    if _covariance(e.prob)
        v = Array(primal === nothing ? stats.solution : primal)
        Σ = zeros(e.npx, e.M+1)
        L = zeros(e.nu, e.nx, e.M)
        sc = scales_S(e)
        gain_scale = _gain_column_scales(sc, e.nx)
        for k in 1:e.M
            o = (k-1)*e.nnode
            Σ[:, k+1] .= sc .* view(v, o+e.code.oS+1:o+e.code.oS+e.npx)
            # the NLP's gain variables hold -L (closed loop A + B (-L)); `L` is the public sign
            L[:, :, k] .= .-reshape(view(v, o+e.code.ou+e.nu+1:o+e.code.oxd), e.nu, e.nx) ./ gain_scale
        end
    end
    Solution{E}(e, x, u, P, S, tf, objective, status, iter, time, stats, p, Σ, L)
end

Solution(e::Engine, x, u, P, S, tf, objective, status, iter, time, stats, p::NamedTuple) =
    Solution{typeof(e)}(e, x, u, P, S, tf, objective, status, iter, time, stats, p)

# The original constructor snapshots the engine just as solve does.
Solution{E}(e::E, x, u, P, S, tf, objective, status, iter, time, stats) where E =
    Solution{E}(e, x, u, P, S, tf, objective, status, iter, time, stats, params(e))
Solution(e::Engine, x, u, P, S, tf, objective, status, iter, time, stats) =
    Solution{typeof(e)}(e, x, u, P, S, tf, objective, status, iter, time, stats)

Base.show(io::IO, s::Solution) = print(io,
    "Solution(:", kind_of(s.engine.prob), " N=", size(s.x, 2),
    " obj=", round(s.objective, sigdigits=8),
    s.engine.oclk == 0 ? "" : " tf=" * string(round(s.tf, sigdigits=6)),
    " ", s.status,
    " iter=", s.iter, " ", round(s.time, digits=3), "s)")

"""
    feedback_gain_cov(sol) -> (L, Σ)

The feedback gains `L`, `nu x nx x (N-1)` (stage k: `u = ū - L[:, :, k] (x̂ - x̄)`),
and `Σ`, the covariance of the state ESTIMATE x̂ about the mean, packed (`vech`) at
the N nodes (column 1 is zero).  Σ is not the state covariance: that is P + Σ, with
P (`psdstates_cov`) the estimation-error covariance.

`formulation = :covariance`: the solved gains and Σ.  `:cost_to_go`: reconstructed,
the Riccati gain `R^-1 (B' S + N')` per stage and Σ propagated forward by implicit Euler
on the solution's grid (the same O(h) pairing as the discretisation).
"""
function feedback_gain_cov(s::Solution)
    prob = s.engine.prob
    prob isa SOFFCProblem || throw(ArgumentError("feedback_gain_cov requires a SOFFC solution"))
    _covariance(prob) && return (L=s.L, Σ=s.Σ)
    M = size(s.u, 2)
    f = _feedback_roll(prob, s.x, s.u, s.P, s.S, fill(s.tf/M, M), s.params)
    (L=.-f.L, Σ=f.Σ)   # _feedback_roll works in the NLP's sign (+L)
end

"""
    policy_cost(prob, sol; engine = Engine(prob)) -> (objective, ok, why)

The expected cost of `sol`'s policy under `prob`'s noise model.  The policy is the
mean (x̄, ū) and the feedback gains L of `sol` (`feedback_gain_cov`, so a
`:cost_to_go` solution works too).  Its second moments P, Σ (and W) are re-solved
from `prob`'s rows with x̄, ū and L held fixed, and the objective is evaluated
there.  Nothing is optimised.

The intended use is pricing a `noise_order = 0` policy under `noise_order = 1`: the
noise-0 objective evaluates the noise along the mean, so it leaves out the noise the
feedback itself injects, and it is not comparable with a noise-1 objective;
`policy_cost` is.  `prob` must have `formulation = :covariance` (the formulation that
carries gains), the same grid, and the same horizon.

`ok = false` (objective `NaN`) when the policy has no valid moments under `prob`:
`why = :domain` (some stage's closed loop h (A - B L) has an eigenvalue with real part
≥ 1/2), `:moments` (the moment Newton did not converge), or `:psd` (the moments are
not PSD, or the closed loop left the domain).  With multiplicative noise this
happens when the gains are too large for the noise they inject.  On a device backend
the PSD and domain checks are skipped.
"""
function policy_cost(prob::SOFFCProblem, sol::Solution; engine::Union{Nothing,Engine}=nothing)
    _covariance(prob) || throw(ArgumentError(
        "policy_cost needs formulation = :covariance (the formulation that carries gains)"))
    e = something(engine, Engine(prob))
    model = try
        build_model(e; _guess_from(e, sol)...)
    catch err
        err isa ArgumentError && occursin("closed-loop domain", err.msg) || rethrow()
        return (objective=NaN, ok=false, why=:domain)
    end
    v = Vector{Float64}(model.meta.x0)
    w = try
        first(_project_flows(e, v; roll=false))
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
    w === nothing && return (objective=NaN, ok=false, why=:moments)
    inside = _closed_loop_domain(e)
    inside === nothing || inside(w) || return (objective=NaN, ok=false, why=:psd)
    (objective=obj_val(w, e), ok=true, why=:ok)
end

"The mean state trajectory, `nx x N`, node-indexed; column 1 is `x0`."
states(s::Solution) = s.x

"The control trajectory, `nu x (N-1)`, stage-indexed: column `t` acts at node `t+1`."
controls(s::Solution) = s.u

"""
    final_time(sol) -> Float64

The horizon the trajectory covers: the given one when fixed, the solved one when
free.
"""
final_time(s::Solution) = s.tf

"The node times, `0` to `final_time(sol)` -- what a plot wants."
times(s::Solution) = range(0.0, s.tf; length=size(s.x, 2))

"""
    psdstates_cov(sol) -> np x N
    psdstates_cov(sol, t) -> nx x nx

The propagated covariance: `vech(P)` per node, or the unpacked matrix at node `t`.
For SOFFC this is the estimation-error covariance.
Column 1 is `P0`.  Empty for `:det`.
"""
psdstates_cov(s::Solution) = s.P
psdstates_cov(s::Solution, t::Int) = unpack_P(view(s.P, :, t), s.engine.nx)

"""
    psdstates_cost(sol) -> np x N
    psdstates_cost(sol, t) -> nx x nx

The cost-to-go: `vech(S)` per node, or the unpacked matrix at node `t`.  Column
`N` is the terminal weight.  Empty for `:det`, `:sooc`, and `:soffc` with
`formulation = :covariance`.
"""
psdstates_cost(s::Solution) = s.S
psdstates_cost(s::Solution, t::Int) = unpack_P(view(s.S, :, t), s.engine.nx)

"One block: the most negative eigenvalue found and the node it sits at."
function _psd_scan(A::AbstractMatrix, nx::Int, rtol::Float64)
    isempty(A) && return (ok=true, worst=0.0, at=0)
    worst, at = 0.0, 0
    for t in axes(A, 2)
        M = Symmetric(unpack_P(view(A, :, t), nx))
        issuccess(cholesky(M, check=false)) && continue    # cheap happy path
        lo = eigmin(M)
        if lo < -rtol * max(1.0, maximum(abs, view(A, :, t))) && lo < worst
            worst, at = lo, t
        end
    end
    (ok=(at == 0), worst=worst, at=at)
end

"""
    psd_report(sol; rtol = 1e-8) -> (ok, cov, cost)

Check that the moment matrices are positive semidefinite at every node. In
`:covariance`, the report checks `P` and `Σ` and includes a `Σ` entry. In
`:cost_to_go`, it checks `P` and `S`.  They are
decision variables tied to their Riccati flows by equality rows only, so PSD is
not enforced; losing it signals a too-coarse mesh, an early stop, or a non-PSD
`P0`/`Qpsi`.  Each of `cov` and `cost` is `(ok, worst, at)`.
"""
function psd_report(s::Solution; rtol::Float64=1e-8)
    nx = s.engine.nx
    cov = _psd_scan(s.P, nx, rtol)
    cost = _psd_scan(s.S, nx, rtol)
    if _covariance(s.engine.prob)
        Σ = _psd_scan(s.Σ, nx, rtol)
        return (ok=cov.ok && Σ.ok, cov=cov, cost=cost, Σ=Σ)
    end
    (ok=cov.ok && cost.ok, cov=cov, cost=cost)
end

"""
    weights_report(sol; rtol = 1e-8) -> (ok, R, Q, Qf, cross)

Check, along the solution, the hypotheses the stochastic expansion rests on:
`R = 1/2 d2l/du2` positive definite (needed by the SOFFC Riccati), `Q = 1/2 d2l/dx2`
and the terminal weight `Qpsi` positive semidefinite and, for SOFFC, which also
costs the x-u cross weight `N = 1/2 d2l/dxdu`, the whole weight `[Q N; N' R]`
positive semidefinite, i.e. `Q - N R^-1 N'` positive semidefinite.

`R`, `Q` are `(ok, worst, at)`: the smallest eigenvalue found and the node; `Qf`
is `(ok, worst)`; `cross` is `(ok, max, worst, at)`: the largest `opnorm(N)`, and
the smallest eigenvalue of `Q - N R^-1 N'` and its node (`ok` counts for SOFFC
only).  Only `l` and `phi` are checked: `l_mean` and `phi_mean` are costed along the
mean and carry no weight.  Trivially ok for `:det`.
"""
function weights_report(s::Solution; rtol::Float64=1e-8)
    e = s.engine
    _weights_scan(e, s.x, s.u, s.tf; rtol=rtol, parameter_values=s.params)
end

function _weights_scan(e::Engine, X::AbstractMatrix, U::AbstractMatrix, tf::Real;
    rtol::Float64=1e-8, parameter_values=params(e))
    prob, d = e.prob, e.prob.data
    none = (ok=true, worst=Inf, at=0)
    e.hasP || return (ok=true, R=none, Q=none, Qf=(ok=true, worst=Inf),
        cross=(ok=true, max=0.0, worst=Inf, at=0))
    p = _with_tf(d, _npar(d) == 0 ? d.params : parameter_values, tf)
    h = tf / (d.N - 1)
    nx = d.nx
    small(A) = rtol * max(1.0, maximum(abs, A))       # a node's own tolerance
    Rw, Qw, cw, jw = (Inf, 0), (Inf, 0), (0.0, 0), (Inf, 0)
    Rok = Qok = crossok = true
    for t in 2:d.N                       # the nodes where the running cost acts
        xu = vcat(float.(X[:, t]), float.(U[:, t-1]))
        H = 0.5 .* ForwardDiff.hessian(
            z -> _u2(prob, prob.l, z[1:nx], z[nx+1:end], (t - 1) * h, p), xu)
        Qm, Rm, Nm = H[1:nx, 1:nx], H[nx+1:end, nx+1:end], H[1:nx, nx+1:end]
        q, r, c = eigmin(Symmetric(Qm)), eigmin(Symmetric(Rm)), opnorm(Nm)
        Qok &= q >= -small(Qm)
        Rok &= r > small(Rm)             # DEFINITE: the Riccati inverts R
        # the joint weight: Q - N R^-1 N' >= 0 (where R > 0)
        j = c == 0 ? q : r > 0 ? eigmin(Symmetric(Qm - Nm * (Rm \ transpose(Nm)))) : -Inf
        crossok &= j >= -small(H)
        q < Qw[1] && (Qw = (q, t))
        r < Rw[1] && (Rw = (r, t))
        c > cw[1] && (cw = (c, t))
        j < jw[1] && (jw = (j, t))
    end
    Qf = _qf_eval(prob, collect(float.(X[:, end])), tf, p)
    qf = eigmin(Symmetric(Qf))
    Qfok = qf >= -small(Qf)
    # R and the cross weight only matter to feedback (SOFFC).
    R = (ok=!e.hasW || Rok, worst=Rw[1], at=Rw[2])
    Q = (ok=Qok, worst=Qw[1], at=Qw[2])
    crossok = !e.hasW || crossok
    (ok=R.ok && Q.ok && Qfok && crossok, R=R, Q=Q, Qf=(ok=Qfok, worst=qf),
        cross=(ok=crossok, max=cw[1], worst=jw[1], at=jw[2]))
end

"""
    _unflatten(engine, v) -> (x, u, P, S, tf)

Undo the node-block layout (block `t` holds `x`, `P` at node `t+1` and `S_t`).
`x_1`, `P_1` and a constant `S_N` come from the engine, not the solution vector;
`P` and `S` are scaled back
to physical units.
"""
function _unflatten(e::Engine, sol::AbstractVector)
    v = Array(sol)                      # a GPU solve hands back a device vector
    c = e.code
    nx, nu, np, M, nnode = e.nx, e.nu, e.npx, e.M, e.nnode
    N = M + 1
    X = Matrix{Float64}(undef, nx, N)
    U = Matrix{Float64}(undef, nu, M)
    P = Matrix{Float64}(undef, e.hasP ? np : 0, e.hasP ? N : 0)
    hasS = e.hasW && !_covariance(e.prob)
    S = Matrix{Float64}(undef, hasS ? np : 0, hasS ? N : 0)
    @inbounds begin
        X[:, 1] .= e.x0c
        for t in 1:M, k in 1:nx
            X[k, t+1] = v[(t-1)*nnode+c.ox+k]
        end
        for t in 1:M, k in 1:nu
            U[k, t] = v[(t-1)*nnode+c.ou+k]
        end
        if e.hasP
            P[:, 1] .= e.p0c
            for t in 1:M, k in 1:np
                P[k, t+1] = v[(t-1)*nnode+c.oP+k]
            end
        end
        if hasS
            for t in 1:M, k in 1:np
                S[k, t] = v[(t-1)*nnode+c.oS+k]
            end
            S[:, N] .= e.otail == 0 ? e.sTc : view(v, e.otail+1:e.otail+np)
        end
    end
    e.hasP && (P .= P .* scales_P(e))
    hasS && (S .= S .* scales_S(e))
    tf = e.oclk == 0 ? e.prob.data.T : v[e.oclk+1]
    (X, U, P, S, tf)
end
