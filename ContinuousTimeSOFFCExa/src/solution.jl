# =============================================================================
# solution.jl --- what comes back: Solution, the accessors, the PSD report
# =============================================================================

# A signal owns its data independently of the solver workspace. Only u needs
# additional interpolation knots (the two bounded endpoints).
struct TrajectorySignal{D}
    t::Vector{Float64}
    values::Array{Float64,D}
    knots::NamedTuple{(:t,:U),Tuple{Vector{Float64},Array{Float64,D}}}
    nx::Int  # nonzero for a packed symmetric matrix
end
TrajectorySignal(t,A; knots=(;t,U=A), nx=0) = TrajectorySignal(t,A,knots,nx)

function (s::TrajectorySignal)(t::Real)
    v = Midpoint.LinearControls.value(s.knots,t)
    s.nx == 0 ? v : unpack_P(v,s.nx)
end

struct ReducedTrajectory
    x::TrajectorySignal{2}
    u::TrajectorySignal{2}
    P::Union{Nothing,TrajectorySignal{2}}
    S::Union{Nothing,TrajectorySignal{2}}
    Σ::Union{Nothing,TrajectorySignal{2}}
    L::Union{Nothing,TrajectorySignal{3}}
    nodes::Vector{Int}
end

"""
    Solution

What `solve` returns, already un-flattened out of the node blocks:

    x   nx x N          states, NODE-indexed; column 1 is `x0`
    u   nu x (N-1)      controls, STAGE-indexed: midpoint samples for reduced KKT
    P   np x N          packed covariance (estimation error for SOFFC), initially P0
    S   np x N          packed cost-to-go for :cost_to_go, ending at Qf
    Σ   np x N          packed estimate covariance for :covariance
    L   nu x nx x (N-1) control gains for :covariance

For reduced covariance with eliminated gains, `sol.L` contains midpoint
samples. Use `sol.nlp.L(t)` for the varying gain and `sol.nlp.S(t)` for
the regulator matrix. For reduced cost-to-go, read the recovered signals
from `sol.nlp.L(t)` and `sol.nlp.Σ(t)`.

`P` and `S` are empty (0 x 0) for the kinds that do not carry them. `tf` is the
horizon flown (solved for when free). `sol.stats` holds the raw MadNLP result and
its multipliers. For first-order covariance solves, the returned policy and
moments can include the initial-gain correction described in `solve`.
`sol.params` holds the declared parameter values at solve time.

For reduced KKT, `sol.nlp` holds signals on the physical grids used by the
solve, including quantities recovered by the oracle. Use [`nominal_grid`](@ref)
to sample all available signals at the same N state nodes.
For example, `sol.nlp.P.t` and `.values` give times and packed columns,
and `sol.nlp.P(t)` interpolates and unpacks a matrix. The same interface
applies to x, u, S, Σ and L. Unavailable signals are `nothing`. Det stores
x and u, SOOC also stores P, and SOFFC with explicit gains omits S.
A failed reduced rollout leaves moment and gain arrays empty and their
signals unavailable. An invalid final time leaves `sol.nlp` as `nothing`.
The full KKT method leaves `sol.nlp` as `nothing`.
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
    nlp::Union{Nothing,ReducedTrajectory}
end

"""
    is_solved(result)

Whether a `solve`, `resolve!` or `solve_chance` result reached
`:SOLVE_SUCCEEDED`. For chance constraints this checks the outer status.
"""
is_solved(result::Union{Solution,NamedTuple}) = result.status === :SOLVE_SUCCEEDED

"""
    solver_stats(result)

Return the status, iteration count and solver time in seconds. Chance solves
sum the inner iterations and times. `inner_status`, `primal_feas` and
`dual_feas` describe the final MadNLP solve.
"""
solver_stats(s::Solution) = (; s.status, s.iter, s.time, inner_status=s.status,
    primal_feas=s.stats.primal_feas, dual_feas=s.stats.dual_feas)
function solver_stats(result::NamedTuple)
    iter = sum(h.iter for h in result.history)
    time = sum(h.time for h in result.history)
    merge(solver_stats(result.solution), (; result.status, iter, time))
end

"""
    nominal_grid(sol)

Return `(t, x, u, P, S, Σ, L)` at the N nominal state nodes of a reduced KKT
solution. The last array dimension indexes time. Symmetric matrices are
packed as in `sol.P`. Unavailable signals are `nothing`.

States and moments are taken directly from the solution. Controls interpolate
the midpoint samples, with extrapolated endpoints clipped to the control
bounds. At a gain jump use the right limit, except at the terminal node.
The returned arrays can share storage with `sol`.
"""
function nominal_grid(sol::Solution)
    nlp = sol.nlp
    isnothing(nlp) && throw(ArgumentError("nominal_grid requires method=:reduced_kkt"))
    t = nlp.x.t
    S = isnothing(nlp.S) ? nothing : nlp.S.values[:,nlp.nodes]
    P = isnothing(nlp.P) ? nothing : sol.P
    Σ = isnothing(nlp.Σ) ? nothing : nlp.Σ.values[:,nlp.nodes]
    L = isnothing(nlp.L) ? nothing : stack(nlp.L,t)
    (;t, x=sol.x, u=stack(nlp.u,t), P, S, Σ, L)
end

Solution{E}(e::E,x,u,P,S,tf,obj,status,iter,time,stats,p,Σ,L) where E =
    Solution{E}(e,x,u,P,S,tf,obj,status,iter,time,stats,p,Σ,L,nothing)
Solution(e,x,u,P,S,tf,obj,status,iter,time,stats,p,Σ,L) =
    Solution{typeof(e)}(e,x,u,P,S,tf,obj,status,iter,time,stats,p,Σ,L)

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
    Solution{E}(e, x, u, P, S, Float64(tf), Float64(objective), status, iter, Float64(time), stats, p, Σ, L)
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
    !_free_time(s.engine.prob) ? "" : " tf=" * string(round(s.tf, sigdigits=6)),
    " ", s.status,
    " iter=", s.iter, " ", round(s.time, digits=3), "s)")

"""
    feedback_gains(sol)

Return the same stage gains as `feedback_gain_cov(sol).L`, skipping the
estimate covariance rollout when only the feedback policy is needed.
"""
feedback_gains(s::Solution) = _solution_feedback(s; propagate_covariance=false).L

"""
    kalman_gains(sol)

Return the Kalman gains at the nominal state nodes as an `nx × ny × N` array.
At order zero, `K = P Cᵀ (H Hᵀ)⁻¹`. At order one the observation noise
covariance also includes `∑ₖ Hxₖ (P + Σ) Hxₖᵀ`, where Hxₖ differentiates
column k of H. P is the estimation error covariance and Σ the estimate
covariance. Evaluate the maps at physical time with the solution's parameters.
"""
function kalman_gains(s::Solution)
    prob = s.engine.prob
    _hasW(prob) || throw(ArgumentError("kalman_gains requires a SOFFC solution"))
    isempty(s.P) && throw(ArgumentError("gains unavailable after a failed moment rollout"))
    p = _with_tf(prob.data, s.params, s.tf)
    nx, ny = prob.data.nx, prob.data.ny
    K = Array{Float64}(undef, nx, ny, size(s.x, 2))
    for (j, t) in enumerate(times(s))
        x = s.x[:, j]
        P = unpack_P(view(s.P, :, j), nx)
        C = ForwardDiff.jacobian(z -> collect(_u1(prob, prob.g, z, t, p)), x)
        H = _observation_noise(prob, x, t, p)
        V = H * H'
        if _noise1(prob) && !isnothing(prob.H)
            X = P + unpack_P(view(s.Σ, :, j), nx)
            Hx = ForwardDiff.jacobian(z -> vec(_observation_noise(prob, z, t, p)), x)
            for k in axes(H, 2)
                Hk = @view Hx[(k-1)*ny+1:k*ny, :]
                V += Hk * X * Hk'
            end
        end
        K[:, :, j] = (P * C') / Symmetric(V)
    end
    K
end

"""
    feedback_gain_cov(sol) -> (L, Σ)

The feedback gains `L`, `nu x nx x (N-1)` (stage k: `u = ū - L[:, :, k] (x̂ - x̄)`),
and `Σ`, the covariance of the state ESTIMATE x̂ about the mean, packed (`vech`) at
the N nodes (column 1 is zero).  Σ is not the state covariance: that is P + Σ, with
P (`psdstates_cov`) the estimation-error covariance.

For `formulation=:covariance`, return the solved gains and Σ. With reduced
`gain_policy=:eliminated`, L contains midpoint samples and Σ corresponds to the
varying gain. Use `sol.nlp.L(t)` to interpolate the stored policy.
For `:cost_to_go`, reconstruct
the Riccati gain `R^-1 (B' S + N')` per stage and Σ propagated forward by implicit Euler
on the solution's grid under `:full_kkt`. Under `:reduced_kkt` read the
interpolated midpoint gains and the estimate covariance from the stored
moment adjoints at the nominal nodes.
"""
feedback_gain_cov(s::Solution) = _solution_feedback(s; propagate_covariance=true)

function _solution_feedback(s::Solution; propagate_covariance::Bool)
    prob = s.engine.prob
    prob isa SOFFCProblem || throw(ArgumentError("feedback_gain_cov requires a SOFFC solution"))
    _covariance(prob) && return (L=s.L, Σ=s.Σ)
    M = size(s.u, 2)
    f = _feedback_roll(prob, s.x, s.u, s.P, s.S, fill(s.tf/M, M), s.params;
        propagate_covariance, stage=_stage_code(prob, _coefficient_key(s.engine)))
    (L=.-f.L, Σ=f.Σ)   # _feedback_roll works in the NLP's sign (+L)
end

"The mean state trajectory, `nx x N`, node-indexed; column 1 is `x0`."
states(s::Solution) = s.x

"The control trajectory, `nu x (N-1)`, sampled at the right endpoint for full KKT and midpoint for reduced KKT."
controls(s::Solution) = s.u

"""
    final_time(sol) -> Float64

The horizon the trajectory covers: the given one when fixed, the solved one when
free.
"""
final_time(s::Solution) = s.tf

"""
    times(sol::Solution)
    times(data::ProblemData; tf_guess=nothing)

Return the state node times from zero to the solution's final time or the
initial horizon of a problem. For a free horizon, the initial grid uses
`data.T` by default and clamps a finite `tf_guess` to the time bounds.
"""
times(s::Solution) = range(0.0, s.tf; length=size(s.x, 2))
times(d::ProblemData; tf_guess=nothing) = range(0.0, _initial_time(d, tf_guess); length=d.N)

"""
    psdstates_cov(sol) -> np x N
    psdstates_cov(sol, t) -> nx x nx

The propagated covariance: `vech(P)` per node, or the unpacked matrix at node `t`.
For SOFFC this is the estimation-error covariance.
Column 1 is `P0`. For `:det`, the whole-trajectory overload returns a
`0 × 0` matrix and the indexed overload throws `BoundsError`.
"""
psdstates_cov(s::Solution) = s.P
psdstates_cov(s::Solution, t::Int) = unpack_P(view(s.P, :, t), s.engine.nx)

"""
    psdstates_cost(sol) -> np x N
    psdstates_cost(sol, t) -> nx x nx

The cost-to-go: `vech(S)` per node, or the unpacked matrix at node `t`.  Column
`N` is the terminal weight. For `:det`, `:sooc`, and `:soffc` with
`formulation = :covariance`, the whole-trajectory overload returns a
`0 × 0` matrix and the indexed overload throws `BoundsError`.
"""
psdstates_cost(s::Solution) = s.S
psdstates_cost(s::Solution, t::Int) = unpack_P(view(s.S, :, t), s.engine.nx)

"One block: the most negative eigenvalue found and the node it sits at."
function _psd_scan(A::AbstractMatrix, nx::Int, rtol::Float64)
    isempty(A) && return (ok=true, worst=0.0, at=0)
    worst, at = 0.0, 0
    for t in axes(A, 2)
        all(isfinite, view(A, :, t)) || return (ok=false, worst=NaN, at=t)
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
`:cost_to_go`, it checks `P` and `S`.  In full KKT they are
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
and the terminal weight `Qpsi` positive semidefinite. With `cross_terms=true`
the whole weight `[Q N; N' R]` must be positive semidefinite, i.e.
`Q - N R^-1 N'` positive semidefinite. The reported `N` is zero when disabled.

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

_coefficient_key(e::Engine) = e.code.trace_key
_weight_node(::Engine, X, t, h) = (X[:, t], (t-1)*h)

function _weights_scan(e, X::AbstractMatrix, U::AbstractMatrix, tf::Real;
    rtol::Float64=1e-8, parameter_values=params(e))
    prob, d = e.prob, e.prob.data
    none = (ok=true, worst=Inf, at=0)
    _hasP(prob) || return (ok=true, R=none, Q=none, Qf=(ok=true, worst=Inf),
        cross=(ok=true, max=0.0, worst=Inf, at=0))
    p = _with_tf(d, _npar(d) == 0 ? d.params : parameter_values, tf)
    h = tf / (d.N - 1)
    small(A) = rtol * max(1.0, maximum(abs, A))       # a node's own tolerance
    Rw, Qw, cw, jw = (Inf, 0), (Inf, 0), (0.0, 0), (Inf, 0)
    Rok = Qok = crossok = true
    code = _weight_code(prob, _coefficient_key(e))
    for t in 2:d.N                       # the nodes where the running cost acts
        x, time = _weight_node(e, X, t, h)
        Qm, Rm, Nm = _running_weights(code, x, U[:, t-1], time, p)
        q, r = eigmin(Symmetric(Qm)), eigmin(Symmetric(Rm))
        c = _cross_terms(prob) ? opnorm(Nm) : 0.0
        Qok &= q >= -small(Qm)
        Rok &= r > small(Rm)             # DEFINITE: the Riccati inverts R
        # the joint weight: Q - N R^-1 N' >= 0 (where R > 0)
        j = c == 0 ? q : r > 0 ? eigmin(Symmetric(Qm - Nm * (Rm \ transpose(Nm)))) : -Inf
        crossok &= j >= -max(small(Qm), small(Rm), small(Nm))
        q < Qw[1] && (Qw = (q, t))
        r < Rw[1] && (Rw = (r, t))
        c > cw[1] && (cw = (c, t))
        j < jw[1] && (jw = (j, t))
    end
    Qf = _qf_eval(prob, collect(float.(X[:, end])), tf, p, code)
    qf = eigmin(Symmetric(Qf))
    Qfok = qf >= -small(Qf)
    # R and the cross weight only matter to feedback (SOFFC).
    R = (ok=!_hasW(prob) || Rok, worst=Rw[1], at=Rw[2])
    Q = (ok=Qok, worst=Qw[1], at=Qw[2])
    crossok = !_hasW(prob) || crossok
    (ok=R.ok && Q.ok && Qfok && crossok, R=R, Q=Q, Qf=(ok=Qfok, worst=qf),
        cross=(ok=crossok, max=cw[1], worst=jw[1], at=jw[2]))
end

"""
    _unflatten(engine, v) -> (x, u, P, S, tf)

Undo the node-block layout (block `t` holds `x`, `P` at node `t+1` and `S_t`).
The engine supplies a fixed `x_1`, `P_1` and a constant `S_N`. A free
initial mean comes from the solution vector. `P` and `S` are scaled back
to physical units.
"""
function _unflatten(e::Engine, sol::AbstractVector)
    v = sol isa Vector ? sol : Array(sol)  # a GPU solve hands back a device vector
    c = e.code
    nx, nu, np, M, nnode = e.nx, e.nu, e.npx, e.M, e.nnode
    N = M + 1
    X = Matrix{Float64}(undef, nx, N)
    U = Matrix{Float64}(undef, nu, M)
    P = Matrix{Float64}(undef, e.hasP ? np : 0, e.hasP ? N : 0)
    hasS = e.hasW && !_covariance(e.prob)
    S = Matrix{Float64}(undef, hasS ? np : 0, hasS ? N : 0)
    @inbounds begin
        X[:, 1] .= _initial_mean(e, v)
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
    tf = e.oclk == 0 ? Float64(e.prob.data.T) : Float64(v[e.oclk+1])
    (X, U, P, S, tf)
end
