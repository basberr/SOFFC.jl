# =============================================================================
# problems.jl --- what a caller writes: ProblemData and the three problem kinds
# =============================================================================

abstract type AbstractOptimalControlProblem end

"""
    ProblemData

Dimensions, horizon, boundary data and box constraints.  See docs/src/api.md for the
keyword list and docs/src/guide.md for how each block is used.
"""
struct ProblemData
    problem_name::String
    nx::Int
    nu::Int
    nw::Int
    ny::Int
    N::Int
    # Time runs on tau in [0, 1] with t = tf*tau.  Tmin == Tmax: fixed horizon T.
    # Tmin < Tmax: tf is a variable in [Tmin, Tmax] started at T.
    T::Float64
    Tmin::Float64
    Tmax::Float64
    x0::Vector{Float64}           # fixed value or a feasible starting mean
    x0_lb::Vector{Float64}        # empty for a completely fixed initial state
    x0_ub::Vector{Float64}
    P0::Matrix{Float64}
    # Terminal second-order weight: empty = derived from `phi`, a matrix = that
    # constant, a function of x = follows the endpoint (makes S_N a variable).
    Qf::Union{Matrix{Float64},Function}
    # `nothing`: user functions are f(x,u,t); a NamedTuple: f(x,u,t,p).
    params::Union{Nothing,NamedTuple}
    x_lb::Vector{Float64}
    x_ub::Vector{Float64}
    # Terminal box (read instead of x_lb/x_ub at node N); lb == ub pins a component.
    xf_lb::Vector{Float64}
    xf_ub::Vector{Float64}
    u_lb::Vector{Float64}
    u_ub::Vector{Float64}
end

"""
    _psd_box(nx) -> (lb, ub)

The box of a second moment on vech: 0 on the diagonal (necessary for PSD), free
off it.  A fixed point of the scaling, since `Inf/s = Inf` and `0/s = 0`.
"""
function _psd_box(nx::Int)
    lb = fill(-Inf, _np(nx))
    lb[_diag_vech(nx)] .= 0.0
    (lb, fill(Inf, _np(nx)))
end

# Intersect each endpoint with the path box. NaN leaves a coordinate free.
function _endpoint_box(name, value, lower, upper, x_lb, x_ub, nx)
    if value !== nothing
        isnothing(lower) && isnothing(upper) ||
            error("Specify either $name or $(name)_lb and $(name)_ub")
        lower = upper = value
    end
    function endpoint(v, fallback, key)
        isnothing(v) && return fill(fallback, nx)
        length(v) == nx || error("$key has length $(length(v)), expected nx = $nx")
        return replace(collect(float.(v)), NaN => fallback)
    end
    lo = max.(x_lb, endpoint(lower, -Inf, "$(name)_lb"))
    hi = min.(x_ub, endpoint(upper, Inf, "$(name)_ub"))
    for i in 1:nx
        lo[i] <= hi[i] && lo[i] < Inf && hi[i] > -Inf ||
            error("Empty $name box at state $i after applying the path bounds")
    end
    return lo, hi
end

function _check_initial_state_box(x0, x_lb, x_ub)
    for i in eachindex(x0)
        isfinite(x0[i]) && x_lb[i] <= x0[i] <= x_ub[i] || throw(ArgumentError(
            "initial state component $i is $(x0[i]); expected a finite value within [$(x_lb[i]), $(x_ub[i])]."))
    end
    return nothing
end

function _initial_box(x0, lower, upper, guess, x_lb, x_ub, nx)
    if !isnothing(x0) && isnothing(lower) && isnothing(upper) && !any(isnan, x0)
        length(x0) == nx || error("x0 has length $(length(x0)), expected $nx")
        _check_initial_state_box(x0, x_lb, x_ub)
        return x0, Float64[], Float64[]
    end
    lo, hi = _endpoint_box(:x0, x0, lower, upper, x_lb, x_ub, nx)
    # A completely fixed box uses the original constant initial condition.
    lo == hi && return lo, Float64[], Float64[]
    start = isnothing(guess) ? zeros(nx) : collect(float.(guess))
    length(start) == nx || throw(DimensionMismatch("invalid x0_guess length"))
    all(isfinite, start) || throw(ArgumentError("x0_guess must be finite"))
    return clamp.(start, lo, hi), lo, hi
end

function ProblemData(; problem_name="problem", nx, nu, nw, ny=0, N, T, Tmin=T, Tmax=T,
    x0=nothing, x0_lb=nothing, x0_ub=nothing, x0_guess=nothing,
    P0, Qf=zeros(0, 0), params=nothing,
    x_lb=fill(-Inf, nx), x_ub=fill(Inf, nx),
    xf=nothing, xf_lb=nothing, xf_ub=nothing,
    u_lb=fill(-Inf, nu), u_ub=fill(Inf, nu))
    # Sizes are checked here: the kernels read these arrays under @inbounds.
    for (nm, v, n) in ((:x_lb, x_lb, nx), (:x_ub, x_ub, nx),
        (:u_lb, u_lb, nu), (:u_ub, u_ub, nu))
        length(v) == n || error("$nm has length $(length(v)), expected $n")
    end
    size(P0) == (nx, nx) || error("P0 is $(size(P0)), expected ($nx, $nx)")
    bad_u = findall(u_lb .> u_ub)
    isempty(bad_u) || @warn("u_lb > u_ub for control(s) $bad_u: the control box is " *
                            "empty, so the problem is infeasible.")
    Qf isa Function || isempty(Qf) || size(Qf) == (nx, nx) ||
        error("Qf is $(size(Qf)), expected ($nx, $nx) or empty")
    Tmin > 0 || error("Tmin must be positive, got $Tmin: t = tf*tau divides by it")
    Tmax >= Tmin || error("Tmax = $Tmax is below Tmin = $Tmin")
    Tmin <= T <= Tmax || error(
        "T = $T is outside [Tmin, Tmax] = [$Tmin, $Tmax].  With a free horizon `T` " *
        "is the starting guess for `tf`, so it has to lie in the box you gave.")
    pars = params === nothing ? nothing :
           NamedTuple{keys(params)}(map(float, values(params)))
    Tmax > Tmin && pars !== nothing && haskey(pars, :tf) && error(
        "`tf` is a reserved parameter name with a free horizon: the maps receive the " *
        "horizon variable as `p.tf`.  Rename your parameter.")
    xflb, xfub = _endpoint_box(:xf, xf, xf_lb, xf_ub, x_lb, x_ub, nx)
    x0, lo, hi = _initial_box(x0, x0_lb, x0_ub, x0_guess, x_lb, x_ub, nx)
    ProblemData(String(problem_name), nx, nu, nw, ny, N, float(T), float(Tmin), float(Tmax), x0, lo, hi, P0,
        Qf isa Function ? Qf : Matrix{Float64}(Qf), pars,
        x_lb, x_ub, xflb, xfub, u_lb, u_ub)
end

_free_initial(d::ProblemData) = !isempty(d.x0_lb)

"Number of declared scalar parameters; 0 when none were declared."
_npar(d::ProblemData) = d.params === nothing ? 0 : length(d.params)
_npar(prob) = _npar(prob.data)

# The only two places the module calls what the caller wrote.  A `p` is passed
# when there are declared parameters, or with a free horizon (as `p.tf`) if the
# map accepts it.
@inline _u2(prob, f, x, u, t, p) =
    p === nothing || (prob.data.params === nothing && !applicable(f, x, u, t, p)) ?
    f(x, u, t) : f(x, u, t, p)
@inline _u1(prob, f, x, t, p) =
    p === nothing || (prob.data.params === nothing && !applicable(f, x, t, p)) ?
    f(x, t) : f(x, t, p)

"The parameters the maps receive: the declared ones, plus `tf` with a free horizon."
function _with_tf(d, p, tf)
    _free_time(d) && return merge(something(p, (;)), (tf=tf,))
    d.params === nothing ? nothing : p
end

"`_with_tf` for a numeric evaluation, at the nominal horizon `d.T`."
function _pnum(d, p=d.params)
    p !== nothing && haskey(p, :tf) && return p
    _with_tf(d, p, d.T)
end

# A free-horizon trial may have a different clock copy in each node block.
_stage_params(d, p, h) = _with_tf(d, p, (d.N - 1) * h)

"Is the horizon a variable?"
_free_time(d::ProblemData) = d.Tmax > d.Tmin
_free_time(prob) = _free_time(prob.data)

"The physical step `T/(N-1)` (at the guess `T` with a free horizon)."
nominal_step(d::ProblemData) = d.T / (d.N - 1)

"The step the kernels are given: physical when fixed, `1/(N-1)` in tau when free."
_kernel_step(d::ProblemData) = _free_time(d) ? 1.0 / (d.N - 1) : nominal_step(d)

# THE COST, IN TWO PARTS, shared by the three problem kinds.
#
#   l(x,u,t), phi(x,t)            the part whose expectation is expanded to second
#                                 order: it gives Q, R and Qpsi (half-Hessians) and
#                                 the variance terms tr(QP), tr(Qpsi P_N).
#   l_mean(x,u,t), phi_mean(x,t)  optional; costed ALONG THE MEAN only -- no
#                                 Hessian taken, no variance term.
#
# The theory (Berret & Jean, arXiv:2603.04994, hypothesis (H)) assumes l and phi
# quadratic in (x, u) with R > 0, Q >= 0, Qpsi >= 0; an x-u cross weight
# N = 1/2 d2l/dxdu is costed by the feedback (the classical LQG extension, which
# needs Q - N R^-1 N' >= 0).  The half-Hessians of a general cost are a heuristic
# extension; terms that are non-quadratic or non-convex belong in l_mean / phi_mean.

"""
    DetProblem(data, f_rhs, l, phi; mass_matrix=nothing, l_mean=nothing, phi_mean=nothing)

Deterministic optimal control: a mean trajectory, no noise anywhere.

Dynamics are in descriptor form, `mass_matrix(x) * xdot = f_rhs(x, u)`;
`mass_matrix = nothing` means the identity, and then nothing is lifted for the
mean channel and `A = df_rhs/dx` directly.  Rows of a supplied `M` that come back
as the identity row are detected symbolically and cost nothing.

`l(x,u,t)` is the running cost and `phi(x,t)` the terminal cost, with that one
signature for every problem kind (and a trailing `p` when `data.params` is set).
`l_mean`, `phi_mean` take the same signatures; for a deterministic problem they
simply add to `l` and `phi`.

See also [`SOOCProblem`](@ref), [`SOFFCProblem`](@ref), [`ProblemData`](@ref).
"""
struct DetProblem{FR,FC,FT,FM,FLM,FPM} <: AbstractOptimalControlProblem
    data::ProblemData
    f_rhs::FR
    l::FC
    phi::FT
    mass_matrix::FM
    l_mean::FLM
    phi_mean::FPM
end

"""
    SOOCProblem(data, f_rhs, G_rhs, l, phi; mass_matrix=nothing, l_mean=nothing, phi_mean=nothing)

Stochastic Optimal Open-Loop Control (SOOC): the covariance `P` is propagated along the
trajectory, but there is no measurement and so no feedback.

`G_rhs(x, u, t)` is the diffusion in descriptor form, `nx x nw`, so the covariance
flows by `Pdot = A P + P A' + G G'`.

What is minimised is the expectation of the cost, expanded to second order about
the mean: `tr(Q P)` and `tr(Qpsi P_N)` are added for you with `Q = 1/2 d2l/dx2`
and `Qpsi` the terminal weight.  `l_mean`/`phi_mean` are costed along the mean
only and enter no weight.

See also [`DetProblem`](@ref), [`SOFFCProblem`](@ref).
"""
struct SOOCProblem{FR,FG,FC,FT,FM,FLM,FPM} <: AbstractOptimalControlProblem
    data::ProblemData
    f_rhs::FR
    G_rhs::FG
    l::FC
    phi::FT
    mass_matrix::FM
    l_mean::FLM
    phi_mean::FPM
end

"""
    SOFFCProblem(data, f_rhs, G_rhs, g, H, l, phi; mass_matrix=nothing, l_mean=nothing, phi_mean=nothing,
                 noise_order=0, formulation=(noise_order == 1 ? :covariance : :cost_to_go), cross_terms=false)

Stochastic Optimal Feedforward-Feedback Control (SOFFC): a feedforward mean
control plus feedback on the estimate of a Kalman filter, `u = ū - L (x̂ - x̄)`.
Order zero defaults to `formulation=:cost_to_go`, which uses a regulator Riccati
equation. Order one selects `formulation=:covariance`, which propagates the
estimate covariance Σ. Full KKT optimizes L explicitly. Reduced covariance
defaults to `gain_policy=:eliminated` for unconstrained, time-varying feedback.
Use `gain_policy=:explicit` for one held gain per interval with reduced covariance.

`noise_order = 1` (covariance formulation only) expands the noise maps to first
order around the mean, `G(x, u) ≈ G + Σ_i (∂G/∂x_i) δx_i + Σ_j (∂G/∂u_j) δu_j` with
`δu = -L δx̂`, and `H(x)` likewise, so that the second moments see the multiplicative
noise the feedback causes: `GG'` in the P rows becomes `E[GG']` (it reads P, Σ and L),
and `W = (HH')^-1` becomes `(E[HH'])^-1`, the filter gain staying `K = P C' W`.  The
default `noise_order = 0` evaluates G and H along the mean.

`g` and `H` are POSITIONAL, right after the dynamics: they are the observation
model `y = g(x) + H(x) w`.  `H = nothing` means identity noise but must be passed
explicitly.

In the cost-to-go formulation the objective also carries the filter's innovation
term `tr(K C P S)` with `K = P C'(H H')^-1` the Kalman gain, and the cost-to-go
`S` is propagated by the backward Riccati with `S_N` the terminal weight.  `C` is
never written by the caller: it is `dg/dx`.  `R = 1/2 d2l/du2` must be positive
definite. By default, the mixed state–control weight is zero in the feedback
approximation, and the full `l` is evaluated along the mean. Set
`cross_terms=true` to include `N = 1/2 d2l/dxdu` in both SOFFC formulations.
In the cost-to-go formulation it enters the Riccati,
`-Sdot = A'S + S A - (S B + N) R^-1 (B'S + N') + Q`, and the gain
`L = R^-1 (B'S + N')`; `Q - N R^-1 N'` should be positive semidefinite.

See also [`DetProblem`](@ref), [`SOOCProblem`](@ref), [`gn_weight`](@ref),
[`weights_report`](@ref).
"""
struct SOFFCProblem{FR,FG,FC,FT,FGG,FH,FM,FLM,FPM} <: AbstractOptimalControlProblem
    data::ProblemData
    f_rhs::FR
    G_rhs::FG
    l::FC
    phi::FT
    g::FGG
    H::FH
    mass_matrix::FM
    l_mean::FLM
    phi_mean::FPM
    formulation::Symbol
    noise_order::Int
    cross_terms::Bool
end

_covariance(prob) = prob isa SOFFCProblem && prob.formulation === :covariance
_cross_terms(prob) = prob isa SOFFCProblem && prob.cross_terms
"First-order (multiplicative) noise: `noise_order = 1`, covariance formulation only."
_noise1(prob) = prob isa SOFFCProblem && prob.noise_order == 1

SOFFCProblem(data, f_rhs, G_rhs, l, phi, g, H, mass_matrix, l_mean, phi_mean) =
    SOFFCProblem(data, f_rhs, G_rhs, l, phi, g, H, mass_matrix, l_mean, phi_mean, :cost_to_go, 0)

SOFFCProblem(data, f_rhs, G_rhs, l, phi, g, H, mass_matrix, l_mean, phi_mean, formulation, noise_order) =
    SOFFCProblem(data, f_rhs, G_rhs, l, phi, g, H, mass_matrix, l_mean, phi_mean, formulation, noise_order, false)

DetProblem(data, f_rhs, l, phi; mass_matrix=nothing, l_mean=nothing, phi_mean=nothing) =
    DetProblem(data, f_rhs, l, phi, mass_matrix, l_mean, phi_mean)

SOOCProblem(data, f_rhs, G_rhs, l, phi; mass_matrix=nothing, l_mean=nothing, phi_mean=nothing) =
    SOOCProblem(data, f_rhs, G_rhs, l, phi, mass_matrix, l_mean, phi_mean)

SOFFCProblem(data, f_rhs, G_rhs, g, H, l, phi; mass_matrix=nothing, l_mean=nothing,
    phi_mean=nothing, noise_order::Int=0, formulation::Symbol=(noise_order == 1 ? :covariance : :cost_to_go),
    cross_terms::Bool=false) = begin
    formulation in (:cost_to_go, :covariance) || throw(ArgumentError("unknown SOFFC formulation $formulation"))
    noise_order in (0, 1) || throw(ArgumentError("noise_order must be 0 or 1, got $noise_order"))
    noise_order == 1 && formulation !== :covariance && throw(ArgumentError(
        "noise_order = 1 (multiplicative noise in the feedback) needs formulation = :covariance"))
    SOFFCProblem(data, f_rhs, G_rhs, l, phi, g, H, mass_matrix, l_mean, phi_mean, formulation, noise_order, cross_terms)
end

_hasP(::DetProblem) = false
_hasP(::SOOCProblem) = true
_hasP(::SOFFCProblem) = true
_hasW(::DetProblem) = false
_hasW(::SOOCProblem) = false
_hasW(::SOFFCProblem) = true

"`:det`, `:sooc` or `:soffc`."
kind_of(::DetProblem) = :det
kind_of(::SOOCProblem) = :sooc
kind_of(::SOFFCProblem) = :soffc

_np(nx::Int) = (nx * (nx + 1)) ÷ 2
const _EPS = 1e-12   # RELATIVE regularisation of constant inverses, see `_eps_shift`
