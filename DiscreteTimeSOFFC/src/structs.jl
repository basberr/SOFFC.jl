"""
    AbstractParams

Supertype of the parameter container `prob.par` built from the user's
`NamedTuple` when constructing a `Problem`. Use [`set_par!`](@ref) to update it.
"""
abstract type AbstractParams end

#---------------------------------------#
#------------ Dimensions ---------------#
#---------------------------------------#

"""
    Dimensions(; N, nx, nu, nw=0, ny=0, nn=ny, nξ=0)

Declare the total state dimension `nx`, grid size `N`, controls `nu`, process
noise `nw`, observations `ny` and observation noise `nn`. Optional `nξ` labels
the last state components as uncertain parameters. Use `dim.idx_s` and
`dim.idx_ξ` to select the two blocks. Both are already included in `nx`.
"""
struct Dimensions
    N::Int
    nx::Int
    nu::Int
    nw::Int
    ny::Int
    nn::Int
    nξ::Int
    ns::Int
    nc::Int
    idx_s::UnitRange{Int}
    idx_ξ::UnitRange{Int}

    function Dimensions(; N, nx, nu, nw=0, ny=0, nn=ny, nξ=0)
        N >= 2 && nx > 0 && nu > 0 && nw >= 0 && ny >= 0 ||
            throw(ArgumentError("Require N ≥ 2, nx and nu positive, nw and ny nonnegative"))
        nn == ny || throw(DimensionMismatch("Expected nn = ny, got $nn and $ny"))
        0 <= nξ <= nx || throw(ArgumentError("Expected 0 ≤ nξ ≤ nx"))
        ns = nx - nξ
        new(N, nx, nu, nw, ny, nn, nξ, ns, nx * (nx + 1) ÷ 2, 1:ns, ns+1:nx)
    end
end

#---------------------------------------#
#-------------- Iniguess ---------------#
#---------------------------------------#

"""
    Iniguess{TY}

Initial guess container for the NLP solver, built by `build_iniguess` (a
problem's `ini` is `nothing` until then, or until its first `solve!`).

Constructors
------------
- `Iniguess(x, u, t, a, b, c, g, h; K, L, s, p, σ)` — covariance and LQG fields optional.
- `Iniguess(x, u, t, a, b, c, g, h, K, L, s, p, σ)` — fully specified.

`p` is the open-loop covariance `vech(P)` for a `Sooc`, the prior estimation-error
covariance `vech(P⁻)` for a `Soffc`, and `nothing` for a `Det`.
"""
struct Iniguess{TY<:Real}
    x::Matrix{TY}   # nx × N mean states
    u::Matrix{TY}
    t::Vector{TY}

    a::Matrix{TY}
    b::Matrix{TY}
    c::Matrix{TY}
    g::Matrix{TY}
    h::Matrix{TY}

    K::Union{Nothing,Array{TY,3}}
    L::Union{Nothing,Array{TY,3}}
    s::Union{Nothing,Matrix{TY}}
    p::Union{Nothing,Matrix{TY}}
    σ::Union{Nothing,Matrix{TY}}

    function Iniguess(x::Matrix{TY}, u::Matrix{TY}, t::Vector{TY},
        a::Matrix{TY}, b::Matrix{TY}, c::Matrix{TY},
        g::Matrix{TY}, h::Matrix{TY};
        K::Union{Nothing,Array{TY,3}}=nothing,
        L::Union{Nothing,Array{TY,3}}=nothing,
        s::Union{Nothing,Matrix{TY}}=nothing,
        p::Union{Nothing,Matrix{TY}}=nothing,
        σ::Union{Nothing,Matrix{TY}}=nothing) where {TY<:Real}
        return new{TY}(x, u, t, a, b, c, g, h, K, L, s, p, σ)
    end

    function Iniguess(x::Matrix{TY}, u::Matrix{TY}, t::Vector{TY},
        a::Matrix{TY}, b::Matrix{TY}, c::Matrix{TY},
        g::Matrix{TY}, h::Matrix{TY},
        K::Array{TY,3}, L::Array{TY,3},
        s::Matrix{TY}, p::Matrix{TY}, σ::Matrix{TY}) where {TY<:Real}
        return new{TY}(x, u, t, a, b, c, g, h, K, L, s, p, σ)
    end
end

#---------------------------------------#
#-------------- Solution ---------------#
#---------------------------------------#

"""
    AbstractSolution

Supertype of the solution containers `DetSolution`, `SoocSolution` and
`SoffcSolution`. Every solution has `x` (nx×N states), `u` (nu×N controls), the
node times `t` and the horizon `T`.
"""
abstract type AbstractSolution end

"""
    DetSolution

Solution of a `Det` problem: states `x` (nx×N), controls `u` (nu×N), node times
`t` and horizon `T`.
"""
mutable struct DetSolution{TY<:Real} <: AbstractSolution
    x::Matrix{TY}
    u::Matrix{TY}
    t::Vector{TY}
    T::TY
end

"""
    SoocSolution

Solution of a `Sooc` problem: mean states `x` (nx×N), controls `u` (nu×N), the
open-loop state covariance `p` as `vech(P)` per node (nc×N), node times `t` and
horizon `T`.
"""
mutable struct SoocSolution{TY<:Real} <: AbstractSolution
    x::Matrix{TY}
    u::Matrix{TY}
    p::Matrix{TY}
    t::Vector{TY}
    T::TY
end

"""
    SoffcSolution

Solution of a `Soffc` problem: mean states `x` (nx×N), controls `u` (nu×N), the
a priori estimation-error covariance `p = vech(P⁻)`, node times `t` and
horizon `T`. The direct solve returns the gain `L` and either `s = vech(S)`
for `:cost_to_go` or `σ = vech(Σ)` for `:covariance`. A missing matrix is
`nothing`. The same quantities as matrices, with the gains `K`, `L`, are in `soffc.lqg` (with
explicit delays `δ > 0` the LQG is delay-augmented and `p`, `s`, `σ` hold its
current-state block).
"""
mutable struct SoffcSolution{TY<:Real} <: AbstractSolution
    x::Matrix{TY}
    u::Matrix{TY}
    p::Matrix{TY}
    s::Union{Nothing,Matrix{TY}}
    σ::Union{Nothing,Matrix{TY}}
    t::Vector{TY}
    T::TY
    L::Union{Nothing,Array{TY,3}}
end
SoffcSolution(x,u,p,s,σ,t,T) = SoffcSolution(x,u,p,s,σ,t,T,nothing)

_placeholder_t(T, N) = collect(range(0.0, T; length=N))
DetSolution(dim::Dimensions; T=1.0) =
    DetSolution(fill(1e-6, dim.nx, dim.N), fill(1e-6, dim.nu, dim.N), _placeholder_t(T, dim.N), float(T))
SoocSolution(dim::Dimensions; T=1.0) =
    SoocSolution(fill(1e-6, dim.nx, dim.N), fill(1e-6, dim.nu, dim.N), fill(1e-6, dim.nc, dim.N),
        _placeholder_t(T, dim.N), float(T))
SoffcSolution(dim::Dimensions; T=1.0) =
    SoffcSolution(fill(1e-6, dim.nx, dim.N), fill(1e-6, dim.nu, dim.N), fill(1e-6, dim.nc, dim.N),
        fill(1e-6, dim.nc, dim.N), nothing, _placeholder_t(T, dim.N), float(T))

#---------------------------------------#
#------------ Solve options ------------#
#---------------------------------------#

"""
    SolveOptions

The solver-agnostic options of `solve!`, with their per-call defaults. Built from
the `solve!` keywords and passed down internally.

`iterative = true` re-solves the JuMP model already built for the problem, starting
from the previous solution (after e.g. a `set_par!`): parameters and start values
are updated in place.
"""
Base.@kwdef struct SolveOptions
    tol::Union{Nothing,Float64} = nothing
    max_iter::Int = 500
    print_iter::Bool = true
    warm_start::Bool = false
    mu_adaptive::Bool = false
    nlp_scaling::Bool = false
    hessian_approx::Bool = false
    iterative::Bool = false
    save_inifile::Bool = false
end

#---------------------------------------#
#--------------- Funcs -----------------#
#---------------------------------------#

"""
    Funcs

Runtime-generated functions compiled from the symbolic problem description.
Built by `build_problem`; do not construct manually.

Unlike the continuous-time variant, `invR_fun` and `invHH_fun` are
absent — the discrete-time NLP uses explicit K and L decision variables.

The boolean field `has_massmatrix` is set to `true` when the user `dynamics`
function returns a 3-tuple `(f, G, M)`; downstream builders use it to
auto-switch `helper_path` to `:oracle` (the tracing path cannot represent the
implicit step `M(x_t)(x_{t+1}-x_t) = f\\,\\Delta t + G\\sqrt{\\Delta t}\\,\\omega_t`).

`oracle_fun = (; det, sooc, soffc)` holds the node residual maps of the `:oracle`
path, one per problem kind, `(x, u, t, x̄, dt, p) -> [f; A?; B?; G?; C?; H?; ℓ]`
(see `_node_residuals`): one cse'd compiled function each for standard
dynamics, an `MMResidual` (one `M_sub` evaluation and Cholesky factorisation per
call) for mass-matrix dynamics. `soffc` is `nothing` without outputs.
"""
mutable struct Funcs{TF<:Function,TO,TG<:Function,
    TA<:Function,TB<:Union{Function,Nothing},TC<:Union{Function,Nothing},TH<:Union{Function,Nothing},
    TL<:Function,TP<:Function,
    TQ<:Function,TQF<:Function,TR<:Function,
    TNoise, TN, TOracle, TConstraints}

    f_fun::TF
    g_fun::TO       # Nothing when outputs not provided
    G_fun::TG

    A_fun::TA
    B_fun::TB
    C_fun::TC       # Nothing when outputs not provided
    H_fun::TH       # Nothing when outputs not provided
    noise_maps::TNoise  # Lazy Jacobians of process and observation noise for noise_order=1

    ℓ_fun::TL
    ϕ_fun::TP

    Q_fun::TQ
    Qf_fun::TQF
    R_fun::TR
    N_fun::TN       # vec(½ ℓ_xu), or nothing when mixed curvature vanishes

    i_nnzA::Vector{CartesianIndex{2}}
    i_nnzB::Vector{CartesianIndex{2}}
    i_nnzC::Vector{CartesianIndex{2}}
    i_nnzG::Vector{CartesianIndex{2}}
    i_nnzH::Vector{CartesianIndex{2}}

    # Constant folding (:tracing path): per-entry split of A,B,C,G,H into a
    # :varying subset (still traced through JuMP as a decision variable per
    # node) and a :fix subset (constant, parameter- or dt-only; evaluated once,
    # never becoming a JuMP variable or tracing constraint).
    # idxX_var/idxX_fix are positions within the full nzval ordering (i.e.
    # within i_nnzX order: the entries sit at i_nnzX[idxX_var]), used to slice
    # X_fun's output — per node with real x,u,t,x̄ for :varying, once at a
    # placeholder point for :fix.
    idxA_var::Vector{Int}
    idxA_fix::Vector{Int}
    idxB_var::Vector{Int}
    idxB_fix::Vector{Int}
    idxC_var::Vector{Int}
    idxC_fix::Vector{Int}
    idxG_var::Vector{Int}
    idxG_fix::Vector{Int}
    idxH_var::Vector{Int}
    idxH_fix::Vector{Int}

    i_nnzQ::Vector{CartesianIndex{2}}
    i_nnzQf::Vector{CartesianIndex{2}}
    i_nnzR::Vector{CartesianIndex{2}}
    has_massmatrix::Bool
    uses_mean::Bool      # True if any user callback accepts the nominal mean state x̄
    # Node residual maps of the :oracle path, per problem kind: (; det, sooc, soffc)
    oracle_fun::TOracle
    constraints::TConstraints    # Compiled state constraints and target coordinates
    # The user maps and build options: (; dynamics, costs, outputs, path, terminal,
    # filter_exact, semi_implicit).
    user_fun::Any
end

#---------------------------------------#
#----------- Parameters ----------------#
#---------------------------------------#

struct Params{T<:NamedTuple} <: AbstractParams
    data::T
end

Base.getproperty(p::Params, s::Symbol) = getproperty(getfield(p, :data), s)
Base.haskey(p::Params, s::Symbol) = haskey(getfield(p, :data), s)
Base.keys(p::Params) = keys(getfield(p, :data))
Base.iterate(p::Params, state...) = iterate(getfield(p, :data), state...)
Base.length(p::Params) = length(getfield(p, :data))
Base.propertynames(p::Params) = propertynames(getfield(p, :data))

#---------------------------------------#
# Validated inputs shared by a Problem and the formulations built from it.
mutable struct ProblemData{P<:AbstractParams,B<:NamedTuple,D<:NamedTuple}
    dim::Dimensions              # Grid size and model dimensions
    par::P                       # Current parameters, including the horizon T
    bounds::B                    # Resolved bounds, endpoint values and P0
    bounds_orig::D               # Original user inputs before bound resolution

    const chance_bounds::Bool
    const chance_path::Bool
    const chance_terminal::Bool
    const target::Union{Nothing,InRegion}

    # Scalar time limits determine how the horizon is modelled, independently of the arrays above.
    # Discrete time requires T_min == T_max == par.T. Both limits track updates to T.
    T_min::Float64
    T_max::Float64

    symb::Tuple{Vararg{Symbol}}  # Parameters whose values appear in warm-start filenames
    cost_scale::Float64          # Positive multiplier for the entire objective

    # set_par! increments this counter when bounds, κ or ϵmin change.
    # Each JuMP model records its revision at build time and is rebuilt on mismatch.
    revision::Int
end

function Base.getproperty(data::ProblemData, name::Symbol)
    name === :T && return getfield(data, :par).T
    return getfield(data, name)
end

#---------------------------------------#
#---------------- Det ------------------#
#---------------------------------------#

"""
    Det{TY}

Container for the deterministic optimal control problem (noise ignored): the mean
trajectory minimising `Σℓ + ϕ`. Built by `build_det`; results in `deter.sol.x`,
`deter.sol.u` and `deter.cost`. Its solution is the recommended starting point of a
SOFFC initial guess (`build_iniguess(soffc, deter.sol)`).
"""
mutable struct Det{TY<:Real}
    problem_name::String

    data::ProblemData
    fun::Funcs
    mod::JuMP.Model
    ini::Union{Nothing,Iniguess}   # nothing until the first solve! (or build_iniguess)
    sol::DetSolution

    cost::TY  # Σℓ + ϕ along the solution
    solved::Bool  # whether the last solve! converged (see is_solved)

    backend::AbstractBackend  # how the NLP is modelled/solved (see JuMPBackend)

    # Internal "built-with" state of the current JuMP model (rebuild detection)
    helper_path::Symbol
end

#---------------------------------------#
#--------------- Sooc -----------------#
#---------------------------------------#

"""
    Sooc{TY}

Container for the stochastic optimal open-loop control (SOOC) problem.
Built by `build_sooc`; results in `sooc.sol.x/u/p` and `sooc.cost`.
"""
mutable struct Sooc{TY<:Real}
    problem_name::String

    data::ProblemData
    fun::Funcs
    mod::JuMP.Model
    ini::Union{Nothing,Iniguess}   # nothing until the first solve! (or build_iniguess)
    sol::SoocSolution

    cost::TY  # expected cost: Σ(ℓ + tr(QP)) + ϕ + tr(Qf P_N)
    solved::Bool  # whether the last solve! converged (see is_solved)

    backend::AbstractBackend  # how the NLP is modelled/solved (see JuMPBackend)

    # Internal "built-with" state of the current JuMP model (rebuild detection)
    chol::Bool
    helper_path::Symbol       # :tracing | :oracle (effective: :oracle forced for mass-matrix dynamics)
    autoscale::Bool           # autoscale: rescale the P variables and rows
    scale_p::Vector{TY}       # variable-facing scale for `p`
    matrix_bounds::NamedTuple
end

#---------------------------------------#
#---------------- Lqg ------------------#
#---------------------------------------#

"""
    Lqg

Time-varying discrete-time LQG problem linearised around a nominal trajectory.

`G` and `H` store noise-input matrices directly; the noise covariances
`Ωʷ = G*G'` and `Ωⁿ = H*H'` are computed inline during `solve!` to avoid
redundant storage allocations.

`P⁻` is the a priori (predict-step) estimation error covariance;
`P⁺` is the a posteriori (update-step) estimation error covariance.
"""
mutable struct Lqg{TY<:Real}
    A::Vector{Matrix{TY}}
    B::Vector{Matrix{TY}}
    G::Vector{Matrix{TY}}   # Ωʷ = G*G' computed inline
    C::Vector{Matrix{TY}}
    H::Vector{Matrix{TY}}   # Ωⁿ = H*H' computed inline

    Qfβ::Matrix{TY}
    Qf::Matrix{TY}
    Qβ::Vector{Matrix{TY}}
    Q::Vector{Matrix{TY}}
    R::Vector{Matrix{TY}}

    P0::Matrix{TY}

    L::Vector{Matrix{TY}}
    K::Vector{Matrix{TY}}
    Sβ::Vector{Matrix{TY}}
    S::Vector{Matrix{TY}}
    P⁻::Vector{Matrix{TY}}  # a priori  (predict step)
    P⁺::Vector{Matrix{TY}}  # a posteriori (update step)
    Σ::Vector{Matrix{TY}}

    cost::TY

    function Lqg(A, B, G, C, H, Qfβ, Qf, Qβ, Q, R, P0)
        N = length(A)
        nx = size(A[1], 1)
        nu = size(B[1], 2)
        ny = size(C[1], 1)

        L = [zeros(nu, nx) for _ in 1:N]
        K = [zeros(nx, ny) for _ in 1:N]
        Sβ = [zeros(nx, nx) for _ in 1:N]
        S = [zeros(nx, nx) for _ in 1:N]
        P⁻ = [zeros(nx, nx) for _ in 1:N]
        P⁺ = [zeros(nx, nx) for _ in 1:N]
        Σ = [fill(eltype(P0)(NaN), nx, nx) for _ in 1:N]   # NaN until propagated or supplied by a covariance solve

        Sβ[N] = deepcopy(Qfβ)
        S[N] = deepcopy(Qf)
        P⁻[1] = deepcopy(P0)

        TY = eltype(P0)
        return new{TY}(A, B, G, C, H, Qfβ, Qf, Qβ, Q, R, P0,
            L, K, Sβ, S, P⁻, P⁺, Σ,
            zero(TY))
    end
end

#---------------------------------------#
#--------------- Soffc -----------------#
#---------------------------------------#

"""
    Soffc{TY}

Container for stochastic optimal feedforward-feedback control.
`build_soffc` resolves the backend request in `soffc.formulation`.
After solving, read the trajectory in `soffc.sol`, the expected cost in
`soffc.cost` and the available matrices and gains in `soffc.lqg` (`P⁻`, `P⁺`, `S`, `Σ`, `K`, `L`).

Solved either as the complete SOFFC NLP (`solve!(soffc)`), or by the bi-level
approximation: restricting the policy search to the family of SOOC solutions
whose covariance cost is weighted by `1 - λ`, always completed by an LQG layer
(`solve!(soffc; λ)` for a fixed `λ ∈ [0, 1]`, `solve!(soffc; bilevel_approx=true)`
to minimise the resulting closed-loop LQG expected cost over `λ`). The latter
supports explicit sensory delays `par.δ > 0`; its open-loop problem is kept in
`soffc.sooc` (built on the first such solve).
The `lqg` field is `nothing` until an initial guess or a solve builds it.
"""
mutable struct Soffc{TY<:Real}
    problem_name::String

    data::ProblemData
    fun::Funcs
    lqg::Union{Nothing,Lqg}
    mod::JuMP.Model
    ini::Union{Nothing,Iniguess}   # nothing until the first solve! (or build_iniguess)
    sol::SoffcSolution

    cost::TY  # expected cost of the SOFFC solution
    solved::Bool  # whether the last solve! converged (see is_solved)
    λ::TY     # λ of the last bi-level (fixed-λ or searched) solve; NaN after a complete solve

    backend::AbstractBackend  # how the NLP is modelled/solved (see JuMPBackend)
    formulation::Symbol  # Resolved SOFFC formulation for this problem
    chance_bounds::Bool

    # Internal "built-with" state of the current JuMP model (rebuild detection)
    chol::Bool
    helper_path::Symbol       # :tracing | :oracle
    autoscale::Union{Bool,Symbol} # :P scales both P and Σ, :S scales S, true scales both groups
    scale_p::Vector{TY}       # variable-facing scale for `p` and `σ`
    scale_s::Vector{TY}       # variable-facing scale for `s`

    sooc::Union{Nothing,Sooc}  # open-loop problem of the bi-level approximation
    matrix_bounds::NamedTuple
end

#---------------------------------------#
#---------------- Traj -----------------#
#---------------------------------------#

"""
    Traj(soffc; n=100)
    Traj(sooc; n=100)
    Traj(deter)

Pre-allocated container for `n` Monte-Carlo closed-loop (soffc) or open-loop
(sooc) trajectories, or for the single noise-free trajectory of a `Det`.
`xs` and `us` are 3-D arrays (nx × N × n, nu × N × n);
`x̂s` and `x̂̄` hold the corresponding filter-estimate trajectories and their sample mean.
`P⁻` and `P⁺` (nx × nx × N) hold the empirical a priori (`Cov(x − x̂⁻)`) and
a posteriori (`Cov(x − x̂⁺)`) estimation-error covariances (for `Sooc`, both
equal the empirical open-loop state covariance `Cov(x)` since there is no
measurement update), and `Σ` (nx × nx × N) holds the empirical a posteriori
state-estimate covariance `Cov(x̂⁺)` (SOFFC).
"""
mutable struct Traj{TY<:Real}
    n::Int
    t::Vector{TY}

    xs::Array{TY,3}   # nx × N × n
    x̄::Matrix{TY}      # nx × N
    x̂s::Array{TY,3}   # nx × N × n  — filter estimate trajectories (a posteriori x̂⁺)
    x̂̄::Matrix{TY}      # nx × N      — sample mean filter estimate
    us::Array{TY,3}   # nu × N × n
    ū::Matrix{TY}       # nu × N
    P⁻::Array{TY,3}   # nx × nx × N — empirical a priori estimation-error (SOFFC) or open-loop (SOOC) covariance
    P⁺::Array{TY,3}   # nx × nx × N — empirical a posteriori estimation-error (SOFFC) or open-loop (SOOC) covariance
    Σ::Array{TY,3}    # nx × nx × N — empirical a posteriori state-estimate covariance (SOFFC)
    costs::Vector{TY}

    function Traj(soffc::Soffc; n::Int=100)
        (; N, nx, nu) = soffc.data.dim
        T = soffc.data.T
        t = collect(range(0.0, T; length=N))
        return new{eltype(t)}(
            n, t,
            zeros(nx, N, n), zeros(nx, N),
            zeros(nx, N, n), zeros(nx, N),
            zeros(nu, N, n), zeros(nu, N),
            zeros(nx, nx, N), zeros(nx, nx, N), zeros(nx, nx, N),
            zeros(n))
    end

    function Traj(sooc::Sooc; n::Int=100)
        (; N, nx, nu) = sooc.data.dim
        T = sooc.data.T
        t = collect(range(0.0, T; length=N))
        TY = eltype(t)
        return new{TY}(
            n, t,
            zeros(TY, nx, N, n), zeros(TY, nx, N),          # xs, x̄  (populated by simulate!)
            fill(TY(NaN), nx, 1, 1), fill(TY(NaN), nx, 1),  # x̂s, x̂̄  (unused)
            fill(TY(NaN), nu, 1, 1), fill(TY(NaN), nu, 1),  # us, ū   (ū set by simulate!)
            zeros(TY, nx, nx, N), zeros(TY, nx, nx, N),     # P⁻, P⁺ (both empirical Cov(x))
            fill(TY(NaN), nx, nx, 1),                       # Σ (unused)
            zeros(TY, n))
    end

    # Deterministic (noise-free) simulation: a single trajectory, see simulate!(traj, det)
    function Traj(det::Det)
        (; N, nx, nu) = det.data.dim
        t = collect(range(0.0, det.data.T; length=N))
        TY = eltype(t)
        return new{TY}(
            1, t,
            zeros(TY, nx, N, 1), zeros(TY, nx, N),          # xs, x̄  (populated by simulate!)
            fill(TY(NaN), nx, 1, 1), fill(TY(NaN), nx, 1),  # x̂s, x̂̄  (unused)
            fill(TY(NaN), nu, 1, 1), zeros(TY, nu, N),      # us (unused), ū
            fill(TY(NaN), nx, nx, 1), fill(TY(NaN), nx, nx, 1), fill(TY(NaN), nx, nx, 1), # P⁻, P⁺, Σ (unused)
            zeros(TY, 1))
    end
end
