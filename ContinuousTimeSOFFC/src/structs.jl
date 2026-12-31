"""
    AbstractParams

Supertype of the scalar-parameter container of a `Problem` (`prob.par`), built
from the user's `NamedTuple` and changed with [`set_par!`](@ref).
"""
abstract type AbstractParams end

#---------------------------------------#
#------------ Dimensions ---------------#
#---------------------------------------#

"""
    Dimensions(; N, nx, nu, nw=0, ny=0, nn=ny, nξ=0, Nmeshes=N, Nnodes=1)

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
    Nmeshes::Int
    Nnodes::Int

    function Dimensions(; N, nx, nu, nw=0, ny=0, nn=ny, nξ=0, Nmeshes=N, Nnodes=1)
        N >= 2 && nx > 0 && nu > 0 && nw >= 0 && ny >= 0 ||
            throw(ArgumentError("Require N ≥ 2, nx and nu positive, nw and ny nonnegative"))
        Nmeshes >= 1 && Nnodes >= 1 || throw(ArgumentError("Nmeshes and Nnodes must be positive"))
        nn == ny || throw(DimensionMismatch("Expected nn = ny, got $nn and $ny"))
        0 <= nξ <= nx || throw(ArgumentError("Expected 0 ≤ nξ ≤ nx"))
        ns = nx - nξ
        new(N, nx, nu, nw, ny, nn, nξ, ns, nx * (nx + 1) ÷ 2, 1:ns, ns+1:nx, Nmeshes, Nnodes)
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
- `Iniguess(x, u, t, a, b, c, g, h; K, L, s, p, σ, ẋ, u_mid, L_mid)` —
  from arrays; covariance, LQG and `ẋ` fields are keyword-optional (default `nothing`).
- `Iniguess(x, u, t, a, b, c, g, h, K, L, s, p, σ; ẋ)` — fully specified.

`p` is the open-loop covariance `vech(P)` for a `Sooc`, the estimation-error
covariance for a `Soffc`, and `nothing` for a `Det`.

The `a`/`b`/`c`/`g`/`h` arrays span the *full* nnz sets. When the `:tracing`
path needs guesses restricted to the `:varying` entries (matching its shrunk
JuMP variables — see `classify_entries`), it slices them on the fly with the
`idxA_var`/… index vectors stored in `Funcs`, e.g. `ini.a[fun.idxA_var, :]`.
"""
struct Iniguess{TY<:Real}
    # Primary trajectory
    x::Matrix{TY}   # nx × N mean states (x = [s; ξ])
    u::Matrix{TY}
    t::Vector{TY}

    # Jacobian / noise helper variables (for constraint linearisation)
    a::Matrix{TY}   # nnz(A) × N
    b::Matrix{TY}   # nnz(B) × N
    c::Matrix{TY}   # nnz(C) × N
    g::Matrix{TY}   # nnz(G) × N
    h::Matrix{TY}   # nnz(H) × N

    # LQG gain / Riccati quantities (SOFFC only)
    K::Union{Nothing, Array{TY,3}}  # Kalman gain
    L::Union{Nothing, Array{TY,3}}  # LQ control gain
    s::Union{Nothing, Matrix{TY}}   # vech(S) — cost-to-go Riccati
    p::Union{Nothing, Matrix{TY}}   # vech(P) — open-loop (SOOC) or estimation (SOFFC) covariance
    σ::Union{Nothing, Matrix{TY}}   # vech(Σ) — state-estimate covariance

    # Oracle path needs it
    ẋ::Union{Nothing, Matrix{TY}}   # nx × N

    # Exact control and held gain samples on transfer between reduced midpoint problems.
    u_mid::Union{Nothing, Matrix{TY}}
    L_mid::Union{Nothing, Array{TY,3}}

    # ---- General array constructor (covariance, LQG and ẋ fields are optional keywords) ----
    function Iniguess(x::Matrix{TY}, u::Matrix{TY}, t::Vector{TY},
                      a::Matrix{TY}, b::Matrix{TY}, c::Matrix{TY},
                      g::Matrix{TY}, h::Matrix{TY};
                      K::Union{Nothing,Array{TY,3}} = nothing,
                      L::Union{Nothing,Array{TY,3}} = nothing,
                      s::Union{Nothing,Matrix{TY}}  = nothing,
                      p::Union{Nothing,Matrix{TY}}  = nothing,
                      σ::Union{Nothing,Matrix{TY}}  = nothing,
                      ẋ::Union{Nothing,Matrix{TY}}  = nothing,
                      u_mid::Union{Nothing,Matrix{TY}} = nothing,
                      L_mid::Union{Nothing,Array{TY,3}} = nothing) where {TY<:Real}
        return new{TY}(x, u, t, a, b, c, g, h,
                       K, L, s, p, σ, ẋ, u_mid, L_mid)
    end

    # ---- Fully-specified constructor (all LQG fields required, ẋ optional) ----
    function Iniguess(x::Matrix{TY}, u::Matrix{TY}, t::Vector{TY},
                      a::Matrix{TY}, b::Matrix{TY}, c::Matrix{TY},
                      g::Matrix{TY}, h::Matrix{TY},
                      K::Array{TY,3}, L::Array{TY,3},
                      s::Matrix{TY},  p::Matrix{TY},  σ::Matrix{TY};
                      ẋ::Union{Nothing,Matrix{TY}}  = nothing) where {TY<:Real}
        return new{TY}(x, u, t, a, b, c, g, h,
                       K, L, s, p, σ, ẋ, nothing, nothing)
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
    nlp::Any
end
DetSolution(x,u,t,T) = DetSolution(x,u,t,T,nothing)
DetSolution{TY}(x,u,t,T) where {TY<:Real} = DetSolution{TY}(x,u,t,T,nothing)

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
    nlp::Any
end
SoocSolution(x,u,p,t,T) = SoocSolution(x,u,p,t,T,nothing)
SoocSolution{TY}(x,u,p,t,T) where {TY<:Real} = SoocSolution{TY}(x,u,p,t,T,nothing)

"""
    SoffcSolution

Solution of a `Soffc` problem: mean states `x` (nx×N), controls `u` (nu×N), the
estimation-error covariance `p = vech(P)`, node times `t` and horizon `T`.
Each column of `s` stores `vech(S)` for the cost-to-go and each column of
`σ` stores `vech(Σ)` for the estimate covariance. A missing matrix is
`nothing`. Reduced Exa solves may supply both.
The same quantities as matrices, with gains `K` and `L`, are in
`soffc.lqg`. Reduced Exa solutions also expose the native signals in
`soffc.sol.nlp`, including the original midpoint controls and moment grid.
All other methods leave `nlp` as `nothing`. The feedback gains in `L`
(nu×nx×N) are sampled at the nodes.
"""
mutable struct SoffcSolution{TY<:Real} <: AbstractSolution
    x::Matrix{TY}
    u::Matrix{TY}
    p::Matrix{TY}
    s::Union{Nothing,Matrix{TY}}
    σ::Union{Nothing,Matrix{TY}}
    t::Vector{TY}
    T::TY
    nlp::Any
    L::Union{Nothing,Array{TY,3}}
end
SoffcSolution(x,u,p,s,σ,t,T,nlp=nothing) = SoffcSolution(x,u,p,s,σ,t,T,nlp,nothing)
SoffcSolution{TY}(x,u,p,s,σ,t,T,nlp=nothing) where {TY<:Real} = SoffcSolution{TY}(x,u,p,s,σ,t,T,nlp,nothing)

_placeholder_t(T, N) = collect(range(0.0, T; length=N))
DetSolution(dim::Dimensions; T=1.0, N=dim.N) =
    DetSolution(fill(1e-6, dim.nx, N), fill(1e-6, dim.nu, N), _placeholder_t(T, N), float(T))
SoocSolution(dim::Dimensions; T=1.0, N=dim.N) =
    SoocSolution(fill(1e-6, dim.nx, N), fill(1e-6, dim.nu, N), fill(1e-6, dim.nc, N),
        _placeholder_t(T, N), float(T))
SoffcSolution(dim::Dimensions; T=1.0, N=dim.N) =
    SoffcSolution(fill(1e-6, dim.nx, N), fill(1e-6, dim.nu, N), fill(1e-6, dim.nc, N),
        fill(1e-6, dim.nc, N), nothing, _placeholder_t(T, N), float(T))

#---------------------------------------#
#--------------- Funcs -----------------#
#---------------------------------------#

"""
    Funcs

Runtime-generated functions compiled from the symbolic problem description.
All functions are built by `build_problem` and should not be constructed manually.

The boolean field `has_massmatrix` is set to `true` when the user `dynamics`
function returns a 3-tuple `(f_rhs, G_rhs, M)`; downstream builders use it to
auto-switch `helper_path` to `:oracle` (the tracing path cannot represent the
implicit dynamics ``M(x)\\,dx = f_{\\text{rhs}}\\,dt + G_{\\text{rhs}}\\,dw``).

`oracle_fun = (; det, sooc, soffc)` holds the node residual maps of the `:oracle`
path, one per problem kind, `(x, u, t, x̄, p) -> [f; A?; B?; G?; C?; H?; ℓ]` (see
`_node_residuals`): one cse'd compiled function each for standard dynamics, an
`MMResidual` (one factorisation of the SPD mass sub-block per call) for
mass-matrix dynamics. `soffc` is `nothing` without outputs.
"""
mutable struct Funcs{TF<:Function, TO, TG<:Function,
                     TA<:Function, TB <: Union{Function, Nothing}, TC <: Union{Function, Nothing}, TH <: Union{Function, Nothing},
                     TL<:Function, TP<:Function,
                     TQ<:Function, TQF<:Function, TR<:Function,
                     TIH <: Union{Function, Nothing}, TIR <: Union{Function, Nothing},
                     TNoise, TN, TOracle, TConstraints}

    f_fun::TF       # drift:            (x, u, t, x̄, p) -> Vector
    g_fun::TO       # observation:      (x, t, x̄, p)        -> Vector; Nothing when outputs not provided
    G_fun::TG       # diffusion matrix: (x, u, t, x̄, p) -> Vector (nzval)

    A_fun::TA       # ∂f/∂x nzval
    B_fun::TB       # ∂f/∂u nzval
    C_fun::TC       # ∂g/∂x nzval; Nothing when outputs not provided
    H_fun::TH       # observation-noise nzval; Nothing when outputs not provided
    noise_maps::TNoise  # Lazy Jacobians of process and observation noise for noise_order=1

    ℓ_fun::TL       # running cost (scalar)
    ϕ_fun::TP       # terminal cost (scalar)

    Q_fun::TQ       # vech of running state-cost Hessian/matrix
    Qf_fun::TQF     # vech of terminal state-cost Hessian/matrix
    R_fun::TR       # vech of control-cost Hessian/matrix
    N_fun::TN       # vec(½ ℓ_xu), or nothing when mixed curvature vanishes
    invR_fun::TIR   # vech of R⁻¹
    invHH_fun::TIH  # vech of (H H')⁻¹; Nothing when outputs not provided

    # Structural non-zero index sets (CartesianIndex into the full matrix)
    i_nnzA::Vector{CartesianIndex{2}} 
    i_nnzB::Vector{CartesianIndex{2}}
    i_nnzC::Vector{CartesianIndex{2}}
    i_nnzG::Vector{CartesianIndex{2}}
    i_nnzH::Vector{CartesianIndex{2}}

    # Varying and fixed (parameter-only, folded on the :tracing path) entries of the
    # Jacobians, as indices in A_fun(...) output order (their positions: i_nnzA[idxA_var])
    idxA_var::Vector{Int}; idxA_fix::Vector{Int}
    idxB_var::Vector{Int}; idxB_fix::Vector{Int}
    idxC_var::Vector{Int}; idxC_fix::Vector{Int}
    idxG_var::Vector{Int}; idxG_fix::Vector{Int}
    idxH_var::Vector{Int}; idxH_fix::Vector{Int}

    # Lower-triangular non-zero index sets for symmetric cost matrices
    i_nnzQ::Vector{CartesianIndex{2}}
    i_nnzQf::Vector{CartesianIndex{2}}
    i_nnzR::Vector{CartesianIndex{2}}
    i_nnzinvR::Vector{CartesianIndex{2}}
    i_nnzinvHH::Vector{CartesianIndex{2}}

    R_is_constant::Bool  # Whether R has no state/control/time-dependent entries
    HH_is_constant::Bool # Whether H*Hᵀ has no state/control/time-dependent entries

    has_massmatrix::Bool # Whether dynamics are provided through a mass-matrix implicit expression

    uses_mean::Bool      # True if any user callback accepts the nominal mean state x̄

    # Node residual maps of the :oracle path, per problem kind: (; det, sooc, soffc)
    oracle_fun::TOracle
    constraints::TConstraints    # Compiled state constraints and target coordinates

    # User-supplied maps (dynamics, costs, outputs, path, terminal) and build options, kept so a
    # non-JuMP backend (ExaBackend) can trace them itself.
    user_fun::Any
end

#---------------------------------------#
#----------- Parameters ----------------#
#---------------------------------------#
struct Params{T <: NamedTuple} <: AbstractParams
    data::T
end

# Extend methods for the Wrapper type Params
function Base.getproperty(p::Params, s::Symbol)
    s === :T && !haskey(p, :T) && throw(ArgumentError(
        "Free time p.T is a decision variable and cannot be used in a bound or P0 function"))
    return getproperty(getfield(p, :data), s)
end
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
    # Equal limits fix T at par.T. Otherwise T is a decision variable with initial guess par.T.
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
#------- OrthogonalCollocation ---------#
#---------------------------------------#

"""
    OrthogonalCollocation(Nnodes, Nmeshes; type=:gausslegendre)

Collocation grid over `Nmeshes` **uniform** mesh intervals, each containing
`Nnodes` collocation points. `type` is `:gausslegendre`, `:gaussradau` or
`:gaussradau_backward`.

## The two Gauss-Radau grids

Gauss-Radau nodes are asymmetric, so the scheme is L-stable in one time
direction only — and a single shared grid forces one choice for every variable.
Depending on the problem, the user may want to use the left- or right-inclusive
Gauss-Radau nodes.

`:gausslegendre` nodes are symmetric, so no such choice arises but it is A-stable.

## Time-grid design

The mesh intervals are uniform so the half-interval length is simply `dt/2`
where `dt = T/Nmeshes`.  The collocation *nodes* within each interval are
however non-uniformly spaced (Gauss points), so the full node time-vector is
non-trivial and is precomputed in dimensionless form:

    time_vector = T .* time_coeffs     # physical node times
    dt          = T / Nmeshes          # mesh step (same for all intervals)

Call `collocation_times(colloc, T)` to obtain both for a given horizon `T`.
`T` may be a `Float64` or a JuMP parameter — the broadcast multiply is valid
in both cases.

## Fields
| Field         | Description |
|---------------|-------------|
| `Nnodes`      | collocation nodes per mesh interval |
| `Nmeshes`     | number of uniform mesh intervals |
| `w`           | quadrature weights |
| `τ`           | collocation nodes in `[-1, 1]` |
| `τ_disc`      | the mesh's full node list (`[-1, +1]` for Gauss-Radau; `[-1, τ_end]` with `τ_end < +1` for `:gausslegendre`) |
| `D`           | differentiation matrix |
| `direction`   | `:forward` or `:backward` (Gauss-Radau only) |
| `colloc_pos`  | local positions, within a mesh, that are collocation points |
| `N`           | total grid-point count |
| `time_coeffs` | dimensionless node positions in `[0,1]`: `time_vector = T .* time_coeffs` |
| `get_col`     | `k -> range` of collocation-point indices in mesh `k` |
| `get_range`   | `k -> range` of all grid-point indices spanning mesh `k` |
"""
mutable struct OrthogonalCollocation
    Nnodes::Int
    Nmeshes::Int

    w::Vector{Float64}       # quadrature weights
    τ::Vector{Float64}       # collocation nodes in [-1, 1]
    τ_disc::Vector{Float64}  # vcat(-1, τ)
    D::Matrix{Float64}       # differentiation matrix

    N::Int                   # total grid-point count

    # Dimensionless node positions in [0,1]: physical times = T .* time_coeffs.
    time_coeffs::Vector{Float64}

    get_col::Function    # k -> collocation-point index range in mesh k
    get_range::Function  # k -> full index range (boundary + colloc) in mesh k

    direction::Symbol           # :forward | :backward (Gauss-Radau only)
    colloc_pos::UnitRange{Int}  # local mesh positions that are collocation points

    function OrthogonalCollocation(Nnodes, Nmeshes;
                                   type::Symbol=:gausslegendre)
        # `:gaussradau_backward` is the left-inclusive (mirrored) Radau grid; it
        # shares :gaussradau's mesh layout, only the node positions differ.
        direction = type == :gaussradau_backward ? :backward : :forward
        type      = type == :gaussradau_backward ? :gaussradau : type

        τ, w = get_collocation_points(Nnodes; type=type)

        if type == :gaussradau && direction == :backward
            # Left-inclusive nodes: mirror of Radau IIA. The mesh node list still
            # runs -1 … +1, but the collocation points are the first Nnodes of
            # them (they include the mesh LEFT end and exclude the right one),
            # which makes the scheme L-stable for a backward integration.
            τ          = -reverse(τ)
            w          = reverse(w)
            τ_disc     = vcat(τ, 1.0)
            colloc_pos = 1:Nnodes
        else
            τ_disc     = vcat(-1.0, τ)
            colloc_pos = 2:Nnodes+1
        end
        D = get_differentiation_matrix(τ_disc, colloc_pos)

        # Dimensionless uniform mesh boundaries b[k] = k/Nmeshes ∈ [0,1].
        b = [k / Nmeshes for k in 0:Nmeshes]

        if type == :gausslegendre
            N = (Nnodes + 1) * Nmeshes + 1
            time_coeffs = vcat(
                vec([tau2time(τ_disc[j], b[k], b[k+1])
                     for j in 1:Nnodes+1, k in 1:Nmeshes]),
                1.0)
            get_col   = k -> (k-1)*(Nnodes+1)+2 : k*(Nnodes+1)
            get_range = k -> (k-1)*(Nnodes+1)+1 : k*(Nnodes+1)+1

        elseif type == :gaussradau
            N = Nnodes * Nmeshes + 1
            time_coeffs = vcat(
                vec([tau2time(τ_disc[j], b[k], b[k+1])
                     for j in 1:Nnodes, k in 1:Nmeshes]),
                1.0)
            # Collocation points sit at local positions `colloc_pos` of each mesh:
            # 2:Nnodes+1 forward (right-inclusive), 1:Nnodes backward (left-inclusive).
            off       = first(colloc_pos) - 1
            get_col   = k -> (k-1)*Nnodes+1+off : k*Nnodes+off
            get_range = k -> (k-1)*Nnodes+1 : k*Nnodes+1

        else
            error("Unknown collocation type $(type). Choose :gausslegendre or :gaussradau.")
        end

        return new(Nnodes, Nmeshes, w, τ, τ_disc, D, N, time_coeffs,
                   get_col, get_range, direction, colloc_pos)
    end
end

"""
    collocation_times(colloc, T) -> (dt, time_vector)

Return the two time-grid quantities needed to build a collocation JuMP model:

- `dt = T / Nmeshes`               — uniform mesh step (same for all intervals)
- `time_vector = T .* time_coeffs` — physical node times (length `N`, non-uniform
                                      due to Gauss nodes within each interval)

The half-interval length used in collocation constraints is simply `dt / 2`
(valid because the mesh is uniform), and should be computed at the call site.

`T` may be a plain `Float64` **or** a JuMP parameter/expression — the broadcast
multiply `T .* time_coeffs` is valid in both cases.

All other collocation quantities (`τ_disc`, `D`, `w`, `get_col`, `get_range`)
are read directly from the `colloc` struct fields.
"""
function collocation_times(colloc::OrthogonalCollocation, T)
    dt          = T / colloc.Nmeshes
    time_vector = T .* colloc.time_coeffs
    return dt, time_vector
end

#---------------------------------------#
#------------ Solve options ------------#
#---------------------------------------#

"""
    SolveOptions

The solver-agnostic options of `solve!`, with their per-call defaults. Built from
the `solve!` keywords and passed down internally; every backend translates them.

`iterative = true` re-solves the model already built for the problem, starting
from the previous solution, after e.g. a `set_par!`: the JuMP model is updated in
place (parameters and start values); with `ExaBackend` the cached Exa engine is
re-solved by `resolve!` (parameters and initial condition updated), unless the
structure or the solver options changed, in which case it is rebuilt.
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
#---------------- Det ------------------#
#---------------------------------------#

"""
    Det{TY}

Container for the deterministic optimal control problem (noise ignored): the mean
trajectory minimising `∫ℓ + ϕ`. Built by `build_det`; results in `deter.sol.x`,
`deter.sol.u` and `deter.cost`. Its solution is the recommended starting point of a
SOFFC initial guess (`build_iniguess(soffc, deter.sol)`).
"""
mutable struct Det{TY<:Real}
    problem_name::String

    data::ProblemData
    fun::Funcs
    mod::JuMP.Model
    engine::Any   # ExaBackend: cached ContinuousTimeSOFFCExa engine (for `iterative = true`), else nothing
    exa_stats::Union{Nothing,NamedTuple}  # last Exa solve, independent of engine reuse
    ini::Union{Nothing,Iniguess}   # nothing until the first solve! (or build_iniguess)
    sol::DetSolution

    cost::TY  # ∫ℓ + ϕ along the solution
    solved::Bool  # whether the last solve! converged (see is_solved)

    backend::AbstractBackend  # how the NLP is modelled/solved (see JuMPBackend, ExaBackend)
    discretization::Symbol

    # Internal "built-with" state of the current JuMP model (rebuild detection)
    helper_path::Symbol

    colloc::Union{Nothing, OrthogonalCollocation}
end

#---------------------------------------#
#--------------- Sooc -----------------#
#---------------------------------------#

"""
    Sooc{TY}

Container for the stochastic optimal open-loop control (SOOC)
problem. Built by `build_sooc`; results in `sooc.sol.x/u/p` and `sooc.cost`.
"""
mutable struct Sooc{TY<:Real}
    problem_name::String

    data::ProblemData
    fun::Funcs
    mod::JuMP.Model
    engine::Any   # ExaBackend: cached ContinuousTimeSOFFCExa engine (for `iterative = true`), else nothing
    exa_stats::Union{Nothing,NamedTuple}  # last Exa solve, independent of engine reuse
    ini::Union{Nothing,Iniguess}   # nothing until the first solve! (or build_iniguess)
    sol::SoocSolution

    cost::TY  # expected cost: ∫(ℓ + tr(QP)) + ϕ + tr(Qf P_N)
    solved::Bool  # whether the last solve! converged (see is_solved)

    backend::AbstractBackend  # how the NLP is modelled/solved (see JuMPBackend, ExaBackend)
    discretization::Symbol  # :euler | :trapz | :euler_implicit | :gausslegendre | :gaussradau | :gaussradau_backward

    # Internal "built-with" state of the current JuMP model (rebuild detection)
    chol::Bool
    helper_path::Symbol       # :tracing | :oracle (effective: :oracle forced for mass-matrix dynamics)
    autoscale::Bool           # autoscale: rescale the P variables and rows
    scale_p::Vector{TY}       # variable-facing scale for `p`

    colloc::Union{Nothing, OrthogonalCollocation}
    matrix_bounds::NamedTuple
end

#---------------------------------------#
#---------------- Lqg ------------------#
#---------------------------------------#

"""
    Lqg

Time-varying LQG problem linearised around a nominal trajectory, together with
its Riccati solution `S`/`P` and Kalman/LQ gain matrices `K`/`L`.

Constructed by `build_lqg`; fields are populated by `solve!(lqg)`.
"""
mutable struct Lqg{TY<:Real}
    tspan::Vector{TY}

    # System matrices (time-varying)
    A::Vector{Matrix{TY}}
    B::Vector{Matrix{TY}}
    G::Vector{Matrix{TY}}
    C::Vector{Matrix{TY}}
    H::Vector{Matrix{TY}}

    # Cost matrices
    Q::Vector{Matrix{TY}}
    R::Vector{Matrix{TY}}
    Qf::Matrix{TY}

    P0::Matrix{TY}          # initial estimation error covariance

    # Solution fields (filled by solve!)
    L::Vector{Matrix{TY}}   # LQ control gains
    K::Vector{Matrix{TY}}   # Kalman gains
    S::Vector{Matrix{TY}}   # cost-to-go (Riccati)
    P::Vector{Matrix{TY}}   # estimation error covariance (Riccati)
    Σ::Vector{Matrix{TY}}   # closed-loop state estimate covariance

    cost::TY

    discretization::Symbol
    continuous_riccati::Bool  # ODE samples use S(t) at the same time as the coefficients

    function Lqg(tspan, A, B, G, C, H, Q, R, Qf, P0, discretization)
        N  = length(tspan)
        nx = size(A[1], 1)
        nu = size(B[1], 2)
        ny = size(C[1], 1)

        L  = [zeros(nu, nx) for _ in 1:N]
        K  = [zeros(nx, ny) for _ in 1:N]
        S  = [zeros(nx, nx) for _ in 1:N]
        P  = [zeros(nx, nx) for _ in 1:N]
        Σ  = [fill(eltype(P0)(NaN), nx, nx) for _ in 1:N]   # NaN until propagated or supplied by a covariance solve

        S[N]  = deepcopy(Qf)
        P[1]  = deepcopy(P0)

        TY = eltype(P0)
        return new{TY}(tspan, A, B, G, C, H, Q, R, Qf, P0,
                       L, K, S, P, Σ,
                       zero(TY), discretization, false)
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
`soffc.cost` and the available matrices and gains in `soffc.lqg` (`P`, `S`, `Σ`, `K`, `L`).
The `lqg` field is `nothing` until an initial guess or a solve builds it.
The `chance` field holds diagnostics for the last Exa chance solve and is `nothing` otherwise.
"""
mutable struct Soffc{TY<:Real}
    problem_name::String

    data::ProblemData
    fun::Funcs
    lqg::Union{Nothing,Lqg}
    mod::JuMP.Model
    engine::Any   # ExaBackend: cached ContinuousTimeSOFFCExa engine (for `iterative = true`), else nothing
    exa_stats::Union{Nothing,NamedTuple}  # last Exa solve, independent of engine reuse
    ini::Union{Nothing,Iniguess}   # nothing until the first solve! (or build_iniguess)
    sol::SoffcSolution

    cost::TY  # expected cost of the SOFFC solution
    solved::Bool  # whether the last solve! converged (see is_solved)

    backend::AbstractBackend  # how the NLP is modelled/solved (see JuMPBackend, ExaBackend)
    discretization::Symbol    # grid the problem is built on (from its backend)
    formulation::Symbol  # Resolved SOFFC formulation for this problem
    chance_bounds::Bool  # JuMP bound tightening
    chance::Union{Nothing,NamedTuple}  # Exa chance diagnostics from the last solve!

    # Internal "built-with" state of the current JuMP model (rebuild detection)
    chol::Bool
    helper_path::Symbol       # :tracing | :oracle (effective: :oracle forced for mass-matrix dynamics)
    autoscale::Union{Bool,Symbol} # :P scales both P and Σ, :S scales S, true scales both groups
    scale_p::Vector{TY}       # variable-facing scale for `p` and `σ`
    scale_s::Vector{TY}       # variable-facing scale for `s`

    colloc::Union{Nothing, OrthogonalCollocation}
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

The arrays `xs`, `x̂s`, `us`, `Σe`, `P`, `Σ` are initially allocated using the OCP grid size `N`,
but `simulate!` reallocates them to match the actual simulation grid (which may differ
from `N` when a custom `dt` is passed).  After `simulate!`, their shapes are:
  - `xs`, `x̂s`: (nx × Nsim × n)
  - `us`: (nu × Nsim × n)
  - `x̄`, `x̂̄`, `ū`: (nx/nu × Nsim) — sample means over trajectories at each time step
  - `ē = x̄ - x̂̄`: (nx × Nsim) — mean estimation error
  - `P`, `Σe`: (nx × nx × Nsim) — empirical estimation-error covariance `Cov(x−x̂)` (SOFFC) or open-loop state covariance `Cov(x)` (`P` only, SOOC)
  - `Σ`: (nx × nx × Nsim) — empirical state-estimate covariance `Cov(x̂)` (SOFFC)
where `Nsim` is the number of simulation time steps and `n` is the trajectory count.
"""
mutable struct Traj{TY<:Real}
    n::Int
    t::Vector{TY}

    xs::Array{TY, 3}   # nx × Nsim × n  — simulated state trajectories
    x̄::Matrix{TY}      # nx × Nsim      — sample mean state
    x̂s::Array{TY, 3}   # nx × Nsim × n  — filter estimate trajectories
    x̂̄::Matrix{TY}      # nx × Nsim      — sample mean filter estimate
    us::Array{TY, 3}   # nu × Nsim × n  — simulated control trajectories
    ū::Matrix{TY}      # nu × Nsim      — sample mean control
    ē::Matrix{TY}      # nx × Nsim      — sample mean estimation error
    Σe::Array{TY, 3}   # nx × nx × Nsim — empirical estimation-error covariance (alias of P for SOFFC)
    P::Array{TY, 3}    # nx × nx × Nsim — empirical estimation-error (SOFFC) or open-loop (SOOC) covariance
    Σ::Array{TY, 3}    # nx × nx × Nsim — empirical state-estimate covariance (SOFFC)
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
            zeros(nx, N),
            zeros(nx, nx, N),
            zeros(nx, nx, N),
            zeros(nx, nx, N),
            zeros(n))
    end

    # Deterministic (noise-free) simulation: a single trajectory, see simulate!(traj, det)
    function Traj(det::Det)
        (; N, nx, nu) = det.data.dim
        t = collect(range(0.0, det.data.T; length=N))
        TY = eltype(t)
        return new{TY}(
            1, t,
            zeros(TY, nx, N, 1), zeros(TY, nx, N),            # xs, x̄  (populated by simulate!)
            fill(TY(NaN), nx, 1, 1), fill(TY(NaN), nx, 1),    # x̂s, x̂̄  (unused)
            fill(TY(NaN), nu, 1, 1), zeros(TY, nu, N),        # us     (unused), ū
            fill(TY(NaN), nx, 1),                             # ē      (unused)
            fill(TY(NaN), nx, nx, 1),                         # Σe     (unused)
            fill(TY(NaN), nx, nx, 1),                         # P      (unused)
            fill(TY(NaN), nx, nx, 1),                         # Σ      (unused)
            zeros(TY, 1))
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
            fill(TY(NaN), nu, 1, 1), fill(TY(NaN), nu, 1),  # us     (unused), ū (reassigned by simulate!(traj, sooc))
            fill(TY(NaN), nx, 1),                           # ē      (unused)
            fill(TY(NaN), nx, nx, 1),                       # Σe     (unused)
            zeros(TY, nx, nx, N),                           # P      (empirical open-loop state covariance)
            fill(TY(NaN), nx, nx, 1),                       # Σ      (unused)
            zeros(TY, n))
    end

end
