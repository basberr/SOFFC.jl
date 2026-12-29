"""
    AbstractParams

Supertype of the parameter container `ocp.par` built from the user's
`NamedTuple` when constructing an [`Ocp`](@ref). Use [`set_par!`](@ref) to update it.
"""
abstract type AbstractParams end

#---------------------------------------#
#------------ Dimensions ---------------#
#---------------------------------------#

"""
    Dimensions(; N, ns, nξ=0, nu, ny=0, nw, nn=ny)

Hold all integer dimensions of the discrete-time optimal control problem.

| Field           | Meaning |
|-----------------|---------|
| `N`             | number of time grid nodes (`N - 1` time steps, `dt = T / (N - 1)`) |
| `ns`            | physical state dimension (may include delay-filter states) |
| `nξ`            | external uncertainty dimension |
| `nx`            | augmented state `ns + nξ` |
| `nu`            | control dimension |
| `nc`            | lower-triangular elements of the `nx × nx` covariance |
| `ny`            | observation dimension |
| `nw`            | motor-noise dimension |
| `nn`            | observation-noise dimension (must equal `ny`) |
"""
struct Dimensions
    N::Int

    ns::Int
    nξ::Int
    nx::Int
    nu::Int
    nc::Int
    ny::Int
    nw::Int
    nn::Int

    function Dimensions(; N, ns, nξ=0, nu, ny=0, nw, nn=ny)

        @assert N >= 2 "N must be at least 2 (the grid needs one interval)"
        @assert ny == nn "ny must equal nn (fold any rectangular H into a square Cholesky factor)"

        nx, nc = get_dims(ns, nξ)
        return new(N, ns, nξ, nx, nu, nc, ny, nw, nn)
    end
end

#---------------------------------------#
#-------------- Settings ---------------#
#---------------------------------------#


"""
    Settings(dim; kwargs...) -> Settings

Problem-level settings: bounds, initial/final states, disturbance statistics,
reference trajectory, and quadratic cost matrices.

All keyword arguments are optional; sensible defaults are supplied for every field.

# Keyword arguments

| Keyword | Default | Description |
|---------|---------|-------------|
| `umin`, `umax` | `-Inf`, `Inf` | Control bounds (length `nu`) |
| `smin`, `smax` | `±Inf` | Physical-state bounds (length `ns`) |
| `ξmin`, `ξmax` | `±Inf` | External-uncertainty bounds (length `nξ`) |
| `cmin`, `cmax` | `±Inf` | Element bounds (vech format) applied to both the covariance `P` and the SOFFC cost-to-go `S` (and `Σ`); the diagonal is floored at 0 (`ϵmin` with `chol`). With `chol = true` the bounds apply to the entries of the Cholesky factors |
| `s0` | `nothing` | Fix initial physical state (sets `s0min = s0max = s0`). Use `NaN` entries to leave individual dimensions free. Mutually exclusive with `s0min`/`s0max`. |
| `s0min`, `s0max` | `±Inf` | Box constraint on initial physical state |
| `P0` | `1e-6 I` | Initial state covariance (`ns × ns`) |
| `sf` | `nothing` | Fix terminal physical state. Mutually exclusive with `sfmin`/`sfmax`. |
| `sfmin`, `sfmax` | `±Inf` | Box constraint on terminal physical state |
| `μ` | `0` | Mean of `ξ`. Fixed `Vector{nξ}` or `(par) -> Vector{nξ}` |
| `Σ` | `1e-6I` | Covariance of `ξ`. Fixed `Matrix{nξ,nξ}` or `(par) -> Matrix{nξ,nξ}` |
| `ref` | `(t,T) -> 0` | Reference trajectory: `(t, T) -> Vector{nx}`, or `Vector{ns}` when `nξ > 0` and `Q` or `Qf` was given as `ns×ns` (zero-padded to `nx`) |
| `r` | `1.0` | Global cost rescaling factor (multiplies `ℓ`, `ϕ`, `Q`, `Qf`, `R`) |
| `Q` | `0` | Running state-cost matrix (`nx × nx`, or `ns × ns`: zero-padded) |
| `Qf` | `0` | Terminal state-cost matrix (`nx × nx`, or `ns × ns`: zero-padded) |
| `R` | `I` | Control-cost matrix (`nu × nu`) |
| `symb` | `()` | Tuple of parameter `Symbol`s used in auto-generated file names |
| `T` | `NaN` | Final time (can also be set in `Params`; `Params` takes priority) |

`μ` and `Σ` may be given as a fixed value or as a function `(par) -> value` of
the full tunable-parameter struct (as passed to `dynamics`/`costs`/`outputs`),
so any parameter can tune them. A function-valued `μ` is re-evaluated whenever
`set_par!` updates `par`, without a JuMP model rebuild.
"""
mutable struct Settings{TY<:Real,
    TR<:Function,
    TS<:Tuple{Vararg{Symbol}}}

    umin::Vector{TY}
    umax::Vector{TY}
    smin::Vector{TY}
    smax::Vector{TY}
    ξmin::Vector{TY}
    ξmax::Vector{TY}
    cmin::Vector{TY}
    cmax::Vector{TY}

    s0min::Vector{TY}
    s0max::Vector{TY}
    P0::Matrix{TY}
    sfmin::Vector{TY}
    sfmax::Vector{TY}

    μ::Union{Vector{TY},Function}     # mean of ξ:       fixed Vector, or (par) -> Vector
    Σ::Union{Matrix{TY},Function}     # covariance of ξ: fixed Matrix, or (par) -> Matrix
    ref::TR

    r::TY
    Q::Matrix{TY}
    Qf::Matrix{TY}
    R::Matrix{TY}

    symb::TS
    T::TY

    function Settings(dim::Dimensions;
        umin=nothing, umax=nothing,
        smin=nothing, smax=nothing,
        ξmin=nothing, ξmax=nothing,
        cmin=nothing, cmax=nothing,
        s0=nothing, s0min=nothing, s0max=nothing,
        P0=nothing,
        sf=nothing, sfmin=nothing, sfmax=nothing,
        μ=nothing, Σ=nothing, ref::TR=nothing,
        r=1.0,
        Q=nothing, Qf=nothing, R=nothing,
        symb=nothing, T=nothing) where {TR<:Union{Nothing,Function}}

        (; ns, nx, nξ, nc, nu) = dim

        umin = something(umin, fill(-Inf, nu))
        umax = something(umax, fill(Inf, nu))
        smin = something(smin, fill(-Inf, ns))
        smax = something(smax, fill(Inf, ns))
        ξmin = something(ξmin, fill(-Inf, nξ))
        ξmax = something(ξmax, fill(Inf, nξ))
        cmin = something(cmin, fill(-Inf, nc))
        cmax = something(cmax, fill(Inf, nc))
        if !isnothing(s0)
            (!isnothing(s0min) || !isnothing(s0max)) && error("Provide either s0 or s0min/s0max, not both.")
            s0min = s0
            s0max = s0
        end
        s0min = something(s0min, fill(-Inf, ns))
        s0max = something(s0max, fill(Inf, ns))
        P0 = something(P0, 1e-6 * eye(ns))
        @assert size(P0) == (ns, ns) "P0 must be ns×ns ($(ns)×$(ns)); for the full augmented covariance use Σ"
        if !isnothing(sf)
            (!isnothing(sfmin) || !isnothing(sfmax)) && error("Provide either sf or sfmin/sfmax, not both.")
            sfmin = sf
            sfmax = sf
        end
        sfmin = something(sfmin, fill(-Inf, ns))
        sfmax = something(sfmax, fill(Inf, ns))
        μ = something(μ, zeros(nξ))
        Σ = something(Σ, 1e-6 * eye(nξ))
        Q = something(Q, zeros(nx, nx))
        Qf = something(Qf, zeros(nx, nx))
        R = something(R, eye(nu))
        # Q/Qf given on the physical state only (ns×ns) are zero-padded to nx×nx,
        # each independently; the reference is then given on s too (Vector{ns}).
        pad_s = false
        if nξ > 0
            pad = M -> [M zeros(ns, nξ); zeros(nξ, nx)]
            size(Q) == (ns, ns) && (Q = pad(Q); pad_s = true)
            size(Qf) == (ns, ns) && (Qf = pad(Qf); pad_s = true)
        end
        if pad_s
            ref_inner = something(ref, (_...) -> zeros(ns))
            ref = let ri = ref_inner
                (args...) -> vcat(ri(args...), zeros(nξ))
            end
        else
            ref = something(ref, (_...) -> zeros(nx))
        end
        size(Q) == (nx, nx) || error("Q must be $(nx)×$(nx) (or $(ns)×$(ns), zero-padded); got $(size(Q)).")
        size(Qf) == (nx, nx) || error("Qf must be $(nx)×$(nx) (or $(ns)×$(ns), zero-padded); got $(size(Qf)).")
        symb = something(symb, ())
        T = something(T, NaN)

        # Float64, not derived from a user-supplied field: integer input (e.g.
        # s0 = [0, 0]) or structured input (P0 = 1e-2I(2)) is accepted, arrays are
        # converted to dense Float64 and function-valued fields are kept as they are.
        TY = Float64
        fl(v) = v isa Function ? v : v isa AbstractVector ? Vector{Float64}(v) : Matrix{Float64}(v)
        umin, umax, smin, smax, ξmin, ξmax, cmin, cmax = fl.((umin, umax, smin, smax, ξmin, ξmax, cmin, cmax))
        s0min, s0max, P0, sfmin, sfmax, μ, Σ, Q, Qf, R = fl.((s0min, s0max, P0, sfmin, sfmax, μ, Σ, Q, Qf, R))
        return new{TY,typeof(ref),typeof(symb)}(
            umin, umax, smin, smax, ξmin, ξmax, cmin, cmax,
            s0min, s0max, P0, sfmin, sfmax, μ, Σ, ref, r, Q, Qf, R, symb, T)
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
a priori estimation-error covariance `p = vech(P⁻)` and cost-to-go `s = vech(S)`
per node (nc×N), the closed-loop state-estimate covariance `σ = vech(Σ)` (nc×N,
only with chance bounds, else `nothing`), node times `t` and horizon `T`. The
same quantities as matrices, with the gains `K`, `L`, are in `soffc.lqg` (with
explicit delays `δ > 0` the LQG is delay-augmented and `p`, `s`, `σ` hold its
current-state block).
"""
mutable struct SoffcSolution{TY<:Real} <: AbstractSolution
    x::Matrix{TY}
    u::Matrix{TY}
    p::Matrix{TY}
    s::Matrix{TY}
    σ::Union{Nothing,Matrix{TY}}
    t::Vector{TY}
    T::TY
end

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
    tol::Float64 = 1e-6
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
Built by `build_funcs`; do not construct manually.

Unlike the continuous-time variant, `invR_fun` and `invHH_fun` are
absent — the discrete-time NLP uses explicit K and L decision variables.

The boolean field `has_massmatrix` is set to `true` when the user `dynamics`
function returns a 3-tuple `(f, G, M)`; downstream builders use it to
auto-switch `helper_path` to `:oracle` (the tracing path cannot represent the
implicit step `M(x_t)(x_{t+1}-x_t) = f\\,\\Delta t + G\\sqrt{\\Delta t}\\,\\omega_t`).

`oracle_fun = (; det, sooc, soffc)` holds the node residual maps of the `:oracle`
path, one per problem kind, `(x, u, t, xr, dt, p) -> [f; A?; B?; G?; C?; H?; ℓ]`
(see `_node_residuals`): one cse'd compiled function each for standard
dynamics, an `MMResidual` (one `M_sub` evaluation and Cholesky factorisation per
call) for mass-matrix dynamics. `soffc` is `nothing` without outputs.
"""
mutable struct Funcs{TF<:Function,TO,TG<:Function,
    TA<:Function,TB<:Union{Function,Nothing},TC<:Union{Function,Nothing},TH<:Union{Function,Nothing},
    TL<:Function,TP<:Function,
    TQ<:Function,TQF<:Function,TR<:Function,
    TOracle}

    f_fun::TF
    g_fun::TO       # Nothing when outputs not provided
    G_fun::TG

    A_fun::TA
    B_fun::TB
    C_fun::TC       # Nothing when outputs not provided
    H_fun::TH       # Nothing when outputs not provided

    ℓ_fun::TL
    ϕ_fun::TP

    Q_fun::TQ
    Qf_fun::TQF
    R_fun::TR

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
    # X_fun's output — per node with real x,u,t,xr for :varying, once at a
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
    # Whether the reference xᵣ is the mean state x̄ (build_funcs keyword `xref_mean`):
    # the maps keep xᵣ as an argument and every call site passes x̄ for it (see `_xr`).
    xref_mean::Bool
    # Node residual maps of the :oracle path, per problem kind: (; det, sooc, soffc)
    oracle_fun::TOracle
    # The user maps and build options: (; dynamics, costs, outputs, xref_mean,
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
#---------------- Ocp ------------------#
#---------------------------------------#

"""
    Ocp(dim, par, set)

Top-level container for an optimal control problem: dimensions, tunable
parameters, and settings.
"""
mutable struct Ocp{TParams<:AbstractParams,TSet<:Settings}
    dim::Dimensions
    par::TParams
    set::TSet

    function Ocp(dim::Dimensions, user_par::NamedTuple, set::TSet) where {TSet<:Settings}
        if haskey(user_par, :T) && hasproperty(set, :T) && !isnan(set.T)
            @warn "Time horizon :T is defined in both Params and Settings. Using the tunable value from Params."
        end
        required_par = (βsooc=1.0, βlqg=1.0, ϵmin=1e-6, δ=0.0, κ=1.645)
        # Integer values become Float64 (Bool flags are kept): Params keeps its field
        # types, so set_par!(…; k=15.5) on an Int k would throw an InexactError
        par = map(v -> v isa Integer && !(v isa Bool) ? Float64(v) : v, merge(required_par, user_par))
        par_struct = Params(par)
        return new{typeof(par_struct),TSet}(dim, par_struct, set)
    end

    function Ocp(dim::Dimensions, par::TParams, set::TSet) where {TParams<:AbstractParams,TSet<:Settings}
        return new{TParams,TSet}(dim, par, set)
    end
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

    ocp::Ocp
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

    ocp::Ocp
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
        Σ = [fill(eltype(P0)(NaN), nx, nx) for _ in 1:N]   # NaN until computed (chance_bounds)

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

Container for the Stochastic Optimal Feedback-Feedforward Control problem.
Built by `build_soffc`; results in `soffc.sol.x/u/p/s(/σ)`, `soffc.cost`, and as
matrices with the gains in `soffc.lqg` (`P⁻`, `P⁺`, `S`, `Σ`, `K`, `L`).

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

    ocp::Ocp
    fun::Funcs
    lqg::Union{Nothing,Lqg}
    mod::JuMP.Model
    ini::Union{Nothing,Iniguess}   # nothing until the first solve! (or build_iniguess)
    sol::SoffcSolution

    cost::TY  # expected cost of the SOFFC solution
    solved::Bool  # whether the last solve! converged (see is_solved)
    λ::TY     # λ of the last bi-level (fixed-λ or searched) solve; NaN after a complete solve

    backend::AbstractBackend  # how the NLP is modelled/solved (see JuMPBackend)
    chance_bounds::Union{Bool,Symbol}

    # Internal "built-with" state of the current JuMP model (rebuild detection)
    chol::Bool
    helper_path::Symbol       # :tracing | :oracle
    autoscale::Union{Bool,Symbol} # autoscale: false | true | :P | :S (rescale the P/S variables and rows)
    scale_p::Vector{TY}       # variable-facing scale for `p` and `σ`
    scale_s::Vector{TY}       # variable-facing scale for `s`

    sooc::Union{Nothing,Sooc}  # open-loop problem of the bi-level approximation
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
        (; N, nx, nu) = soffc.ocp.dim
        T = soffc.ocp.T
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
        (; N, nx, nu) = sooc.ocp.dim
        T = sooc.ocp.T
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
        (; N, nx, nu) = det.ocp.dim
        t = collect(range(0.0, det.ocp.T; length=N))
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
