# Public model construction and validation, shared by every formulation.

function _parse_dim(dim)
    dim isa NamedTuple || throw(ArgumentError("dim must be a NamedTuple, e.g. (; N=51, nx=2, nu=1)"))
    required = (:N, :nx, :nu)
    allowed = (required..., :nw, :ny, :nξ, :Nmeshes, :Nnodes)
    for key in required
        haskey(dim, key) || throw(ArgumentError("Missing required dimension `$key`"))
    end
    for (key, value) in pairs(dim)
        key in allowed || throw(ArgumentError("Unknown dimension `$key`. Expected one of $allowed"))
        value isa Integer && !(value isa Bool) || throw(ArgumentError("Dimension `$key` must be an integer"))
    end
    return Dimensions(; dim...)
end

_normalize_par(par::NamedTuple) = par
_normalize_par(::Nothing) = (;)
_normalize_par(par) = throw(ArgumentError("par must be a NamedTuple, e.g. (; σ=0.1), or nothing"))

"""A compiled model shared by the deterministic, SOOC and SOFFC formulations."""
struct Problem{D<:ProblemData,F<:Funcs}
    problem_name::String
    data::D
    fun::F
end

# Public array access must not bypass validation and JuMP model invalidation.
struct _ReadOnlyBound{N} <: AbstractArray{Float64,N}
    values::Array{Float64,N}
end
Base.size(a::_ReadOnlyBound) = size(a.values)
Base.IndexStyle(::Type{<:_ReadOnlyBound}) = IndexLinear()
Base.getindex(a::_ReadOnlyBound, i::Int) = a.values[i]
Base.setindex!(::_ReadOnlyBound, args...) = throw(ArgumentError(
    "Problem arrays are read-only. Use set_par! for parameter-dependent inputs or rebuild the problem."))

const _PROBLEM_FIELDS = (:dim, :par, :cost_scale, :T, :T_min, :T_max,
                         :chance_bounds, :chance_path, :chance_terminal, :target)

function Base.getproperty(prob::Problem, key::Symbol)
    key in _PROBLEM_FIELDS && return getproperty(prob.data, key)
    key in fieldnames(typeof(prob)) && return getfield(prob, key)
    value = getproperty(prob.data.bounds, key)
    return isnothing(value) ? nothing : _ReadOnlyBound(value)
end
Base.propertynames(prob::Problem, private::Bool=false) =
    (:problem_name, :data, :fun, _PROBLEM_FIELDS..., keys(prob.data.bounds)...)

function Base.show(io::IO, prob::Problem)
    d = prob.dim
    print(io, "Problem(", repr(prob.problem_name), ", N=", d.N, ", nx=", d.nx,
        ", nu=", d.nu, ", ny=", d.ny, ", nw=", d.nw, ", parameters=", keys(prob.par), ")")
end

function _shape(name, value, expected)
    size(value) == expected || throw(DimensionMismatch(
        "$name has size $(size(value)), expected $expected"))
    return value
end

function _box(lo, hi, n, name)
    lower = lo === nothing ? fill(-Inf, n) : Vector{Float64}(_shape("$(name)_min", lo, (n,)))
    upper = hi === nothing ? fill( Inf, n) : Vector{Float64}(_shape("$(name)_max", hi, (n,)))
    all(lower .<= upper) && all(lower .< Inf) && all(upper .> -Inf) ||
        throw(ArgumentError("Invalid bounds for $name"))
    return lower, upper
end

# A scalar constraint is a single row. Never broadcast a scalar over several rows.
function _constraint_bounds(lo, hi, name)
    lo === hi === nothing && return (Float64[], Float64[])
    lo isa Real && (lo = [lo])
    hi isa Real && (hi = [hi])
    for v in (lo, hi)
        v === nothing && continue
        v isa AbstractVector{<:Real} && !isempty(v) ||
            throw(ArgumentError("$name bounds must be real scalars or nonempty vectors"))
    end
    n = length(something(lo, hi))
    lower, upper = _box(lo, hi, n, name)
    for i in 1:n
        isfinite(lower[i]) || isfinite(upper[i]) ||
            throw(ArgumentError("$name row $i needs at least one finite bound"))
    end
    return lower, upper
end

# Only tracing tells us how many zero equalities a callback supplies.
# Use the same compiled row counts when set_par! resolves fresh bounds.
function _default_equalities!(bounds, rows)
    isnothing(rows) && return
    for (block, lo, hi) in (
        (rows.path, bounds.path_min, bounds.path_max),
        (rows.terminal, bounds.terminal_min, bounds.terminal_max),
        (rows.boundary, bounds.boundary_min, bounds.boundary_max),
    )
        isempty(lo) || continue
        fill!(resize!(lo, length(block)), 0.0)
        fill!(resize!(hi, length(block)), 0.0)
    end
end

function _endpoint(value, lo, hi, n, name)
    value === nothing && return (nothing, _box(lo, hi, n, name)...)
    isnothing(lo) && isnothing(hi) || throw(ArgumentError(
        "Use either $name or $(name)_min and $(name)_max"))
    x = Vector{Float64}(_shape(name, value, (n,)))
    any(isinf, x) && throw(ArgumentError("Use NaN for free components of $name"))
    return x, copy(x), copy(x)
end

function _resolve_bounds(dim, par, bounds_orig, free)
    # A decision variable has no value when these arrays are constructed.
    if free
        par = Params(Base.structdiff(getfield(par, :data), NamedTuple{(:T,)}))
    end
    (; nx, nu, idx_s, idx_ξ) = dim
    d = map(v -> v isa Function ? v(par) : v, bounds_orig)
    x_min, x_max = _box(d.x_min, d.x_max, nx, :x)
    u_min, u_max = _box(d.u_min, d.u_max, nu, :u)
    x0, x0_min, x0_max = _endpoint(d.x0, d.x0_min, d.x0_max, nx, :x0)
    xf, xf_min, xf_max = _endpoint(d.xf, d.xf_min, d.xf_max, nx, :xf)
    path_min, path_max = _constraint_bounds(d.path_min, d.path_max, :path)
    terminal_min, terminal_max = _constraint_bounds(d.terminal_min, d.terminal_max, :terminal)
    boundary_min, boundary_max = _constraint_bounds(d.boundary_min, d.boundary_max, :boundary)
    P0 = d.P0 === nothing ? 1e-6 * eye(nx) : Matrix{Float64}(_shape(:P0, d.P0, (nx, nx)))
    all(isfinite, P0) && issymmetric(P0) &&
        eigmin(Symmetric(P0)) >= -100eps(Float64) * max(1, opnorm(P0, Inf)) ||
        throw(ArgumentError("P0 must be symmetric and positive semidefinite"))
    iszero(view(P0, idx_s, idx_ξ)) || throw(ArgumentError(
        "P0 must have zero initial cross-covariance between physical states and ξ"))
    return (; x_min, x_max, u_min, u_max, x0, x0_min, x0_max, xf, xf_min, xf_max, P0,
        path_min, path_max, terminal_min, terminal_max, boundary_min, boundary_max)
end

function _validate_chance_rows(bounds, chance_path, chance_terminal)
    for (name, enabled, lo, hi) in (
        (:path, chance_path, bounds.path_min, bounds.path_max),
        (:terminal, chance_terminal, bounds.terminal_min, bounds.terminal_max))
        enabled isa Bool || throw(ArgumentError("chance_$name must be true or false"))
        enabled || continue
        isempty(lo) && throw(ArgumentError("chance_$name requires $name with explicit inequality bounds"))
        any(lo .== hi) && throw(ArgumentError("Cannot tighten a $name equality"))
    end
end

function _resolve_horizon(par, T, T_min, T_max)
    haskey(par, :T) && T !== nothing && throw(ArgumentError("Specify T only once"))
    T = Float64(something(T, get(par, :T, NaN)))
    isfinite(T) && T > 0 || throw(ArgumentError("Supply a finite positive T"))

    T_min = Float64(something(T_min, T))
    T_max = Float64(something(T_max, T))
    0 < T_min <= T <= T_max || throw(ArgumentError("Require 0 < T_min ≤ T ≤ T_max"))
    T_min < T_max && haskey(par, :T) &&
        throw(ArgumentError("Pass the free-time guess T to build_problem"))
    any(k -> haskey(par, k), (:T_min, :T_max)) &&
        throw(ArgumentError("Time bounds belong in build_problem"))
    return T, T_min, T_max
end

function _validate_parameters(p)
    isfinite(p.ϵmin) && p.ϵmin > 0 || throw(ArgumentError("ϵmin must be finite and positive"))
    isfinite(p.κ) && p.κ >= 0 || throw(ArgumentError("κ must be finite and nonnegative"))
    return p
end

_normalize_parameter(v) = v isa Integer && !(v isa Bool) ? Float64(v) : v
_copy_input(v) = v isa AbstractArray ? copy(v) : v

function ProblemData(dim::Dimensions, par::NamedTuple;
    T=nothing, T_min=nothing, T_max=nothing,
    x0=nothing, xf=nothing, P0=nothing,
    x_min=nothing, x_max=nothing,
    u_min=nothing, u_max=nothing,
    x0_min=nothing, x0_max=nothing,
    xf_min=nothing, xf_max=nothing,
    path_min=nothing, path_max=nothing,
    terminal_min=nothing, terminal_max=nothing,
    boundary_min=nothing, boundary_max=nothing,
    chance_bounds=false, chance_path=false, chance_terminal=false, target=nothing,
    symb=(), cost_scale=1.0)

    # Time horizon
    T, T_min, T_max = _resolve_horizon(par, T, T_min, T_max)

    # Model parameters
    defaults = (; T, ϵmin=1e-6, κ=1.645)
    params = _validate_parameters(Params(map(_normalize_parameter, merge(defaults, par))))

    # Bounds and initial covariance
    bounds_orig = map(_copy_input, (;
        x0, xf, P0,
        x_min, x_max, u_min, u_max,
        x0_min, x0_max, xf_min, xf_max,
        path_min, path_max, terminal_min, terminal_max, boundary_min, boundary_max,
    ))
    bounds = _resolve_bounds(dim, params, bounds_orig, T_min < T_max)

    _check_chance_bounds(chance_bounds)
    _validate_chance_rows(bounds, chance_path, chance_terminal)
    target isa Union{Nothing,InRegion} || throw(ArgumentError("target must be an InRegion"))

    # Objective scaling
    isfinite(cost_scale) && cost_scale > 0 ||
        throw(ArgumentError("cost_scale must be positive and finite"))

    return ProblemData(dim, params, bounds, bounds_orig,
        chance_bounds, chance_path, chance_terminal, target,
        T_min, T_max, symb, Float64(cost_scale), 0)
end

"""
    build_problem(; dim, dynamics, costs, outputs=nothing, path=nothing, terminal=nothing, boundary=nothing,
                  chance_bounds=false, chance_path=false, chance_terminal=false, target=nothing,
                  par=(;), problem_name="", ...)

Compile a model once. Supply `dim` as a named tuple with integer entries
`N` (grid size), `nx` (total states) and `nu` (controls). Declare `nw` for
process noise and `ny` for observations. Both default to zero. Optional
`nξ=0` labels the last state components as uncertain parameters.
Collocation also accepts `Nmeshes=N` and `Nnodes=1`.
Read the validated dimensions and derived fields `ns`, `nn=ny`, `nc`,
`idx_s` and `idx_ξ` from `prob.dim`.

Pass tunable scalar parameters as a named tuple, e.g. `par=(; σ=0.1)`.
Omit `par` or pass `(;)` or `nothing` for a parameter-free model.
Supply `T` directly or in `par`. Use `x0`, `xf` for fixed
endpoints (NaN entries are free), or paired `x0_min`, `x0_max`, `xf_min`, `xf_max`.
State and control bounds (`x_min`, `x_max`, `u_min`, `u_max`), endpoint values and
initial covariance `P0` accept arrays or functions of the current parameters.
These arrays are read-only on `prob`. Use `set_par!` to update parameter-dependent inputs.
For free time, set `T_min` and `T_max` around the initial guess `T`.
Only model callbacks see the trial `p.T`. Build-time arrays cannot depend on it.

Define `dynamics(x,u,t,p)` returning `f` when `nw=0`, `(f,G)` or `(f,G,M)`, and
`costs(x,u,t,p)` returning `(ℓ,ϕ)` or `(ℓ,ϕ,ℓ_mean,ϕ_mean)`. Supply
`outputs(x,t,p)` returning `(g,H)` for SOFFC. Append the nominal mean `x̄` to
these three callbacks for mean-dependent models. Local derivatives hold it fixed.

Supply `path(x,t,p)` at all state nodes and/or `terminal(xf,T,p)`
at the final node. Each returns a scalar or vector evaluated on the nominal state.
Use `path_min` or `path_max` for `path` and `terminal_min` or `terminal_max` for `terminal`.
For coupled endpoints, use `boundary(x0, xf, T, p)` with `boundary_min` and/or
`boundary_max`. These constraints always apply to the mean. At the final node,
both callbacks receive `T = p.T`, including for free time.
Omit both bounds to constrain every component to zero. A single bound gives
a one-sided inequality. Bounds can be scalars, matching vectors or functions of `p`.
For SOOC and SOFFC, `chance_bounds=true` tightens state bounds. Use
`chance_path=true` or `chance_terminal=true` for the corresponding inequalities.
Each finite side receives a margin of `p.κ` standard deviations. All three
options default to `false`. Control bounds always apply to the nominal command.
Use [`saturation`](@ref) in the dynamics for physical actuator limits.
Use `target=InRegion(map, region; probability=0.95)` for a joint terminal event.
Det enforces membership at the mean. SOOC and SOFFC use the projected Gaussian.

Set `cost_scale` to multiply the entire cost (default 1). Use `p.T` for the horizon. Compilation options include `cse` and `symbolic_simplify`.
"""
function build_problem(; dim, dynamics, costs, outputs=nothing, path=nothing, terminal=nothing, boundary=nothing,
    chance_bounds=false, chance_path=false, chance_terminal=false, target=nothing,
    par=(;), problem_name::String="", cse=true, symbolic_simplify=false, kwargs...)
    data = ProblemData(_parse_dim(dim), _normalize_par(par);
        chance_bounds, chance_path, chance_terminal, target, kwargs...)
    fun = build_funcs(dynamics, costs, outputs, data; path, terminal, boundary, cse, symbolic_simplify)
    return Problem(problem_name, data, fun)
end

"""
    set_par!(prob; kwargs...)

Validate parameter changes and update all formulations sharing this problem.
The next solve reuses the JuMP model when its embedded data remain valid.
"""
function set_par!(prob::Union{Problem,Det,Sooc,Soffc}; kwargs...)
    data = prob.data
    for key in keys(kwargs)
        haskey(data.par, key) || throw(ArgumentError("Unknown parameter $key"))
    end
    p = _validate_parameters(update_par(data.par; kwargs...))
    if haskey(kwargs, :T)
        data.T_min == data.T_max || throw(ArgumentError("Free T is a decision variable"))
        isfinite(p.T) && p.T > 0 || throw(ArgumentError("T must be finite and positive"))
    end
    bounds = _resolve_bounds(data.dim, p, data.bounds_orig, free_time(data))
    _default_equalities!(bounds, prob.fun.constraints)
    _validate_chance_rows(bounds, data.chance_path, data.chance_terminal)
    for key in (:path_min, :terminal_min, :boundary_min)
        length(bounds[key]) == length(data.bounds[key]) ||
            throw(DimensionMismatch("Changing the number of $key rows requires rebuilding the problem"))
    end
    if !isequal(bounds, data.bounds) || p.κ != data.par.κ || p.ϵmin != data.par.ϵmin
        data.revision += 1
    end
    haskey(kwargs, :T) && (data.T_min = data.T_max = p.T)
    data.par, data.bounds = p, bounds
    return prob
end

function build_det(prob::Problem, backend::AbstractBackend=JuMPBackend();
    problem_name::String=prob.problem_name)
    return build_det(prob.data, prob.fun, backend; problem_name)
end

function build_sooc(prob::Problem, backend::AbstractBackend=JuMPBackend();
    problem_name::String=prob.problem_name, P_min=nothing, P_max=nothing)
    return build_sooc(prob.data, prob.fun, backend; problem_name, matrix_bounds=(; P_min, P_max))
end

function build_soffc(prob::Problem, backend::AbstractBackend=JuMPBackend();
    problem_name::String=prob.problem_name, P_min=nothing, P_max=nothing, S_min=nothing, S_max=nothing, Σ_min=nothing, Σ_max=nothing)
    return build_soffc(prob.data, prob.fun, backend; problem_name, matrix_bounds=(; P_min, P_max, S_min, S_max, Σ_min, Σ_max))
end
