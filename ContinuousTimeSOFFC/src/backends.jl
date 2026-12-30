#---------------------------------------#
#---------- Modelling backends ---------#
#---------------------------------------#

# A backend says HOW the NLP is modelled and solved: modeller, NLP solver,
# linear solver, formulation. WHAT is solved lives in `build_sooc`/`build_soffc`,
# and the solver-agnostic options (tol, max_iter, …) are `solve!` keywords.

"""
    AbstractBackend

Supertype of the modelling/solving backends, [`JuMPBackend`](@ref) and
[`ExaBackend`](@ref), given to `build_*(prob, backend)` or `solve!(x, backend)`.
"""
abstract type AbstractBackend end

"""
    JuMPBackend(; optim=:ipopt, linear_solver=:mumps, helper_path=:tracing,
                  discretization=:euler_implicit, chance_bounds=false, kwargs=(;))

Model the NLP with JuMP (the default backend). Given to `build_det`/`build_sooc`/`build_soffc`,
which store it in `x.backend`; `solve!(x, backend)` replaces it.

| Field | Values | Description |
|-------|--------|-------------|
| `optim` | `:ipopt`, `:madnlp`, `:uno` | NLP solver |
| `linear_solver` | `:mumps`, `:ma27`, `:ma57`, `:ma77`, `:ma86`, `:ma97`, `:umfpack` (MadNLP only), `:accelerate` (MadNLP ≥ 0.12 on macOS, `using AppleAccelerate`) | KKT linear solver; HSL names need `import HSL_jll` (Ipopt) or `import MadNLPHSL` (MadNLP) |
| `helper_path` | `:tracing`, `:oracle` | NLP encoding of the dynamics: `:tracing` traces the maps into JuMP expressions (JuMP's AD), with per-node helper variables for the non-constant entries of `A`,`B`,`C`,`G`,`H` only (constant/parameter-only entries folded); `:oracle` lifts the dynamics into a per-node `MOI.VectorNonlinearOracle` (evaluated in parallel with `julia -t N`). Mass-matrix dynamics always use `:oracle`. |
| `discretization` | `:euler_implicit`, `:euler`, `:trapz`, `:gausslegendre`, `:gaussradau` (L-stable forward), `:gaussradau_backward` (L-stable backward, for a stiff terminal S) | Time discretization of the NLP. A problem is built on the grid of its backend; `solve!` with a backend of another discretization re-grids it (the current guess or solution is interpolated). |
| `chance_bounds` | `false`, `true` | Tighten state bounds by `p.κ` standard deviations in SOOC and SOFFC. Prefer setting this on [`build_problem`](@ref). |
| `kwargs` | `NamedTuple` | Solver-native options, passed verbatim to the solver with `JuMP.set_attribute` (names are those of `optim`), for anything the generic `solve!` options do not cover, e.g. `(; bound_relax_factor=1e-10, max_cpu_time=600.0)` for Ipopt or `(; kkt_system=MadNLP.SparseCondensedKKTSystem)` for MadNLP. Unlike the `solve!` options (`tol`, `mu_adaptive`, …, translated for each solver), they are not translated; they are applied last, so they override a `solve!` option with the same effect (e.g. `max_iter`). |

`JuMPBackend(b; kw...)` copies `b` with some fields changed, e.g.
`solve!(soffc, JuMPBackend(soffc.backend; optim=:madnlp))`, or for one call with
extra attributes `solve!(soffc, JuMPBackend(soffc.backend; kwargs=(; max_cpu_time=60.0)))`.
"""
Base.@kwdef struct JuMPBackend <: AbstractBackend
    optim::Symbol = :ipopt
    linear_solver::Symbol = :mumps
    helper_path::Symbol = :tracing
    discretization::Symbol = :euler_implicit
    chance_bounds::Bool = false
    kwargs::NamedTuple = (;)
    function JuMPBackend(optim, linear_solver, helper_path, discretization, chance_bounds, kwargs)
        discretization in (:euler, :trapz, :euler_implicit, :gausslegendre, :gaussradau, :gaussradau_backward) ||
            error("Unknown discretization :$discretization (expected :euler, :trapz, :euler_implicit, " *
                  ":gausslegendre, :gaussradau or :gaussradau_backward).")
        _check_chance_bounds(chance_bounds)
        new(optim, linear_solver, helper_path, discretization, chance_bounds, kwargs)
    end
end
JuMPBackend(b::JuMPBackend; kw...) =
    JuMPBackend(; optim=b.optim, linear_solver=b.linear_solver, helper_path=b.helper_path,
        discretization=b.discretization, chance_bounds=b.chance_bounds, kwargs=b.kwargs, kw...)

"""
    ExaBackend(; method, gain_policy, linear_solver=:auto,
               device=nothing, eval_on=:auto, eltype=nothing,
               noise_order=0, formulation,
               cross_terms=false, chance_bounds=nothing, chance_path=nothing,
               path_probability=0.99, chance_terminal=nothing, terminal_probability=0.99,
               kwargs=(;))

Load `ContinuousTimeSOFFCExa` before calling [`solve!`](@ref). Pass the backend
to `build_det`, `build_sooc` or `build_soffc`, or switch with `solve!(soffc, backend)`.

- `method=:full_kkt` uses implicit Euler. `:reduced_kkt` uses implicit midpoint.
  The default is full KKT. Supplying chance events directly to the backend
  defaults to reduced KKT. Options on `build_problem` preserve the backend's method.
- For SOFFC, `noise_order=1` or any chance constraint selects `:covariance`.
  Otherwise the default is `:cost_to_go`. Use `cross_terms=true` for mixed
  state–control cost curvature. Reduced covariance defaults to eliminated
  gains. Use `gain_policy=:explicit` to impose gain bounds.
- Prefer the portable chance options on [`build_problem`](@ref). For SOFFC
  you can also supply Exa events directly to the backend. In that case
  `chance_bounds` is a probability per state and node, `chance_path` supplies
  inequalities and `chance_terminal` takes a `ContinuousTimeSOFFCExa.InRegion`.
  Check `is_solved(soffc)` and `soffc.chance`.
- `device` corresponds to Exa's `backend`. Pass extra solver options in
  `kwargs`, for example `kwargs=(; substeps=counts)` for reduced KKT.

`ExaBackend(b; kw...)` copies `b` and keeps its KKT method unless overridden.
Changing noise order or toggling chance constraints recomputes the default
formulation. Specify `formulation` explicitly to override that default.

Both methods require a fixed initial state. Free `x0` entries are pinned to
the guess. Initial boxes, `chol=true` and callbacks with a nominal mean argument are unsupported.
Diagnostic matrix bounds require JuMP. For free duration, `p.T` gives
the trial duration and `tf` is a reserved parameter name.

See the [Exa guide for ContinuousTimeSOFFC](https://github.com/basberr/SOFFC.jl/blob/main/ContinuousTimeSOFFCExa/docs/src/bridge.md)
for precision, linear solvers, output grids and restart behaviour.
"""
struct ExaBackend <: AbstractBackend
    linear_solver::Symbol
    device::Any
    eval_on::Symbol
    eltype::Union{Nothing,Type{<:AbstractFloat}}
    formulation::Symbol
    noise_order::Int
    cross_terms::Bool
    kwargs::NamedTuple
    method::Symbol
    gain_policy::Symbol
    chance_bounds::Union{Nothing,Float64}
    chance_path::Any
    path_probability::Union{Real,AbstractVector,Tuple}
    chance_terminal::Any
    terminal_probability::Float64

    function ExaBackend(linear_solver, device, eval_on, eltype, formulation, noise_order,
        cross_terms, kwargs, method, gain_policy, chance_bounds=nothing, chance_path=nothing,
        path_probability=0.99, chance_terminal=nothing, terminal_probability=0.99)
        # Older callers supplied these selectors through kwargs. Resolve them
        # once so copying the backend and selecting its grid agree with solve!.
        method = get(kwargs, :method, method)
        gain_policy = get(kwargs, :gain_policy, gain_policy)
        kwargs = Base.structdiff(kwargs, (; method=nothing, gain_policy=nothing))
        if method === :reduced_kkt && get(kwargs, :eval_on, eval_on) ∉ (:auto, :host)
            throw(ArgumentError("reduced KKT supports eval_on=:host or :auto for GPU linear solves"))
        end
        noise_order == 1 && formulation !== :covariance &&
            throw(ArgumentError("noise_order=1 requires formulation=:covariance"))
        valid(q) = q isa Real && 0.5 < q < 1
        probs = path_probability isa Real ? (path_probability,) : path_probability
        probs isa Union{Tuple,AbstractVector} && !isempty(probs) && all(valid,probs) ||
            throw(ArgumentError("path_probability must contain probabilities in (0.5, 1)"))
        valid(terminal_probability) ||
            throw(ArgumentError("terminal_probability must be a probability in (0.5, 1)"))
        for (name, value) in pairs((; chance_bounds, chance_path, chance_terminal))
            value isa Bool && throw(ArgumentError("Pass Boolean $name to build_problem, not ExaBackend"))
        end
        if _exa_chance(chance_bounds, chance_path, chance_terminal)
            formulation === :covariance || throw(ArgumentError("chance constraints require formulation=:covariance"))
            isnothing(chance_bounds) || valid(chance_bounds) ||
                throw(ArgumentError("ExaBackend chance_bounds must be a probability in (0.5, 1)"))
        end
        any(k -> haskey(kwargs, k), (:chance_bounds, :chance_path, :chance_terminal, :path_probability, :terminal_probability)) &&
            throw(ArgumentError("pass chance constraints and probabilities directly to ExaBackend, outside kwargs"))
        new(linear_solver, device, eval_on, eltype, formulation, noise_order,
            cross_terms, kwargs, method, gain_policy, chance_bounds, chance_path,
            path_probability, chance_terminal, terminal_probability)
    end
end
_exa_chance(bounds, path, terminal) = !(isnothing(bounds) && isnothing(path) && isnothing(terminal))
_exa_chance(b::ExaBackend) = _exa_chance(b.chance_bounds, b.chance_path, b.chance_terminal)
_exa_formulation(noise_order, chance) = noise_order == 1 || chance ? :covariance : :cost_to_go
_exa_default_policy(method, formulation, kwargs) =
    get(kwargs, :method, method) === :reduced_kkt && formulation === :covariance ? :eliminated : :explicit
ExaBackend(; linear_solver=:auto, device=nothing, eval_on=:auto,
    eltype=nothing, noise_order=0, chance_bounds=nothing, chance_path=nothing,
    path_probability=0.99, chance_terminal=nothing, terminal_probability=0.99,
    method=_exa_chance(chance_bounds, chance_path, chance_terminal) ? :reduced_kkt : :full_kkt,
    formulation=_exa_formulation(noise_order, _exa_chance(chance_bounds, chance_path, chance_terminal)),
    cross_terms=false, kwargs=(;),
    gain_policy=_exa_default_policy(method, formulation, kwargs)) =
    ExaBackend(linear_solver, device, eval_on, eltype, formulation, noise_order, cross_terms,
        kwargs, method, gain_policy, chance_bounds, chance_path, path_probability,
        chance_terminal, terminal_probability)
ExaBackend(linear_solver, device, eval_on, eltype, formulation, noise_order, cross_terms, kwargs) =
    ExaBackend(; linear_solver, device, eval_on, eltype, formulation, noise_order, cross_terms, kwargs)
ExaBackend(linear_solver, device, eval_on, formulation, noise_order, kwargs) =
    ExaBackend(linear_solver, device, eval_on, nothing, formulation, noise_order, false, kwargs)
ExaBackend(linear_solver, device, eval_on, formulation, noise_order, cross_terms, kwargs) =
    ExaBackend(linear_solver, device, eval_on, nothing, formulation, noise_order, cross_terms, kwargs)
function ExaBackend(b::ExaBackend; method=b.method, noise_order=b.noise_order, kwargs=b.kwargs,
    chance_bounds=b.chance_bounds, chance_path=b.chance_path, chance_terminal=b.chance_terminal,
    formulation=nothing, kw...)
    chance = _exa_chance(chance_bounds, chance_path, chance_terminal)
    if isnothing(formulation)
        formulation = noise_order == b.noise_order && chance == _exa_chance(b) ?
            b.formulation : _exa_formulation(noise_order, chance)
    end
    # Preserve the selected policy within reduced covariance. Recompute the
    # default when entering or leaving it, including through a noise-order change.
    previous = _exa_default_policy(b.method, b.formulation, b.kwargs)
    default = _exa_default_policy(method, formulation, kwargs)
    policy = previous == default ? b.gain_policy : default
    ExaBackend(; linear_solver=b.linear_solver, device=b.device, eval_on=b.eval_on, eltype=b.eltype,
        formulation, noise_order, cross_terms=b.cross_terms, kwargs, method, gain_policy=policy,
        chance_bounds, chance_path, chance_terminal, path_probability=b.path_probability,
        terminal_probability=b.terminal_probability, kw...)
end

# Error of a solve with a backend whose package extension is not loaded (the
# `_solve_*!` fallbacks, solvers.jl)
_backend_not_loaded(backend) =
    error("$(nameof(typeof(backend))) is not available: load its package first " *
          "(for ExaBackend: `using ContinuousTimeSOFFCExa`).")

#---------------------------------------#
#-------- Linear-solver hooks ----------#
#---------------------------------------#

const HSL_SOLVERS = (:ma27, :ma57, :ma77, :ma86, :ma97)

# Implemented by ext/HSL_jllExt.jl as `_ipopt_hsllib(::Nothing)` (called with `nothing`)
_ipopt_hsllib(::Any) = error("linear_solver = :maXX with Ipopt needs HSL: `import HSL_jll` first.")

# Implemented by ext/MadNLPHSLExt.jl (MadNLP <= 0.11); in MadNLP >= 0.12 HSL is built in.
_madnlp_hsl_solver(::Val{S}) where {S} =
    error("linear_solver = :$S with MadNLP needs HSL: `import MadNLPHSL` first.")

if isdefined(MadNLP, :Ma97Solver)
    _madnlp_hsl_solver(::Val{:ma27}) = MadNLP.Ma27Solver
    _madnlp_hsl_solver(::Val{:ma57}) = MadNLP.Ma57Solver
    _madnlp_hsl_solver(::Val{:ma77}) = MadNLP.Ma77Solver
    _madnlp_hsl_solver(::Val{:ma86}) = MadNLP.Ma86Solver
    _madnlp_hsl_solver(::Val{:ma97}) = MadNLP.Ma97Solver
end

"""
    _madnlp_linear_solver(s::Symbol) -> MadNLP linear-solver type
"""
function _madnlp_linear_solver(s::Symbol)
    s === :mumps && return MadNLP.MumpsSolver
    s === :umfpack && return MadNLP.UmfpackSolver
    if s === :accelerate
        isdefined(MadNLP, :AccelerateSolver) && return MadNLP.AccelerateSolver
        error("linear_solver = :accelerate requires MadNLP >= 0.12 and `using AppleAccelerate`.")
    end
    s in HSL_SOLVERS && return _madnlp_hsl_solver(Val(s))
    error("Unknown MadNLP linear_solver :$s (expected :mumps, :umfpack, :accelerate, or one of $(HSL_SOLVERS)).")
end

# Solver-specific MadNLP options; for MadNLP <= 0.11 the :ma97 method lives in ext/MadNLPHSLExt.jl.
_madnlp_ls_options!(::Val, model) = nothing
if isdefined(MadNLP, :Ma97Solver)
    const MA97_NUM_THREADS = Ref{Int}(clamp(Sys.CPU_THREADS ÷ 2 + 1, 1, 8))
    function _madnlp_ls_options!(::Val{:ma97}, model)
        JuMP.set_attribute(model, "ma97_order", MadNLP.METIS)
        JuMP.set_attribute(model, "ma97_scaling", MadNLP.MC64)
        JuMP.set_attribute(model, "ma97_u", 1e-2)
        JuMP.set_attribute(model, "ma97_umax", 1e-1)
        JuMP.set_attribute(model, "ma97_num_threads", MA97_NUM_THREADS[])
        @info "ma97_num_threads = " * string(MA97_NUM_THREADS[])
    end
end
function _madnlp_ls_options!(::Val{:mumps}, model)
    JuMP.set_attribute(model, "mumps_mem_percent", 2000)
    JuMP.set_attribute(model, "mumps_permuting_scaling", 7)
    JuMP.set_attribute(model, "mumps_pivot_order", 7) # 7=auto
    JuMP.set_attribute(model, "mumps_pivtol", 1e-2)
    JuMP.set_attribute(model, "mumps_pivtolmax", 1e-1)
    JuMP.set_attribute(model, "mumps_scaling", 77) # 77=auto
end

"""
    _ipopt_linear_solver!(model, s::Symbol)

Select Ipopt's linear solver: MUMPS (built in) or an HSL solver from `HSL_jll`.
"""
function _ipopt_linear_solver!(model, s::Symbol)
    s === :mumps && return nothing
    s in HSL_SOLVERS ||
        error("Unknown Ipopt linear_solver :$s (expected :mumps or one of $(HSL_SOLVERS)).")
    JuMP.set_attribute(model, "hsllib", _ipopt_hsllib(nothing))
    JuMP.set_attribute(model, "linear_solver", String(s))
    return nothing
end

"""
    _discretization(backend) -> Symbol

Time discretization a backend solves on: `b.discretization` for `JuMPBackend`,
Exa uses midpoint for reduced KKT and implicit Euler otherwise.
"""
_discretization(b::JuMPBackend) = b.discretization
_discretization(b::ExaBackend) = b.method === :reduced_kkt ? :implicit_midpoint : :euler_implicit
_default_autoscale(::AbstractBackend) = false
_default_autoscale(::ExaBackend) = :auto
_discretization(::AbstractBackend) = :euler_implicit

# The portable switch applies to SOOC and SOFFC. Exa's optional numerical
# probability is handled separately by the bridge.
_chance_bounds(data, backend) = !iszero(data.par.κ) &&
    (data.chance_bounds || (backend isa JuMPBackend && backend.chance_bounds))

_check_chance_bounds(cb) = cb isa Bool ||
    throw(ArgumentError("chance_bounds must be true or false and applies only to state bounds"))
