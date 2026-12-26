#---------------------------------------#
#---------- Modelling backends ---------#
#---------------------------------------#

# A backend says HOW the NLP is modelled and solved: modeller, NLP solver,
# linear solver, formulation. WHAT is solved lives in `build_sooc`/`build_soffc`,
# and the solver-agnostic options (tol, max_iter, …) are `solve!` keywords.

"""
    AbstractBackend

Supertype of the modelling/solving backends, [`JuMPBackend`](@ref) and
[`ExaBackend`](@ref), given to `build_*(ocp, fun, backend)` or `solve!(x, backend)`.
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
| `chance_bounds` | `false`, `true`, `:state`, `:control` | SOFFC chance constraints: state/control bounds tightened by `κ` (`ocp.par.κ`) standard deviations of the closed-loop state/control; changing it rebuilds the SOFFC model. Ignored by `Det`/`Sooc`. |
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
    chance_bounds::Union{Bool,Symbol} = false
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

Model the NLP with ExaModels and solve it with MadNLP (package `ContinuousTimeSOFFCExa`,
loaded as an extension: `using ContinuousTimeSOFFCExa` must precede `solve!`). Given to
`build_*(ocp, fun, ExaBackend())` or `solve!(x, ExaBackend())`; the same `fun` serves both
backends, as the ExaModels path traces the user functions itself.

| Field | Description |
|-------|-------------|
| `method` | Det, SOOC and SOFFC use implicit Euler with `:full_kkt` or implicit midpoint with `:reduced_kkt`. New backends default to `:reduced_kkt` with chance constraints and `:full_kkt` otherwise. Reduced Det uses the exact Hessian. Reduced SOOC and SOFFC propagate moments inside the objective. |
| `gain_policy` | Reduced covariance defaults to `:eliminated` for unconstrained, time-varying feedback. Choose `:explicit` for held gains, gain bounds or an initial gain guess. |
| `linear_solver` | With `:auto`, full KKT chance solves use `:mumps` on CPU, `:sds` on Metal or `:cudss` on NVIDIA GPUs. Without chance constraints, standard full KKT Float64 CPU models with moments and `nlp_scaling=false` use `:sweeps`, Metal uses `:sds`, NVIDIA GPUs use `:cudss` and other CPU models use `:mumps`. Other options for ordinary solves include `:accelerate` (macOS, MadNLP ≥ 0.12, `using AppleAccelerate`), `:ma27`/`:ma57`/`:ma86`/`:ma97` (licensed HSL), and `:cudss` (NVIDIA GPU, `using CUDA, MadNLPGPU`). |
| `device` | KernelAbstractions backend, e.g. `Metal.MetalBackend()` or `CUDABackend()`. Leave it at `nothing` for CPU threads. This corresponds to `backend` in Exa. |
| `eval_on` | Reduced KKT accepts `:auto` and `:host`. Full KKT with a direct GPU solver also accepts `:device`. Use `:sweeps` on CPU only. |
| `eltype` | Floating-point precision (`Float64`, `Float32`, or `nothing` = `Float32` on `MetalBackend()`, `Float64` otherwise) |
| `formulation` | SOFFC only. `:cost_to_go` (default at order zero without chance constraints) obtains the gain from the regulator Riccati equation. `:covariance` optimizes the gain and propagates `Σ`, the estimate covariance. Without chance constraints, for unconstrained feedback with `noise_order = 0`, the continuous formulations have the same optimum. On a finite midpoint grid, holding an explicit gain constant per interval can change the optimum. The covariance formulation stores `Σ` in `soffc.sol.σ` and `soffc.lqg.Σ`, with zeros for the cost-to-go fields when gains are explicit. |
| `noise_order` | SOFFC only. Order `0` (default) evaluates `G` and `H` along the mean. Order `1` selects `:covariance` automatically and expands both maps to first order so the moments account for noise induced by feedback. The Kalman gain is then `K = P C' E[HHᵀ]⁻¹`. |
| `cross_terms` | SOFFC only. Set to `true` to include the mixed state–control cost curvature in the feedback approximation and in `simulate!(...; cost_approx=true)`. Defaults to `false`. The full nominal running cost is always evaluated. |
| `chance_bounds` | Probability per state and node for the finite state bounds in Settings. |
| `chance_path` | Scalar or vector of inequalities `g(x,t[,params]) ≤ 0` at each node. Set `path_probability` per component or once for all components. |
| `chance_terminal` | `InRegion(map, region)` from ContinuousTimeSOFFCExa. One `terminal_probability` applies to the whole interval, disk or rectangle. |
| `kwargs` | Additional Exa and MadNLP options. For reduced SOFFC, `(; hessian=:approx, substeps=counts)` fixes the moment grid with one positive integer per nominal interval. Omit `substeps` for automatic selection. |

With full KKT, `autoscale=:auto` scales moments when Exa selects `:sweeps`
or a chance solve requests `:sweeps` explicitly. For an explicit `:sweeps`
choice without chance constraints, pass `autoscale=true` to enable scaling. Reduced KKT
eliminates the moments, ignores `autoscale` and requires `nlp_scaling=false`.
The wrapper disables NLP scaling for this method. Reduced covariance needs
`hessian=:approx`. On CPU, reduced KKT defaults to `:mumps` for explicit
feedback gains and `:blocktridiag` otherwise. With a GPU, it evaluates the
model on CPU and solves the sparse linear system on Metal (`:sds`) or NVIDIA (`:cudss`).
Metal requires `Float32` and MadNLP ≥ 0.12. Load `Metal` and `SparseDirectSolver`
before selecting the Metal backend.

A state bound probability, path or terminal target selects `:covariance` for SOFFC with fixed or free time. Use
`soffc.chance` for the overall status, margins, multipliers and iteration history.
Det and SOOC ignore the SOFFC chance options.

Both methods exclude `chol` and `xref_mean = true`. Free (`NaN`)
components of `s0` are pinned to the guess, a box is refused. The covariance bounds
`cmin`/`cmax` and `hessian_approx` are ignored with a warning. A free horizon is
supported: the reference is traced as `ref(t, tf)` on the horizon variable (`tf`
is then a reserved parameter name).
For the same unconstrained cost-to-go problem, the full KKT backward Riccati
equation evaluates the flow one node later than the JuMP scheme. Expect O(dt)
differences in the SOFFC results.

`ExaBackend(b; kw...)` copies `b` and keeps its KKT method unless explicitly overridden. Changing the
noise order or switching chance constraints on or off selects the default
formulation unless you supply one explicitly. Order one requires `:covariance`. Entering or leaving reduced
covariance selects the corresponding default gain policy. Within reduced
covariance a copy keeps the selected policy unless you override it.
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

"""
    _chance_bounds(backend) -> Union{Bool,Symbol}

JuMP bound tightening flag for the model and LQG initialization.
Exa reads its probabilities directly from `ExaBackend`.
"""
_chance_bounds(b::JuMPBackend) = b.chance_bounds
_chance_bounds(::AbstractBackend) = false
_check_chance_bounds(cb) = cb in (false, true, :state, :control) ||
                           error("chance_bounds: expected false, true, :state or :control, got $(repr(cb)).")
