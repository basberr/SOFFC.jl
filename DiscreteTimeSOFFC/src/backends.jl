#---------------------------------------#
#---------- Modelling backends ---------#
#---------------------------------------#

# A backend says HOW the NLP is modelled and solved: modeller, NLP solver,
# linear solver, formulation. WHAT is solved lives in `build_det`/`build_sooc`/`build_soffc`,
# and the solver-agnostic options (tol, max_iter, …) are `solve!` keywords.

"""
    AbstractBackend

Supertype of solver backends such as [`JuMPBackend`](@ref), passed to the
problem builders or to [`solve!`](@ref).
"""
abstract type AbstractBackend end

"""
    JuMPBackend(; optim=:ipopt, linear_solver=:mumps, helper_path=:tracing,
                  chance_bounds=false, kwargs=(;))

Model the NLP with JuMP (the default backend). Given to `build_det`/`build_sooc`/`build_soffc`,
which store it in `x.backend`; `solve!(x, backend)` replaces it.

| Field | Values | Description |
|-------|--------|-------------|
| `optim` | `:ipopt`, `:madnlp`, `:uno` | NLP solver |
| `linear_solver` | `:mumps`, `:ma27`, `:ma57`, `:ma77`, `:ma86`, `:ma97`, `:umfpack` (MadNLP only) | KKT linear solver; HSL names need `import HSL_jll` (Ipopt) or `import MadNLPHSL` (MadNLP) |
| `helper_path` | `:tracing`, `:oracle` | NLP encoding of the dynamics: `:tracing` traces the maps into JuMP expressions (JuMP's AD), with per-step helper variables for the non-constant entries of `A`,`B`,`C`,`G`,`H` only (constant/parameter/`dt`-only entries folded); `:oracle` lifts the dynamics into a per-node `MOI.VectorNonlinearOracle` (evaluated in parallel with `julia -t N`). Mass-matrix dynamics always use `:oracle`. |
| `chance_bounds` | `false`, `true`, `:state`, `:control` | SOFFC chance constraints: state/control bounds tightened by `κ` (`prob.par.κ`) standard deviations of the closed-loop state/control; changing it rebuilds the SOFFC model. Complete SOFFC problem only: the bi-level approximation (`λ`, `bilevel_approx`) rejects it. Ignored by `Det`/`Sooc`. |
| `kwargs` | `NamedTuple` | Solver-native options, passed verbatim to the solver with `JuMP.set_attribute` (names are those of `optim`), for anything the generic `solve!` options do not cover, e.g. `(; bound_relax_factor=1e-10, max_cpu_time=600.0)` for Ipopt or `(; kkt_system=MadNLP.SparseCondensedKKTSystem)` for MadNLP. Unlike the `solve!` options (`tol`, `mu_adaptive`, …, translated for each solver), they are not translated; they are applied last, so they override a `solve!` option with the same effect (e.g. `max_iter`). |

`JuMPBackend(b; kw...)` copies `b` with some fields changed, e.g.
`solve!(soffc, JuMPBackend(soffc.backend; optim=:madnlp))`, or for one call with
extra attributes `solve!(soffc, JuMPBackend(soffc.backend; kwargs=(; max_cpu_time=60.0)))`.
"""
Base.@kwdef struct JuMPBackend <: AbstractBackend
    optim::Symbol = :ipopt
    linear_solver::Symbol = :mumps
    helper_path::Symbol = :tracing
    chance_bounds::Union{Bool,Symbol} = false
    kwargs::NamedTuple = (;)
    function JuMPBackend(optim, linear_solver, helper_path, chance_bounds, kwargs)
        _check_chance_bounds(chance_bounds)
        new(optim, linear_solver, helper_path, chance_bounds, kwargs)
    end
end
JuMPBackend(b::JuMPBackend; kw...) =
    JuMPBackend(; optim=b.optim, linear_solver=b.linear_solver, helper_path=b.helper_path,
        chance_bounds=b.chance_bounds, kwargs=b.kwargs, kw...)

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
    s in HSL_SOLVERS && return _madnlp_hsl_solver(Val(s))
    error("Unknown MadNLP linear_solver :$s (expected :mumps, :umfpack, or one of $(HSL_SOLVERS)).")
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
    _chance_bounds(backend) -> Union{Bool,Symbol}

Chance constraints of the SOFFC model: `b.chance_bounds` for `JuMPBackend`,
none for other backends.
"""
_chance_bounds(b::JuMPBackend) = b.chance_bounds
_chance_bounds(::AbstractBackend) = false
_check_chance_bounds(cb) = cb in (false, true, :state, :control) ||
                           error("chance_bounds: expected false, true, :state or :control, got $(repr(cb)).")