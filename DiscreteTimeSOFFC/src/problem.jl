# Assemble a reusable problem while leaving the formulation and backend open.

"""
    Parameters(; kwargs...) -> NamedTuple

Declare tunable model parameters, for example `Parameters(σ=0.1, T=1.0)`.
The result supports field access such as `par.σ`. [`Ocp`](@ref) applies the
same defaults and numeric conversions as for a hand-written named tuple.
"""
Parameters(; kwargs...) = (; kwargs...)

struct SettingsSpec{T<:NamedTuple}
    values::T
end

"""
    Settings(; kwargs...)

Specify settings for [`build_problem`](@ref). Defaults and validation are
deferred until the dimensions are known. Use `Settings(dim; kwargs...)`
to construct the resolved settings immediately.
"""
Settings(; kwargs...) = SettingsSpec((; kwargs...))

_resolve_settings(dim, spec::SettingsSpec) = Settings(dim; spec.values...)
_resolve_settings(dim, settings::Settings) = settings
_resolve_settings(dim, _) = throw(ArgumentError(
    "Expected Settings(...), Settings(dim; ...), or a function (dim, par) returning either form."))

"""
    CompiledProblem

A problem assembled by [`build_problem`](@ref). The fields `ocp` and `fun`
hold the model data and compiled functions shared by its formulations.
`problem_name` supplies the default name for each formulation.
"""
struct CompiledProblem{O<:Ocp,F<:Funcs}
    problem_name::String
    ocp::O
    fun::F
end

"""
    build_problem(; dim, par, set, dynamics, costs, outputs=nothing,
                    problem_name="", kwargs...) -> CompiledProblem

Assemble an [`Ocp`](@ref) and compile the model once with [`build_funcs`](@ref).
Pass `par` as [`Parameters`](@ref) or a named tuple. Supply `set` as
`Settings(...)`, `Settings(dim; ...)`, or a function `(dim, par) -> set`
returning either form. The function runs once, with the supplied parameters.
The former keyword `settings` is accepted as an alias for `set`. Supply only one.
Only [`build_soffc`](@ref) requires `outputs`.

Additional keywords go to `build_funcs`, including `cse`, `symbolic_simplify`
and `xref_mean`. Choose a backend when building each formulation.
[`set_par!`](@ref) updates the shared parameters without rerunning the settings
function. Rebuild the problem to recompute fixed quantities derived there.

```julia
prob = build_problem(; dim, par, set, dynamics, costs, outputs)
det = build_det(prob)
soffc = build_soffc(prob, JuMPBackend(optim=:madnlp))
```
"""
function build_problem(; dim::Dimensions, par, set=nothing, dynamics, costs,
    outputs=nothing, problem_name::String="", settings=nothing, kwargs...)
    if set === nothing
        settings === nothing && throw(UndefKeywordError(:set))
        set = settings
    elseif settings !== nothing
        throw(ArgumentError("Pass only one of `set` and `settings` to build_problem."))
    end
    spec = set isa Function ? set(dim, par) : set
    ocp = Ocp(dim, par, _resolve_settings(dim, spec))
    fun = build_funcs(dynamics, costs, outputs, ocp; kwargs...)
    return CompiledProblem(problem_name, ocp, fun)
end

function build_det(prob::CompiledProblem, backend::AbstractBackend=JuMPBackend();
    problem_name::String=prob.problem_name)
    return build_det(prob.ocp, prob.fun, backend; problem_name)
end

function build_sooc(prob::CompiledProblem, backend::AbstractBackend=JuMPBackend();
    problem_name::String=prob.problem_name)
    return build_sooc(prob.ocp, prob.fun, backend; problem_name)
end

function build_soffc(prob::CompiledProblem, backend::AbstractBackend=JuMPBackend();
    problem_name::String=prob.problem_name)
    return build_soffc(prob.ocp, prob.fun, backend; problem_name)
end
