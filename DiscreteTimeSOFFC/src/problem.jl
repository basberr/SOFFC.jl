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

Specify settings for [`build_problem`](@ref) or [`Ocp`](@ref). You can inspect
the supplied fields immediately, e.g. `Settings(T=1.0).T`. Both builders
apply defaults and validate the settings once the dimensions are known.
Use `Settings(dim; kwargs...)` to construct the resolved settings immediately.
"""
Settings(; kwargs...) = SettingsSpec((; kwargs...))

Base.propertynames(spec::SettingsSpec, private::Bool=false) = keys(getfield(spec, :values))

function Base.getproperty(spec::SettingsSpec, name::Symbol)
    values = getfield(spec, :values)
    haskey(values, name) && return getproperty(values, name)
    throw(ArgumentError("Setting `$name` was not supplied. Use Settings(dim; ...) to include defaults."))
end

function Base.show(io::IO, spec::SettingsSpec)
    print(io, "Settings(")
    for (i, (name, value)) in enumerate(pairs(getfield(spec, :values)))
        i > 1 && print(io, ", ")
        print(io, name, "=")
        if value isa AbstractArray && length(value) > 8
            summary(io, value)
        else
            show(IOContext(io, :compact => true, :limit => true), value)
        end
    end
    print(io, ")")
end

_resolve_settings(dim, spec::SettingsSpec) = Settings(dim; getfield(spec, :values)...)
_resolve_settings(dim, settings::Settings) = settings
_resolve_settings(dim, _) = throw(ArgumentError(
    "Expected Settings(...), Settings(dim; ...), or a function (dim, par) returning either form."))

Ocp(dim::Dimensions, par, spec::SettingsSpec) = Ocp(dim, par, _resolve_settings(dim, spec))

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

function Base.show(io::IO, prob::CompiledProblem)
    d = prob.ocp.dim
    print(io, "CompiledProblem(")
    if !isempty(prob.problem_name)
        show(io, prob.problem_name)
        print(io, ", ")
    end
    print(io, "N=", d.N, ", ns=", d.ns, ", nξ=", d.nξ, ", nu=", d.nu,
        ", ny=", d.ny, ", nw=", d.nw, ", outputs=", !isnothing(prob.fun.g_fun),
        ", parameters=", propertynames(prob.ocp.par), ")")
end

"""
    build_problem(; dim, par=Parameters(), set, dynamics, costs, outputs=nothing,
                    problem_name="", kwargs...) -> CompiledProblem

Assemble an [`Ocp`](@ref) and compile the model once with [`build_funcs`](@ref).
Pass `par` as [`Parameters`](@ref) or a named tuple, or omit it if the model
has no tunable parameters. Supply `set` as
`Settings(...)`, `Settings(dim; ...)`, or a function `(dim, par) -> set`
returning either form. The function runs once, with the supplied parameters.
Only [`build_soffc`](@ref) requires `outputs`.

Additional keywords go to `build_funcs`, including `cse`, `symbolic_simplify`,
`xref_mean`, `filter_exact` and `semi_implicit`. Choose a backend when building
each formulation.
[`set_par!`](@ref) updates the shared parameters without rerunning the settings
function. Rebuild the problem to recompute fixed quantities derived there.

```julia
prob = build_problem(; dim, par, set, dynamics, costs, outputs)
det_prob   = build_det(prob)    # deterministic open-loop control
sooc_prob  = build_sooc(prob)   # stochastic open-loop control
soffc_prob = build_soffc(prob)  # stochastic feedforward and feedback control
```
"""
function build_problem(; dim::Dimensions, par=Parameters(), set, dynamics, costs,
    outputs=nothing, problem_name::String="", kwargs...)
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
