# Update parameters and boundary data in place and check whether an existing
# engine can be reused.

"""
    params(engine) -> NamedTuple

The declared scalar parameters currently in force, by name.  Empty when the
problem declares none.

See also [`update_params!`](@ref).
"""
function params(e::Engine)
    d = e.prob.data
    _npar(d) == 0 && return NamedTuple()
    NamedTuple{keys(d.params)}(ntuple(i -> e.par[][2+i], _npar(d)))
end

"""
    update_params!(engine; kw...) -> engine

Overwrite declared scalar parameters WITHOUT re-tracing or rebuilding.

    e = Engine(prob)                       # traces once
    update_params!(e; sigma = 2.0)
    sol = resolve!(e)                      # rebuilds nothing at all

The constraint kernels and the objective both read the engine's parameter vector,
so this one write reaches both.

Only `resolve!` solves with these values: `solve(prob; engine = e)` solves `prob`,
and so first copies `prob`'s own parameter values and initial condition into `e`
(the same holds for `update_boundary!`).

See also [`params`](@ref), [`resolve!`](@ref).
"""
update_params!(e::Engine; kw...) = _update_params!(e, e.x0c, kw)

function _update_params!(e::Engine{T}, x0, kw, prob=e.prob) where {T}
    d = e.prob.data
    _npar(d) == 0 && error(
        "this problem declares no parameters; add `params = (...)` to ProblemData " *
        "and write the plant and cost as f(x,u,t,p) / phi(x,t,p).")
    ks = keys(d.params)
    v = e.par[]
    for (k, val) in kw
        i = findfirst(==(k), ks)
        i === nothing && error("unknown parameter :$k; declared: $(ks)")
        v = Base.setindex(v, T(val), 2 + i)
    end
    p = NamedTuple{ks}(ntuple(i -> Float64(v[2+i]), length(ks)))
    _check_observation(prob, Float64.(x0), 0.0, _pnum(d, p))
    e.par[] = v
    e
end

"""
    update_boundary!(engine; x0 = ..., P0 = ...) -> engine

Overwrite the initial condition, with nothing rebuilt: `x0` and `P0` are data
read by the residual, not generated code.  The model's start values are not
touched. For a variable initial mean, `x0` is only a starting value for
future model builds and must respect the initial box. It cannot change
that box. See `resolve!`.
"""
update_boundary!(e::Engine; x0=nothing, P0=nothing) = _update_boundary!(e,e.prob,x0,P0)

function _update_boundary!(e::Engine{T}, prob, x0, P0) where {T}
    x = if x0 !== nothing
        v = collect(T, x0)
        length(v) == e.nx || error("x0 has length $(length(v)), expected $(e.nx)")
        d = e.prob.data
        lo, hi = _free_initial(d) ? (d.x0_lb, d.x0_ub) : (d.x_lb, d.x_ub)
        # Compare in solver precision so a Float32 solution respects its own pins.
        _check_initial_state_box(v, convert(Vector{T}, lo), convert(Vector{T}, hi))
        _check_observation(prob, v, 0.0, _pnum(d, params(e)))
        v
    end
    p = if P0 !== nothing
        e.hasP || error("this problem carries no covariance, so P0 means nothing")
        size(P0) == (e.nx, e.nx) || error("P0 is $(size(P0)), expected $(e.nx) x $(e.nx)")
        Vector{T}(pack_vech(Matrix(float.(P0))) ./ scales_P(e))
    end
    if x !== nothing
        copyto!(e.x0c, x)
        copyto!(e.x0, x)
    end
    if p !== nothing
        copyto!(e.p0c, p)
        copyto!(e.p0, p)
    end
    e
end

"""
    _check_engine_problem(prob, e)

`build_solver(prob; engine = e)` reuses `e`'s traced code and layout for `prob`;
refuse a `prob` they do not fit.  The functions must be the same maps (`_same_fn`)
and the data equal, except for the values `_sync_engine!` then copies into the
engine: the initial condition `x0`/`P0` and the parameter values (same names).
"""
function _check_engine_problem(prob, e::Engine)
    _engine_fits(prob, e) && return nothing
    error("`engine` was built for a different problem than the one passed in: only " *
          "the initial condition (x0, P0) and the parameter values may differ.  A " *
          "closure that captures a value (`k -> (x, u, t) -> ... k ...`) is another " *
          "problem for each value: declare it in `params` to sweep it on one engine, " *
          "or build a new Engine for this problem.")
end

"Can `e`'s traced code and layout solve `prob`?  (See `_check_engine_problem`.)"
_engine_fits(prob, e::Union{Engine,ReducedEngine}) = _same_problem(prob, e.prob)
function _same_problem(prob, q)
    prob === q && return true
    _covariance(prob) == _covariance(q) || return false
    _noise1(prob) == _noise1(q) || return false
    _cross_terms(prob) == _cross_terms(q) || return false
    same_fns = typeof(prob) == typeof(q) &&
        all(f -> f in (:data, :formulation, :noise_order, :cross_terms) ||
                 _same_fn(getfield(prob, f), getfield(q, f)), fieldnames(typeof(q)))
    same_fns && _same_structure(_structure(prob.data), _structure(q.data))
end

# Only the initial distribution and parameter values can change on resolve!.
# Snapshot arrays at construction so later edits to input bounds are visible.
function _structure(d::ProblemData)
    names = isnothing(d.params) ? nothing : keys(d.params)
    (; d.problem_name, d.nx, d.nu, d.nw, d.ny, d.N, d.T, d.Tmin, d.Tmax, d.Qf,
        names, d.x0_lb, d.x0_ub, d.x_lb, d.x_ub, d.xf_lb, d.xf_ub, d.u_lb, d.u_ub)
end
_structure_snapshot(d) = map(x -> x isa AbstractArray ? copy(x) : x, _structure(d))

function _same_structure(a, b)
    all(keys(a)) do k
        x, y = a[k], b[k]
        isequal(x,y) || (k === :Qf && x isa Function && _same_fn(x,y))
    end
end

"""
    _same_fn(f, g) -> Bool

Are two user maps the same?  Identical, or closures of one type whose captured
values are equal (recursively, a closure may capture a closure).  The type alone is
not enough: `make(k) = (x, u, t) -> ... k ...` gives one closure type for every `k`,
and the engine's trace holds the first `k` as a constant.  Anything not comparable
by `isequal` (a captured variable that is reassigned, held in a `Core.Box`) counts
as different, which only costs a new Engine.
"""
function _same_fn(f, g)
    f === g && return true
    typeof(f) === typeof(g) || return false
    all(i -> _same_captured(getfield(f, i), getfield(g, i)), 1:nfields(f))
end
_same_captured(a, b) = a isa Function ? _same_fn(a, b) : (a === b || isequal(a, b))

"""
    _sync_engine!(e, prob) -> e

Copy `prob`'s initial condition and parameter values into `e`, so that
`build_solver(prob; engine = e)` solves `prob` and not whatever the engine held.
"""
function _sync_engine!(e::Engine, prob, d=prob.data)
    d.params === nothing || _update_params!(e, d.x0, pairs(d.params))
    update_boundary!(e; x0=d.x0, P0=e.hasP ? d.P0 : nothing)
    e
end

# Reduced engines share the nominal parameters and store the initial covariance separately.

params(e::ReducedEngine) = params(e.nominal)

function update_boundary!(e::ReducedEngine; x0=nothing,P0=nothing)
    isnothing(P0) || size(P0)==size(e.P0) || throw(DimensionMismatch("invalid P0"))
    _update_boundary!(e.nominal,e.prob,x0,nothing)
    isnothing(P0) || copyto!(e.P0,P0)
    e
end
function update_params!(e::ReducedEngine;kw...)
    _update_params!(e.nominal,e.nominal.x0c,kw,e.prob)
    e
end
function _sync_engine!(e::ReducedEngine, p, d=p.data)
    # Validate the new state and parameters together before changing either.
    _check_observation(p,d.x0,0.,_pnum(d))
    _sync_engine!(e.nominal, p, d)
    copyto!(e.P0,d.P0)
    e
end
