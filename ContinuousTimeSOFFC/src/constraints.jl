# Nominal and chance constraints on the physical time grid, independent of the dynamics helpers.

# Initial and final bounds on the nominal state.
function _add_boundary_constraints!(model, bnd)
    x = model[:x]
    for (j, lo, hi) in ((1, bnd.x0_min, bnd.x0_max), (size(x, 2), bnd.xf_min, bnd.xf_max))
        for i in eachindex(lo)
            if isfinite(lo[i]) && lo[i] == hi[i]
                JuMP.@constraint(model, x[i, j] == lo[i])
            elseif isfinite(lo[i]) || isfinite(hi[i])
                JuMP.@constraint(model, lo[i] <= x[i, j] <= hi[i])
            end
        end
    end
    return nothing
end

function _constraint_rows(name, f, bounds, x, t, p, params; cse, symbolic_simplify)
    if f === nothing
        isempty(bounds) || throw(ArgumentError("Bounds supplied without a $name callback"))
        return ()
    end
    if name === :boundary
        x0 = Symbolics.variables(:x0, 1:length(x))
        applicable(f, x0, x, t, p) || throw(ArgumentError("Expected boundary(x0, xf, T, p)"))
        values = f(x0, x, t, p)
        x = [x0; x]
    else
        applicable(f, x, t, p) || throw(ArgumentError(
            name === :terminal ? "Expected terminal(xf, T, p)" : "Expected $name(x, t, p)"))
        values = f(x, t, p)
    end
    values isa Real && (values = [values])
    values isa AbstractVector && !isempty(values) && all(v -> v isa Real && !(v isa Bool), values) ||
        throw(ArgumentError("$name must return a real scalar or nonempty vector"))
    isempty(bounds) || length(values) == length(bounds) || throw(DimensionMismatch(
        "$name returned $(length(values)) rows for $(length(bounds)) bounds"))

    return map(collect(values)) do v
        v isa Symbolics.Num || isfinite(v) || throw(ArgumentError("$name contains a nonfinite value"))
        expr = symbolic_simplify ? Symbolics.simplify(v) : v
        vars = Symbolics.get_variables(Symbolics.Num(expr))
        states = findall(xi -> xi in vars, x)
        value = _build_rgf_scalar(expr, x, t, params; cse)
        # Only the state coordinates used by this row enter its projected variance.
        gradient = name === :boundary || isempty(states) ? nothing :
            _build_rgf(Symbolics.gradient(expr, x[states]), x, t, params; cse)
        (; value, gradient, states, uses_time=t in vars, uses_T=p.T in vars)
    end
end

function _compile_constraints(path, terminal, boundary, data, x, t, p, params; kwargs...)
    bnd = data.bounds
    rows = _constraint_rows(:path, path, bnd.path_min, x, t, p, params; kwargs...)
    final = _constraint_rows(:terminal, terminal, bnd.terminal_min, x, t, p, params; kwargs...)
    coupled = _constraint_rows(:boundary, boundary, bnd.boundary_min, x, t, p, params; kwargs...)
    target = _compile_target(data.target, x, t, p, params; kwargs...)
    isempty(rows) && isempty(final) && isempty(coupled) && isnothing(target) && return nothing
    constraints = (; path=rows, terminal=final, boundary=coupled, target)
    _default_equalities!(bnd, constraints)
    return constraints
end

_tighten(data, name) = !iszero(data.par.κ) &&
    ((name === :path && data.chance_path) || (name === :terminal && data.chance_terminal))

_chance_events(data) = !isnothing(data.target) || _tighten(data, :path) || _tighten(data, :terminal)

_needs_covariance(soffc) = soffc.formulation === :covariance

# NaN marks a free coordinate. A row can be fixed even at a partially free endpoint.
function _fixed_state(bnd, j, N)
    lo, hi = j == 1 ? (bnd.x0_min, bnd.x0_max) :
             j == N ? (bnd.xf_min, bnd.xf_max) : (bnd.x_min, bnd.x_max)
    return [lo[i] == hi[i] ? lo[i] :
            bnd.x_min[i] == bnd.x_max[i] ? bnd.x_min[i] : NaN for i in eachindex(lo)]
end

function _add_state_row!(model, h, lo, hi)
    if lo == hi
        JuMP.@constraint(model, h == lo)
    elseif isinf(lo)
        JuMP.@constraint(model, h <= hi)
    elseif isinf(hi)
        JuMP.@constraint(model, h >= lo)
    else
        JuMP.@constraint(model, lo <= h <= hi)
    end
end

# A nonnegative auxiliary deviation avoids differentiating sqrt at zero.
# Each finite side receives the same one-sided margin as chance_bounds.
function _add_chance_row!(model, row, x, t, params, h, lo, hi, κ, covariance)
    isempty(row.states) && return _add_state_row!(model, h, lo, hi)
    a = row.gradient(x, t, params)
    V = covariance[row.states, row.states]
    _add_margin!(model, h, lo, hi, κ, dot(a, V*a))
end

function _add_margin!(model, h, lo, hi, κ, variance)
    σ = JuMP.@variable(model, lower_bound=0.0)
    push!(get!(Vector, model.ext, :margin_starts), (σ, variance))
    JuMP.@constraint(model, σ^2 >= variance)
    isfinite(lo) && JuMP.@constraint(model, h - κ*σ >= lo)
    isfinite(hi) && JuMP.@constraint(model, h + κ*σ <= hi)
end

# Use physical covariance, including both contributions in closed loop.
_state_covariance(model, kind, j) = kind === :sooc ? model[:P][j] :
    model[:P][j] + model[:CovΣ][j]

function _add_chance_bounds!(model, data, kind)
    (; x_min, x_max, x0_min, x0_max, P0) = data.bounds
    indices = findall(isfinite.(x_min) .| isfinite.(x_max))
    isempty(indices) && return
    x = model[:x]
    κ = data.par.κ
    for j in axes(x, 2)
        V = _state_covariance(model, kind, j)
        for i in indices
            lo, hi = x_min[i], x_max[i]
            # A pinned initial coordinate has a known distribution.
            if j == 1 && x0_min[i] == x0_max[i]
                margin = κ * sqrt(max(0.0, P0[i,i]))
                tol = 32eps(Float64) * max(1.0, abs(x0_min[i]), margin)
                lo + margin - tol <= x0_min[i] <= hi - margin + tol ||
                    throw(ArgumentError("Initial distribution violates state bound $i"))
                continue
            end
            _add_margin!(model, x[i,j], lo, hi, κ, V[i,i])
        end
    end
end

function _add_state_constraints!(model, data, fun, params, τ; kind=:det)
    rows = fun.constraints
    isnothing(rows) && return
    bnd = data.bounds
    x, t = model[:x], model[:t]
    N = size(x, 2)
    free = data.T_min < data.T_max
    fixed = model.ext[:fixed_constraints] = NamedTuple[]
    target = rows.target
    nominal = kind === :det && !isnothing(target) ? target.nominal : nothing
    groups = (
        (:path, rows.path, bnd.path_min, bnd.path_max, 1:N),
        (:terminal, rows.terminal, bnd.terminal_min, bnd.terminal_max, N:N),
        (:boundary, rows.boundary, bnd.boundary_min, bnd.boundary_max, N:N))
    if !isnothing(nominal)
        groups = (groups..., (:target, nominal.rows, nominal.lo, nominal.hi, N:N))
    end
    for (name, block, lower, upper, nodes) in groups
        isempty(block) && continue
        for j in nodes
            state = _fixed_state(bnd, j, N)
            xj = x[:, j]
            if name === :boundary
                state = [_fixed_state(bnd, 1, N); state]
                xj = [x[:, 1]; xj]
            end
            for (i, row) in enumerate(block)
                lo, hi = lower[i], upper[i]
                varies = free && (row.uses_T || (row.uses_time && j != 1))
                chance = kind !== :det && _tighten(data, name) && !isempty(row.states)
                # A fixed terminal mean still has a decision-dependent covariance.
                if (!chance || j == 1) && !varies && all(k -> isfinite(state[k]), row.states)
                    push!(fixed, (; name, i, j, lo, hi, state, τ=τ[j], value=row.value,
                        gradient=chance ? row.gradient : nothing, states=row.states))
                    continue
                end
                h = row.value(xj, t[j], params)
                if chance
                    V = _state_covariance(model, kind, j)
                    _add_chance_row!(model, row, xj, t[j], params, h, lo, hi, data.par.κ, V)
                else
                    _add_state_row!(model, h, lo, hi)
                end
            end
        end
    end
    if !isnothing(target) && kind !== :det
        V = _state_covariance(model, kind, N)
        _add_target!(model, data.target, target.coordinates, x[:,end], t[end], params, V)
    end
    return nothing
end

# Recheck omitted rows on every solve, including parameter updates without a rebuild.
function _check_fixed_constraints(model, data)
    fixed = get(model.ext, :fixed_constraints, ())
    isempty(fixed) && return
    params = get_par_array(data.par)
    for r in fixed
        h = r.value(r.state, r.τ * data.T, params)
        margin = 0.0
        if !isnothing(r.gradient)
            a = r.gradient(r.state, 0.0, params)
            margin = data.par.κ * sqrt(max(0.0, dot(a, data.bounds.P0[r.states,r.states] * a)))
        end
        # Allow roundoff when a fixed nonlinear equality holds analytically.
        tol = 32eps(Float64) * max(1.0, abs(h))
        isfinite(h) && r.lo + margin - tol <= h <= r.hi - margin + tol || throw(ArgumentError(
            "Fixed $(r.name)[$(r.i)] at node $(r.j) is $h, outside [$(r.lo + margin), $(r.hi - margin)]"))
    end
    return nothing
end

_chance_boxes(data) = data.chance_bounds && !iszero(data.par.κ) &&
    (any(isfinite, data.bounds.x_min) || any(isfinite, data.bounds.x_max))

_exa_chance(data::ProblemData) = _chance_boxes(data) || _chance_events(data)
_exa_chance(b::ExaBackend, data) = _exa_chance(b) || _exa_chance(data)

_feedback_backend(data, b, form) = b
function _feedback_backend(data, b::ExaBackend, form)
    return b.formulation === form ? b : ExaBackend(b; formulation=form)
end

function _check_exa_events(data, b)
    _chance_boxes(data) && !isnothing(b.chance_bounds) &&
        throw(ArgumentError("Specify state chance bounds only once"))
    data.chance_path && !isnothing(b.chance_path) &&
        throw(ArgumentError("Specify path chance constraints only once"))
    !isnothing(data.target) && !isnothing(b.chance_terminal) &&
        throw(ArgumentError("Specify the target only once"))
    return nothing
end

function _check_constraint_backend(data, fun, backend, sol_type)
    backend isa ExaBackend && !(sol_type <: DetSolution) && _check_exa_events(data, backend)
    rows = fun.constraints
    isnothing(rows) && return
    backend isa JuMPBackend && return
    if backend isa ExaBackend
        # If all groups are chance events, Exa can use its existing outer solver.
        det = sol_type <: DetSolution
        path = !isempty(rows.path) && (det || !_tighten(data, :path))
        endpoint = !isempty(rows.boundary) || (det && !isnothing(data.target)) ||
                   (!isempty(rows.terminal) && (det || !_tighten(data, :terminal)))
        path || endpoint || return
        isnothing(backend.device) || throw(ArgumentError("Nominal state constraints require an Exa CPU solver"))
        return
    end
    throw(ArgumentError("Nominal state constraints require JuMP or an Exa CPU solver"))
end
