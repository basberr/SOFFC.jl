# Nominal state constraints on the physical time grid, independent of the dynamics helpers.

# Initial and final bounds on the nominal state.
function _add_boundary_constraints!(model, bnd)
    x = model[:x]
    for (j, lo, hi) in ((1, bnd.x0_min, bnd.x0_max), (size(x, 2), bnd.xf_min, bnd.xf_max))
        for i in eachindex(lo)
            if isfinite(lo[i]) && lo[i] == hi[i]
                if j == 1
                    JuMP.@constraint(model, x[i, j] == lo[i])
                else
                    bnd.x_min[i] <= lo[i] <= bnd.x_max[i] || throw(ArgumentError(
                        "terminal state component $i is fixed to $(lo[i]), outside its path bounds [$(bnd.x_min[i]), $(bnd.x_max[i])]."))
                    JuMP.fix(x[i, j], lo[i]; force=true)
                end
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
    isempty(bounds) && throw(ArgumentError("Supply bounds for $name"))
    applicable(f, x, t, p) || throw(ArgumentError("Expected $name(x, t, p)"))
    values = f(x, t, p)
    values isa Real && (values = [values])
    values isa AbstractVector && all(v -> v isa Real && !(v isa Bool), values) ||
        throw(ArgumentError("$name must return a real scalar or vector"))
    length(values) == length(bounds) || throw(DimensionMismatch(
        "$name returned $(length(values)) rows for $(length(bounds)) bounds"))

    return map(collect(values)) do v
        v isa Symbolics.Num || isfinite(v) || throw(ArgumentError("$name contains a nonfinite value"))
        expr = symbolic_simplify ? Symbolics.simplify(v) : v
        vars = Symbolics.get_variables(Symbolics.Num(expr))
        states = findall(xi -> xi in vars, x)
        value = _build_rgf_scalar(expr, x, t, params; cse)
        (; value, states, uses_time=t in vars, uses_T=p.T in vars)
    end
end

function _compile_constraints(path, terminal, bnd, x, t, p, params; kwargs...)
    rows = _constraint_rows(:path, path, bnd.path_min, x, t, p, params; kwargs...)
    final = _constraint_rows(:terminal, terminal, bnd.term_min, x, t, p, params; kwargs...)
    isempty(rows) && isempty(final) && return nothing
    return (; path=rows, terminal=final)
end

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

function _add_state_constraints!(model, data, fun, params, τ=range(0.0, 1.0; length=data.dim.N))
    rows = fun.constraints
    isnothing(rows) && return
    bnd = data.bounds
    x, t = model[:x], model[:t]
    N = size(x, 2)
    free = data.T_min < data.T_max
    fixed = model.ext[:fixed_constraints] = NamedTuple[]
    for (name, block, lower, upper, nodes) in (
        (:path, rows.path, bnd.path_min, bnd.path_max, 1:N),
        (:terminal, rows.terminal, bnd.term_min, bnd.term_max, N:N))
        isempty(block) && continue
        for j in nodes
            state = _fixed_state(bnd, j, N)
            xj = x[:, j]
            for (i, row) in enumerate(block)
                lo, hi = lower[i], upper[i]
                varies = free && (row.uses_T || (row.uses_time && j != 1))
                if !varies && all(k -> isfinite(state[k]), row.states)
                    push!(fixed, (; name, i, j, lo, hi, state, τ=τ[j], value=row.value))
                    continue
                end
                _add_state_row!(model, row.value(xj, t[j], params), lo, hi)
            end
        end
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
        # Allow roundoff when a fixed nonlinear equality holds analytically.
        tol = 32eps(Float64) * max(1.0, abs(h))
        isfinite(h) && r.lo - tol <= h <= r.hi + tol || throw(ArgumentError(
            "Fixed $(r.name)[$(r.i)] at node $(r.j) is $h, outside [$(r.lo), $(r.hi)]"))
    end
    return nothing
end
