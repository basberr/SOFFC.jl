# Translate the unified model into Exa's separate drift, diffusion and cost maps.
function _exa_maps(data::ProblemData, fun::Funcs)
    (; dynamics, costs, outputs, has_cost_mean) = fun.user_fun
    fun.uses_mean && throw(ArgumentError("Mean-dependent callbacks require JuMPBackend"))
    (; nw) = data.dim
    # The combined callbacks also evaluate the running terms when requesting M or ϕ.
    # Choose a control inside the box so e.g. log(u - c) remains defined for u_min > c.
    u_ref = map(data.bounds.u_min, data.bounds.u_max) do lo, hi
        lo < 0 < hi && return 0.0
        isfinite(lo) && isfinite(hi) && return lo / 2 + hi / 2
        return isfinite(lo) ? lo + 1 : hi - 1
    end
    control(x) = convert.(eltype(x), u_ref)
    scale(x) = eltype(x) === Float32 ? Float32(data.cost_scale) : data.cost_scale
    free = free_time(data)
    # Exa differentiates in x and u using dual numbers even at fixed numeric time.
    tp(t, args...) = convert(promote_type(typeof(t), map(eltype, args)...), t)
    function parameters(p)
        p === nothing && return data.par
        free && haskey(p, :tf) ? merge(Base.structdiff(p, NamedTuple{(:tf,)}), (T=p.tf,)) : p
    end
    function dyn(x, u, t, p)
        y = dynamics(x, u, tp(t, x, u), parameters(p))
        return y isa Tuple ? y : (y, zeros(eltype(x), length(x), nw))
    end
    cst(x, u, t, p) = costs(x, u, tp(t, x, u), parameters(p))

    f_rhs(x, u, t, p=nothing) = collect(dyn(x, u, t, p)[1])
    G_rhs(x, u, t, p=nothing) = Matrix(dyn(x, u, t, p)[2])
    # M(x) never depends on u (same assumption as the JuMP mass-matrix path)
    M(x, t, p=nothing) = Matrix(dyn(x, control(x), t, p)[3])
    l(x, u, t, p=nothing) = scale(x) * cst(x, u, t, p)[1]
    # ϕ never depends on u (its arguments are x, t, x̄ and p)
    phi(x, t, p=nothing) = scale(x) * cst(x, control(x), t, p)[2]
    # ℓ_mean/ϕ_mean (4-tuple costs): costed along the mean only, as in JuMP
    l_mean = has_cost_mean ? (x, u, t, p=nothing) -> scale(x) * cst(x, u, t, p)[3] : nothing
    phi_mean = has_cost_mean ? (x, t, p=nothing) -> scale(x) * cst(x, control(x), t, p)[4] : nothing

    if outputs === nothing
        g = H = nothing
    else
        out(x, t, p) = outputs(x, tp(t, x), parameters(p))
        g = (x, t, p=nothing) -> collect(out(x, t, p)[1])
        H = (x, t, p=nothing) -> Matrix(out(x, t, p)[2])
    end

    return (; f_rhs, G_rhs, M=fun.has_massmatrix ? M : nothing, l, phi, l_mean, phi_mean, g, H)
end

function _exa_data(data::ProblemData, problem_name; x0_fill=nothing)
    (; dim, bounds, par) = data
    (; nx, nu, nw, ny, N) = dim
    (; x0_min, x0_max, P0, xf_min, xf_max) = bounds
    free = isnan.(x0_min) .& isnan.(x0_max)
    if any(free)
        x0_fill === nothing &&
            error("ExaBackend needs a fixed initial state: x0 has free (NaN) components $(findall(free)) and no guess to pin them to.")
        @warn "ExaBackend fixes the initial state: the free (NaN) components $(findall(free)) of x0 " *
              "are pinned to the initial guess at t = 0, $(round.(x0_fill[1:nx][free]; sigdigits=6))." maxlog = 1
        x0_min = ifelse.(free, x0_fill[1:nx], x0_min)
        x0_max = ifelse.(free, x0_fill[1:nx], x0_max)   # keep non-free entries: a box still errors below
    end
    (x0_min == x0_max && all(isfinite, x0_min)) ||
        error("ExaBackend needs a fixed initial state (x0_min == x0_max, finite, or NaN = free, pinned to the guess); got a box.")
    free_time(data) && hasproperty(par, :tf) &&
        error("ExaBackend with a free horizon passes it to the maps as `tf`: rename the parameter `tf` of data.par.")

    x0 = x0_min
    pnames = Tuple(propertynames(par))
    params = isempty(pnames) ? nothing : NamedTuple{pnames}(Tuple(float.(get_par_array(par))))

    return CTE.ProblemData(; problem_name=isempty(problem_name) ? "ctsoffc" : problem_name,
        nx, nu, nw, ny, N, T=data.T, Tmin=data.T_min, Tmax=data.T_max, x0, P0, params,
        x_lb=copy(bounds.x_min), x_ub=copy(bounds.x_max),
        xf_lb=copy(xf_min), xf_ub=copy(xf_max),
        u_lb=copy(bounds.u_min), u_ub=copy(bounds.u_max))
end

# SOFFC structure comes from the backend. The completion uses the cost-to-go form.
function _exa_problem(kind::Symbol, data::ProblemData, fun::Funcs, problem_name; x0_fill=nothing,
    formulation::Symbol=:cost_to_go, noise_order::Int=0, cross_terms::Bool=false)
    exa_data = _exa_data(data, problem_name; x0_fill)
    m = _exa_maps(data, fun)
    kw = (; mass_matrix=m.M, l_mean=m.l_mean, phi_mean=m.phi_mean)
    if kind === :det
        return CTE.DetProblem(exa_data, m.f_rhs, m.l, m.phi; kw...)
    elseif kind === :sooc
        return CTE.SOOCProblem(exa_data, m.f_rhs, m.G_rhs, m.l, m.phi; kw...)
    else
        m.g === nothing && error("SOFFC requires an `outputs` function in build_problem.")
        return CTE.SOFFCProblem(exa_data, m.f_rhs, m.G_rhs, m.g, m.H, m.l, m.phi; kw...,
            formulation, noise_order, cross_terms)
    end
end

_covariance(prob) = prob isa CTE.SOFFCProblem && prob.formulation === :covariance
