# Translate Ocp settings and user maps into Exa problem data and callbacks.

"""
    _exa_maps(ocp, fun) -> NamedTuple

Wrap the user's `dynamics`/`costs`/`outputs` (stored in `fun.user_fun`) into the
`(x, u, t, p)` / `(x, t, p)` signatures ContinuousTimeSOFFCExa traces. `p` is
Exa's (symbolic) parameter NamedTuple; it is turned back into an `Ocp` exactly
as `build_funcs` does with its symbolic parameters.
"""
function _exa_maps(ocp::Ocp, fun::Funcs)
    fun.user_fun === nothing && error("These Funcs carry no user maps; rebuild them with build_funcs.")
    (; dynamics, costs, outputs, xref_mean, has_cost_mean) = fun.user_fun
    # Exa differentiates the maps itself: with xᵣ = x it would linearise the
    # covariance with the total derivative instead of ∂f/∂x at fixed xᵣ.
    xref_mean && error("ExaBackend does not support xref_mean = true: use JuMPBackend.")
    (; dim, set) = ocp
    (; ns, nξ, nu) = dim
    T, ref, r = ocp.T, set.ref, set.r
    free_horizon = free_time(ocp)

    # Exa adds its clock to the map parameters only for a free horizon.
    function ocp_p(p)
        p === nothing && return ocp
        user_par = free_horizon ? Base.structdiff(p, NamedTuple{(:tf,)}) : p
        isempty(user_par) && return ocp
        return Ocp(dim, update_par(ocp.par, collect(values(user_par))), set)
    end
    horizon(p) = free_horizon && p !== nothing && haskey(p, :tf) ? p.tf : T
    split_x(x) = (x[1:ns], x[ns+1:ns+nξ])
    # User maps allocate with `zeros(typeof(t), n)` (t is symbolic in build_funcs);
    # Exa also calls them with ForwardDiff duals in x/u and a Float64 t, so t is
    # promoted to the common element type.
    tp(t, args...) = convert(promote_type(typeof(t), map(eltype, args)...), t)
    # xᵣ = ref(t, T) on Exa's symbolic time, with T its horizon variable `p.tf` when
    # free (as JuMP's T_var)
    xr(t, p) = ref(t, horizon(p))

    function dyn(x, u, t, p)
        s, ξ = split_x(x)
        t = tp(t, x, u)
        return dynamics(s, u, t, ξ, xr(t, p); ocp=ocp_p(p))
    end
    function cst(x, u, t, p)
        s, ξ = split_x(x)
        t = tp(t, x, u)
        return costs(s, u, t, ξ, xr(t, p); ocp=ocp_p(p))
    end

    f_rhs(x, u, t, p=nothing) = collect(dyn(x, u, t, p)[1])
    G_rhs(x, u, t, p=nothing) = Matrix(dyn(x, u, t, p)[2])
    # M(x) never depends on u (same assumption as the JuMP mass-matrix path)
    M(x, t, p=nothing) = Matrix(dyn(x, zeros(nu), t, p)[3])
    l(x, u, t, p=nothing) = r * cst(x, u, t, p)[1]
    # ϕ never depends on u (ϕ_fun is built on (x, t, xᵣ, p) in build_funcs)
    phi(x, t, p=nothing) = r * cst(x, zeros(nu), t, p)[2]
    # ℓ_mean/ϕ_mean (4-tuple costs): costed along the mean only, as in build_funcs
    l_mean = has_cost_mean ? (x, u, t, p=nothing) -> r * cst(x, u, t, p)[3] : nothing
    phi_mean = has_cost_mean ? (x, t, p=nothing) -> r * cst(x, zeros(nu), t, p)[4] : nothing

    if outputs === nothing
        g = H = nothing
    else
        out(x, t, p) = (sξ = split_x(x); outputs(sξ[1], tp(t, x), sξ[2]; ocp=ocp_p(p)))
        g = (x, t, p=nothing) -> collect(out(x, t, p)[1])
        H = (x, t, p=nothing) -> Matrix(out(x, t, p)[2])
    end

    return (; f_rhs, G_rhs, M=fun.has_massmatrix ? M : nothing, l, phi, l_mean, phi_mean, g, H)
end

"""
    _exa_data(ocp, problem_name; x0_fill=nothing) -> ContinuousTimeSOFFCExa.ProblemData

Dimensions, horizon, boundary data and boxes of `ocp`, with the uncertain
parameters ξ appended to the state (`x = [s; ξ]`, `x0 = [s0; μ]`,
`P0 = blkdiag(P0, Σ)` as in `build_lqg`).

Exa's initial state is fixed data. Free components of `s0` (`NaN` in `s0`, i.e.
`s0min = s0max = NaN`) are therefore pinned to `x0_fill` (the initial guess at
t = 0, e.g. the value chosen by a `Det` solve), with a warning.
"""
function _exa_data(ocp::Ocp, problem_name::AbstractString; x0_fill=nothing)
    (; dim, set, par) = ocp
    (; ns, nξ, nx, nu, nw, ny, N) = dim

    s0min, s0max = _resolve(set.s0min, par), _resolve(set.s0max, par)
    free = isnan.(s0min) .& isnan.(s0max)
    if any(free)
        x0_fill === nothing &&
            error("ExaBackend needs a fixed initial state: s0 has free (NaN) components $(findall(free)) and no guess to pin them to.")
        @warn "ExaBackend fixes the initial state: the free (NaN) components $(findall(free)) of s0 " *
              "are pinned to the initial guess at t = 0, $(round.(x0_fill[1:ns][free]; sigdigits=6))." maxlog = 1
        s0min = ifelse.(free, x0_fill[1:ns], s0min)
        s0max = ifelse.(free, x0_fill[1:ns], s0max)   # keep non-free entries: a box still errors below
    end
    (s0min == s0max && all(isfinite, s0min)) ||
        error("ExaBackend needs a fixed initial state (s0min == s0max, finite, or NaN = free, pinned to the guess); got a box.")
    if any(isfinite, set.cmin) || any(isfinite, set.cmax)
        @warn "ExaBackend ignores the covariance bounds cmin/cmax (P and S are only " *
              "constrained to a nonnegative diagonal)." maxlog = 1
    end
    free_time(ocp) && hasproperty(par, :tf) &&
        error("ExaBackend with a free horizon passes it to the maps as `tf`: rename the parameter `tf` of ocp.par.")

    x0 = vcat(s0min, _resolve(set.μ, par))
    P0 = Matrix{Float64}(cat(_resolve(set.P0, par), _resolve(set.Σ, par), dims=(1, 2)))
    sfmin, sfmax = _resolve(set.sfmin, par), _resolve(set.sfmax, par)

    pnames = Tuple(propertynames(par))
    params = isempty(pnames) ? nothing : NamedTuple{pnames}(Tuple(float.(get_par_array(par))))

    return CTE.ProblemData(; problem_name=isempty(problem_name) ? "ctsoffc" : problem_name,
        nx, nu, nw, ny, N, T=ocp.T, Tmin=ocp.Tmin, Tmax=ocp.Tmax, x0, P0, params,
        x_lb=vcat(set.smin, set.ξmin), x_ub=vcat(set.smax, set.ξmax),
        # NaN in sfmin/sfmax means "free", which Exa's terminal box also reads as free
        xf_lb=vcat(sfmin, fill(-Inf, nξ)), xf_ub=vcat(sfmax, fill(Inf, nξ)),
        # Keep the engine and its reuse key independent of later edits to Settings.
        u_lb=copy(set.umin), u_ub=copy(set.umax))
end

# SOFFC structure comes from the backend. The completion uses the cost-to-go form.
function _exa_problem(kind::Symbol, ocp::Ocp, fun::Funcs, problem_name; x0_fill=nothing,
    formulation::Symbol=:cost_to_go, noise_order::Int=0, cross_terms::Bool=false)
    data = _exa_data(ocp, problem_name; x0_fill)
    m = _exa_maps(ocp, fun)
    kw = (; mass_matrix=m.M, l_mean=m.l_mean, phi_mean=m.phi_mean)
    if kind === :det
        return CTE.DetProblem(data, m.f_rhs, m.l, m.phi; kw...)
    elseif kind === :sooc
        return CTE.SOOCProblem(data, m.f_rhs, m.G_rhs, m.l, m.phi; kw...)
    else
        m.g === nothing && error("SOFFC requires an `outputs` function in build_funcs.")
        return CTE.SOFFCProblem(data, m.f_rhs, m.G_rhs, m.g, m.H, m.l, m.phi; kw...,
            formulation, noise_order, cross_terms)
    end
end

_covariance(prob) = prob isa CTE.SOFFCProblem && prob.formulation === :covariance
