module ContinuousTimeSOFFCExaExt

# Map the JuMP-facing problem to Exa, then recover the node samples used by
# simulation and plotting. Reduced solutions also retain their native grid.

import ContinuousTimeSOFFC
import ContinuousTimeSOFFCExa as CTE
using ContinuousTimeSOFFC: Det, Sooc, Soffc, Ocp, Funcs, ExaBackend,
    DetSolution, SoocSolution,
    _resolve, free_time, get_par_array, update_par, compute_cost!, saveload,
    get_filename, build_iniguess, check_psd, fix_psd_cols,
    _exa_chance, _store_soffc_solution!, SolveOptions, _exa_method, _exa_policy
using LinearAlgebra

const MadNLP = ContinuousTimeSOFFC.MadNLP

#---------------------------------------#
#--------- Ocp → Exa problem -----------#
#---------------------------------------#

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
        u_lb=set.umin, u_ub=set.umax)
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

# Retain the native midpoint samples and the physical horizon on transfer.
# Only full KKT needs initial values for the moment variables.
function _exa_guess(prob, ini, u, reduced)
    x, tf = ini.x, ini.t[end]
    reduced && return (;guess=(;x,u,tf))
    guess = (;x_guess=x, u_guess=u, tf_guess=tf)
    prob isa CTE.DetProblem && return guess
    if _covariance(prob)
        P,S = ini.p,ini.s
        if !isnothing(P) && !isnothing(ini.σ) && !isnothing(ini.L) && (isnothing(S) || all(iszero,S))
            # The first gain duplicates the first interval's right-endpoint gain.
            return (;guess=(;x,u,tf,P,Σ=ini.σ), L_guess=ini.L[:,:,2:end])
        end
        g = isnothing(P) || isnothing(S) || all(iszero,S) ?
            CTE.complete_guess(prob,x,u) : (;x,u,P,S)
        return (;guess=g, tf_guess=tf)
    end
    isnothing(ini.p) || (guess = merge(guess,(;P_guess=ini.p)))
    if prob isa CTE.SOFFCProblem && !isnothing(ini.s)
        guess = merge(guess,(;S_guess=ini.s))
    end
    guess
end

#---------------------------------------#
#------------ Checks / solve -----------#
#---------------------------------------#

"""
    _check_common(cfg, opts; chol)

Reject the options ExaBackend cannot honour and warn (once) about the ones it
ignores.
"""
function _check_common(cfg, opts::SolveOptions; chol)
    b = cfg.backend
    _exa_method(b) in (:full_kkt, :reduced_kkt) ||
        throw(ArgumentError("method must be :full_kkt or :reduced_kkt"))
    if cfg isa Soffc && _exa_method(b) === :full_kkt && _exa_policy(b) !== :explicit
        throw(ArgumentError("eliminating gains requires method=:reduced_kkt and formulation=:covariance"))
    end
    chol && error("ExaBackend does not support chol = true.")
    opts.hessian_approx &&
        @warn "ExaBackend selects the Hessian from the KKT method. Ignoring hessian_approx=true." maxlog = 1
    return nothing
end

# `is_solved`: as JuMP's is_solved_and_feasible, the acceptable level does not count
_solved(sol) = sol.status === :SOLVE_SUCCEEDED

# Store the primal-dual restart beside the saved solution unless
# ExaBackend(kwargs = (; warm_state = false)) disables it.
_warm_path(cfg) = get_filename(cfg) * ".warm"
_use_warm(cfg) = get(cfg.backend.kwargs, :warm_state, true) !== false &&
    (!(cfg isa Det) || cfg.discretization === :implicit_midpoint)

# The SOFFC model a warm state belongs to (a :covariance noise-0 and noise-1 NLP have the
# same size, but not the same optimum)
_form(prob) = prob isa CTE.SOFFCProblem ? (prob.formulation, prob.noise_order, prob.cross_terms) : (:cost_to_go, 0, false)
_form(b::ExaBackend) = (b.formulation, b.noise_order, b.cross_terms)

function _save_warm(cfg, sol)
    _use_warm(cfg) || return nothing
    try
        CTE.Serialization.serialize(_warm_path(cfg),
            (version=2, ws=CTE.warm_state(sol), x=Matrix(sol.x), u=Matrix(sol.u),
                node_u=isnothing(sol.nlp) ? nothing : cfg.sol.u,
                form=_form(sol.engine.prob), disc=cfg.discretization,
                policy=cfg isa Soffc ? _exa_policy(cfg.backend) : :explicit))
    catch err
        err isa InterruptException && rethrow()
        @debug "ExaBackend: warm state not saved" exception = err
    end
    return nothing
end

# The saved warm state, if the guess about to be used is the solution it belongs to.
function _load_warm(cfg, b::ExaBackend, xg, ug)
    _use_warm(cfg) || return nothing
    f = _warm_path(cfg)
    isfile(f) || return nothing
    d = try
        CTE.Serialization.deserialize(f)
    catch err
        err isa InterruptException && rethrow()
        return nothing
    end
    (d isa NamedTuple && haskey(d, :ws) && d.ws isa CTE.WarmState && haskey(d, :x) && haskey(d, :u)) ||
        return nothing
    get(d, :disc, :euler_implicit) === cfg.discretization || return nothing
    if cfg isa Soffc
        get(d, :policy, :explicit) === _exa_policy(b) || return nothing
        form = get(d, :form, (:cost_to_go, 0))
        # Older solves always included any mixed curvature present in the cost.
        legacy_match = form == (b.formulation, b.noise_order) &&
            (b.cross_terms || cfg.fun.user_fun.N_fun === nothing)
        (form == _form(b) || legacy_match) || return nothing
    end
    same(a, c) = size(a) == size(c) && isapprox(a, c; rtol=1e-8, atol=1e-10)
    same(xg, d.x) || return nothing
    # A reduced solution carries the optimized midpoints in memory. A
    # generic JLD2 trajectory carries the corresponding node controls.
    nodes = get(d, :node_u, nothing)
    (same(ug, d.u) || (!isnothing(nodes) && same(ug, _midpoint_controls(nodes)))) ||
        return nothing
    return d.ws
end

# A map independent of the model parameters may omit the third argument.
function _event_map(f, data)
    if isnothing(f) || isnothing(data.params) || applicable(f, data.x0, 0., data.params)
        return f
    end
    return (x, t, p) -> f(x, t)
end

function _solve_chance(prob, b, opts, autoscale, options)
    isdefined(CTE, :solve_chance) || throw(ArgumentError("update ContinuousTimeSOFFCExa to use chance constraints"))
    target = b.chance_terminal
    if !isnothing(target)
        target isa CTE.InRegion || throw(ArgumentError("use chance_terminal=InRegion(map, region)"))
        target = CTE.InRegion(_event_map(target.map, prob.data), target.region)
    end
    tol = something(get(options, :tol, opts.tol), 1e-8)
    warm = opts.warm_start ? (;warm_start=true) : (;)
    CTE.solve_chance(prob; b.chance_bounds, chance_path=_event_map(b.chance_path, prob.data),
        b.path_probability, chance_terminal=target, b.terminal_probability, autoscale, warm..., options..., tol)
end

function _exa_solve(prob, b::ExaBackend, opts::SolveOptions; autoscale=false, warm=nothing, guess...)
    # mu_adaptive: same MadNLP barrier as the JuMP MadNLP path; monotone (the
    # default) is left to Exa, which then applies its own warm-start barrier.
    barrier = opts.mu_adaptive ?
              (barrier=MadNLP.QualityFunctionUpdate(mu_init=opts.warm_start ? 1e-8 : 1e-2),) : (;)
    method = _exa_method(b)
    reduced = method === :reduced_kkt
    extra = Base.structdiff(b.kwargs, (;warm_state=nothing, fast_completion=nothing,
        method=nothing, gain_policy=nothing))
    chance = prob isa CTE.SOFFCProblem && _exa_chance(b)
    if !chance
        # A deterministic or open-loop solve may share the SOFFC backend.
        extra = Base.structdiff(extra, (;chance_update=nothing, chance_tol=nothing,
            max_outer=nothing, penalty=nothing, variance_floor=nothing))
    end
    if reduced
        if get(extra, :nlp_scaling, opts.nlp_scaling)
            @warn "Reduced KKT requires nlp_scaling=false. Disabling NLP scaling." maxlog=1
        end
        if !(prob isa CTE.SOFFCProblem)
            extra = Base.structdiff(extra, (;L_guess=nothing, L_lb=nothing, L_ub=nothing))
        end
        policy = prob isa CTE.SOFFCProblem ? _exa_policy(b) : :explicit
        extra = merge(extra, (;gain_policy=policy, nlp_scaling=false))
    end
    options = (; method, backend=b.device, eval_on=b.eval_on, linear_solver=b.linear_solver,
        max_iter=opts.max_iter, nlp_scaling=opts.nlp_scaling,
        print_level=opts.print_iter ? MadNLP.INFO : MadNLP.ERROR,
        barrier..., guess..., extra...)
    chance && return _solve_chance(prob, b, opts, autoscale, options)
    sol = CTE.solve(prob; eltype=b.eltype, autoscale, tol=opts.tol,
        warm_start=opts.warm_start ? true : nothing,
        (warm === nothing ? (;) : (; warm=warm))..., options...)
    _solved(sol) || @warn "ExaBackend: MadNLP returned status $(sol.status)."
    @info "ExaBackend: $(sol.status) in $(sol.iter) iterations, $(round(sol.time, digits=3)) s, " *
          "objective $(sol.objective)"
    return sol
end

# Everything the built Exa model depends on, except what `resolve!` can update in
# place (parameter values, x0, P0). Equal keys ⇒ the cached engine can be re-solved.
function _exa_key(kind, data, fun, b::ExaBackend, opts::SolveOptions, autoscale)
    fixed = Tuple(getfield(data, f) for f in fieldnames(typeof(data)) if f ∉ (:x0, :P0, :params))
    pnames = data.params === nothing ? () : keys(data.params)
    # Both scaling flags are inactive for reduced KKT. A shared set of
    # solve! options must not force a rebuild when only those flags change.
    reduced = _exa_method(b) === :reduced_kkt
    scaling = reduced ? nothing : (autoscale, opts.nlp_scaling)
    sopts = (opts.tol, opts.max_iter, opts.print_iter, opts.mu_adaptive, scaling)
    return (kind, objectid(fun), b, sopts, pnames, fixed)
end

# Iterative solves can update the cached engine without rebuilding a guess.
function _exa_run!(cfg, kind::Symbol, b::ExaBackend, opts::SolveOptions; autoscale=false)
    prev = opts.iterative && !isnan(cfg.cost) && size(cfg.sol.x,2) == cfg.ocp.dim.N
    ini = prev ? cfg.sol : cfg.ini
    prob = _exa_problem(kind, cfg.ocp, cfg.fun, cfg.problem_name;
        x0_fill=ini.x[:,1],
        (kind === :soffc ? (; b.formulation, b.noise_order, b.cross_terms) : (;))...)
    chance = kind === :soffc && _exa_chance(b)
    chance && (cfg.engine = nothing)
    d = prob.data
    key = _exa_key(kind, d, cfg.fun, b, opts, autoscale)
    c = cfg.engine
    if opts.iterative && c !== nothing && c.engine.cache[] !== nothing && isequal(c.key, key)
        e = c.engine
        CTE._sync_engine!(e, prob)
        sol = CTE.resolve!(e; warm=true)   # counters reset per call: sol.iter is this one's
        _solved(sol) || @warn "ExaBackend: MadNLP returned status $(sol.status)."
        @info "ExaBackend (resolve!): $(sol.status) in $(sol.iter) iterations, " *
              "$(round(sol.time, digits=3)) s, objective $(sol.objective)"
    else
        opts.iterative && c !== nothing &&
            @info "ExaBackend: structure or solver options changed since the last solve; rebuilding."
        reduced = cfg.discretization === :implicit_midpoint
        u = reduced ? _midpoint_controls(ini) : _to_exa_u(ini.u)
        guess = _exa_guess(prob, ini, u, reduced)
        # Rebuild events and check the new initial distribution. The last
        # inner solver and its duals belong to the previous chance problem.
        chance && return _exa_solve(prob, b, opts; autoscale, guess...)
        ws = _load_warm(cfg, b, ini.x, u)
        sol = nothing
        if ws !== nothing
            sol = try
                # A reduced warm state already supplies the nominal primal.
                # Let the current backend choose subdivisions on that primal.
                start = reduced ? (;) : guess
                _exa_solve(prob, b, opts; autoscale, warm=ws, start...)
            catch err
                err isa InterruptException && rethrow()
                @info "ExaBackend: the saved warm state does not fit this problem; starting from the solution alone."
                nothing
            end
            sol !== nothing && !_solved(sol) && (sol = nothing)
        end
        sol === nothing && (sol = _exa_solve(prob, b, opts; autoscale, guess...))
        cfg.engine = (engine=sol.engine, key=key)
    end
    return sol
end

# Main-toolbox controls are node-indexed (nu×N) with u[:,1] == u[:,2] under
# :euler_implicit; Exa's are stage-indexed (nu×(N-1)), column t acting at node t+1.
_to_exa_u(u) = u[:, 2:end]
_from_exa_u(U) = hcat(U[:, 1], U)
_midpoint_controls(u::AbstractMatrix) = @views (u[:,1:end-1] .+ u[:,2:end]) ./ 2
_midpoint_controls(ini::ContinuousTimeSOFFC.Iniguess) =
    isnothing(ini.u_mid) ? _midpoint_controls(ini.u) : ini.u_mid
_midpoint_controls(sol::ContinuousTimeSOFFC.AbstractSolution) =
    isnothing(sol.nlp) ? _midpoint_controls(sol.u) : sol.nlp.u.values

# The wrapper already stores the node table. Mirror nominal_grid(::CTE.Solution).
function CTE.nominal_grid(sol::Union{DetSolution,SoocSolution,ContinuousTimeSOFFC.SoffcSolution})
    nlp = sol.nlp
    isnothing(nlp) && throw(ArgumentError("nominal_grid requires method=:reduced_kkt"))
    P = isnothing(nlp.P) ? nothing : sol.p
    S = isnothing(nlp.S) ? nothing : sol.s
    Σ = isnothing(nlp.Σ) ? nothing : sol.σ
    L = isnothing(nlp.L) ? nothing : stack(nlp.L,sol.t)
    (;sol.t,sol.x,sol.u,P,S,Σ,L)
end

function _solve_openloop!(cfg,b,opts;chol=false,autoscale=false)
    _check_common(cfg,opts;chol)
    kind = cfg isa Det ? :det : :sooc
    sol = _exa_run!(cfg,kind,b,opts;autoscale)
    reduced = !isnothing(sol.nlp)
    xopt,tsopt = sol.x,collect(CTE.times(sol))
    uopt = reduced ? CTE.nominal_grid(sol).u : _from_exa_u(sol.u)
    cfg.solved = _solved(sol)
    save = cfg.solved && opts.save_inifile
    if cfg isa Det
        cfg.sol = DetSolution(xopt,uopt,tsopt,sol.tf,sol.nlp)
        save && saveload(get_filename(cfg);xopt,uopt,tsopt)
    else
        popt = sol.P
        if save
            check_psd(popt) || (popt = fix_psd_cols(popt))
            saveload(get_filename(cfg);xopt,uopt,popt,tsopt)
        end
        cfg.sol = SoocSolution(xopt,uopt,popt,tsopt,sol.tf,sol.nlp)
    end
    save && _save_warm(cfg,sol)
    if reduced
        cfg.cost = sol.objective
    else
        compute_cost!(cfg)
    end
    nothing
end

ContinuousTimeSOFFC._solve_det!(det::Det,b::ExaBackend,opts::SolveOptions) =
    _solve_openloop!(det,b,opts)
ContinuousTimeSOFFC._solve_sooc!(sooc::Sooc,b::ExaBackend,opts::SolveOptions;
    chol::Bool=false,autoscale=:auto) = _solve_openloop!(sooc,b,opts;chol,autoscale)

#---------------------------------------#
#---------------- SOFFC ----------------#
#---------------------------------------#

# Full KKT can complete a nominal guess with Exa's own flow equations.
# Reduced KKT propagates the moments inside its objective.
function ContinuousTimeSOFFC.build_iniguess(soffc::Soffc, sol::Union{DetSolution,SoocSolution};
    chance_bounds::Union{Bool,Symbol}=true, method::Symbol=:ode_exact)
    b = soffc.backend
    if !(b isa ExaBackend) || soffc.discretization === :implicit_midpoint ||
            get(b.kwargs, :fast_completion, true) === false
        return invoke(build_iniguess, Tuple{Soffc,ContinuousTimeSOFFC.AbstractSolution}, soffc, sol;
            chance_bounds, method)
    end
    ini = ContinuousTimeSOFFC._openloop_iniguess(soffc.ocp, soffc.fun, soffc.discretization,
        soffc.colloc, sol.x, sol.u, sol.t; method, with_P=false)
    prob = _exa_problem(:soffc, soffc.ocp, soffc.fun, soffc.problem_name;
        x0_fill=ini.x[:, 1], b.cross_terms)
    g = CTE.complete_guess(prob, ini.x, _to_exa_u(ini.u))
    cov_min, cov_max = ContinuousTimeSOFFC._cov_bounds(soffc.ocp)
    pg = clamp.(Matrix{Float64}(g.P), cov_min, cov_max)
    sg = clamp.(Matrix{Float64}(g.S), cov_min, cov_max)
    @info "Completing initial guess with Exa's Riccati recursions (complete_guess)."
    soffc.ini = ContinuousTimeSOFFC.Iniguess(ini.x, ini.u, ini.t, ini.a, ini.b, ini.c, ini.g, ini.h;
        s=sg, p=pg, ẋ=ini.ẋ)
    return nothing
end

"""
    _exa_gains(soffc, sol, t, T, grid) -> (L, K)

Reduced solutions sample `L` on the nominal grid. With implicit Euler, stage k
acts at node k+1 and node 1 takes stage 1. `K = P C' W` uses
`W = (H Hᵀ)⁻¹` under `noise_order = 0` and `W = E[H Hᵀ]⁻¹` under `noise_order = 1`, with
`E[H Hᵀ] = H Hᵀ + Σₖ Hxₖ (P + Σ) Hxₖᵀ` (`Hxₖ = ∂H[:, k]/∂x`, `Σ` the covariance of the
estimate), as in Exa's filter rows.
"""
function _exa_gains(soffc, sol, t, T, grid)
    (; ocp, fun) = soffc
    n = length(t)
    L = if isnothing(grid)
        fb = CTE._solution_feedback(sol; propagate_covariance=false)
        [fb.L[:, :, max(j - 1, 1)] for j in 1:n]
    else
        [grid.L[:,:,j] for j in 1:n]
    end
    prob = sol.engine.prob
    if prob.noise_order == 0
        par_array = get_par_array(ocp.par)
        K = [ContinuousTimeSOFFC._kalman_gain(fun, sol.x[:, j], t[j], sol.P[:, j],
                 par_array, ocp.dim) for j in 1:n]
        return L, K
    end
    p = something(sol.params, (;))
    free_time(ocp) && (p = merge(p, (tf=T,)))
    FD = CTE.ForwardDiff
    K = map(1:n) do j
        x, tj = sol.x[:, j], t[j]
        C = FD.jacobian(z -> prob.g(z, tj, p), x)
        H = prob.H(x, tj, p)
        ny = size(H, 1)
        Hx = FD.jacobian(z -> vec(prob.H(z, tj, p)), x)        # (ny nn) × nx, column k of H by blocks
        P = Symmetric(Matrix(ContinuousTimeSOFFC.vech2symm(sol.P[:, j])))
        Σ = Symmetric(Matrix(ContinuousTimeSOFFC.vech2symm(sol.Σ[:, j])))
        E = H * H'
        for k in axes(H, 2)
            Hk = Hx[(k-1)*ny+1:k*ny, :]
            E += Hk * (P + Σ) * Hk'
        end
        Matrix(P * C' / Symmetric(E))
    end
    return L, K
end

function ContinuousTimeSOFFC._solve_soffc!(soffc, b::ExaBackend, opts::SolveOptions; chol, autoscale)

    _check_common(soffc, opts; chol)
    result = _exa_run!(soffc, :soffc, b, opts; autoscale)
    if _exa_chance(b)
        soffc.chance = Base.structdiff(result, (; solution=nothing))
        _solved(result) || @warn "ExaBackend: chance solve returned $(result.status), violation $(result.violation)"
        sol = result.solution
    else
        sol = result
    end
    _store_exa_soffc!(soffc, sol, _solved(result) && opts.save_inifile; result)
    return nothing
end

function _store_exa_soffc!(soffc, sol, save; result=sol)
    grid = isnothing(sol.nlp) ? nothing : CTE.nominal_grid(sol)
    xopt = sol.x
    uopt = isnothing(grid) ? _from_exa_u(sol.u) : grid.u
    tsopt = collect(CTE.times(sol))
    T_val = CTE.final_time(sol)
    popt = sol.P
    # Explicit covariance has no regulator S. Preserve the wrapper's zero
    # placeholder there and expose every available reduced moment otherwise.
    S = isnothing(grid) ? sol.S : grid.S
    sopt = isnothing(S) || isempty(S) ? zeros(size(popt)) : S
    σopt = isnothing(grid) ? (_covariance(sol.engine.prob) ? sol.Σ : nothing) : grid.Σ
    if isempty(popt)
        # A failed reduced rollout has no moments from which to recover gains.
        soffc.sol = ContinuousTimeSOFFC.SoffcSolution(xopt, uopt, popt, sopt,
            nothing, tsopt, T_val, sol.nlp)
        soffc.lqg = nothing
    else
        gains = _exa_gains(soffc, sol, tsopt, T_val, grid)
        _store_soffc_solution!(soffc, xopt, uopt, tsopt, T_val, sopt, popt, σopt;
            save, gains, nlp=sol.nlp)
        if isnothing(grid) && _covariance(sol.engine.prob)
            soffc.sol.L = stack(first(gains))
        end
        save && isnothing(soffc.chance) && _save_warm(soffc, sol)
    end
    soffc.cost = result.objective
    soffc.solved = _solved(result)
    @info "Total cost $(soffc.cost) with direct SOFFC solving (ExaBackend)"
    return nothing
end

end # module ContinuousTimeSOFFCExaExt
