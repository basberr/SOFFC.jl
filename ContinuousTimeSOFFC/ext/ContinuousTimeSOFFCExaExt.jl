module ContinuousTimeSOFFCExaExt

# ExaModels backend: translate a Sooc/Soffc (Ocp + user symbolic maps) into a
# ContinuousTimeSOFFCExa problem, solve it with MadNLP, and write the result back
# into the same fields the JuMP path fills (x.sol, soffc.lqg, costs), so that
# build_lqg / simulate! / plotting work unchanged.
#
# Scope: implicit Euler or reduced SOFFC midpoint, no chol, no chance bounds, no
# covariance bounds, fixed initial state.  The SOFFC formulation (:cost_to_go or
# :covariance) and noise model (noise_order 0 or 1) are the backend's.
#
# `iterative = true` re-solves the cached Exa engine (`x.engine`) with
# `CTE.resolve!`: parameters (`set_par!`) and the initial condition (s0, μ, P0, Σ)
# are overwritten in place and nothing is re-traced or rebuilt. Any other change
# (dimensions, horizon, boxes, maps, backend, solver options) rebuilds.

import ContinuousTimeSOFFC
import ContinuousTimeSOFFCExa as CTE
using ContinuousTimeSOFFC: Det, Sooc, Soffc, Ocp, Funcs, ExaBackend,
    DetSolution, SoocSolution,
    _resolve, free_time, get_par_array, update_par, compute_cost!, saveload,
    get_filename, build_iniguess, check_psd, fix_psd_cols, vech,
    _chance_any, _store_soffc_solution!, SolveOptions, _exa_method, _exa_policy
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

# The start of a `:covariance` solve.  The generic guess (x, u, P, S) is given to Exa as
# one guess, from which it rolls Σ and the gains L forward (the Riccati gains of S, an
# exact start under noise_order = 0; under noise_order = 1 Exa replaces them by the best
# gains for that mean, `gain_start = :auto`).  Without S (a previous :covariance
# solution, whose S is zero), complete_guess along (x, u).
function _exa_guess(prob, guess)
    _covariance(prob) || return guess
    x, u = guess[:x_guess], guess[:u_guess]
    P, S = get(guess, :P_guess, nothing), get(guess, :S_guess, nothing)
    g = P === nothing || S === nothing || all(iszero, S) ? CTE.complete_guess(prob, x, u) :
        (; x, u, P, S)
    return (; guess=g)
end

#---------------------------------------#
#------------ Checks / solve -----------#
#---------------------------------------#

"""
    _check_common(cfg, opts; chol)

Reject the options ExaBackend cannot honour and warn (once) about the ones it
ignores. `cfg` is the `Sooc` or `Soffc` being solved.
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

# ---- the warm state of a saved solution ---------------------------------------
# A converged solve that saves its solution (`save_inifile`) also saves, next to it, the
# state MadNLP ended in (`CTE.warm_state`: primal point, multipliers, barrier, scales).
# A later solve that starts from that very solution (`init = :file`, typically in
# another session) is then a primal-dual warm start: no iteration on the same problem,
# a few on a neighbouring one, where the primal solution alone takes ~16 (planar arm).
# `ExaBackend(kwargs = (; warm_state = false))` turns it off.
_warm_path(cfg) = get_filename(cfg) * ".warm"

# The SOFFC model a warm state belongs to (a :covariance noise-0 and noise-1 NLP have the
# same size, but not the same optimum)
_form(prob) = prob isa CTE.SOFFCProblem ? (prob.formulation, prob.noise_order, prob.cross_terms) : (:cost_to_go, 0, false)
_form(b::ExaBackend) = (b.formulation, b.noise_order, b.cross_terms)

function _save_warm(cfg, sol)
    isdefined(CTE, :warm_state) || return nothing
    try
        CTE.Serialization.serialize(_warm_path(cfg),
            (version=2, ws=CTE.warm_state(sol), x=Matrix(sol.x), u=Matrix(sol.u),
                node_u=isnothing(sol.nlp) ? nothing : cfg.sol.u,
                form=_form(sol.engine.prob), disc=cfg.discretization,
                policy=cfg isa Soffc ? _exa_policy(cfg.backend) : :explicit,
                substeps=isnothing(sol.nlp) ? nothing : diff(sol.nlp.nodes)))
    catch err
        err isa InterruptException && rethrow()
        @debug "ExaBackend: warm state not saved" exception = err
    end
    return nothing
end

# The saved warm state, if the guess about to be used is the solution it belongs to.
function _load_warm(cfg, b::ExaBackend, guess)
    get(b.kwargs, :warm_state, true) === false && return nothing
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
    xg, ug = get(guess, :x_guess, nothing), get(guess, :u_guess, nothing)
    (xg === nothing || ug === nothing) && return nothing
    same(a, c) = size(a) == size(c) && isapprox(a, c; rtol=1e-8, atol=1e-10)
    same(xg, d.x) || return nothing
    # A reduced solution carries the optimized midpoints in memory. A
    # generic JLD2 trajectory carries the corresponding node controls.
    nodes = get(d, :node_u, nothing)
    (same(ug, d.u) || (!isnothing(nodes) && same(ug, _stage_controls(cfg, nodes)))) ||
        return nothing
    return (;warm=d.ws, substeps=get(d, :substeps, nothing))
end

function _exa_solve(prob, b::ExaBackend, opts::SolveOptions; autoscale=false, warm=nothing, guess...)
    # mu_adaptive: same MadNLP barrier as the JuMP MadNLP path; monotone (the
    # default) is left to Exa, which then applies its own warm-start barrier.
    barrier = opts.mu_adaptive ?
              (barrier=MadNLP.QualityFunctionUpdate(mu_init=opts.warm_start ? 1e-8 : 1e-2),) : (;)
    method = prob isa CTE.SOFFCProblem ? _exa_method(b) : :full_kkt
    reduced = method === :reduced_kkt
    extra = Base.structdiff(b.kwargs, (;warm_state=nothing, fast_completion=nothing,
        method=nothing, gain_policy=nothing))
    if reduced
        if get(extra, :nlp_scaling, opts.nlp_scaling)
            @warn "Reduced KKT uses SR1 and requires nlp_scaling=false. Disabling NLP scaling." maxlog=1
        end
        extra = merge(extra, (;gain_policy=_exa_policy(b), nlp_scaling=false))
    elseif !(prob isa CTE.SOFFCProblem) && _exa_method(b) === :reduced_kkt
        # The same backend can initialize SOFFC from Det or SOOC.
        extra = Base.structdiff(extra, (;substeps=nothing, memory=nothing, L_guess=nothing,
            L_lb=nothing, L_ub=nothing, hessian=nothing, discretization=nothing))
    end
    sol = CTE.solve(prob; method, backend=b.device, eval_on=b.eval_on, eltype=b.eltype,
        linear_solver=b.linear_solver, autoscale=autoscale,
        max_iter=opts.max_iter, tol=opts.tol, nlp_scaling=opts.nlp_scaling,
        warm_start=opts.warm_start ? true : nothing,
        print_level=opts.print_iter ? MadNLP.INFO : MadNLP.ERROR,
        (warm === nothing ? (;) : (; warm=warm))..., barrier..., guess..., extra...)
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
    # Both scaling flags are inactive for reduced SR1. A shared set of
    # solve! options must not force a rebuild when only those flags change.
    reduced = kind === :soffc && _exa_method(b) === :reduced_kkt
    scaling = reduced ? nothing : (autoscale, opts.nlp_scaling)
    sopts = (opts.tol, opts.max_iter, opts.print_iter, opts.mu_adaptive, scaling)
    return (kind, objectid(fun), b, sopts, pnames, fixed)
end

"""
    _exa_run!(cfg, kind, b, opts; autoscale=false, guess...) -> CTE.Solution

Solve `cfg` (a `Det`, `Sooc` or `Soffc`) with Exa. With `opts.iterative` and a
cached engine built for the same structure, update its parameters and initial
condition and `resolve!` from the previous solution; otherwise build and solve
from `guess`, and cache the new engine in `cfg.engine`.
"""
function _exa_run!(cfg, kind::Symbol, b::ExaBackend, opts::SolveOptions; autoscale=false, guess...)
    xg = get(guess, :x_guess, nothing)
    prob = _exa_problem(kind, cfg.ocp, cfg.fun, cfg.problem_name;
        x0_fill=xg === nothing ? nothing : xg[:, 1],
        (kind === :soffc ? (; b.formulation, b.noise_order, b.cross_terms) : (;))...)
    d = prob.data
    key = _exa_key(kind, d, cfg.fun, b, opts, autoscale)
    c = cfg.engine
    if opts.iterative && c !== nothing && isequal(c.key, key)
        e = c.engine
        CTE._sync_engine!(e, prob)
        sol = CTE.resolve!(e; warm=true)   # counters reset per call: sol.iter is this one's
        _solved(sol) || @warn "ExaBackend: MadNLP returned status $(sol.status)."
        @info "ExaBackend (resolve!): $(sol.status) in $(sol.iter) iterations, " *
              "$(round(sol.time, digits=3)) s, objective $(sol.objective)"
    else
        opts.iterative && c !== nothing &&
            @info "ExaBackend: structure or solver options changed since the last solve; rebuilding."
        # from the saved solution: with its saved multipliers and barrier, if any
        ws = kind === :det ? nothing : _load_warm(cfg, b, guess)
        reduced = cfg.discretization === :implicit_midpoint
        if reduced
            # Preserve the physical final time on free-time transfers.
            guess = (;guess=(;x=guess[:x_guess], u=guess[:u_guess], tf=guess[:tf_guess]))
        else
            guess = _exa_guess(prob, guess)
        end
        sol = nothing
        if ws !== nothing
            sol = try
                # A reduced warm state already supplies the nominal primal.
                start = reduced ? (;substeps=ws.substeps) : guess
                _exa_solve(prob, b, opts; autoscale, warm=ws.warm, start...)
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
_stage_controls(cfg, u) = cfg.discretization === :implicit_midpoint ?
    (u[:,1:end-1] + u[:,2:end])/2 : _to_exa_u(u)

# The wrapper already stores the node table. Keep the same names and
# availability conventions as nominal_grid(::CTE.Solution).
function CTE.nominal_grid(sol::ContinuousTimeSOFFC.SoffcSolution)
    isnothing(sol.nlp) && throw(ArgumentError("nominal_grid requires method=:reduced_kkt"))
    (;sol.t, sol.x, sol.u, P=sol.p, S=isnothing(sol.nlp.S) ? nothing : sol.s,
        Σ=sol.σ, L=stack(sol.nlp.L, sol.t))
end

#---------------------------------------#
#------------- Det / SOOC -------------#
#---------------------------------------#

function ContinuousTimeSOFFC._solve_det!(det::Det, b::ExaBackend, opts::SolveOptions)
    (; ocp) = det
    (; N) = ocp.dim
    _check_common(det, opts; chol=false)


    # Guess of a (re)build: previous solution when iterating, else the stored initial guess
    x0, u0 = opts.iterative && !isnan(det.cost) && size(det.sol.x, 2) == N ?
             (det.sol.x, det.sol.u) : (det.ini.x, det.ini.u)
    sol = _exa_run!(det, :det, b, opts; x_guess=x0, u_guess=_to_exa_u(u0))

    xopt, uopt, tsopt = sol.x, _from_exa_u(sol.u), collect(CTE.times(sol))
    _solved(sol) && opts.save_inifile && saveload(get_filename(det); xopt, uopt, tsopt)
    det.sol = DetSolution(xopt, uopt, tsopt, CTE.final_time(sol))
    det.solved = _solved(sol)
    compute_cost!(det)
    return nothing
end

function ContinuousTimeSOFFC._solve_sooc!(sooc::Sooc, b::ExaBackend, opts::SolveOptions;
    chol::Bool=false, autoscale=:auto)

    (; ocp) = sooc
    (; N) = ocp.dim
    _check_common(sooc, opts; chol)


    # Guess of a (re)build: previous solution when iterating, else the stored initial guess
    x0, u0, p0 = opts.iterative && !isnan(sooc.cost) && size(sooc.sol.x, 2) == N ?
                 (sooc.sol.x, sooc.sol.u, sooc.sol.p) :
                 (sooc.ini.x, sooc.ini.u, sooc.ini.p)
    sol = _exa_run!(sooc, :sooc, b, opts; autoscale, x_guess=x0, u_guess=_to_exa_u(u0), P_guess=p0)

    xopt, popt, uopt, tsopt = sol.x, sol.P, _from_exa_u(sol.u), collect(CTE.times(sol))
    if _solved(sol) && opts.save_inifile
        check_psd(popt) || (popt = fix_psd_cols(popt))
        saveload(get_filename(sooc); xopt, uopt, tsopt, popt)
        _save_warm(sooc, sol)
    end
    sooc.sol = SoocSolution(xopt, uopt, popt, tsopt, CTE.final_time(sol))
    sooc.solved = _solved(sol)
    compute_cost!(sooc)
    return nothing
end

#---------------------------------------#
#---------------- SOFFC ----------------#
#---------------------------------------#

# The SOFFC guess from a solution without the filter / control Riccati (det, SOOC).
# The generic path solves an LQG problem around (x, u) for P, S and the gains K, L; Exa
# starts from x, u, P, S only, and `CTE.complete_guess` gives the P, S that satisfy the
# flow rows of Exa's own scheme at (x, u), in a few tens of ms where the LQG solve takes
# seconds (planar arm, N = 376).  Only under ExaBackend (`soffc.backend`, set by
# `_prepare!` before the guess is built); `ExaBackend(kwargs = (; fast_completion = false))`
# keeps the LQG completion.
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
    _exa_gains(soffc, sol, t, T) -> (L, K)

The gains of an Exa solution on the nodes of `soffc`. Stage k's gain acts at
node k+1, and node 1 takes stage 1 as in `_from_exa_u`. `K = P C' W` uses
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

    (; ocp) = soffc
    (; N) = ocp.dim
    _check_common(soffc, opts; chol)
    _chance_any(soffc.chance_bounds) && error("ExaBackend does not support chance_bounds yet.")


    prev = opts.iterative && !isnan(soffc.cost) && size(soffc.sol.x, 2) == N
    ini = prev ? soffc.sol : soffc.ini
    if soffc.discretization === :implicit_midpoint
        mid = prev ? ini.nlp.u.values : ini.u_mid
        U = isnothing(mid) ? _stage_controls(soffc, ini.u) : mid
        guess = (x_guess=ini.x, u_guess=U, tf_guess=ini.t[end])
    else
        guess = (x_guess=ini.x, u_guess=_to_exa_u(ini.u))
        isnothing(ini.p) || (guess = merge(guess, (P_guess=ini.p,)))
        isnothing(ini.s) || (guess = merge(guess, (S_guess=ini.s,)))
    end

    sol = _exa_run!(soffc, :soffc, b, opts; autoscale, guess...)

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
    gains = _exa_gains(soffc, sol, tsopt, T_val, grid)
    _store_soffc_solution!(soffc, xopt, uopt, tsopt, T_val, sopt, popt, σopt;
        save=_solved(sol) && opts.save_inifile, gains, nlp=sol.nlp)
    _solved(sol) && opts.save_inifile && _save_warm(soffc, sol)
    soffc.cost = sol.objective
    soffc.solved = _solved(sol)

    @info "Total cost $(soffc.cost) with direct SOFFC solving (ExaBackend)"
    return nothing
end

end # module ContinuousTimeSOFFCExaExt
