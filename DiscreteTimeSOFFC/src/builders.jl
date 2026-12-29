"""
    _configure_optimizer!(model, opts::SolveOptions, b::JuMPBackend) -> nothing

Attach `b.optim` to `model` with linear solver `b.linear_solver` and translate the
solver-agnostic `opts` into its attributes. The configuration is recorded in
`model.ext[:solver_key]` so that `_ensure_optimizer!` can tell when it changed.

Supported optimizers: `:ipopt`, `:madnlp`, `:uno`.
"""
function _configure_optimizer!(model::JuMP.Model, opts::SolveOptions, b::JuMPBackend)

    if b.optim == :ipopt
        JuMP.set_optimizer(model, Ipopt.Optimizer)
        _ipopt_linear_solver!(model, b.linear_solver)
        JuMP.set_attribute(model, "sb", "yes")
        JuMP.set_attribute(model, "max_iter", opts.max_iter)
        JuMP.set_attribute(model, "tol", opts.tol)

        if opts.warm_start
            for (k, v) in (("warm_start_init_point", "yes"),
                ("bound_mult_init_method", "mu-based"),
                ("warm_start_bound_push", 1e-8),
                ("warm_start_bound_frac", 1e-8),
                ("warm_start_slack_bound_frac", 1e-8),
                ("warm_start_slack_bound_push", 1e-8),
                ("warm_start_mult_bound_push", 1e-8),
                ("mu_init", 1e-8))
                JuMP.set_attribute(model, k, v)
            end
        else
            JuMP.set_attribute(model, "warm_start_init_point", "no")
        end

        JuMP.set_attribute(model, "mu_strategy", opts.mu_adaptive ? "adaptive" : "monotone")

        JuMP.set_attribute(model, "nlp_scaling_method", opts.nlp_scaling ? "gradient-based" : "none")

        opts.print_iter ? JuMP.unset_silent(model) : JuMP.set_silent(model)

        if opts.hessian_approx
            JuMP.set_attribute(model, "hessian_approximation", "limited-memory")
        else
            JuMP.set_attribute(model, "hessian_approximation", "exact")
        end

    elseif b.optim == :madnlp
        JuMP.set_optimizer(model, MadNLP.Optimizer)
        JuMP.set_attribute(model, "tol", opts.tol)
        JuMP.set_attribute(model, "max_iter", opts.max_iter)

        if opts.warm_start
            JuMP.set_attribute(model, "bound_push", 1e-8)
            JuMP.set_attribute(model, "bound_fac", 1e-8)
        else
            JuMP.set_attribute(model, "bound_push", 1e-2)
            JuMP.set_attribute(model, "bound_fac", 1e-2)
        end

        if opts.mu_adaptive
            JuMP.set_attribute(model, "barrier", MadNLP.QualityFunctionUpdate(mu_init=opts.warm_start ? 1e-8 : 1e-2))
        else
            JuMP.set_attribute(model, "barrier", MadNLP.MonotoneUpdate(mu_init=opts.warm_start ? 1e-8 : 1e-2))
        end

        JuMP.set_attribute(model, "nlp_scaling", opts.nlp_scaling)
        JuMP.set_attribute(model, "linear_solver", _madnlp_linear_solver(b.linear_solver))
        _madnlp_ls_options!(Val(b.linear_solver), model)

        opts.print_iter ?
        JuMP.set_attribute(model, "print_level", MadNLP.INFO) :
        JuMP.set_attribute(model, "print_level", MadNLP.ERROR)

        if opts.hessian_approx
            JuMP.set_attribute(model, "hessian_approximation", MadNLP.CompactLBFGS)
            JuMP.set_attribute(model, "quasi_newton_options", MadNLP.QuasiNewtonOptions(max_history=6))
        else
            JuMP.set_attribute(model, "hessian_approximation", MadNLP.ExactHessian)
        end

    elseif b.optim == :uno
        JuMP.set_optimizer(model, () -> UnoSolver.Optimizer()) # preset="ipopt"
        JuMP.set_attribute(model, "max_iterations", opts.max_iter)
        JuMP.set_attribute(model, "primal_tolerance", opts.tol)
        JuMP.set_attribute(model, "dual_tolerance", opts.tol)
        opts.print_iter ? JuMP.unset_silent(model) : JuMP.set_silent(model)
        # warm_start / mu_adaptive / hessian_approx / linear_solver have no direct
        # Uno equivalents here and are left at the preset's defaults.
        b.linear_solver === :mumps ||
            @warn "Uno uses its preset linear solver; linear_solver = :$(b.linear_solver) is ignored." maxlog = 1

    else
        error("Unknown optimizer: $(b.optim). Choose :ipopt, :madnlp, or :uno.")
    end
    # user attributes last: they override the defaults above
    for (k, v) in pairs(b.kwargs)
        JuMP.set_attribute(model, String(k), v)
    end
    model.ext[:solver_key] = _solver_key(opts, b)
    return nothing
end

_solver_key(opts::SolveOptions, b::JuMPBackend) =
    (b.optim, b.linear_solver, opts.tol, opts.max_iter, opts.print_iter, opts.warm_start,
        opts.mu_adaptive, opts.nlp_scaling, opts.hessian_approx, b.kwargs)

"""
    _ensure_optimizer!(model, opts, b) -> nothing

Re-attach the optimizer when the solver configuration changed since the model was
configured (no model rebuild: JuMP copies the model into the new optimizer).
"""
function _ensure_optimizer!(model::JuMP.Model, opts::SolveOptions, b::JuMPBackend)
    get(model.ext, :solver_key, nothing) == _solver_key(opts, b) && return nothing
    @info "Solver configuration changed: re-attaching $(b.optim) ($(b.linear_solver))"
    _configure_optimizer!(model, opts, b)
end

#---------------------------------------#
#------- Symbolic Function Builder -----#
#---------------------------------------#

# Trace each callback once. Independent mean symbols preserve local partial derivatives.
function _evaluate(f, x̄, args...)
    applicable(f, args..., x̄) && return (f(args..., x̄), true)
    applicable(f, args...) || throw(ArgumentError(
        "Expected $f with $(length(args)) arguments and optional final mean state"))
    return f(args...), false
end

function _build_model_expressions(dim, dynamics, costs, outputs, x, u, t, p, x̄)
    (; nx, nw, ny, nn) = dim
    dyn, dyn_mean = _evaluate(dynamics, x̄, x, u, t, p)
    if dyn isa AbstractVector && nw == 0
        dyn = (dyn, zeros(eltype(x), nx, 0))
    end
    dyn isa Tuple && length(dyn) in (2, 3) ||
        throw(ArgumentError("dynamics must return (f,G), (f,G,M) or f alone for nw=0"))
    _shape("dynamics f", dyn[1], (nx,))
    _shape("dynamics G", dyn[2], (nx, nw))
    length(dyn) == 3 && _shape("mass matrix", dyn[3], (nx, nx))
    cost, cost_mean = _evaluate(costs, x̄, x, u, t, p)
    cost isa Tuple && length(cost) in (2, 4) && all(v -> v isa Number, cost) ||
        throw(ArgumentError("costs must return two or four scalar terms"))
    for term in cost[2:2:end]
        term isa Symbolics.Num || continue
        isdisjoint(Symbolics.get_variables(term), u) ||
            throw(ArgumentError("Terminal costs cannot depend on the control u"))
    end
    obs, obs_mean = outputs === nothing ? (nothing, false) : _evaluate(outputs, x̄, x, t, p)
    if outputs !== nothing
        obs isa Tuple && length(obs) == 2 || throw(ArgumentError("outputs must return (g,H)"))
        _shape("outputs g", obs[1], (ny,))
        _shape("outputs H", obs[2], (ny, nn))
    end
    return dyn, cost, obs, dyn_mean || cost_mean || obs_mean
end

build_funcs(dynamics, costs, data::ProblemData; kwargs...) = build_funcs(dynamics, costs, nothing, data; kwargs...)

function build_funcs(dynamics::TD, costs::TC, outputs::TO, data::ProblemData;
    symbolic_simplify::Bool=false,
    cse::Bool=true,
    filter_exact::Bool=false, semi_implicit::Bool=false) where {TD<:Function,TC<:Function,TO<:Union{Function,Nothing}}

    (; dim, par) = data
    (; nx, nu, nw) = dim

    par_array = get_par_array(par; sym=true)
    par_sym = update_par(par, par_array)
    Symbolics.@variables t dt
    x, u, x̄ = add_symbolic_variables((:x, nx), (:u, nu), (:x̄, nx))

    dynamics_expr, costs_expr, outputs_expr, uses_mean =
        _build_model_expressions(dim, dynamics, costs, outputs, x, u, t, par_sym, x̄)
    has_outputs = outputs !== nothing

    drift = dynamics_expr[1]
    diffusion = dynamics_expr[2]

    has_massmatrix = length(dynamics_expr) == 3
    M_expr_raw = has_massmatrix ? Symbolics.Num.(dynamics_expr[3]) : nothing

    has_cost_mean = length(costs_expr) == 4   # user returned (ℓ, ϕ, ℓ_mean, ϕ_mean)
    ℓ_expr = data.cost_scale * dt * costs_expr[1]
    ϕ_expr = data.cost_scale * costs_expr[2]
    # ℓ_mean carries the same dt factor as ℓ (per-step running cost); ϕ_mean, like
    # ϕ, is a one-off terminal term and does not.
    ℓmean_expr = has_cost_mean ? data.cost_scale * dt * costs_expr[3] : zero(ℓ_expr)
    ϕmean_expr = has_cost_mean ? data.cost_scale * costs_expr[4] : zero(ϕ_expr)

    g_expr = H_expr = nothing   # set below when present
    if has_outputs
        # Discretisation of dyₜ = g dt + H dnₜ
        g_expr = outputs_expr[1] * dt
        H_expr = outputs_expr[2] * sqrt(dt)
    end

    if symbolic_simplify   # every expression present (`nothing`: absent)
        _symp(::Nothing) = nothing
        _symp(v::AbstractArray) = Symbolics.simplify.(v)
        _symp(v) = Symbolics.simplify(v)
        drift, diffusion, M_expr_raw, g_expr, H_expr, ℓ_expr, ϕ_expr, ℓmean_expr, ϕmean_expr =
            _symp.((drift, diffusion, M_expr_raw, g_expr, H_expr, ℓ_expr, ϕ_expr, ℓmean_expr, ϕmean_expr))
    end

    # Constant folding (:tracing path): each matrix's nzval splits into a
    # :varying subset (still JuMP-traced per node, tied to the shrunk a/b/c/g/h
    # JuMP variables) and a :fix subset, evaluated once. `dt` counts as fixed
    # alongside the parameters: the Jacobians below come from the stepped map
    # x + f·dt, so nearly every entry carries a dt factor, and dt = T/(N-1) is
    # node-invariant. See `classify_entries`/`assemble_spmat`.
    fixed_syms = vcat(par_array, dt)
    # Trivial split used where classification does not apply (mass-matrix
    # dynamics — always solved via :oracle — and absent B/C/H).
    _all_varying(i_nnz) = (collect(1:length(i_nnz)), Int[])

    # ---- Jacobians of observation map (common to both dynamics paths) ----
    if has_outputs
        H_expr_sp = sparse(H_expr)
        C_expr = Symbolics.sparsejacobian(g_expr, x)
        i_nnzC = nnz_indices(C_expr)
        i_nnzH = nnz_indices(H_expr_sp)
        idxC_var, idxC_fix = classify_entries(C_expr.nzval, fixed_syms)
        idxH_var, idxH_fix = classify_entries(H_expr_sp.nzval, fixed_syms)
    else
        i_nnzC = CartesianIndex{2}[]
        i_nnzH = CartesianIndex{2}[]
        idxC_var, idxC_fix = _all_varying(i_nnzC)
        idxH_var, idxH_fix = _all_varying(i_nnzH)
    end

    @info "Compiling RuntimeGeneratedFunctions from symbolic expressions..."

    ℓtot_expr = ℓ_expr + ℓmean_expr   # ℓ_fun's per-step cost (ℓ + ℓ_mean)
    C_nz = has_outputs ? C_expr.nzval : nothing
    H_nz = has_outputs ? H_expr_sp.nzval : nothing

    # ---- Dynamics: mass-matrix path or standard Euler-Maruyama ----
    if has_massmatrix
        filter_exact &&
            @warn "filter_exact is not implemented for mass-matrix dynamics: the filter states use the Euler step."
        semi_implicit &&
            @warn "semi_implicit is not implemented for mass-matrix dynamics: the position states use the Euler step."
        # The dynamics maps and the :oracle residual maps are built in massmatrix.jl
        # (runtime factorisation of M, no symbolic inverse).
        f_fun, A_fun, B_fun, G_fun, oracle_fun, i_nnzA, i_nnzB, i_nnzG =
            _mm_build_discrete(M_expr_raw, drift, diffusion, C_nz, H_nz, ℓtot_expr,
                x, u, t, x̄, dt, par_array, nx, nu, nw; cse)
        # Mass-matrix dynamics always run through :oracle — no folding.
        idxA_var, idxA_fix = _all_varying(i_nnzA)
        idxB_var, idxB_fix = _all_varying(i_nnzB)
        idxG_var, idxG_fix = _all_varying(i_nnzG)
    else
        # Standard Euler-Maruyama: x_{k+1} = x_k + f*dt + G*√dt*dw where dw=N(0,I) 
        @info "Computing Jacobians..."
        f_expr = x + drift * dt

        # Position rows ẋᵢ = xⱼ (the drift is exactly another state): position i => velocity j
        pos = Dict{Int,Int}()
        for i in 1:nx
            j = findfirst(k -> k != i && isequal(drift[i], x[k]), 1:nx)
            j === nothing || (pos[i] = j)
        end

        if filter_exact
            # First-order filter rows ẋᵢ = aᵢxᵢ + bᵢ(other states, u, t) with a constant
            # rate aᵢ = ∂fᵢ/∂xᵢ (parameters only, e.g. -1/τ): exact drift step with the
            # inputs held over [t, t+dt], xᵢ⁺ = xᵢ + fᵢ(eᵃᵈᵗ - 1)/a. The noise entering the
            # row gets its exact gain as well (see the noise below).
            # Velocities (the drift of a position row) are not filters, even with a linear
            # damping (q̈ = (u - Bq̇ - Kq)/I): they keep the Euler step.
            velocities = Set(values(pos))
            par_set = Set(par_array)
            id_filt = Int[]
            rate_filt = Dict{Int,Any}()
            for i in 1:nx
                i in velocities && continue
                aᵢ = Symbolics.derivative(drift[i], x[i])
                issubset(Symbolics.get_variables(aᵢ), par_set) || continue
                iszero(Symbolics.simplify(aᵢ)) && continue
                f_expr[i] = x[i] + drift[i] * dt * _filter_exprel(aᵢ * dt)
                push!(id_filt, i)
                rate_filt[i] = aᵢ
            end
            @info "filter_exact: exact first-order step for states $id_filt."
        end

        if semi_implicit
            # Semi-implicit (symplectic) Euler for position rows ẋᵢ = xⱼ (xⱼ another state, the
            # velocity): xᵢ⁺ = xᵢ + xⱼ⁺dt, with xⱼ⁺ the velocity after its own step instead
            # of xⱼ (velocities never take the filter_exact step, see above).
            # Velocities are stepped before their positions (chain ẋ₁ = x₂, ẋ₂ = x₃: x₂ first);
            # rows in a cycle keep the explicit step. The noise keeps Gᵢ√dt: the consistent extra
            # term dt·Gⱼ√dt (velocity noise carried into the position) is O(dt^{3/2}).
            id_pos = Pair{Int,Int}[]
            while !isempty(pos)
                ready = [i for (i, j) in pos if !haskey(pos, j)]
                isempty(ready) && (@warn "semi_implicit: cyclic position rows $(sort(collect(keys(pos)))) keep the explicit step."; break)
                for i in sort(ready)
                    f_expr[i] = x[i] + f_expr[pos[i]] * dt
                    push!(id_pos, i => pos[i])
                    delete!(pos, i)
                end
            end
            if isempty(id_pos)
                @warn "semi_implicit: no position row found (a row whose drift is exactly another state, " *
                      "e.g. ẋ₁ = s[2]): all states keep the Euler step."
            else
                @info "semi_implicit: semi-implicit step for position states (position => velocity) " *
                      join(("$i => $j" for (i, j) in id_pos), ", ") * "."
            end
        end

        # Noise over the step: Gᵢ√dt (Euler-Maruyama). For a filter row stepped exactly, the noise
        # injected at s ∈ [0, dt] decays by e^{aᵢ(dt-s)} before the end of the step, so its
        # variance is Gᵢ²∫₀ᵈᵗe^{2aᵢs}ds = Gᵢ²(e^{2aᵢdt} - 1)/(2aᵢ).
        G_dt = diffusion * sqrt(dt)
        if filter_exact
            for (i, aᵢ) in rate_filt
                G_dt[i, :] = diffusion[i, :] * sqrt(dt * _filter_exprel(2aᵢ * dt))
            end
            # This row scaling makes each row's variance exact, not the covariance between a
            # filter row and another row driven by the same noise column (exact gain:
            # GᵢGⱼ∫₀ᵈᵗe^{(aᵢ+aⱼ)s}ds, overestimated by the product of the row gains).
            _nzG(e) = !iszero(e)   # structural zero (a symbolic constant 0 included)
            shared = sort([i for i in keys(rate_filt)
                           if any(k -> _nzG(diffusion[i, k]) &&
                                       any(j -> j != i && _nzG(diffusion[j, k]), 1:nx), 1:nw)])
            isempty(shared) ||
                @warn "filter_exact: filter states $shared share a noise column with other states; their " *
                      "variances are exact but their cross-covariances with those states are approximate. " *
                      "Give each filter row its own noise column (e.g. a diagonal G) for an exact noise step."
        end
        G_expr_sp = sparse(G_dt)
        A_expr = Symbolics.sparsejacobian(f_expr, x)
        B_expr = Symbolics.sparsejacobian(f_expr, u)

        i_nnzA = nnz_indices(A_expr)
        i_nnzG = nnz_indices(G_expr_sp)

        f_fun = _build_rgf(f_expr, x, u, t, x̄, dt, par_array; cse)
        A_fun = _build_rgf(A_expr.nzval, x, u, t, x̄, dt, par_array; cse)
        idxA_var, idxA_fix = classify_entries(A_expr.nzval, fixed_syms)

        i_nnzB = nnz_indices(B_expr)
        B_fun = _build_rgf(B_expr.nzval, x, u, t, x̄, dt, par_array; cse)
        idxB_var, idxB_fix = classify_entries(B_expr.nzval, fixed_syms)
        G_fun = _build_rgf(G_expr_sp.nzval, x, u, t, x̄, dt, par_array; cse)
        idxG_var, idxG_fix = classify_entries(G_expr_sp.nzval, fixed_syms)
        oracle_fun = _residual_maps(f_expr, A_expr.nzval, B_expr.nzval, G_expr_sp.nzval,
            C_nz, H_nz, ℓtot_expr, (x, u, t, x̄, dt, par_array); cse)
    end

    # ---- Remaining compiled functions (same for both paths) ----
    if has_outputs
        g_fun = _build_rgf(g_expr, x, t, x̄, dt, par_array; cse)
        C_fun = _build_rgf(C_expr.nzval, x, t, x̄, dt, par_array; cse)
        H_fun = _build_rgf(H_expr_sp.nzval, x, t, x̄, dt, par_array; cse)
    else
        g_fun = C_fun = H_fun = nothing
    end

    # ℓ_mean/ϕ_mean are folded into the compiled running/terminal cost here —
    # evaluated at the mean trajectory like ℓ/ϕ themselves, but excluded from
    # the Q/R/Qf Hessian derivation below (which uses bare ℓ_expr/ϕ_expr).
    ℓ_fun = _build_rgf_scalar(ℓtot_expr, x, u, t, x̄, dt, par_array; cse)
    ϕ_fun = _build_rgf_scalar(ϕ_expr + ϕmean_expr, x, t, x̄, par_array; cse)

    # ---- Cost matrices R, Q, Qf ----
    # Always the exact Hessian of the user's own ℓ, ϕ (never ℓ_mean/ϕ_mean —
    # see build_problem docstring); e.g., for a quadratic ℓ = x'Qx+u'Ru
    # this reproduces Q, R exactly (Hessian(x'Qx) = 2Q).
    @info "R, Q, Qf built as the sparse Hessians of ℓ and ϕ."
    R_expr = 0.5 * Symbolics.sparsehessian(ℓ_expr, u)
    Q_expr = 0.5 * Symbolics.sparsehessian(ℓ_expr, x)
    Qf_expr = 0.5 * Symbolics.sparsehessian(ϕ_expr, x)

    # The feedback design and the covariance terms of the expected cost use the Q and R
    # blocks only: a mixed curvature ∂²ℓ/∂x∂u (e.g. a term x·u) is ignored there.
    let Nxu = Symbolics.sparsejacobian(Symbolics.gradient(ℓ_expr, u), x)
        any(!iszero, Nxu.nzval) &&
            @warn "ℓ has a mixed state-control curvature ∂²ℓ/∂x∂u ≠ 0: it shapes the mean trajectory but is " *
                  "ignored by the feedback gains and the covariance terms of the expected cost, which use " *
                  "only ∂²ℓ/∂x² and ∂²ℓ/∂u². Write ℓ without state-control cross terms for a consistent design."
    end

    # lower triangles: positions from nnz_indices, in the order of the .nzval compiled below
    Q_tril, Qf_tril, R_tril = tril(Q_expr), tril(Qf_expr), tril(R_expr)
    i_nnzQ, i_nnzQf, i_nnzR = nnz_indices(Q_tril), nnz_indices(Qf_tril), nnz_indices(R_tril)

    Q_fun = _build_rgf(Q_tril.nzval, x, u, t, x̄, dt, par_array; cse)
    Qf_fun = _build_rgf(Qf_tril.nzval, x, t, x̄, par_array; cse)
    R_fun = _build_rgf(R_tril.nzval, x, u, t, x̄, dt, par_array; cse)

    # Argument order below must match the Funcs field declaration order exactly: the
    # var/fix index vectors are same-typed and passed positionally. Keep them paired.
    return Funcs(f_fun, g_fun, G_fun, A_fun, B_fun, C_fun, H_fun,
        ℓ_fun, ϕ_fun, Q_fun, Qf_fun, R_fun,
        i_nnzA, i_nnzB, i_nnzC, i_nnzG, i_nnzH,
        idxA_var, idxA_fix, idxB_var, idxB_fix,
        idxC_var, idxC_fix, idxG_var, idxG_fix,
        idxH_var, idxH_fix,
        i_nnzQ, i_nnzQf, i_nnzR,
        has_massmatrix, uses_mean,
        oracle_fun,   # residual maps of the JuMP :oracle path, per problem kind
        (; dynamics, costs, outputs, filter_exact, semi_implicit))
end

"""
    _residual_maps(f, A, B, G, C, H, ℓ, args; cse) -> (; det, sooc, soffc)

Node residual maps of the `:oracle` path for standard dynamics: one compiled
function of `args` per problem kind, over the rows `[f; ℓ]` (Det),
`[f; A; G; ℓ]` (SOOC) and `[f; A; B; G; C; H; ℓ]` (SOFFC; `nothing` without
outputs), `A`…`H` being nonzero values. Compiling each kind as a whole lets CSE
share subexpressions across all its rows.
"""
function _residual_maps(f, A, B, G, C, H, ℓ, args; cse::Bool=true)
    res(blocks...) = _build_rgf(vcat(blocks...), args...; cse)
    return (det=res(f, ℓ), sooc=res(f, A, G, ℓ),
        soffc=C === nothing ? nothing : res(f, A, B, G, C, H, ℓ))
end

#---------------------------------------#
#----------- Struct Builders -----------#
#---------------------------------------#

const _BUILD_KWARGS_DOC = """
The builder stores the `backend` and allocates solution arrays. Call
[`solve!`](@ref) to construct the optimisation model and solve it. Pass
`init` and solver options to `solve!`. You can also switch backends there.

`problem_name` prefixes warm-start filenames. It defaults to
`prob.problem_name`.
"""

"""
    build_det(prob::Problem, backend=JuMPBackend(); problem_name=prob.problem_name) -> Det

Prepare a deterministic open-loop control problem. The solver minimises
the running and terminal costs along a noise-free trajectory subject to
the dynamics and bounds. It ignores initial uncertainty and process noise.

After `solve!(deter)`, read the states in `deter.sol.x`, controls in
`deter.sol.u` and objective in `deter.cost`. The solution can initialise
a feedback problem with `solve!(soffc; init=deter.sol)`.

$(_BUILD_KWARGS_DOC)
"""
function build_det(data::ProblemData, fun::Funcs, backend::AbstractBackend=JuMPBackend();
    problem_name::String="")

    sol = DetSolution(data.dim; T=data.T)
    TY = eltype(sol.x)
    return Det{TY}(problem_name, data, fun, JuMP.Model(),
        nothing, sol, TY(NaN), false,
        backend, _effective_helper_path(backend, fun))
end

"""
    build_sooc(prob::Problem, backend=JuMPBackend(); problem_name=prob.problem_name) -> Sooc

Prepare a stochastic open-loop control problem. The solver chooses one
control sequence for all trials. It propagates the covariance due to initial
uncertainty and process noise to approximate the expected cost. Observations
and feedback gains play no role in this formulation.

After `solve!(sooc)`, `sooc.sol.x` holds the mean states,
`sooc.sol.u` the controls and `sooc.sol.p` the packed state
covariances. Read the approximate expected cost in `sooc.cost`.

$(_BUILD_KWARGS_DOC)
"""
function build_sooc(data::ProblemData, fun::Funcs, backend::AbstractBackend=JuMPBackend();
    problem_name::String="", matrix_bounds=(;))

    sol = SoocSolution(data.dim; T=data.T)
    TY = eltype(sol.x)
    return Sooc{TY}(problem_name, data, fun, JuMP.Model(),
        nothing, sol, TY(NaN), false,
        backend, false, _effective_helper_path(backend, fun), false, ones(TY, data.dim.nc), _matrix_bounds(data.dim, backend, matrix_bounds))
end

"""
    _effective_helper_path(b::JuMPBackend, fun) -> Symbol

`b.helper_path`, except that mass-matrix dynamics always use `:oracle`
(`M\\rhs` cannot be traced by JuMP).
"""
function _effective_helper_path(b::JuMPBackend, fun::Funcs)
    b.helper_path in (:tracing, :oracle) ||
        error("Unknown helper_path :$(b.helper_path) — expected :tracing or :oracle")
    if fun.has_massmatrix && b.helper_path == :tracing
        @info "Mass-matrix dynamics require helper_path=:oracle (M\\rhs cannot be traced by JuMP): using :oracle." maxlog = 1
        return :oracle
    end
    return b.helper_path
end

"""
    build_soffc(prob::Problem, backend=JuMPBackend(); problem_name=prob.problem_name) -> Soffc

Prepare a stochastic feedforward and feedback control problem. Supply
`outputs` to [`build_problem`](@ref) to describe the observations and their
noise. The solver accounts for feedback from the estimated state when
optimising the mean trajectory and feedforward controls.

After `solve!(soffc)`, read the mean states and feedforward controls
in `soffc.sol.x` and `soffc.sol.u`, the control and Kalman gains
in `soffc.lqg.L` and `soffc.lqg.K`, and the approximate expected
cost in `soffc.cost`.

You can solve SOFFC directly or initialise it from a deterministic solution.
In this example `solve!` computes the initial gains along that trajectory.

```julia
deter = build_det(prob)
solve!(deter; init=0.0)
soffc = build_soffc(prob)
solve!(soffc; init=deter.sol)
```

$(_BUILD_KWARGS_DOC)
"""
function build_soffc(data::ProblemData, fun::Funcs, backend::AbstractBackend=JuMPBackend();
    problem_name::String="", matrix_bounds=(;))

    fun.g_fun === nothing &&
        error("A Soffc problem needs an `outputs` function. Supply it to build_problem.")

    sol = SoffcSolution(data.dim; T=data.T)
    TY = eltype(sol.x)
    limits = _matrix_bounds(data.dim, backend, matrix_bounds)
    mode = _covariance_mode(limits, _chance_bounds(backend))
    return Soffc{TY}(problem_name, data, fun, nothing, JuMP.Model(), nothing,
        sol, TY(NaN), false, TY(NaN),
        backend, mode,
        false, _effective_helper_path(backend, fun), false,
        ones(TY, data.dim.nc), ones(TY, data.dim.nc), nothing, limits)
end

#---------------------------------------#
#------------ LQG Builder --------------#
#---------------------------------------#

"""
    build_lqg(deter | sooc | soffc) -> Lqg

Use a solved problem to compute feedback around a fixed trajectory.
For example, `lqg = build_lqg(deter)` followed by `solve!(lqg)` computes
gains while keeping the deterministic plan fixed. A [`build_soffc`](@ref)
problem also optimises the plan.

The discrete-time LQG matrices linearise the dynamics around the mean
trajectory `(x, u)` on the grid `t`, or around the current solution of
a problem. Handles sensory delays of `δ` (time, rounded to steps) via state
augmentation: the augmented state is `x̃ = [xₜ; xₜ₋₁; …; xₜ₋δ]` of dimension
`nx*(δ+1)`. The weights `βlqg` (from `data.par`) enter `Qβ`/`Qfβ` for the
bi-level approximation.
"""
function build_lqg(data::ProblemData, fun::Funcs, x::AbstractMatrix, u::AbstractMatrix,
    t::AbstractVector; δ::Real=data.par.δ, T=t[end])
    (; A_fun, B_fun, G_fun, R_fun, Q_fun, Qf_fun, C_fun, H_fun) = fun
    (; N, nx, ny, nw, nu, nn) = data.dim
    (; βlqg) = data.par

    (; P0) = data.bounds
    TY = eltype(t)
    dt = T / (N - 1)
    par_array = _trajectory_parameters(data.par, T)

    # Delay in number of time steps (δ is a time: rounded to a whole number of steps)
    δ_steps = δ / dt
    δ = round(Int, δ_steps)
    abs(δ_steps - δ) > 1e-6 &&
        @warn "The delay δ = $(δ_steps * dt) is not a multiple of dt = $dt: using $δ steps ($(δ * dt))." maxlog = 1
    nx̃ = nx * (δ + 1)   # augmented state dimension

    x = x[1:nx, :]

    # ---- Evaluate matrices along the trajectory ----
    # Observations see the most-delayed block x_{i-δ} (constant history x_1 before
    # the start), at the current time t[i] — as in `simulate!` (g_fun_aug/H_fun_aug).
    iδ = [max(1, i - δ) for i in 1:N]
    C_traj = [Matrix{TY}(vec2mat(float(C_fun(x[:, iδ[i]], t[i], x[:, iδ[i]], dt, par_array)), ny, nx, fun.i_nnzC)) for i in 1:N]
    H_traj = [Matrix{TY}(vec2mat(float(H_fun(x[:, iδ[i]], t[i], x[:, iδ[i]], dt, par_array)), ny, nn, fun.i_nnzH)) for i in 1:N]
    A_traj = [Matrix{TY}(vec2mat(float(A_fun(x[:, i], u[:, i], t[i], x[:, i], dt, par_array)), nx, nx, fun.i_nnzA)) for i in 1:N]
    B_traj = [Matrix{TY}(vec2mat(float(B_fun(x[:, i], u[:, i], t[i], x[:, i], dt, par_array)), nx, nu, fun.i_nnzB)) for i in 1:N]
    G_traj = [Matrix{TY}(vec2mat(float(G_fun(x[:, i], u[:, i], t[i], x[:, i], dt, par_array)), nx, nw, fun.i_nnzG)) for i in 1:N]
    Q_traj = [Matrix{TY}(vec2symm(Q_fun(x[:, i], u[:, i], t[i], x[:, i], dt, par_array), nx, fun.i_nnzQ)) for i in 1:N-1]
    R_traj = [Matrix{TY}(vec2symm(R_fun(x[:, i], u[:, i], t[i], x[:, i], dt, par_array), nu, fun.i_nnzR)) for i in 1:N-1]
    Qf = Matrix{TY}(vec2symm(Qf_fun(x[:, end], t[end], x[:, end], par_array), nx, fun.i_nnzQf))

    # ---- Build augmented matrices for delay handling ----
    Ã = [zeros(TY, nx̃, nx̃) for _ in 1:N]
    B̃ = [zeros(TY, nx̃, nu) for _ in 1:N]
    C̃ = [hcat(zeros(TY, ny, nx * δ), C_traj[i]) for i in 1:N]
    G̃ = [zeros(TY, nx̃, nw) for _ in 1:N]
    H̃ = H_traj

    Q̃β = [zeros(TY, nx̃, nx̃) for _ in 1:N-1]
    Q̃fβ = zeros(TY, nx̃, nx̃)
    Q̃ = [zeros(TY, nx̃, nx̃) for _ in 1:N-1]
    Q̃f = zeros(TY, nx̃, nx̃)
    R̃ = R_traj

    # Initial augmented covariance: FULLY CORRELATED, P̃0 = 1_{(δ+1)×(δ+1)} ⊗ P0.
    # Paired with `simulate!`, which repeats one draw across the δ+1 slots.
    P̃0 = zeros(TY, nx̃, nx̃)
    for j in 0:δ, k in 0:δ
        P̃0[(1+nx*j):(nx*(j+1)), (1+nx*k):(nx*(k+1))] .= P0
    end

    @inbounds for i in 1:N
        # Augmented linearisation
        Ã[i][1:nx, 1:nx] .= A_traj[i]
        δ > 0 && (Ã[i][nx+1:nx̃, 1:nx*δ] .= I(nx * δ))
        B̃[i][1:nx, :] .= B_traj[i]
        G̃[i][1:nx, :] .= G_traj[i]

        if i < N
            Q̃β[i][1:nx, 1:nx] .= βlqg .* Q_traj[i]
            Q̃[i][1:nx, 1:nx] .= Q_traj[i]
        end
    end

    Q̃fβ[1:nx, 1:nx] .= βlqg .* Qf
    Q̃f[1:nx, 1:nx] .= Qf

    return Lqg(Ã, B̃, G̃, C̃, H̃, Q̃fβ, Q̃f, Q̃β, Q̃, R̃, P̃0)
end

build_lqg(formulation::Union{Det,Sooc,Soffc}) =
    build_lqg(formulation.data, formulation.fun, formulation.sol.x, formulation.sol.u, formulation.sol.t; T=formulation.sol.T)

# (exp(z) - 1) / z, including its derivatives at zero. Keep the operation
# intact through symbolic code generation so it can also build a JuMP expression.
_filter_exprel_series(z) = 1 + z * (1/2 + z * (1/6 + z * (1/24 + z/120)))
_filter_exprel(z::Real) = abs(z) <= 1e-3 ? _filter_exprel_series(z) : expm1(z) / z

function _filter_exprel(z::JuMP.AbstractJuMPScalar)
    small = JuMP.op_less_than_or_equal_to(z * z, 1e-6)
    denominator = JuMP.op_ifelse(small, 1.0, z)
    return JuMP.op_ifelse(small, _filter_exprel_series(z), (exp(z) - 1) / denominator)
end
Symbolics.@register_symbolic _filter_exprel(z)

#---------------------------------------#
#---------- JuMP Model Builders --------#
#---------------------------------------#

"""
    build_jump_model(deter; opts, backend, helper_path=deter.helper_path) -> nothing

Construct the lean JuMP NLP of the deterministic problem: states `x`, controls
`u` and the step `x_{k+1} = f(x_k, u_k)`, with the objective `Σℓ + ϕ`. On the
`:oracle` path (needed for mass-matrix dynamics) the per-node oracle carries only
`x_{k+1}` and `ℓ` (no `A`/`G` helper variables).
"""
function build_jump_model(det::Det; opts::SolveOptions, backend::JuMPBackend,
    helper_path::Symbol=det.helper_path)

    (; data, fun, ini) = det
    (; N, nx, nu) = data.dim

    (; u_min, u_max, x_min, x_max) = data.bounds
    par = data.par

    model = det.mod
    JuMP.num_variables(model) != 0 && JuMP.empty!(model)
    model.ext[:revision] = det.data.revision
    _configure_optimizer!(model, opts, backend)

    # ---- Parameters ----
    par_array = get_par_array(par)
    par_idx = field_positions(par)
    JuMP.@variable(model, params[i in 1:length(par_array)] in JuMP.Parameter(par_array[i]))
    T = haskey(par_idx, :T) ? params[par_idx[:T]] : data.T

    dt = T / (N - 1)

    # ---- Decision variables ----
    JuMP.@variables(model, begin
        x_min[i] ≤ x[i=1:nx, j=1:N] ≤ x_max[i]
        u_min[i] ≤ u[i=1:nu, j=1:N] ≤ u_max[i]
    end)
    JuMP.@expression(model, t[j=1:N], (j - 1) * dt)

    # ---- Dynamics ----
    @info "Add JuMP dynamics (path: $helper_path)"
    if helper_path == :oracle
        T_concrete = haskey(par_idx, :T) ? JuMP.parameter_value(params[par_idx[:T]]) : data.T
        dt_concrete = T_concrete / (N - 1)
        t_concrete = [(j - 1) * dt_concrete for j in 1:N]
        # No A/G helpers: without covariance recursion nothing consumes them (the
        # oracle Jacobian of the step evaluates A/B directly at the iterate).
        ℓ_cost, ϕ_cost = _add_oracle_helpers!(model, fun, x, dt_concrete, t_concrete,
            params, par_idx, N, nx, nothing, nothing, nothing, nothing, nothing, ini;
            x_ref=ini.x[:, 1], u_ref=ini.u[:, 1], x_ref_terminal=ini.x[:, end])
        JuMP.@constraint(model, u[:, end-1] .== u[:, end])  # unused terminal control
        _init_oracle_cost_starts!(model, fun, t_concrete, dt_concrete, par_array, ini, N)
    else
        _add_state_dynamics!(model, N, dt, fun, params)
    end

    # ---- Boundary conditions ----
    _add_boundary_constraints!(model, data.bounds)

    # ---- Objective ----
    @info "Add JuMP objective"
    if helper_path == :oracle
        JuMP.@objective(model, Min, ϕ_cost + sum(ℓ_cost[j] for j in 1:N-1))
    else
        _add_objective_sooc!(model, N, dt, 0.0, fun.ℓ_fun, fun.ϕ_fun, params; stochastic=false)
    end

    # ---- Initial guess ----
    JuMP.set_start_value.(x, ini.x)
    JuMP.set_start_value.(u, ini.u)

    det.mod = model
    det.helper_path = helper_path
    return nothing
end

"""
    build_jump_model(sooc; opts, backend, chol=false, helper_path=sooc.helper_path) -> nothing

Construct and populate the JuMP NLP model for the discrete-time SOOC problem.
The covariance propagation uses the discrete Lyapunov recursion
`Pⱼ₊₁ = Aⱼ Pⱼ Aⱼᵀ + Gⱼ Gⱼᵀ`. The covariance terms of the objective are weighted
by `βsooc` (from `data.par`, `1` by default; the bi-level approximation sets it
to `1 - λ`).
"""
function build_jump_model(sooc::Sooc; opts::SolveOptions, backend::JuMPBackend,
    chol::Bool=false, helper_path::Symbol=sooc.helper_path, autoscale::Bool=sooc.autoscale)

    dim = sooc.data.dim
    (; N, nx, nc, nu, nw) = dim

    bounds = sooc.data.bounds

    (; u_min, u_max, x_min, x_max, P0) = bounds
    data = sooc.data
    par = data.par
    fun = sooc.fun
    (; A_fun, G_fun, ℓ_fun, ϕ_fun, Q_fun, Qf_fun, i_nnzA, i_nnzG, i_nnzQ, i_nnzQf,
        idxA_var, idxA_fix, idxG_var, idxG_fix) = fun
    # helper sizes (the structural non-zeros of this Funcs)
    nnzA, nnzG = length(i_nnzA), length(i_nnzG)

    # Constant/parameter/dt-only A,G entries are folded whenever the :tracing
    # path is used (the :oracle path handles the full Jacobians itself).
    nnzA_decl = helper_path == :tracing ? length(idxA_var) : nnzA
    nnzG_decl = helper_path == :tracing ? length(idxG_var) : nnzG

    ini = sooc.ini
    model = sooc.mod

    JuMP.num_variables(model) != 0 && JuMP.empty!(model)
    model.ext[:revision] = sooc.data.revision
    _configure_optimizer!(model, opts, backend)

    # ---- Parameters ----
    par_array = get_par_array(par)
    par_idx = field_positions(par)
    JuMP.@variable(model, params[i in 1:length(par_array)] in JuMP.Parameter(par_array[i]))

    T = haskey(par_idx, :T) ? params[par_idx[:T]] : data.T
    βsooc = params[par_idx[:βsooc]]

    ϵmin = par.ϵmin

    dt = T / (N - 1)

    # Concrete (Float64) time/reference, used only by the oracle path.
    # (`if` does not introduce a scope, so these stay visible at the
    #  oracle-guarded use sites below.)
    if helper_path == :oracle
        T_concrete = haskey(par_idx, :T) ? JuMP.parameter_value(params[par_idx[:T]]) : data.T
        dt_concrete = T_concrete / (N - 1)
        t_concrete = [(j - 1) * dt_concrete for j in 1:N]
    end

    # p: vech(P), or vech of its Cholesky factor with chol = true (diagonal ≥ ϵmin)
    psdmin = _psd_min(fill(-Inf, nc), chol ? ϵmin : 0.0, nx)

    # ---- AUTOSCALE: rewrite p as O(1) quantities, and the P rows in the same units ----
    # As for the SOFFC: P = D P̃ D, D = diag(d_scale) of powers of two from the envelope
    # of P₀ and the guess ini.p, and the P recursion rows and the P₀ pin divided by
    # d_r d_c (`rP`, on vech(P) whatever `chol`). P can span many orders of magnitude
    # (e.g. ~1e-7 for filtered activations, ~1e-2 for velocities): with absolute residuals,
    # the tolerance would let the solver erase most of the variance of a tiny entry.
    d_scale = autoscale ? _scale_from_diag(_envelope_diag(diag(P0), ini.p, nx), nx) : ones(nx)
    sP = autoscale ? (chol ? _vech_row(d_scale, nx) : _vech_outer(d_scale, nx)) : ones(nc)
    rP = autoscale ? _vech_outer(d_scale, nx) : nothing

    # `sP` is strictly positive: -Inf, 0.0 and +Inf bounds are unchanged
    p_lb, p_ub = _scaled_bounds(sooc.matrix_bounds, :P_min, :P_max, psdmin, sP, chol)
    pguess = (chol ? psd_to_chol(ini.p, ϵmin) : ini.p) ./ sP

    # ---- Decision variables ----
    JuMP.@variables(model, begin
        x_min[i] ≤ x[i=1:nx, j=1:N] ≤ x_max[i]
        p_lb[i] ≤ p[i=1:nc, j=1:N] ≤ p_ub[i]
        u_min[i] ≤ u[i=1:nu, j=1:N] ≤ u_max[i]
        a[i=1:nnzA_decl, j=1:N]
        g[i=1:nnzG_decl, j=1:N]
    end)
    model[:scale_p] = sP

    JuMP.@expression(model, t[j=1:N], (j - 1) * dt)

    # ---- Matrix expressions ----
    if helper_path == :tracing
        # Node-invariant folded entries (depend only on `params`/`dt`, so any
        # x,u,t,x̄ placeholder works — using the initial guess avoids
        # evaluating the discarded :varying entries at a possibly-singular
        # point), evaluated once.
        Afix = A_fun(ini.x[:, 1], ini.u[:, 1], ini.t[1], ini.x[:, 1], dt, params)[idxA_fix]
        Gfix = G_fun(ini.x[:, 1], ini.u[:, 1], ini.t[1], ini.x[:, 1], dt, params)[idxG_fix]
        JuMP.@expressions(model, begin
            A[j=1:N-1], assemble_spmat(1.0a[:, j], i_nnzA[idxA_var], Afix, i_nnzA[idxA_fix], nx, nx)
            G[j=1:N-1], assemble_spmat(1.0g[:, j], i_nnzG[idxG_var], Gfix, i_nnzG[idxG_fix], nx, nw)
        end)
    else
        JuMP.@expressions(model, begin
            A[j=1:N-1], vec2spmat(1.0a[:, j], nx, nx, i_nnzA)
            G[j=1:N-1], vec2spmat(1.0g[:, j], nx, nw, i_nnzG)
        end)
    end
    JuMP.@expressions(model, begin
        Q[j=1:N-1], vec2spsymm(1.0Q_fun(x[:, j], u[:, j], t[j], x[:, j], dt, params), nx, i_nnzQ)
        Qf, vec2spsymm(1.0Qf_fun(x[:, end], t[end], x[:, end], params), nx, i_nnzQf)
    end)
    JuMP.@expression(model, GG[j=1:N-1], G[j] * G[j]')

    # `sP .* p` is the AUTOSCALE change of variables: `P[j]` and `pc` (vech(P)) remain
    # the PHYSICAL quantities for every downstream consumer.
    if chol
        JuMP.@expressions(model, begin
            Lc[j=1:N], unvech(sP .* p[:, j])
            P[j=1:N], Symmetric(Lc[j] * Lc[j]')
        end)
        vP = [vech(P[j]) for j in 1:N]
        JuMP.@expression(model, pc[i=1:nc, j=1:N], vP[j][i])
    else
        p_phys = autoscale ? sP .* p : p
        JuMP.@expressions(model, begin
            pc[i=1:nc, j=1:N], p_phys[i, j]
            P[j=1:N], vech2symm(1.0pc[:, j])
        end)
    end

    P = model[:P]
    Q = model[:Q]
    Qf = model[:Qf]

    # ---- Helper constraints + dynamics ----
    @info "Add JuMP helper variable constraints (path: $helper_path)"
    if helper_path == :oracle
        ℓ_cost, ϕ_cost = _add_oracle_helpers!(model, fun, x, dt_concrete, t_concrete,
            params, par_idx, N, nx, a, nothing, g, nothing, nothing, ini;
            x_ref=ini.x[:, 1],
            u_ref=ini.u[:, 1],
            x_ref_terminal=ini.x[:, end])
        JuMP.@constraint(model, u[:, end-1] .== u[:, end])
        _add_covariance_recursion_sooc!(model, N, pc, A, P, GG; row_scale=rP)
    else
        _add_helper_constraints!(model, fun, params, dt, a, nothing, g, nothing, nothing)
        _add_dynamics_constraints_sooc!(model, N, dt, fun, params; row_scale=rP)
    end

    # ---- Boundary conditions ----
    _add_boundary_constraints!(model, data.bounds)
    _add_pin!(model, vech(P[1]), chol ? vech(_chol_pin(P0, ϵmin, nx)) : vech(P0), rP)

    # ---- Objective ----
    @info "Add JuMP objective"
    if helper_path == :oracle
        JuMP.@objective(model, Min,
            ϕ_cost + sum(ℓ_cost[j] for j in 1:N-1)
            + βsooc * tr(Qf * P[end])
            + βsooc * sum(tr(Q[j] * P[j]) for j in 1:N-1))
    else
        _add_objective_sooc!(model, N, dt, βsooc, ℓ_fun, ϕ_fun, params)
    end

    # ---- Initial guess ----
    JuMP.set_start_value.(x, ini.x)
    JuMP.set_start_value.(p, pguess)
    JuMP.set_start_value.(u, ini.u)
    JuMP.set_start_value.(a, helper_path == :tracing ? ini.a[idxA_var, :] : ini.a)
    JuMP.set_start_value.(g, helper_path == :tracing ? ini.g[idxG_var, :] : ini.g)
    helper_path == :oracle &&
        _init_oracle_cost_starts!(model, fun, t_concrete, dt_concrete, par_array, ini, N)

    chol && _matrix_constraints!(model, sooc.matrix_bounds, P)
    sooc.mod = model
    sooc.chol = chol
    sooc.helper_path = helper_path
    sooc.autoscale = autoscale
    sooc.scale_p = sP
    return nothing
end

# Value to which a covariance-like matrix M (P₀, S_N = Qf, Σ₀) is pinned when its
# Cholesky factor is the variable (chol = true): M + (2ϵmin)²I. Whatever M ⪰ 0 (even
# singular, e.g. Qf = 0 on some states), every diagonal of the factor then satisfies
# L_ii² ≥ λ_min(M) + 4ϵmin², i.e. L_ii ≥ 2ϵmin: strictly inside its bound L_ii ≥ ϵmin
# (a pin on the bound makes the NLP degenerate at the solution).
_chol_pin(M, ϵmin, n) = M + (2ϵmin)^2 * I(n)

# AUTOSCALE rows: a recursion row or pin of a scaled covariance block (P, S, Σ⁺) is divided
# by its scale `r` (on vech; exact, powers of two), so that its residual is in the units of
# the scaled variables. `r === nothing`: the row as it is.
_add_pin!(model, vM, v, r) =
    r === nothing ? JuMP.@constraint(model, vM .== v) : JuMP.@constraint(model, vM ./ r .== v ./ r)

_chance_any(fb) = fb !== false
_chance_state(fb) = fb === true || fb === :state
_chance_control(fb) = fb === true || fb === :control

# Which of P, S get the autoscale change of variables: `false` (neither),
# `true` (both), or `:P`/`:S` (one block only).
function _autoscale_targets(a::Union{Bool,Symbol})
    a === false && return (false, false)
    a === true && return (true, true)
    a === :P && return (true, false)
    a === :S && return (false, true)
    error("autoscale: expected false, true, :P, or :S, got $(repr(a))")
end

"""
    build_jump_model(soffc; opts, backend, chol=false, helper_path=soffc.helper_path, autoscale=soffc.autoscale) -> nothing

Construct and populate the JuMP NLP model for the complete discrete-time SOFFC
problem.  The Kalman gain `K` and LQ gain `L` are explicit decision variables
constrained by the discrete Riccati equations; covariances `P` (a priori) and
`S` (cost-to-go) evolve via the discrete recursions.

`autoscale` rewrites the `p`/`s`/`σ` decision variables as O(1) quantities, and
divides their recursion rows and boundary pins by the same scales — see the
"AUTOSCALE" notes below for the mechanism.
"""
function build_jump_model(soffc::Soffc; opts::SolveOptions, backend::JuMPBackend,
    chol::Bool=false, helper_path::Symbol=soffc.helper_path,
    autoscale::Union{Bool,Symbol}=soffc.autoscale)

    chance_bounds = soffc.chance_bounds
    dim = soffc.data.dim
    (; N, nx, nc, nu, ny, nw, nn) = dim

    bounds = soffc.data.bounds

    (; u_min, u_max, x_min, x_max, P0) = bounds
    data = soffc.data
    par = data.par
    fun = soffc.fun
    (; A_fun, B_fun, C_fun, G_fun, H_fun,
        ℓ_fun, ϕ_fun, Q_fun, Qf_fun, R_fun,
        i_nnzA, i_nnzB, i_nnzC, i_nnzG, i_nnzH, i_nnzQ, i_nnzQf, i_nnzR,
        idxA_var, idxA_fix, idxB_var, idxB_fix,
        idxC_var, idxC_fix, idxG_var, idxG_fix,
        idxH_var, idxH_fix) = fun
    # helper sizes (the structural non-zeros of this Funcs)
    nnzA, nnzB, nnzC, nnzG, nnzH = length.((i_nnzA, i_nnzB, i_nnzC, i_nnzG, i_nnzH))

    # Constant/parameter/dt-only A,B,C,G,H entries are folded whenever the
    # :tracing path is used (the :oracle path handles the full Jacobians itself).
    nnzA_decl = helper_path == :tracing ? length(idxA_var) : nnzA
    nnzB_decl = helper_path == :tracing ? length(idxB_var) : nnzB
    nnzC_decl = helper_path == :tracing ? length(idxC_var) : nnzC
    nnzG_decl = helper_path == :tracing ? length(idxG_var) : nnzG
    nnzH_decl = helper_path == :tracing ? length(idxH_var) : nnzH

    ini = soffc.ini
    model = soffc.mod

    _check_no_delay(par)

    @info "Building JuMP model for complete discrete-time SOFFC problem..."

    JuMP.num_variables(model) != 0 && JuMP.empty!(model)
    model.ext[:revision] = soffc.data.revision
    _configure_optimizer!(model, opts, backend)

    # ---- Parameters ----
    par_array = get_par_array(par)
    par_idx = field_positions(par)
    JuMP.@variable(model, params[i in 1:length(par_array)] in JuMP.Parameter(par_array[i]))

    T = haskey(par_idx, :T) ? params[par_idx[:T]] : data.T

    ϵmin = par.ϵmin

    dt = T / (N - 1)

    # Concrete (Float64) time/reference, used only by the oracle path.
    # (`if` does not introduce a scope, so these stay visible at the
    #  oracle-guarded use sites below.)
    if helper_path == :oracle
        T_concrete = haskey(par_idx, :T) ? JuMP.parameter_value(params[par_idx[:T]]) : data.T
        dt_concrete = T_concrete / (N - 1)
        t_concrete = [(j - 1) * dt_concrete for j in 1:N]
    end

    psdmin = _psd_min(fill(-Inf, nc), chol ? ϵmin : 0.0, nx)

    # ---- AUTOSCALE: rewrite p/s/σ as O(1) quantities ----
    do_scale_P, do_scale_S = _autoscale_targets(autoscale)

    P_diag_ref = _envelope_diag(diag(P0), ini.p, nx)
    d_scale = do_scale_P ? _scale_from_diag(P_diag_ref, nx) : ones(nx)

    # `Qf` is a JuMP expression in `x[:,end]` in the model below (it depends on
    # the terminal state), so it cannot be read numerically from there;
    # evaluate `Qf_fun` directly at the nominal terminal state instead. `S[N]`
    # is PINNED to `Qf` (see the boundary conditions below), so `Qf_ii` is a
    # true value of `S_ii` at the optimum, not a guess.
    T_nom = data.T
    Qf_num = do_scale_S ?
             Matrix(vec2symm(Qf_fun(ini.x[:, end], T_nom, ini.x[:, end], get_par_array(par)),
        nx, i_nnzQf)) : zeros(nx, nx)
    S_diag_ref = _envelope_diag(diag(Qf_num), ini.s, nx)
    e_scale = do_scale_S ? _scale_from_diag(S_diag_ref, nx) : ones(nx)

    sP = do_scale_P ? (chol ? _vech_row(d_scale, nx) : _vech_outer(d_scale, nx)) : ones(nc)
    sS = do_scale_S ? (chol ? _vech_row(e_scale, nx) : _vech_outer(e_scale, nx)) : ones(nc)
    # The P (and Σ⁺) and S recursion rows and pins in the same units: divided by d_r d_c
    # and e_r e_c on vech, whatever `chol` (see _add_pin!)
    rP = do_scale_P ? _vech_outer(d_scale, nx) : nothing
    rS = do_scale_S ? _vech_outer(e_scale, nx) : nothing

    # Scale each matrix independently, including the Cholesky diagonal floor.
    p_lb, p_ub = _scaled_bounds(soffc.matrix_bounds, :P_min, :P_max, psdmin, sP, chol)
    s_lb, s_ub = _scaled_bounds(soffc.matrix_bounds, :S_min, :S_max, psdmin, sS, chol)

    σini = _chance_any(chance_bounds) ? _σ_start(ini.σ) : nothing
    if chol
        pguess = psd_to_chol(ini.p, ϵmin) ./ sP
        sguess = psd_to_chol(ini.s, ϵmin) ./ sS
        σguess = isnothing(σini) ? nothing : psd_to_chol(σini, ϵmin) ./ sP
    else
        pguess = ini.p ./ sP
        sguess = ini.s ./ sS
        σguess = isnothing(σini) ? nothing : σini ./ sP
    end

    # ---- Decision variables ----
    x_lb = _chance_state(chance_bounds) ? fill(-Inf, nx) : x_min
    x_ub = _chance_state(chance_bounds) ? fill(Inf, nx) : x_max
    JuMP.@variable(model, x_lb[i] ≤ x[i=1:nx, j=1:N] ≤ x_ub[i])
    if _chance_control(chance_bounds)
        JuMP.@variable(model, u[i=1:nu, j=1:N])
    else
        JuMP.@variable(model, u_min[i] ≤ u[i=1:nu, j=1:N] ≤ u_max[i])
    end

    JuMP.@variables(model, begin
        p_lb[i] ≤ p[i=1:nc, j=1:N] ≤ p_ub[i] # for P⁻
        s_lb[i] ≤ s[i=1:nc, j=1:N] ≤ s_ub[i] # for S
        K[i=1:nx, k=1:ny, j=1:N]
        L[i=1:nu, k=1:nx, j=1:N]
        a[i=1:nnzA_decl, j=1:N]
        b[i=1:nnzB_decl, j=1:N]
        c[i=1:nnzC_decl, j=1:N]
        g[i=1:nnzG_decl, j=1:N]
        h[i=1:nnzH_decl, j=1:N]
    end)

    if _chance_any(chance_bounds)
        σ_lb, σ_ub = _scaled_bounds(soffc.matrix_bounds, :Σ_min, :Σ_max, psdmin, sP, chol)
        JuMP.@variable(model, σ_lb[i] ≤ σ[i=1:nc, j=1:N] ≤ σ_ub[i])
    end

    model[:scale_p] = sP
    model[:scale_s] = sS

    # ---- Time and matrix expressions ----
    JuMP.@expression(model, t[j=1:N], (j - 1) * dt)

    if helper_path == :tracing
        # Node-invariant folded entries (params/dt only), evaluated once at the
        # initial-guess reference point.
        x_ref0, u_ref0 = ini.x[:, 1], ini.u[:, 1]
        Afix = A_fun(x_ref0, u_ref0, ini.t[1], x_ref0, dt, params)[idxA_fix]
        Bfix = B_fun(x_ref0, u_ref0, ini.t[1], x_ref0, dt, params)[idxB_fix]
        Cfix = C_fun(x_ref0, ini.t[1], x_ref0, dt, params)[idxC_fix]
        Gfix = G_fun(x_ref0, u_ref0, ini.t[1], x_ref0, dt, params)[idxG_fix]
        Hfix = H_fun(x_ref0, ini.t[1], x_ref0, dt, params)[idxH_fix]
        JuMP.@expressions(model, begin
            A[j=1:N], assemble_spmat(1.0a[:, j], i_nnzA[idxA_var], Afix, i_nnzA[idxA_fix], nx, nx)
            B[j=1:N], assemble_spmat(1.0b[:, j], i_nnzB[idxB_var], Bfix, i_nnzB[idxB_fix], nx, nu)
            C[j=1:N], assemble_spmat(1.0c[:, j], i_nnzC[idxC_var], Cfix, i_nnzC[idxC_fix], ny, nx)
            G[j=1:N], assemble_spmat(1.0g[:, j], i_nnzG[idxG_var], Gfix, i_nnzG[idxG_fix], nx, nw)
            H[j=1:N], assemble_spmat(1.0h[:, j], i_nnzH[idxH_var], Hfix, i_nnzH[idxH_fix], ny, nn)
        end)
    else
        JuMP.@expressions(model, begin
            A[j=1:N], vec2spmat(1.0a[:, j], nx, nx, i_nnzA)
            B[j=1:N], vec2spmat(1.0b[:, j], nx, nu, i_nnzB)
            C[j=1:N], vec2spmat(1.0c[:, j], ny, nx, i_nnzC)
            G[j=1:N], vec2spmat(1.0g[:, j], nx, nw, i_nnzG)
            H[j=1:N], vec2spmat(1.0h[:, j], ny, nn, i_nnzH)
        end)
    end
    JuMP.@expressions(model, begin
        Q[j=1:N-1], vec2spsymm(1.0Q_fun(x[:, j], u[:, j], t[j], x[:, j], dt, params), nx, i_nnzQ)
        R[j=1:N-1], vec2spsymm(1.0R_fun(x[:, j], u[:, j], t[j], x[:, j], dt, params), nu, i_nnzR)
        Qf, vec2spsymm(1.0Qf_fun(x[:, end], t[end], x[:, end], params), nx, i_nnzQf)
    end)

    # ---- Covariance PSD matrix expressions ----
    # `sP .* p[:,j]` / `sS .* s[:,j]` are the AUTOSCALE change of variables (see
    # the note above `p_lb`): `P[j]`/`S[j]`/`Σ⁺[j]` remain the PHYSICAL
    # matrices for every downstream consumer. With autoscale off, `sP`/`sS`
    # are all-ones vectors and this is exactly the previous `1.0 * p[:,j]`.
    if chol
        JuMP.@expressions(model, begin
            S[j=1:N], Symmetric(unvech(sS .* s[:, j]) * unvech(sS .* s[:, j])')
            P[j=1:N], Symmetric(unvech(sP .* p[:, j]) * unvech(sP .* p[:, j])')
        end)
        _chance_any(chance_bounds) && JuMP.@expression(model, Σ⁺[j=1:N], Symmetric(unvech(sP .* σ[:, j]) * unvech(sP .* σ[:, j])'))
    else
        JuMP.@expressions(model, begin
            S[j=1:N], vech2symm(sS .* s[:, j])
            P[j=1:N], vech2symm(sP .* p[:, j])
        end)
        _chance_any(chance_bounds) && JuMP.@expression(model, Σ⁺[j=1:N], vech2symm(sP .* σ[:, j])) # cov(x̂)
    end

    # ---- Derived expressions (registered so helpers can access them) ----
    JuMP.@expression(model, P⁺[j=1:N],
        Symmetric(P[j] - (j == 1 ? 0.0 : 1.0) * K[:, :, j] * (C[j] * P[j]))) # cov(x̂-x)
    JuMP.@expression(model, V[j=1:N], A[j] - B[j] * L[:, :, j])
    JuMP.@expression(model, GG[j=1:N], G[j] * G[j]')

    # ---- Helper constraints + dynamics ----
    @info "Add JuMP helper variable constraints (path: $helper_path)"
    if helper_path == :oracle
        ℓ_cost, ϕ_cost = _add_oracle_helpers!(model, fun, x, dt_concrete, t_concrete,
            params, par_idx, N, nx, a, b, g, c, h, ini;
            x_ref=ini.x[:, 1],
            u_ref=ini.u[:, 1],
            x_ref_terminal=ini.x[:, end])
        _add_dynamics_constraints_soffc!(model, N, dt, fun, params; chance_bounds, use_oracle=true,
            row_scale_P=rP, row_scale_S=rS)
    else
        _add_helper_constraints!(model, fun, params, dt, a, b, g, c, h)
        _add_dynamics_constraints_soffc!(model, N, dt, fun, params; chance_bounds,
            row_scale_P=rP, row_scale_S=rS)
    end

    # ---- Chance constraints (optional) ----
    if _chance_any(chance_bounds)
        # A fixed endpoint on a state bound can conflict with a stochastic margin.
        _chance_state(chance_bounds) && _check_chance_endpoints(data.bounds)
        κ = par.κ
        if _chance_control(chance_bounds)
            LΣL = [L[:, :, j] * Σ⁺[j] * L[:, :, j]' for j in 1:N]
            JuMP.@expression(model, cov_u[i=1:nu, j=1:N], LΣL[j][i, i])
            JuMP.@variable(model, σ_u[1:nu, 1:N] >= 0.0)
            JuMP.@constraints(model, begin
                [i = 1:nu, j = 1:N], σ_u[i, j]^2 ≥ cov_u[i, j]
                [i = findall(isfinite, u_max), j = 1:N], u[i, j] + κ * σ_u[i, j] ≤ u_max[i]
                [i = findall(isfinite, u_min), j = 1:N], u[i, j] - κ * σ_u[i, j] ≥ u_min[i]
            end)
        end
        if _chance_state(chance_bounds)
            ΣP = [Σ⁺[j] + P⁺[j] for j in 1:N]
            JuMP.@expression(model, cov_x[i=1:nx, j=1:N], ΣP[j][i, i]) # Σ⁺ + P⁺ = cov(x)
            JuMP.@variable(model, σ_x[1:nx, 1:N] >= 0.0)
            JuMP.@constraints(model, begin
                [i = 1:nx, j = 1:N], σ_x[i, j]^2 ≥ cov_x[i, j]
                [i = findall(isfinite, x_max), j = 1:N], x[i, j] + κ * σ_x[i, j] ≤ x_max[i]
                [i = findall(isfinite, x_min), j = 1:N], x[i, j] - κ * σ_x[i, j] ≥ x_min[i]
            end)
        end
    end

    # ---- Boundary conditions ----
    _add_boundary_constraints!(model, data.bounds)
    _add_pin!(model, vech(P[1]), chol ? vech(_chol_pin(P0, ϵmin, nx)) : vech(P0), rP)
    _add_pin!(model, vech(S[N]), chol ? vech(_chol_pin(Qf, ϵmin, nx)) : vech(Qf), rS)
    _chance_any(chance_bounds) &&
        _add_pin!(model, vech(Σ⁺[1]), chol ? vech(_chol_pin(zeros(nx, nx), ϵmin, nx)) : zeros(nc), rP)

    # ---- Objective ----
    @info "Add JuMP objective"
    if helper_path == :oracle
        JuMP.@objective(model, Min,
            ϕ_cost + sum(ℓ_cost[j] for j in 1:N-1)
            + tr(S[1] * P0)
            + sum(tr(S[j+1] * (B[j] * L[:, :, j] * P⁺[j] * A[j]' + GG[j])) for j in 1:N-1))
    else
        _add_objective_soffc!(model, N, dt, ℓ_fun, ϕ_fun, params, P0)
    end

    # ---- Initial guess ----
    JuMP.set_start_value.(x, ini.x)
    JuMP.set_start_value.(u, ini.u)
    JuMP.set_start_value.(a, helper_path == :tracing ? ini.a[idxA_var, :] : ini.a)
    JuMP.set_start_value.(b, helper_path == :tracing ? ini.b[idxB_var, :] : ini.b)
    JuMP.set_start_value.(c, helper_path == :tracing ? ini.c[idxC_var, :] : ini.c)
    JuMP.set_start_value.(g, helper_path == :tracing ? ini.g[idxG_var, :] : ini.g)
    JuMP.set_start_value.(h, helper_path == :tracing ? ini.h[idxH_var, :] : ini.h)
    JuMP.set_start_value.(K, ini.K)
    JuMP.set_start_value.(L, ini.L)
    helper_path == :oracle &&
        _init_oracle_cost_starts!(model, fun, t_concrete, dt_concrete, par_array, ini, N)
    JuMP.set_start_value.(p, pguess)
    JuMP.set_start_value.(s, sguess)
    isnothing(σguess) || JuMP.set_start_value.(σ, σguess)

    # initial guess for bounds auxiliary variables
    if !isnothing(σini)
        ini_Σ⁺ = [vech2symm(σini[:, j]) for j in 1:N]
        if _chance_control(chance_bounds)
            for j in 1:N
                val_u = diag(ini.L[:, :, j] * ini_Σ⁺[j] * ini.L[:, :, j]')
                for i in 1:nu
                    JuMP.set_start_value(σ_u[i, j], sqrt(max(ϵmin, val_u[i])))
                end
            end
        end
        if _chance_state(chance_bounds)
            ini_P⁺ = [vech2symm(ini.p[:, j]) for j in 1:N]
            for j in 1:N
                val_x = diag(ini_Σ⁺[j] + ini_P⁺[j])
                for i in 1:nx
                    JuMP.set_start_value(σ_x[i, j], sqrt(max(ϵmin, val_x[i])))
                end
            end
        end
    end

    soffc.mod = model
    soffc.chol = chol
    soffc.autoscale = autoscale
    soffc.scale_p = sP
    soffc.scale_s = sS
    soffc.helper_path = helper_path
    chol && _matrix_constraints!(model, soffc.matrix_bounds, P, S, _chance_any(chance_bounds) ? Σ⁺ : nothing)
    return nothing
end

#---------------------------------------#
#------- Helper Constraint Functions ---#
#---------------------------------------#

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

# x_ref / u_ref: AD preparation reference point for the node oracle (defaults
#   to x̄ at node 1 / zeros(nu) when nothing — see oracle.jl).
#   Pass ini.x[:, 1] and ini.u[:, 1] so DI evaluate-at-prep-time lands on
#   a physically valid state; avoids M(x=0) singularity for manipulator dynamics.
# x_ref_terminal: same for the phi oracle; ini.x[:, end] is more appropriate
#   than node 1 because terminal-cost curvature can be zero at the initial state.
function _add_oracle_helpers!(model, fun::Funcs, x, dt_concrete, t_concrete,
    params, par_idx, N, nx, a, b, g, c, h, ini;
    x_ref=nothing,
    u_ref=nothing,
    x_ref_terminal=nothing)
    JuMP.@variable(model, xnext[i=1:nx, j=1:N])
    JuMP.@variable(model, ℓ_cost[j=1:N])
    JuMP.@variable(model, ϕ_cost)
    _build_oracle_constraints!(model, fun, dt_concrete, t_concrete,
        params, par_idx, xnext, a, b, g, c, h, ℓ_cost;
        x_ref=x_ref,
        u_ref=u_ref)
    _build_phi_oracle_constraint!(model, fun, t_concrete[end],
        params, par_idx, ϕ_cost;
        x_ref=x_ref_terminal)
    JuMP.@constraint(model, [j = 1:N-1], x[:, j+1] .== xnext[:, j])
    JuMP.set_start_value.(xnext[:, 1:N-1], ini.x[:, 2:N])
    JuMP.set_start_value.(xnext[:, N], ini.x[:, N])
    return ℓ_cost, ϕ_cost
end

# Warm-start the lifted cost variables from the actual cost at the initial guess
# (otherwise they default to 0). Shared by the SOOC and SOFFC builders.
function _init_oracle_cost_starts!(model, fun::Funcs, t_concrete,
    dt_concrete, par_array, ini, N)
    for j in 1:N
        JuMP.set_start_value(model[:ℓ_cost][j],
            fun.ℓ_fun(ini.x[:, j], ini.u[:, j], t_concrete[j], ini.x[:, j], dt_concrete, par_array))
    end
    JuMP.set_start_value(model[:ϕ_cost],
        fun.ϕ_fun(ini.x[:, end], t_concrete[end], ini.x[:, end], par_array))
    return nothing
end

# Pins all Jacobian/diffusion helper variables to their analytical values.
# A_fun/B_fun/G_fun/C_fun/H_fun return nzval vectors directly (M⁻¹ already incorporated).
# b, c, h = nothing for SOOC.
#
# Only the :varying entries are traced (constant folding is unconditional on
# this path) — each X_fun is sliced by idxX_var, the positions of the :varying
# entries within its full nzval ordering (== every position whenever
# classification was skipped, e.g. mass-matrix dynamics or a missing B/C/H).
function _add_helper_constraints!(model, fun::Funcs, params, dt, a, b, g, c, h)
    x = model[:x]
    u = model[:u]
    t = model[:t]
    _, N = size(x)
    (; A_fun, B_fun, G_fun, C_fun, H_fun,
        idxA_var, idxB_var, idxG_var, idxC_var, idxH_var) = fun

    jrange = isnothing(b) ? (1:N-1) : (1:N)
    for j in jrange
        JuMP.@constraint(model, A_fun(x[:, j], u[:, j], t[j], x[:, j], dt, params)[idxA_var] .== a[:, j])
        JuMP.@constraint(model, G_fun(x[:, j], u[:, j], t[j], x[:, j], dt, params)[idxG_var] .== g[:, j])
        !isnothing(b) && JuMP.@constraint(model, B_fun(x[:, j], u[:, j], t[j], x[:, j], dt, params)[idxB_var] .== b[:, j])
        !isnothing(c) && JuMP.@constraint(model, C_fun(x[:, j], t[j], x[:, j], dt, params)[idxC_var] .== c[:, j])
        !isnothing(h) && JuMP.@constraint(model, H_fun(x[:, j], t[j], x[:, j], dt, params)[idxH_var] .== h[:, j])
    end
    return nothing
end

#---------------------------------------#
#------- Dynamics Constraint Helpers ---#
#---------------------------------------#

# Mean state step x_{k+1} = f(x_k, u_k) (the unused terminal control is pinned)
function _add_state_dynamics!(model, N::Int, dt, fun::Funcs, params)
    x = model[:x]
    u = model[:u]
    t = model[:t]
    JuMP.@constraint(model, [j = 1:N-1],
        x[:, j+1] .== fun.f_fun(x[:, j], u[:, j], t[j], x[:, j], dt, params))
    JuMP.@constraint(model, u[:, end-1] .== u[:, end])  # unused terminal control
    return nothing
end

# Mean step and discrete Lyapunov recursion for the SOOC covariance:
#   Pⱼ₊₁ = Aⱼ Pⱼ Aⱼᵀ + Gⱼ Gⱼᵀ
function _add_dynamics_constraints_sooc!(model, N::Int, dt, fun::Funcs, params; row_scale=nothing)
    _add_state_dynamics!(model, N, dt, fun, params)
    pc = model[:pc]
    A = model[:A]
    G = model[:G]
    P = model[:P]
    GG = [G[j] * G[j]' for j in 1:N-1]
    _add_covariance_recursion_sooc!(model, N, pc, A, P, GG; row_scale)
    return nothing
end

# P recursion of the SOOC, vech(P[j+1]) = vech(A P Aᵀ + GGᵀ). With `row_scale` (AUTOSCALE),
# each row is divided by its scale, i.e. written in the units of the scaled variables.
# With tunable dt, GG can be sparse nonlinear while A P Aᵀ is dense affine.
# Dense addition lets JuMP promote both terms to nonlinear expressions.
function _add_covariance_recursion_sooc!(model, N::Int, pc, A, P, GG; row_scale=nothing)
    if row_scale === nothing
        JuMP.@constraint(model, [j = 1:N-1], pc[:, j+1] .== vech(Symmetric(A[j] * P[j] * A[j]' + Matrix(GG[j]))))
    else
        JuMP.@constraint(model, [j = 1:N-1],
            pc[:, j+1] ./ row_scale .== vech(Symmetric(A[j] * P[j] * A[j]' + Matrix(GG[j]))) ./ row_scale)
    end
    return nothing
end

# Discrete Riccati recursions for the SOFFC:
#   Kalman: K(CPCᵀ + HHᵀ) = PCᵀ
#   LQ:     (BᵀS⁺B + R)L = BᵀS⁺A
#   S:      S[j] = Q[j] + Aᵀ S[j+1] V[j]
#   P:      P[j+1] = A P⁺[j] Aᵀ + GGᵀ
# With `row_scale_P`/`row_scale_S` (AUTOSCALE), the P (and Σ⁺) and S rows are divided by
# their scales, i.e. written in the units of the scaled variables.
function _add_dynamics_constraints_soffc!(model, N::Int, dt, fun::Funcs, params;
    chance_bounds::Union{Bool,Symbol}=false, use_oracle::Bool=false,
    row_scale_P=nothing, row_scale_S=nothing)
    x = model[:x]
    u = model[:u]
    t = model[:t]
    P = model[:P]
    S = model[:S]
    K = model[:K]
    L = model[:L]
    A = model[:A]
    B = model[:B]
    C = model[:C]
    H = model[:H]
    R = model[:R]
    Q = model[:Q]
    P⁺ = model[:P⁺]
    V = model[:V]
    GG = model[:GG]

    # State dynamics (skipped when use_oracle=true; oracle + linear constraint handle it)
    if !use_oracle
        JuMP.@constraint(model, [j = 1:N-1],
            x[:, j+1] .== fun.f_fun(x[:, j], u[:, j], t[j], x[:, j], dt, params))
    end

    # Gain equations (always active — static relationships between P, S and K, L)
    BS = [B[j]' * S[j+1] for j in 1:N-1]
    CP = [C[j] * P[j] for j in 1:N]
    SΛ = [Matrix(CP[j] * C[j]' + H[j] * H[j]') for j in 1:N]
    JuMP.@constraints(model, begin
        [j = 1:N-1], (BS[j] * B[j] + R[j]) * L[:, :, j] .== BS[j] * A[j]
        [j = 1:N], K[:, :, j] * SΛ[j] .== CP[j]'
    end)
    JuMP.@constraints(model, begin
        u[:, end-1] .== u[:, end]   # unused terminal control
        L[:, :, end-1] .== L[:, :, end] # unused terminal gain
    end)

    rP, rS = row_scale_P, row_scale_S
    if rS === nothing
        JuMP.@constraint(model, [j = 1:N-1], vech(S[j]) .== vech(Q[j] + A[j]' * S[j+1] * V[j]))
    else
        JuMP.@constraint(model, [j = 1:N-1], vech(S[j]) ./ rS .== vech(Q[j] + A[j]' * S[j+1] * V[j]) ./ rS)
    end
    if rP === nothing
        JuMP.@constraint(model, [j = 1:N-1], vech(P[j+1]) .== vech(A[j] * P⁺[j] * A[j]' + GG[j]))
    else
        JuMP.@constraint(model, [j = 1:N-1], vech(P[j+1]) ./ rP .== vech(A[j] * P⁺[j] * A[j]' + GG[j]) ./ rP)
    end
    if _chance_any(chance_bounds)
        Σ⁺ = model[:Σ⁺]
        if rP === nothing
            JuMP.@constraint(model, [j = 1:N-1],
                vech(Σ⁺[j+1]) .== vech(Symmetric(V[j] * Σ⁺[j] * V[j]' +
                                                 K[:, :, j+1] * CP[j+1])))
        else
            JuMP.@constraint(model, [j = 1:N-1],
                vech(Σ⁺[j+1]) ./ rP .== vech(Symmetric(V[j] * Σ⁺[j] * V[j]' + K[:, :, j+1] * CP[j+1])) ./ rP)
        end
    end
    return nothing
end

#---------------------------------------#
#------- Objective Function Helpers ----#
#---------------------------------------#

# Σℓ + ϕ, plus (stochastic = true) the βsooc-weighted covariance terms
# Σ tr(QP) + tr(Qf P_N) of the open-loop expected cost
function _add_objective_sooc!(model, N::Int, dt, βsooc,
    ℓ_fun, ϕ_fun, params; stochastic::Bool=true)
    x = model[:x]
    u = model[:u]
    t = model[:t]
    J = ϕ_fun(x[:, end], t[end], x[:, end], params) +
        sum(ℓ_fun(x[:, j], u[:, j], t[j], x[:, j], dt, params) for j in 1:N-1)
    if stochastic
        Q = model[:Q]
        Qf = model[:Qf]
        P = model[:P]
        J += βsooc * tr(Qf * P[end]) + βsooc * sum(tr(Q[j] * P[j]) for j in 1:N-1)
    end
    JuMP.@objective(model, Min, J)
    return nothing
end

# The complete SOFFC NLP has no explicit delays (the bi-level approximation does)
_check_no_delay(par) = (haskey(par, :δ) && par.δ > 0) && error(
    "Explicit sensory delays (par.δ = $(par.δ) > 0) are only supported by the bi-level " *
    "approximation: solve!(soffc; λ) or solve!(soffc; bilevel_approx=true). " *
    "Use set_par!(soffc; δ=0.0) for the complete SOFFC problem.")

# The SOFFC objective in discrete time is:
#   J = ϕ(xN) + Σⱼ ℓ(xⱼ,uⱼ) + tr(S₁ Σ₀) + Σⱼ tr(S[j+1](Bⱼ Lⱼ P⁺ⱼ Aⱼᵀ + GGⱼ))
# where the last term accounts for the stochastic cost propagation.
function _add_objective_soffc!(model, N::Int, dt,
    ℓ_fun, ϕ_fun, params, P0)
    x = model[:x]
    u = model[:u]
    t = model[:t]
    S = model[:S]
    B = model[:B]
    L = model[:L]
    P⁺ = model[:P⁺]
    A = model[:A]
    GG = model[:GG]
    JuMP.@objective(model, Min,
        ϕ_fun(x[:, end], t[end], x[:, end], params)
        + sum(ℓ_fun(x[:, j], u[:, j], t[j], x[:, j], dt, params) for j in 1:N-1)
        + tr(S[1] * P0)
        + sum(tr(S[j+1] * (B[j] * L[:, :, j] * P⁺[j] * A[j]' + GG[j])) for j in 1:N-1))
    return nothing
end

# Debug bounds always refer to physical entries, including with Cholesky factors.
function _matrix_bounds(dim, backend, bounds)
    all(isnothing, bounds) && return (;)
    backend isa JuMPBackend || throw(ArgumentError("Matrix bounds require JuMPBackend"))
    for (name, B) in pairs(bounds)
        B === nothing && continue
        _shape(name, B, (dim.nx, dim.nx))
        lower = name in (:P_min, :S_min, :Σ_min)
        issymmetric(B) && (lower ? all(B .< Inf) : all(B .> -Inf)) ||
            throw(ArgumentError("Invalid $name"))
        !lower && any(<(0), diag(B)) && throw(ArgumentError(
            "$name must have nonnegative diagonal entries"))
    end
    for (lo, hi) in ((:P_min, :P_max), (:S_min, :S_max), (:Σ_min, :Σ_max))
        L, U = get(bounds, lo, nothing), get(bounds, hi, nothing)
        L === nothing || U === nothing || all(L .<= U) || throw(ArgumentError("$lo exceeds $hi"))
    end
    return map(B -> isnothing(B) ? nothing : copy(B), bounds)
end

# Direct variables store scaled matrix entries. Cholesky variables store
# factors, so only their diagonal floor applies here.
function _scaled_bounds(bounds, lo, hi, floor, scale, chol)
    L, U = get(bounds, lo, nothing), get(bounds, hi, nothing)
    lower = chol || L === nothing ? floor : max.(floor, vech(L))
    upper = chol || U === nothing ? fill(Inf, length(scale)) : vech(U) ./ scale
    return lower ./ scale, upper
end

function _matrix_constraints!(model, bounds, P, S=nothing, Σ=nothing)
    for (name, B) in pairs(bounds)
        B === nothing && continue
        matrices = name in (:P_min, :P_max) ? P : name in (:S_min, :S_max) ? S : Σ
        for j in axes(B, 2), i in j:size(B, 1)
            isfinite(B[i,j]) || continue
            for M in matrices
                if name in (:P_min, :S_min, :Σ_min)
                    JuMP.@constraint(model, M[i,j] >= B[i,j])
                else
                    JuMP.@constraint(model, M[i,j] <= B[i,j])
                end
            end
        end
    end
end

function _covariance_mode(matrix_bounds, mode)
    mode !== false && return mode
    for key in (:Σ_min, :Σ_max)
        b = get(matrix_bounds, key, nothing)
        b !== nothing && any(isfinite, b) && return :covariance
    end
    return false
end

function _check_chance_endpoints(bnd)
    for (lo, hi) in ((bnd.x0_min, bnd.x0_max), (bnd.xf_min, bnd.xf_max))
        for i in eachindex(lo)
            if isfinite(lo[i]) && lo[i] == hi[i] && (lo[i] == bnd.x_min[i] || lo[i] == bnd.x_max[i])
                error("Initial or final mean state lies on a bound — incompatible with chance_bounds involving state.")
            end
        end
    end
end
