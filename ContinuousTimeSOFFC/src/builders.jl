"""
    _configure_optimizer!(model, opts::SolveOptions, b::JuMPBackend) -> nothing

Attach `b.optim` to `model` with linear solver `b.linear_solver` and translate the
solver-agnostic `opts` into its attributes. The configuration is recorded in
`model.ext[:solver_key]` so that `_ensure_optimizer!` can tell when it changed.

Supported optimizers: `:ipopt`, `:madnlp`, `:uno`.
"""
function _configure_optimizer!(model::JuMP.Model, opts::SolveOptions, b::JuMPBackend)
    tol = something(opts.tol, 1e-6)

    if b.optim == :ipopt
        JuMP.set_optimizer(model, Ipopt.Optimizer)
        _ipopt_linear_solver!(model, b.linear_solver)
        JuMP.set_attribute(model, "sb", "yes")
        JuMP.set_attribute(model, "max_iter", opts.max_iter)
        JuMP.set_attribute(model, "tol", tol)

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
        JuMP.set_attribute(model, "tol", tol)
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
        JuMP.set_attribute(model, "primal_tolerance", tol)
        JuMP.set_attribute(model, "dual_tolerance", tol)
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
    (b.optim, b.linear_solver, something(opts.tol, 1e-6), opts.max_iter, opts.print_iter, opts.warm_start,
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

# Choose each signature once, before symbolic tracing. Keep the general form
# for all downstream uses, and read the current parameters on every call.
_callback_state(s, ξ) = isempty(ξ) ? s : vcat(s, ξ)

# hasmethod(..., (:ocp,)) also matches a basic callback with only kwargs...
function _declares_ocp(f, args...)
    applicable(f, args...) && :ocp in Base.kwarg_decl(which(f, typeof(args)))
end

function _control_callback(f, s, u, t, ξ, xᵣ, p)
    _declares_ocp(f, s, u, t, ξ, xᵣ) && return f
    x = _callback_state(s, ξ)
    if applicable(f, x, u, t, p, xᵣ)
        return (s, u, t, ξ, xᵣ; ocp) -> f(_callback_state(s, ξ), u, t, ocp.par, xᵣ)
    end
    applicable(f, x, u, t, p) || throw(ArgumentError(
        "Expected $f(x, u, t, p), $f(x, u, t, p, xᵣ) or $f(s, u, t, ξ, xᵣ; ocp)."))
    return (s, u, t, ξ, xᵣ; ocp) -> f(_callback_state(s, ξ), u, t, ocp.par)
end

function _output_callback(f, s, t, ξ, p)
    f === nothing && return nothing
    _declares_ocp(f, s, t, ξ) && return f
    applicable(f, _callback_state(s, ξ), t, p) || throw(ArgumentError(
        "Expected outputs(x, t, p) or outputs(s, t, ξ; ocp)."))
    return (s, t, ξ; ocp) -> f(_callback_state(s, ξ), t, ocp.par)
end

"""
    build_funcs(dynamics, costs, outputs, ocp; kwargs...) -> Funcs

Generate all runtime-compiled functions needed by the SOOC/SOFFC solver
from user-supplied symbolic dynamics, costs, and observation maps.

Each callback can use a basic signature with the augmented state `x = [s; ξ]`
and the current parameters `p = ocp.par`. When `nξ = 0`, `x` is just `s`.

```julia
dynamics(x, u, t, p)     -> (f, G)
dynamics(x, u, t, p, xᵣ) -> (f, G)
costs(x, u, t, p)        -> (ℓ, ϕ)
costs(x, u, t, p, xᵣ)    -> (ℓ, ϕ)
outputs(x, t, p)         -> (g, H)
```

Append the reference state `xᵣ` to dynamics or costs when needed. Use the
general form to access settings or receive `s` and `ξ` separately. You can
mix forms across callbacks. They accept the same return tuples. A method
that explicitly declares `ocp` takes precedence, followed by the basic form
with `xᵣ`. A catch-all `kwargs...` alone does not select the general form.

```julia
dynamics(s, u, t, ξ, xᵣ; ocp) -> (f, G)             # dx = f dt + G dw
dynamics(s, u, t, ξ, xᵣ; ocp) -> (f_rhs, G_rhs, M)  # M(x) dx = f_rhs dt + G_rhs dw
costs(s, u, t, ξ, xᵣ; ocp)    -> (ℓ, ϕ)                     # running and terminal cost
costs(s, u, t, ξ, xᵣ; ocp)    -> (ℓ, ϕ, ℓ_mean, ϕ_mean)      # + deterministic-only mean-trajectory costs
outputs(s, t, ξ; ocp)         -> (g, H)      # observation and noise matrix
```

where `s` is the physical state (`ns`), `u` the control (`nu`), `t` time,
`ξ` the external uncertainty (`nξ`), and `xᵣ` the reference trajectory (`nx`).

When a 3-tuple `(f_rhs, G_rhs, M)` is returned, `M(x)` is a state-dependent
mass matrix (never inverted symbolically). The effective drift and diffusion
are `M(x)⁻¹f_rhs` and `M(x)⁻¹G_rhs`, evaluated numerically at runtime.

`Q`, `Qf`, `R` — the state/terminal/control cost-sensitivity matrices feeding
the SOFFC covariance correction and Riccati equations — are always built as
`0.5·Hessian(ℓ, x)`, `0.5·Hessian(ϕ, x)`, `0.5·Hessian(ℓ, u)`: whatever `ℓ`,
`ϕ` you write, however nonlinear (e.g. a task-space cost composed with
forward kinematics), Symbolics differentiates it exactly via the chain rule.
When `costs` returns a 4-tuple, `ℓ_mean`/`ϕ_mean` are added to the running/
terminal cost integrand evaluated at the mean trajectory (`ℓ(x̄,ū)+ℓ_mean(x̄,ū)`,
`ϕ(x̄)+ϕ_mean(x̄)`) but excluded from the Hessian derivation — only `ℓ`,`ϕ`
feed `Q`/`Qf`/`R`. Use `ℓ_mean`/`ϕ_mean` for cost terms evaluated along the mean.

# Keyword arguments

| Keyword | Default | Description |
|---------|---------|-------------|
| `symbolic_simplify` | `false` | Apply `Symbolics.simplify` to all expressions before code generation (slower build, potentially faster runtime). |
| `xref_mean` | `false` | Use the mean state `x̄` as the reference `xᵣ`: the mean dynamics and costs see `xᵣ = x̄`, while `A`, `B`, `C` and `Q`, `R`, `Qf` are derivatives with `xᵣ` held fixed (a deviation from the mean does not move the mean), evaluated at `xᵣ = x̄`. In simulations the reference is the nominal mean trajectory. Not supported by `ExaBackend`. |
| `cse` | `true` | Enable common subexpression elimination during code generation. |

# Inverses in the feedback gains

The gains `L = R⁻¹B'S` and `K = PC'(HHᵀ)⁻¹` are never decision variables. For the
JuMP model, `R⁻¹` (resp. `(HHᵀ)⁻¹`) is formed symbolically here only when `R`
(resp. `HHᵀ`) depends on the parameters alone; when it depends on the state,
control or time, its inverse is lifted in the NLP instead, as a symmetric
`nu×nu` (resp. `ny×ny`) block per node, stored as vech (`nu(nu+1)/2` variables)
and tied by `R*Ri + Ri*R == 2I` (resp. `HHᵀ*HHi + HHi*HHᵀ == 2I`), lower triangle only.

"""
build_funcs(dynamics::TD, costs::TC, ocp::Ocp; kwargs...) where {TD<:Function,TC<:Function} =
    build_funcs(dynamics, costs, nothing, ocp; kwargs...)

function build_funcs(dynamics::TD, costs::TC, outputs::TO, ocp::Ocp;
    symbolic_simplify::Bool=false, xref_mean::Bool=false,
    cse::Bool=true) where {TD<:Function,TC<:Function,TO<:Union{Function,Nothing}}

    (; dim, par, set) = ocp
    (; ns, nx, nu, nξ, nw) = dim

    par_array = get_par_array(par; sym=true) # Create symbolic vars for parameters
    par_sym = update_par(par, par_array)     # Create a Params struct with symbolic vars
    ocp_sym = Ocp(dim, par_sym, set)         # Ocp holding symbolic parameters

    Symbolics.@variables t
    z, u, xᵣ = add_symbolic_variables((:z, nx), (:u, nu), (:xᵣ, nx))
    s, ξ = z[1:ns], z[ns+1:ns+nξ]
    x = vcat(s, ξ)

    # ---- Evaluate user-supplied symbolic maps ----
    dynamics = _control_callback(dynamics, s, u, t, ξ, xᵣ, ocp_sym.par)
    costs = _control_callback(costs, s, u, t, ξ, xᵣ, ocp_sym.par)
    outputs = _output_callback(outputs, s, t, ξ, ocp_sym.par)
    dynamics_expr = dynamics(s, u, t, ξ, xᵣ; ocp=ocp_sym)
    costs_expr = costs(s, u, t, ξ, xᵣ; ocp=ocp_sym)

    has_outputs = outputs !== nothing
    if has_outputs
        outputs_expr = outputs(s, t, ξ; ocp=ocp_sym)
    end

    has_mass = length(dynamics_expr) == 3   # user returned (f_rhs, G_rhs, M)
    A_expr = B_expr = g_expr = C_expr = H_expr = nothing   # set below when present

    f_expr = dynamics_expr[1]           # f or f_rhs depending on has_mass
    G_expr = dynamics_expr[2]           # G or G_rhs depending on has_mass
    M_expr = has_mass ? dynamics_expr[3] : nothing
    @assert length(costs_expr) in (2, 4) "costs(...) must return a 2-tuple (ℓ, ϕ) or a " *
                                         "4-tuple (ℓ, ϕ, ℓ_mean, ϕ_mean); got $(length(costs_expr)) values."
    has_cost_mean = length(costs_expr) == 4   # user returned (ℓ, ϕ, ℓ_mean, ϕ_mean)
    ℓ_expr = set.r * costs_expr[1]
    ϕ_expr = set.r * costs_expr[2]
    ℓmean_expr = has_cost_mean ? set.r * costs_expr[3] : zero(ℓ_expr)
    ϕmean_expr = has_cost_mean ? set.r * costs_expr[4] : zero(ϕ_expr)
    if has_outputs
        g_expr = outputs_expr[1]
        H_expr = outputs_expr[2]
        HHt = H_expr * H_expr'
        idxHH_var, _ = classify_entries(vec(HHt), par_array)
        HH_is_constant = isempty(idxHH_var)
        # symbolic inverse (lower triangle) when HHᵀ depends on the parameters only
        invHH_tril = HH_is_constant ? _weight_inverse_tril(HHt) : nothing
    else
        HH_is_constant = true
        invHH_tril = nothing
    end

    # ---- Jacobians (standard 2-output path) ----
    @info "Computing sparse Jacobians from user-provided functions..."

    if !has_mass
        A_expr = Symbolics.sparsejacobian(f_expr, x) # df/dx
        B_expr = Symbolics.sparsejacobian(f_expr, u) # df/du 
    end

    if has_outputs
        C_expr = Symbolics.sparsejacobian(g_expr, x) # dg/dx
        H_expr = sparse(H_expr)                      # H
    end
    G_expr = sparse(G_expr)                          # G or G_rhs

    # xref_mean: every call site will pass the mean state of x for xᵣ (see `_xr`).
    xref_mean && @info "xref_mean: every call site will pass the mean state of x for xᵣ."

    if symbolic_simplify   # every expression present (`nothing`: absent)
        _symp(::Nothing) = nothing
        _symp(x::AbstractArray) = Symbolics.simplify.(x)
        _symp(x) = Symbolics.simplify(x)
        f_expr, G_expr, M_expr, A_expr, B_expr, g_expr, C_expr, H_expr, ℓ_expr, ϕ_expr, ℓmean_expr, ϕmean_expr =
            _symp.((f_expr, G_expr, M_expr, A_expr, B_expr, g_expr, C_expr, H_expr, ℓ_expr, ϕ_expr, ℓmean_expr, ϕmean_expr))
    end

    # ---- Cost matrices R, Q, Qf ----
    # Exact Hessian of the user's own ℓ, ϕ (not ℓ_mean/ϕ_mean —
    # see build_funcs docstring); e.g., for a quadratic ℓ = x'Qx+u'Ru
    # this reproduces Q, R exactly (because Hessian(x'Qx) = 2Q).
    @info "R, Q, Qf built as the sparse Hessians of ℓ and ϕ."
    R_expr = 0.5 * Symbolics.sparsehessian(ℓ_expr, u)
    Q_expr = 0.5 * Symbolics.sparsehessian(ℓ_expr, x)
    Qf_expr = 0.5 * Symbolics.sparsehessian(ϕ_expr, x)

    # Save the mixed half-Hessian for Exa's opt-in quadratic rollout evaluation.
    Nux = Symbolics.sparsejacobian(Symbolics.gradient(ℓ_expr, u), x)
    has_cross = any(!iszero, Nux.nzval)
    has_cross && @warn "ℓ has mixed state-control curvature ∂²ℓ/∂x∂u ≠ 0. " *
                       "The feedback approximation excludes it by default. Use ExaBackend(cross_terms=true) to include it."

    # Symbolic inversion of R, only when constant (see above) and used (SOFFC
    # gains, which need outputs)
    idxR_var, _ = classify_entries(R_expr.nzval, par_array)
    R_is_constant = isempty(idxR_var)
    invR_tril = has_outputs && R_is_constant ? _weight_inverse_tril(R_expr) : nothing

    # ---- Non-zero index sets ----
    if has_outputs
        i_nnzC = nnz_indices(C_expr)
        i_nnzH = nnz_indices(H_expr)
    else
        i_nnzC = CartesianIndex{2}[]
        i_nnzH = CartesianIndex{2}[]
    end

    # ---- Lower-triangular non-zero index sets for symmetric cost matrices ----
    # (positions from nnz_indices, in the order of the .nzval the compiled maps return)
    Q_tril, Qf_tril, R_tril = tril(Q_expr), tril(Qf_expr), tril(R_expr)
    i_nnzQ, i_nnzQf, i_nnzR = nnz_indices(Q_tril), nnz_indices(Qf_tril), nnz_indices(R_tril)

    # ... and of the symbolic inverses (none when lifted in the NLP)
    i_nnzinvR = invR_tril === nothing ? CartesianIndex{2}[] : nnz_indices(invR_tril)
    i_nnzinvHH = invHH_tril === nothing ? CartesianIndex{2}[] : nnz_indices(invHH_tril)

    @info "Compiling RuntimeGeneratedFunctions from symbolic expressions..."
    # ---- Compile functions ----
    ℓtot_expr = ℓ_expr + ℓmean_expr   # ℓ_fun's integrand (ℓ + ℓ_mean)
    C_nz = has_outputs ? C_expr.nzval : nothing
    H_nz = has_outputs ? H_expr.nzval : nothing
    if has_mass
        # Mass-matrix path: the dynamics maps and the :oracle residual maps are
        # built in massmatrix.jl (runtime factorisation of M, no symbolic inverse).
        f_fun, A_fun, B_fun, G_fun, oracle_fun, i_nnzA, i_nnzB, i_nnzG =
            _mm_build(M_expr, f_expr, G_expr, C_nz, H_nz, ℓtot_expr,
                x, u, t, xᵣ, par_array, nx, nu, nw; cse)
        # with the :oracle, every entry is assumed to be potentially varying
        idxA_var, idxA_fix = _all_varying(i_nnzA)
        idxB_var, idxB_fix = _all_varying(i_nnzB)
        idxG_var, idxG_fix = _all_varying(i_nnzG)
    else
        i_nnzA = nnz_indices(A_expr)
        i_nnzG = nnz_indices(G_expr)
        f_fun = _build_rgf(f_expr, x, u, t, xᵣ, par_array; cse)
        G_fun = _build_rgf(G_expr.nzval, x, u, t, xᵣ, par_array; cse)
        A_fun = _build_rgf(A_expr.nzval, x, u, t, xᵣ, par_array; cse)
        idxA_var, idxA_fix = classify_entries(A_expr.nzval, par_array)
        idxG_var, idxG_fix = classify_entries(G_expr.nzval, par_array)
        i_nnzB = nnz_indices(B_expr)
        B_fun = _build_rgf(B_expr.nzval, x, u, t, xᵣ, par_array; cse)
        idxB_var, idxB_fix = classify_entries(B_expr.nzval, par_array)
        oracle_fun = _residual_maps(f_expr, A_expr.nzval, B_expr.nzval, G_expr.nzval,
            C_nz, H_nz, ℓtot_expr, (x, u, t, xᵣ, par_array); cse)
    end

    if has_outputs
        g_fun = _build_rgf(g_expr, x, t, par_array; cse)
        C_fun = _build_rgf(C_expr.nzval, x, t, par_array; cse)
        H_fun = _build_rgf(H_expr.nzval, x, t, par_array; cse)
        invHH_fun = invHH_tril === nothing ? nothing : _build_rgf(invHH_tril.nzval, x, t, par_array; cse)
        idxC_var, idxC_fix = classify_entries(C_expr.nzval, par_array)
        idxH_var, idxH_fix = classify_entries(H_expr.nzval, par_array)
    else
        g_fun = C_fun = H_fun = invHH_fun = nothing
        idxC_var, idxC_fix = _all_varying(i_nnzC)
        idxH_var, idxH_fix = _all_varying(i_nnzH)
    end

    # ℓ_mean/ϕ_mean are integrated to ℓ_fun/ϕ_fun —
    # evaluated at the mean trajectory like ℓ/ϕ themselves, but excluded from
    # the Q/R/Qf Hessian derivation above (which used bare ℓ_expr/ϕ_expr as expected).
    ℓ_fun = _build_rgf_scalar(ℓtot_expr, x, u, t, xᵣ, par_array; cse)
    ϕ_fun = _build_rgf_scalar(ϕ_expr + ϕmean_expr, x, t, xᵣ, par_array; cse)
    Qf_fun = _build_rgf(Qf_tril.nzval, x, t, xᵣ, par_array; cse)
    Q_fun = _build_rgf(Q_tril.nzval, x, u, t, xᵣ, par_array; cse)
    R_fun = _build_rgf(R_tril.nzval, x, u, t, xᵣ, par_array; cse)
    N_fun = has_cross ? _build_rgf(vec(0.5 .* Matrix(transpose(Nux))), x, u, t, xᵣ, par_array; cse) : nothing
    invR_fun = invR_tril === nothing ? nothing : _build_rgf(invR_tril.nzval, x, u, t, xᵣ, par_array; cse)

    @info "Finished Compiling RuntimeGeneratedFunctions..."

    return Funcs(f_fun, g_fun, G_fun, A_fun, B_fun, C_fun, H_fun,
        ℓ_fun, ϕ_fun, Q_fun, Qf_fun, R_fun, invR_fun, invHH_fun,
        i_nnzA, i_nnzB, i_nnzC, i_nnzG, i_nnzH,
        idxA_var, idxA_fix, idxB_var, idxB_fix,
        idxC_var, idxC_fix, idxG_var, idxG_fix,
        idxH_var, idxH_fix,
        i_nnzQ, i_nnzQf, i_nnzR, i_nnzinvR, i_nnzinvHH,
        R_is_constant, HH_is_constant,
        has_mass, xref_mean,
        oracle_fun,   # residual maps of the JuMP :oracle path, per problem kind
        (; dynamics, costs, outputs, xref_mean, has_cost_mean, N_fun))
end

# Symbolics' dense inverse expands minors even for a diagonal weight. Keep
# parameter-dependent diagonal entries symbolic and invert them independently.
function _weight_inverse_tril(W)
    isdiag(W) && return spdiagm(inv.(diag(W)))
    return tril(sparse(inv(Matrix(W))))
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

# Index split where no entry is folded (mass-matrix dynamics, absent C/H): all varying
_all_varying(i_nnz) = (collect(1:length(i_nnz)), Int[])

#---------------------------------------#
#----------- Struct Builders -----------#
#---------------------------------------#

# Solver grid and solution container for a problem
function _grid_containers(ocp::Ocp, discretization::Symbol, sol_type::Type{<:AbstractSolution})
    if is_colloc(discretization)
        colloc = OrthogonalCollocation(ocp.dim.Nnodes, ocp.dim.Nmeshes; type=discretization)
        N = colloc.N
    else
        colloc = nothing
        N = ocp.dim.N
    end
    return colloc, sol_type(ocp.dim; T=ocp.T, N=N)
end

# Setup shared by the formulation builders
const _BUILD_KWARGS_DOC = """
The builder stores the `backend` and allocates solution arrays. Call
[`solve!`](@ref) to construct the optimisation model and solve it. Pass
`init` and solver options to `solve!`. You can also switch backends there.

`problem_name` prefixes warm-start filenames. It defaults to
`prob.problem_name` with a [`CompiledProblem`](@ref) and to `""` with `ocp, fun`.
"""

# Grid, helper path and containers of a problem built for `backend`
function _problem_setup(ocp::Ocp, fun::Funcs, backend::AbstractBackend, sol_type::Type{<:AbstractSolution})
    disc = _discretization(backend)
    helper_path = backend isa JuMPBackend ? _effective_helper_path(backend, fun) : :tracing
    colloc, sol = _grid_containers(ocp, disc, sol_type)
    return disc, helper_path, colloc, sol
end

"""
    build_det(prob::CompiledProblem, backend=JuMPBackend(); problem_name=prob.problem_name) -> Det
    build_det(ocp, fun, backend=JuMPBackend(); problem_name="") -> Det

Prepare a deterministic open-loop control problem. The solver minimises
the running and terminal costs along a noise-free trajectory subject to
the dynamics and bounds. It ignores initial uncertainty and process noise.

After `solve!(deter)`, read the states in `deter.sol.x`, controls in
`deter.sol.u` and objective in `deter.cost`. The solution can initialise
a feedback problem with `solve!(soffc; init=deter.sol)`.

$(_BUILD_KWARGS_DOC)
"""
function build_det(ocp::Ocp, fun::Funcs, backend::AbstractBackend=JuMPBackend();
    problem_name::String="")

    disc, helper_path, colloc, sol = _problem_setup(ocp, fun, backend, DetSolution)
    TY = eltype(sol.x)
    return Det{TY}(problem_name, ocp, fun, JuMP.Model(), nothing, nothing, nothing, sol, TY(NaN), false,
        backend, disc, helper_path, colloc)
end

"""
    build_sooc(prob::CompiledProblem, backend=JuMPBackend(); problem_name=prob.problem_name) -> Sooc
    build_sooc(ocp, fun, backend=JuMPBackend(); problem_name="") -> Sooc

Prepare a stochastic open-loop control problem. The solver chooses one
control sequence for all trials. It propagates the covariance due to initial
uncertainty and process noise to approximate the expected cost. Observations
and feedback gains play no role in this formulation.

After `solve!(sooc)`, `sooc.sol.x` holds the mean states,
`sooc.sol.u` the controls and `sooc.sol.p` the packed state
covariances. Read the approximate expected cost in `sooc.cost`.

$(_BUILD_KWARGS_DOC)
"""
function build_sooc(ocp::Ocp, fun::Funcs, backend::AbstractBackend=JuMPBackend();
    problem_name::String="")

    disc, helper_path, colloc, sol = _problem_setup(ocp, fun, backend, SoocSolution)
    TY = eltype(sol.x)
    return Sooc{TY}(problem_name, ocp, fun, JuMP.Model(), nothing, nothing, nothing, sol, TY(NaN), false,
        backend, disc, false, helper_path, false, ones(TY, ocp.dim.nc), colloc)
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
    build_soffc(prob::CompiledProblem, backend=JuMPBackend(); problem_name=prob.problem_name) -> Soffc
    build_soffc(ocp, fun, backend=JuMPBackend(); problem_name="") -> Soffc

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
function build_soffc(ocp::Ocp, fun::Funcs, backend::AbstractBackend=JuMPBackend();
    problem_name::String="")

    fun.g_fun === nothing &&
        error("A Soffc problem needs an `outputs` function. Supply it to build_problem or build_funcs.")

    disc, helper_path, colloc, sol = _problem_setup(ocp, fun, backend, SoffcSolution)
    TY = eltype(sol.x)

    return Soffc{TY}(problem_name, ocp, fun, nothing, JuMP.Model(), nothing, nothing, nothing, sol, TY(NaN), false,
        backend, disc, _chance_bounds(backend), nothing,
        false, helper_path, false, ones(TY, ocp.dim.nc), ones(TY, ocp.dim.nc), colloc)
end

#---------------------------------------#
#------------ LQG Builder --------------#
#---------------------------------------#

"""
    build_lqg(ocp, fun, x, u, t, T, discretization) -> Lqg
    build_lqg(deter | sooc | soffc) -> Lqg

Use a solved problem to compute feedback around a fixed trajectory.
For example, `lqg = build_lqg(deter)` followed by `solve!(lqg)` computes
gains while keeping the deterministic plan fixed. A [`build_soffc`](@ref)
problem also optimises the plan.

The continuous-time LQG model is linearised around the mean trajectory
`(x, u)` on the grid `t` (horizon `T`), or around the current solution of a
problem. The initial covariance is augmented as `P0_aug = blkdiag(P0, Σ(par))`
to account for parametric uncertainty.
"""
function build_lqg(ocp::Ocp, fun::Funcs, x::AbstractMatrix, u::AbstractMatrix,
    t::AbstractVector, T::Real, discretization::Symbol)
    (; A_fun, B_fun, G_fun, R_fun, Q_fun, Qf_fun, C_fun, H_fun,
        i_nnzA, i_nnzB, i_nnzG, i_nnzC, i_nnzH,
        i_nnzQ, i_nnzQf, i_nnzR) = fun
    (; nx, ny, nw, nu, nn) = ocp.dim
    (; P0, Σ, ref) = ocp.set
    par = ocp.par

    TY = eltype(t)
    par_array = get_par_array(par)
    x = x[1:nx, :]
    xᵣ = _xr_traj(fun, ref, x, t, T)

    P0_aug = cat(_resolve(P0, par), _resolve(Σ, par), dims=(1, 2))
    Qf = Matrix{TY}(vec2symm(Qf_fun(x[:, end], t[end], xᵣ[:, end], par_array), nx, i_nnzQf))

    N = length(t)
    A = Vector{Matrix{TY}}(undef, N)
    B = Vector{Matrix{TY}}(undef, N)
    G = Vector{Matrix{TY}}(undef, N)
    C = Vector{Matrix{TY}}(undef, N)
    H = Vector{Matrix{TY}}(undef, N)
    R = Vector{Matrix{TY}}(undef, N)
    Q = Vector{Matrix{TY}}(undef, N)
    for i in 1:N
        A[i] = vec2mat(A_fun(x[:, i], u[:, i], t[i], xᵣ[:, i], par_array), nx, nx, i_nnzA)
        B[i] = vec2mat(B_fun(x[:, i], u[:, i], t[i], xᵣ[:, i], par_array), nx, nu, i_nnzB)
        G[i] = vec2mat(G_fun(x[:, i], u[:, i], t[i], xᵣ[:, i], par_array), nx, nw, i_nnzG)
        C[i] = C_fun === nothing ? zeros(TY, ny, nx) : vec2mat(C_fun(x[:, i], t[i], par_array), ny, nx, i_nnzC)
        H[i] = H_fun === nothing ? zeros(TY, ny, nn) : vec2mat(H_fun(x[:, i], t[i], par_array), ny, nn, i_nnzH)
        R[i] = vec2symm(R_fun(x[:, i], u[:, i], t[i], xᵣ[:, i], par_array), nu, i_nnzR)
        Q[i] = vec2symm(Q_fun(x[:, i], u[:, i], t[i], xᵣ[:, i], par_array), nx, i_nnzQ)
    end

    return Lqg(t, A, B, G, C, H, Q, R, Qf, Matrix{TY}(P0_aug), discretization)
end

build_lqg(prob::Union{Det,Sooc,Soffc}) =
    build_lqg(prob.ocp, prob.fun, prob.sol.x, prob.sol.u, prob.sol.t, prob.sol.T, prob.discretization)

#---------------------------------------#
#---------- JuMP Model Builders --------#
#---------------------------------------#

# Common start of the Det/SOOC/SOFFC models: the emptied model with its optimizer,
# the parameters (JuMP parameters: set_par! updates propagate without a rebuild), the
# horizon (T_var when free) and the node times `t`. `grid_ref` is what the :oracle path
# evaluates in its callbacks: node times t_j = T·τ_j and references ref(t_j, T), T
# being T_var (free), the parameter `params[iT]` (iT > 0) or the fixed `T_nom`.
# `bnd`: the boundary conditions,
# equality vs box decided on concrete values (fixed at build), values through
# `par_jump`; see _add_boundary_constraints!.
function _model_setup!(prob, opts::SolveOptions, backend::JuMPBackend)
    (; ocp, colloc, discretization) = prob
    (; par) = ocp
    (; ref, s0min, s0max, sfmin, sfmax, μ) = ocp.set
    N = is_colloc(discretization) ? colloc.N : ocp.dim.N

    model = prob.mod
    JuMP.num_variables(model) != 0 && JuMP.empty!(model)
    _configure_optimizer!(model, opts, backend)

    # ---- Parameters ----
    par_array = get_par_array(par) # Array of the values of parameters
    par_idx = field_positions(par) # Indices of parameters in the array
    # Create JuMP parameters - useful for quick updates without a model rebuild
    JuMP.@variable(model, params[i in 1:length(par_array)] in JuMP.Parameter(par_array[i]))
    par_jump = Params(NamedTuple{propertynames(par)}(Tuple(params[par_idx[k]] for k in propertynames(par))))

    # ---- Horizon: decision variable (free time) or parameter/fixed scalar ----
    T_nom = ocp.T
    if free_time(ocp)
        JuMP.@variable(model, ocp.Tmin <= T_var <= ocp.Tmax, start = T_nom)
        T_scale = T_var
        @info "Free time horizon: T ∈ [$(ocp.Tmin), $(ocp.Tmax)], initial guess T = $T_nom"
    else
        # T could be a tunable parameter or a fixed value
        T_scale = haskey(par_idx, :T) ? params[par_idx[:T]] : T_nom
        @info "Fixed time horizon: T = $T_nom"
    end

    # ---- Time grid, normalised to [0, 1] ----
    dt_norm, τ = is_colloc(discretization) ? collocation_times(colloc, 1.0) :
                 (1.0 / (N - 1), collect(range(0.0, 1.0, length=N)))
    JuMP.@expression(model, t[j=1:N], T_scale * τ[j]) # true time grid (may be non-uniform with colloc)
    grid_ref = (; τ, ref, T_nom, iT=haskey(par_idx, :T) ? par_idx[:T] : 0)

    # ---- Boundary conditions ----
    s0min_c, s0max_c = _resolve(s0min, par), _resolve(s0max, par) # concrete bounds
    sfmin_c, sfmax_c = _resolve(sfmin, par), _resolve(sfmax, par) # concrete bounds
    s0_eq = isfinite.(s0min_c) .&& (s0min_c .== s0max_c)
    sf_eq = isfinite.(sfmin_c) .&& (sfmin_c .== sfmax_c)
    bnd = (; s0_eq, sf_eq, s0min_c, sfmin_c, s0max_c, sfmax_c,
        s0_box=(isfinite.(s0min_c) .| isfinite.(s0max_c)) .&& .!s0_eq, # 
        sf_box=(isfinite.(sfmin_c) .| isfinite.(sfmax_c)) .&& .!sf_eq,
        s0min=_resolve(s0min, par_jump), s0max=_resolve(s0max, par_jump), # bounds with JuMP parameters
        sfmin=_resolve(sfmin, par_jump), sfmax=_resolve(sfmax, par_jump), # bounds with JuMP parameters
        x0_mask=vcat(s0_eq, .!isnan.(_resolve(μ, par))),     # fixed s₀ entries, and ξ₀ = μ
        x0_vals=vcat(_resolve(s0min, par_jump), _resolve(μ, par_jump)))

    return (; model, N, params, par_jump, T_nom, T_scale, dt_norm, grid_ref, bnd)
end

# Initial and final mean-state conditions (`bnd` from _model_setup!)
function _add_boundary_constraints!(model, bnd)
    x = model[:x]
    (; s0_box, sf_eq, sf_box, s0min, s0max, sfmin, sfmax, x0_mask, x0_vals,
        s0min_c, s0max_c, sfmin_c, sfmax_c) = bnd
    JuMP.@constraint(model, x[x0_mask, 1] .== x0_vals[x0_mask])
    any(s0_box) && _add_box_constraints!(model, x[findall(s0_box), 1],
        s0min[s0_box], s0max[s0_box], s0min_c[s0_box], s0max_c[s0_box])
    JuMP.@constraint(model, x[findall(sf_eq), end] .== sfmin[sf_eq])
    any(sf_box) && _add_box_constraints!(model, x[findall(sf_box), end],
        sfmin[sf_box], sfmax[sf_box], sfmin_c[sf_box], sfmax_c[sf_box])
    return nothing
end

# lo ≤ xs ≤ hi. Constant bounds: one interval row each. Bounds depending on JuMP
# parameters (function-valued s0min/…): JuMP rejects non-constant interval sides,
# so one row per side that is finite (`lo_c`/`hi_c`: the bounds at the build values).
function _add_box_constraints!(model, xs, lo, hi, lo_c, hi_c)
    if all(v -> v isa Real, lo) && all(v -> v isa Real, hi)
        JuMP.@constraint(model, lo .≤ xs .≤ hi)
    else
        for i in eachindex(xs)
            isfinite(lo_c[i]) && JuMP.@constraint(model, xs[i] ≥ lo[i])
            isfinite(hi_c[i]) && JuMP.@constraint(model, xs[i] ≤ hi[i])
        end
    end
    return nothing
end

# Per-node n×m matrices from the helper variables `v` (nonzeros, one column per
# node). Under :tracing only the varying nonzeros are variables: the parameter-only
# ones are folded in, their values `fold()[idx_fix]` evaluated once.
function _helper_matrices(v, i_nnz, idx_var, idx_fix, fold, n, m, tracing::Bool)
    tracing || return [vec2spmat(1.0v[:, j], n, m, i_nnz) for j in axes(v, 2)]
    fix, i_var, i_fix = fold()[idx_fix], i_nnz[idx_var], i_nnz[idx_fix]
    return [assemble_spmat(1.0v[:, j], i_var, fix, i_fix, n, m) for j in axes(v, 2)]
end

"""
    build_jump_model(deter; opts, backend, helper_path=deter.helper_path) -> nothing

Construct the lean JuMP NLP of the deterministic problem: states `x`, controls
`u` and `ẋ = f(x, u)`, with the objective `∫ℓ + ϕ`. On the `:oracle` path (needed
for mass-matrix dynamics) the per-node oracle carries only `ẋ` and `ℓ` (no `A`/`G`
helper variables).
"""
function build_jump_model(det::Det; opts::SolveOptions, backend::JuMPBackend,
    helper_path::Symbol=det.helper_path)

    (; ocp, fun, ini, discretization, colloc) = det
    (; nx, nu) = ocp.dim
    (; umin, umax, smin, smax, ξmin, ξmax, ref) = ocp.set
    (; model, N, params, T_nom, T_scale, dt_norm, grid_ref, bnd) = _model_setup!(det, opts, backend)

    xmin, xmax = vcat(smin, ξmin), vcat(smax, ξmax)
    JuMP.@variables(model, begin
        xmin[i] ≤ x[i=1:nx, j=1:N] ≤ xmax[i]
        umin[i] ≤ u[i=1:nu, j=1:N] ≤ umax[i]
    end)
    model[:xr] = _xr_traj(fun, ref, x, model[:t], T_scale)

    # ẋ = f(x, u) only: without covariance dynamics nothing consumes A/G helpers
    _add_helper_constraints!(model, fun, grid_ref, params,
        nothing, nothing, nothing, nothing, nothing; path=helper_path,
        x_ref=ini.x[:, 1], u_ref=ini.u[:, 1], x_ref_terminal=ini.x[:, end])
    _add_state_dynamics_and_pins!(model, discretization, dt_norm * T_scale, colloc)
    _add_boundary_constraints!(model, bnd)

    # ---- Objective ∫ℓ + ϕ ----
    ℓv, φ = _node_costs(model, fun, params)
    _add_objective!(model, discretization, dt_norm, T_scale, ℓv, φ, colloc)

    # ---- Initial guess ----
    JuMP.set_start_value.(x, ini.x)
    JuMP.set_start_value.(u, ini.u)
    helper_path == :oracle && _set_oracle_start!(model, fun, ini, ref, T_nom .* grid_ref.τ, T_nom)

    det.mod = model
    det.helper_path = helper_path
    return nothing
end

# Start values of the :oracle variables ẋ, ℓ_cost, ϕ_cost from `ini`, its nodes taken
# at the times `ts` of a horizon `T`.
function _set_oracle_start!(model, fun::Funcs, ini, ref, ts, T)
    !isnothing(ini.ẋ) && JuMP.set_start_value.(model[:ẋ], ini.ẋ)
    par_arr = JuMP.parameter_value.(model[:params])
    xr = _xr_traj(fun, ref, ini.x, ts, T)
    for j in eachindex(ts)
        JuMP.set_start_value(model[:ℓ_cost][j], fun.ℓ_fun(ini.x[:, j], ini.u[:, j], ts[j], xr[:, j], par_arr))
    end
    JuMP.set_start_value(model[:ϕ_cost], fun.ϕ_fun(ini.x[:, end], ts[end], xr[:, end], par_arr))
    return nothing
end

# Same, on the grid of the guess itself (model updates, see solvers.jl)
_set_oracle_start!(prob) =
    _set_oracle_start!(prob.mod, prob.fun, prob.ini, prob.ocp.set.ref, prob.ini.t, prob.ini.t[end])

# Start values of the Jacobian helpers a, b, c, g, h present in the model (:tracing
# declares only their varying entries).
function _set_helper_start!(model, fun::Funcs, ini, tracing::Bool)
    for (k, idx) in ((:a, fun.idxA_var), (:b, fun.idxB_var), (:c, fun.idxC_var),
        (:g, fun.idxG_var), (:h, fun.idxH_var))
        haskey(model, k) || continue
        v = getproperty(ini, k)
        JuMP.set_start_value.(model[k], tracing ? v[idx, :] : v)
    end
    return nothing
end

"""
    build_jump_model(sooc; opts, backend, chol=false, helper_path=sooc.helper_path, autoscale=sooc.autoscale) -> nothing

Construct and populate the JuMP NLP model for the SOOC problem.

`autoscale` rewrites the `p` decision variables as O(1) quantities, and the `P`
flow rows in the same units — see the "AUTOSCALE" note below for the mechanism.
"""
function build_jump_model(sooc::Sooc; opts::SolveOptions, backend::JuMPBackend,
    chol::Bool=false, helper_path::Symbol=sooc.helper_path, autoscale::Bool=sooc.autoscale)

    (; ocp, fun, ini, discretization, colloc) = sooc
    (; nx, nc, nu, nw) = ocp.dim
    (; umin, umax, smin, smax, ξmin, ξmax, cmin, cmax, Σ, ref, P0) = ocp.set
    (; A_fun, G_fun, Q_fun, Qf_fun, i_nnzA, i_nnzG, i_nnzQ, i_nnzQf,
        idxA_var, idxG_var, idxA_fix, idxG_fix) = fun
    # helper sizes (the structural non-zeros of this Funcs)
    nnzA, nnzG = length(i_nnzA), length(i_nnzG)
    (; model, N, params, par_jump, T_nom, T_scale, dt_norm, grid_ref, bnd) = _model_setup!(sooc, opts, backend)
    ϵmin = ocp.par.ϵmin
    tracing = helper_path == :tracing

    xmin, xmax = vcat(smin, ξmin), vcat(smax, ξmax)
    psdmin = _psd_min(cmin, chol ? ϵmin : 0.0, nx)

    # ---- AUTOSCALE: rewrite p as O(1) quantities, and the P rows in the same units ----
    # As for the SOFFC (and ExaBackend): P = D P̃ D, D = diag(d_scale) of powers of two
    # from the envelope of P₀ and the guess ini.p, and the P flow rows and the P₀ pin
    # divided by d_r d_c (`rP`, on vech(P) whatever `chol`). P can span many orders of
    # magnitude (e.g. ~1e-7 for filtered activations, ~1e-2 for velocities): with absolute
    # residuals, the tolerance would let the solver erase most of the variance of a tiny entry.
    Σ0_num = cat(_resolve(P0, ocp.par), _resolve(Σ, ocp.par), dims=(1, 2))
    d_scale = autoscale ? _scale_from_diag(_envelope_diag(diag(Σ0_num), ini.p, nx), nx) : ones(nx)
    sP = autoscale ? (chol ? _vech_row(d_scale, nx) : _vech_outer(d_scale, nx)) : ones(nc)
    rP = autoscale ? _vech_outer(d_scale, nx) : nothing

    # `sP` is strictly positive (Inf or 0.0 values remain identical)
    p_lb, p_ub = psdmin ./ sP, cmax ./ sP

    # ---- Decision variables ----
    # p: vech(P), or vech of its Cholesky factor with chol = true (diagonal ≥ ϵmin).
    # Constant/parameter A, G entries are folded on the :tracing path.
    nnzA_decl, nnzG_decl = tracing ? (length(idxA_var), length(idxG_var)) : (nnzA, nnzG)
    JuMP.@variables(model, begin
        xmin[i] ≤ x[i=1:nx, j=1:N] ≤ xmax[i]
        p_lb[i] ≤ p[i=1:nc, j=1:N] ≤ p_ub[i]
        umin[i] ≤ u[i=1:nu, j=1:N] ≤ umax[i]
        a[i=1:nnzA_decl, j=1:N]
        g[i=1:nnzG_decl, j=1:N]
    end)
    model[:scale_p] = sP
    t = model[:t]
    model[:xr] = xr = _xr_traj(fun, ref, x, t, T_scale)

    # ---- Matrix expressions (folded entries evaluated at the first node of the guess) ----
    x1, u1, t1 = ini.x[:, 1], ini.u[:, 1], ini.t[1]
    xr1 = fun.xref_mean ? x1 : xr[:, 1]
    model[:A] = A = _helper_matrices(a, i_nnzA, idxA_var, idxA_fix, () -> A_fun(x1, u1, t1, xr1, params), nx, nx, tracing)
    model[:G] = G = _helper_matrices(g, i_nnzG, idxG_var, idxG_fix, () -> G_fun(x1, u1, t1, xr1, params), nx, nw, tracing)
    JuMP.@expressions(model, begin
        Qf, vec2spsymm(Qf_fun(x[:, end], t[end], xr[:, end], params), nx, i_nnzQf)
        Q[j=1:N], vec2spsymm(Q_fun(x[:, j], u[:, j], t[j], xr[:, j], params), nx, i_nnzQ)
    end)

    # `sP .* p` is the AUTOSCALE change of variables: `P[j]` and `pc` (vech(P)) remain
    # the PHYSICAL quantities for every downstream consumer.
    if chol
        JuMP.@expressions(model, begin
            L[j=1:N], unvech(sP .* p[:, j])
            P[j=1:N], L[j] * L[j]'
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

    # ---- Helper variable constraints ----
    @info "Add JuMP helper variable constraints"
    _add_helper_constraints!(model, fun, grid_ref, params, a, nothing, g, nothing, nothing;
        path=helper_path,
        x_ref=ini.x[:, 1], u_ref=ini.u[:, 1], x_ref_terminal=ini.x[:, end])

    Ṗ = [Symmetric(A[j] * P[j] + P[j] * A[j]' + G[j] * G[j]') for j in 1:N]
    vṖ = [vech(Ṗ[j]) for j in 1:N]
    JuMP.@expression(model, ṗc[i=1:nc, j=1:N], vṖ[j][i])

    # ---- Dynamics and boundary conditions ----
    @info "Add JuMP dynamic constraints"
    dt = dt_norm * T_scale
    _add_state_dynamics_and_pins!(model, discretization, dt, colloc)
    _add_ode_constraints!(model, [(_scale_rows(eachcol(pc), rP), _scale_rows(eachcol(ṗc), rP))],
        discretization, dt, colloc)
    _add_boundary_constraints!(model, bnd)
    Σ0 = cat(_resolve(P0, par_jump), _resolve(Σ, par_jump), dims=(1, 2))
    _add_pin!(model, vech(P[1]), chol ? vech(_chol_pin(Σ0, ϵmin, nx)) : vech(Σ0), rP)

    # ---- Objective ∫(ℓ + tr(QP)) + ϕ + tr(Qf P_N) (dot(Q, P) == tr(QP), P symmetric) ----
    @info "Add JuMP objective"
    ℓv, φ = _node_costs(model, fun, params)
    _add_objective!(model, discretization, dt_norm, T_scale,
        [ℓv[j] + dot(Q[j], P[j]) for j in 1:N], φ + tr(Qf * P[end]), colloc)

    # ---- Initial guess ----
    JuMP.set_start_value.(x, ini.x)
    JuMP.set_start_value.(p, (chol ? psd_to_chol(ini.p, ϵmin) : ini.p) ./ sP)
    JuMP.set_start_value.(u, ini.u)
    _set_helper_start!(model, fun, ini, tracing)
    tracing || _set_oracle_start!(model, fun, ini, ref, T_nom .* grid_ref.τ, T_nom)

    sooc.mod = model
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

_chance_any(cb) = cb !== false
_chance_state(cb) = cb === true || cb === :state
_chance_control(cb) = cb === true || cb === :control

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
    build_jump_model(soffc; opts, backend, chol=soffc.chol, helper_path=soffc.helper_path, autoscale=soffc.autoscale) -> nothing

Construct and populate the JuMP NLP model for the complete SOFFC problem.

Under `helper_path == :tracing`, constant/parameter entries of
`A`,`B`,`C`,`G`,`H` are folded into the expressions (no per-node variable or
tracing constraint).

The gains `L = R⁻¹B'S` and `K = PC'(HHᵀ)⁻¹` are always expressions. The inverse
of a constant `R` (resp. `HHᵀ`) comes from `invR_fun` (resp. `invHH_fun`); the
inverse of a varying one is lifted as a symmetric per-node block, stored as vech
in `Ri` (resp. `HHi`), tied by `R*Ri + Ri*R == 2I` (resp. `HHᵀ*HHi + HHi*HHᵀ == 2I`).

`autoscale` rewrites the `p`/`s`/`σ` decision variables as O(1) quantities, and divides
their flow rows and boundary pins by the same scales (as ExaBackend) — see the "AUTOSCALE"
notes below for the mechanism.
"""
function build_jump_model(soffc::Soffc; opts::SolveOptions, backend::JuMPBackend,
    chol::Bool=soffc.chol, helper_path::Symbol=soffc.helper_path,
    autoscale::Union{Bool,Symbol}=soffc.autoscale)

    (; ocp, fun, ini, discretization, colloc) = soffc
    cb = soffc.chance_bounds
    dim = ocp.dim
    (; nx, ns, nc, nu, ny, nw, nn) = dim
    (; umin, umax, smin, smax, ξmin, ξmax, cmin, cmax, Σ, ref, P0) = ocp.set
    (; A_fun, B_fun, C_fun, G_fun, H_fun, Q_fun, Qf_fun, R_fun, invR_fun, invHH_fun,
        i_nnzA, i_nnzB, i_nnzC, i_nnzG, i_nnzH, i_nnzQ, i_nnzQf, i_nnzR, i_nnzinvR, i_nnzinvHH,
        idxA_var, idxB_var, idxC_var, idxG_var, idxH_var,
        idxA_fix, idxB_fix, idxC_fix, idxG_fix, idxH_fix) = fun
    # helper sizes (the structural non-zeros of this Funcs)
    nnzA, nnzB, nnzC, nnzG, nnzH = length.((i_nnzA, i_nnzB, i_nnzC, i_nnzG, i_nnzH))

    @info "Building JuMP model for complete SOFFC problem..."
    (; model, N, params, par_jump, T_nom, T_scale, dt_norm, grid_ref, bnd) = _model_setup!(soffc, opts, backend)
    par = ocp.par
    ϵmin = par.ϵmin
    tracing = helper_path == :tracing

    Σ0 = cat(_resolve(P0, par_jump), _resolve(Σ, par_jump), dims=(1, 2))
    xmin, xmax = vcat(smin, ξmin), vcat(smax, ξmax)
    psdmin = _psd_min(cmin, chol ? ϵmin : 0.0, nx)

    # ---- AUTOSCALE: rewrite p/s/σ as O(1) quantities ----
    do_scale_P, do_scale_S = _autoscale_targets(autoscale)

    Σ0_num = cat(_resolve(P0, par), _resolve(Σ, par), dims=(1, 2))
    P_diag_ref = _envelope_diag(diag(Σ0_num), ini.p, nx)
    d_scale = do_scale_P ? _scale_from_diag(P_diag_ref, nx) : ones(nx)

    # `Qf` is a JuMP expression in `x[:,end]` in the model below (it depends on
    # the terminal state), so it cannot be read numerically from there;
    # evaluate `Qf_fun` directly at the nominal terminal state instead. `S[N]`
    # is PINNED to `Qf` (see the boundary conditions below).
    Qf_num = do_scale_S ?
             Matrix(vec2symm(Qf_fun(ini.x[:, end], T_nom, _xr(fun, ref, ini.x[:, end], T_nom, T_nom), get_par_array(par)),
        nx, i_nnzQf)) : zeros(nx, nx)
    S_diag_ref = _envelope_diag(diag(Qf_num), ini.s, nx)
    e_scale = do_scale_S ? _scale_from_diag(S_diag_ref, nx) : ones(nx)

    sP = do_scale_P ? (chol ? _vech_row(d_scale, nx) : _vech_outer(d_scale, nx)) : ones(nc)
    sS = do_scale_S ? (chol ? _vech_row(e_scale, nx) : _vech_outer(e_scale, nx)) : ones(nc)
    # The P (and Σ) and S flow rows and pins in the same units (as ExaBackend): divided by
    # d_r d_c and e_r e_c on vech, whatever `chol` (see _scale_rows)
    rP = do_scale_P ? _vech_outer(d_scale, nx) : nothing
    rS = do_scale_S ? _vech_outer(e_scale, nx) : nothing

    # `sP`/`sS` are strictly positive (Inf or 0.0 values remain identical)
    p_lb, p_ub = psdmin ./ sP, cmax ./ sP
    s_lb, s_ub = psdmin ./ sS, cmax ./ sS

    to_var(v) = chol ? psd_to_chol(v, ϵmin) : v
    pguess, sguess = to_var(ini.p) ./ sP, to_var(ini.s) ./ sS
    σini = _chance_any(cb) ? _σ_start(ini.σ) : nothing
    σguess = isnothing(σini) ? nothing : to_var(σini) ./ sP   # no Σ guess (e.g. ExaBackend start)

    # ---- Decision variables (constant/parameter A…H entries folded on :tracing) ----
    ndecl(idx, nnz) = tracing ? length(idx) : nnz
    JuMP.@variables(model, begin
        xmin[i] ≤ x[i=1:nx, j=1:N] ≤ xmax[i]
        umin[i] ≤ u[i=1:nu, j=1:N] ≤ umax[i]
        p_lb[i] ≤ p[i=1:nc, j=1:N] ≤ p_ub[i]
        s_lb[i] ≤ s[i=1:nc, j=1:N] ≤ s_ub[i]
        a[i=1:ndecl(idxA_var, nnzA), j=1:N]
        b[i=1:ndecl(idxB_var, nnzB), j=1:N]
        c[i=1:ndecl(idxC_var, nnzC), j=1:N]
        g[i=1:ndecl(idxG_var, nnzG), j=1:N]
        h[i=1:ndecl(idxH_var, nnzH), j=1:N]
    end)

    _chance_any(cb) && JuMP.@variable(model, p_lb[i] ≤ σ[i=1:nc, j=1:N] ≤ p_ub[i])

    model[:scale_p] = sP
    model[:scale_s] = sS

    t = model[:t]
    model[:xr] = xr = _xr_traj(fun, ref, x, t, T_scale)

    # ---- Matrix expressions (folded entries evaluated at the first node of the guess) ----
    x1, u1, t1 = ini.x[:, 1], ini.u[:, 1], ini.t[1]
    xr1 = fun.xref_mean ? x1 : xr[:, 1]
    model[:A] = A = _helper_matrices(a, i_nnzA, idxA_var, idxA_fix, () -> A_fun(x1, u1, t1, xr1, params), nx, nx, tracing)
    model[:B] = B = _helper_matrices(b, i_nnzB, idxB_var, idxB_fix, () -> B_fun(x1, u1, t1, xr1, params), nx, nu, tracing)
    model[:C] = C = _helper_matrices(c, i_nnzC, idxC_var, idxC_fix, () -> C_fun(x1, t1, params), ny, nx, tracing)
    model[:G] = G = _helper_matrices(g, i_nnzG, idxG_var, idxG_fix, () -> G_fun(x1, u1, t1, xr1, params), nx, nw, tracing)
    model[:H] = H = _helper_matrices(h, i_nnzH, idxH_var, idxH_fix, () -> H_fun(x1, t1, params), ny, nn, tracing)
    JuMP.@expressions(model, begin
        Qf, vec2spsymm(Qf_fun(x[:, end], t[end], xr[:, end], params), nx, i_nnzQf)
        Q[j=1:N], vec2spsymm(Q_fun(x[:, j], u[:, j], t[j], xr[:, j], params), nx, i_nnzQ)
        R[j=1:N], vec2spsymm(R_fun(x[:, j], u[:, j], t[j], xr[:, j], params), nu, i_nnzR)
    end)

    if chol
        JuMP.@expressions(model, begin
            S[j=1:N], unvech(sS .* s[:, j]) * unvech(sS .* s[:, j])'
            P[j=1:N], unvech(sP .* p[:, j]) * unvech(sP .* p[:, j])'
        end)
        _chance_any(cb) && JuMP.@expression(model, CovΣ[j=1:N],
            Symmetric(unvech(sP .* σ[:, j]) * unvech(sP .* σ[:, j])'))
    else
        JuMP.@expressions(model, begin
            S[j=1:N], vech2symm(sS .* s[:, j])
            P[j=1:N], vech2symm(sP .* p[:, j])
        end)
        _chance_any(cb) && JuMP.@expression(model, CovΣ[j=1:N], vech2symm(sP .* σ[:, j]))
    end

    # Feedback gains L = R⁻¹B'S and K = PC'(HHᵀ)⁻¹, always expressions. A constant R
    # (resp. HHᵀ) uses its symbolic inverse; a varying one is lifted as a symmetric
    # vech block Ri (resp. HHi) tied by R*Ri + Ri*R == 2I: square, and Ri = R⁻¹ is
    # its unique solution for R ≻ 0.
    if invR_fun !== nothing
        JuMP.@expression(model, invR[j=1:N],
            vec2spsymm(invR_fun(x[:, j], u[:, j], t[j], xr[:, j], params), nu, i_nnzinvR))
    else
        JuMP.@variable(model, Ri[1:nu*(nu+1)÷2, 1:N])
        JuMP.@expression(model, invR[j=1:N], vech2symm(1.0 .* Ri[:, j]))
        # built outside the macro: mixed-degree sums inside it can overflow MutableArithmetics
        Rlyap = [vech(Matrix(R[j] * invR[j] + invR[j] * R[j])) for j in 1:N]
        JuMP.@constraint(model, [j = 1:N], Rlyap[j] .== vech(Matrix(2.0I, nu, nu)))
    end
    if invHH_fun !== nothing
        JuMP.@expression(model, invHH[j=1:N],
            vec2spsymm(invHH_fun(x[:, j], t[j], params), ny, i_nnzinvHH))
    else
        JuMP.@variable(model, HHi[1:ny*(ny+1)÷2, 1:N])
        JuMP.@expression(model, invHH[j=1:N], vech2symm(1.0 .* HHi[:, j]))
        HHdense = [Matrix(H[j] * H[j]') for j in 1:N]
        HHlyap = [vech(Matrix(HHdense[j] * invHH[j] + invHH[j] * HHdense[j])) for j in 1:N]
        JuMP.@constraint(model, [j = 1:N], HHlyap[j] .== vech(Matrix(2.0I, ny, ny)))
    end
    JuMP.@expressions(model, begin
        K[j=1:N], P[j] * C[j]' * invHH[j]
        L[j=1:N], invR[j] * B[j]' * S[j]
    end)

    # ---- Helper variable constraints ----
    @info "Add JuMP helper variable constraints"
    _add_helper_constraints!(model, fun, grid_ref, params, a, b, g, c, h;
        path=helper_path,
        x_ref=ini.x[:, 1], u_ref=ini.u[:, 1], x_ref_terminal=ini.x[:, end])

    # Useful containers to reduce matrix multiplications
    BL = [B[j] * L[j] for j in 1:N]
    KCP = [K[j] * C[j] * P[j] for j in 1:N]
    Ṗ = [Symmetric(A[j] * P[j] + P[j] * A[j]' - KCP[j] + G[j] * G[j]') for j in 1:N]
    Ṡ = [Symmetric(A[j]' * S[j] + S[j] * A[j] - S[j] * BL[j] + Q[j]) for j in 1:N]
    vṖ = [vech(Ṗ[j]) for j in 1:N]
    vṠ = [vech(Ṡ[j]) for j in 1:N]
    JuMP.@expressions(model, begin
        ṗ[i=1:nc, j=1:N], vṖ[j][i]
        ṡ[i=1:nc, j=1:N], -vṠ[j][i]       # dS/dt
    end)

    # ---- Chance constraints (optional) ----
    if _chance_any(cb)
        # The state chance constraints act on s only: a fixed mean s₀ or s_f on an
        # s bound makes them infeasible (σ > 0). ξ has no chance constraint.
        # Concrete values (s0min_c, sfmin_c): with (par)->... bounds the JuMP-side
        # values are parameter expressions, on which `==` is never numeric.
        (; s0_eq, sf_eq, s0min_c, sfmin_c) = bnd
        if _chance_state(cb) &&
           (any(s0min_c[s0_eq] .== smin[s0_eq]) || any(s0min_c[s0_eq] .== smax[s0_eq]) ||
            any(sfmin_c[sf_eq] .== smin[sf_eq]) || any(sfmin_c[sf_eq] .== smax[sf_eq]))
            error("Initial or final mean state lies on a bound — incompatible with chance_bounds involving state.")
        end
        κ = par.κ
        Σ̇ = [Symmetric((A[j] - BL[j]) * CovΣ[j] + CovΣ[j] * (A[j] - BL[j])' + KCP[j]) for j in 1:N]
        vΣ̇ = [vech(Σ̇[j]) for j in 1:N]
        JuMP.@expression(model, σ̇[i=1:nc, j=1:N], vΣ̇[j][i])
        if _chance_control(cb)
            LΣL = [L[j] * CovΣ[j] * L[j]' for j in 1:N]
            JuMP.@expression(model, cov_u[i=1:nu, j=1:N], (LΣL[j])[i, i])
            JuMP.@variable(model, σ_u[1:nu, 1:N] >= 0.0)
            JuMP.@constraints(model, begin
                [i = 1:nu, j = 1:N], σ_u[i, j]^2 ≥ cov_u[i, j]
                [i = findall(isfinite, umax), j = 1:N], u[i, j] + κ * σ_u[i, j] ≤ umax[i]
                [i = findall(isfinite, umin), j = 1:N], u[i, j] - κ * σ_u[i, j] ≥ umin[i]
            end)
        end
        if _chance_state(cb)
            ΣP = [CovΣ[j] + P[j] for j in 1:N]
            JuMP.@expression(model, cov_x[i=1:ns, j=1:N], ΣP[j][i, i])
            JuMP.@variable(model, σ_x[1:ns, 1:N] >= 0.0)
            JuMP.@constraints(model, begin
                [i = 1:ns, j = 1:N], σ_x[i, j]^2 ≥ cov_x[i, j]
                [i = findall(isfinite, xmax[1:ns]), j = 1:N], x[i, j] + κ * σ_x[i, j] ≤ xmax[i]
                [i = findall(isfinite, xmin[1:ns]), j = 1:N], x[i, j] - κ * σ_x[i, j] ≥ xmin[i]
            end)
        end
    end

    # ---- Dynamics ----
    # S is integrated backward from S[N] = Qf: the one-step schemes run on the
    # reversed grid (S̃(τ) = S(T - τ), dS̃/dτ = -ṡ); collocation uses the forward
    # grid and the terminal condition directly.
    @info "Add JuMP dynamic constraints"
    dt = dt_norm * T_scale
    _add_state_dynamics_and_pins!(model, discretization, dt, colloc; increment=true)
    # (AUTOSCALE: rows divided by rP/rS, see _scale_rows; Σ is scaled as P)
    odeS = is_colloc(discretization) ? (vech.(S), eachcol(ṡ)) : (reverse(vech.(S)), [-ṡ[:, j] for j in N:-1:1])
    odes = [(_scale_rows(vech.(P), rP), _scale_rows(eachcol(ṗ), rP)),
        (_scale_rows(odeS[1], rS), _scale_rows(odeS[2], rS))]
    _chance_any(cb) && push!(odes, (_scale_rows(vech.(CovΣ), rP), _scale_rows(eachcol(σ̇), rP)))
    _add_ode_constraints!(model, odes, discretization, dt, colloc; increment=true)

    # ---- Boundary conditions ----
    _add_boundary_constraints!(model, bnd)
    _add_pin!(model, vech(P[1]), chol ? vech(_chol_pin(Σ0, ϵmin, nx)) : vech(Σ0), rP)
    _add_pin!(model, vech(S[N]), chol ? vech(_chol_pin(Qf, ϵmin, nx)) : vech(Qf), rS)
    _chance_any(cb) && _add_pin!(model, vech(CovΣ[1]), chol ? vech(_chol_pin(zeros(nx, nx), ϵmin, nx)) : zeros(nc), rP)

    # ---- Objective ∫(ℓ + tr(QP + KCPS)) + ϕ + tr(Qf P_N) (dot(K', CPS) == tr(KCPS)) ----
    @info "Add JuMP objective"
    ℓv, φ = _node_costs(model, fun, params)
    rv = [ℓv[j] + (dot(Q[j], P[j]) + dot(K[j]', C[j] * P[j] * S[j])) for j in 1:N]
    _add_objective!(model, discretization, dt_norm, T_scale, rv, φ + tr(Qf * P[end]), colloc)

    # ---- Initial guess ----
    JuMP.set_start_value.(x, ini.x)
    JuMP.set_start_value.(u, ini.u)
    _set_helper_start!(model, fun, ini, tracing)
    JuMP.set_start_value.(p, pguess)
    JuMP.set_start_value.(s, sguess)
    _chance_any(cb) && !isnothing(σguess) && JuMP.set_start_value.(σ, σguess)
    _set_lifted_inverse_start!(model, fun, ini, T_nom, ref, JuMP.parameter_value.(params), dim)
    tracing || _set_oracle_start!(model, fun, ini, ref, T_nom .* grid_ref.τ, T_nom)

    # Initial guess for bounds auxiliary variables
    if _chance_any(cb) && !isnothing(σini)
        N_σ = min(N, size(σini, 2))
        ini_CovΣ = [vech2symm(σini[:, j]) for j in 1:N_σ]
        if _chance_control(cb) && !isnothing(ini.L)
            for j in 1:min(N_σ, size(ini.L, 3))
                val_u = diag(ini.L[:, :, j] * ini_CovΣ[j] * ini.L[:, :, j]')
                for i in 1:nu
                    JuMP.set_start_value(σ_u[i, j], sqrt(max(ϵmin, val_u[i])))
                end
            end
        end
        if _chance_state(cb) && !isnothing(ini.p)
            N_p = min(N_σ, size(ini.p, 2))
            ini_P = [vech2symm(ini.p[:, j]) for j in 1:N_p]
            for j in 1:N_p
                val_x = diag(ini_CovΣ[j] + ini_P[j])
                for i in 1:ns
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
    return nothing
end

"""
    _set_lifted_inverse_start!(model, fun, ini, T, ref, par_arr, dim)

Start values for the lifted inverses `Ri` (of `R`) and `HHi` (of `HHᵀ`), stored as
vech, when the model has them: the numerical inverses along the initial guess `ini`.
"""
function _set_lifted_inverse_start!(model, fun::Funcs, ini, T, ref, par_arr, dim::Dimensions)
    haskey(model, :Ri) || haskey(model, :HHi) || return nothing
    (; nu, ny, nn) = dim
    N = min(size(ini.x, 2), size(model[:x], 2))
    for j in 1:N
        xj, uj, tj = ini.x[:, j], ini.u[:, j], ini.t[j]
        if haskey(model, :Ri)
            Rj = vec2symm(fun.R_fun(xj, uj, tj, _xr(fun, ref, xj, tj, T), par_arr), nu, fun.i_nnzR)
            JuMP.set_start_value.(model[:Ri][:, j], vech(inv(Matrix(Rj))))
        end
        if haskey(model, :HHi)
            Hj = vec2mat(fun.H_fun(xj, tj, par_arr), ny, nn, fun.i_nnzH)
            JuMP.set_start_value.(model[:HHi][:, j], vech(inv(Hj * Hj')))
        end
    end
    return nothing
end

#---------------------------------------#
#---------- Shared Helper Constraints --#
#---------------------------------------#

# Shared by Det, SOOC and SOFFC. Enforces ẋ = f and the helper-variable
# definitions present (a = A_nzval, g = G_nzval, and b/c/h for SOFFC) via one of
# two paths selected by the `path` keyword:
#
# :tracing — ẋ is a JuMP expression (f(x,u,t) traced symbolically).
#             A, B, G, C, H equalities added as direct JuMP nonlinear constraints.
#
# :oracle  — ẋ, ℓ_cost, ϕ_cost are declared as JuMP variables.
#             All node residuals and the terminal residual are enforced via
#             MOI.VectorNonlinearOracle with pattern-based sparsity and exact
#             second derivatives (see oracle.jl).
#
# `x_ref` / `u_ref`: reference point for DI AD preparation calls inside the
#   oracle. Defaults to xr at node 1 / zeros(nu) when nothing. Pass
#   ini.x[:, 1] and ini.u[:, 1] so that the AD evaluate-at-prep-time call
#   lands on a physically valid (and typically non-singular) state. For the phi
#   oracle the terminal point ini.x[:, end] is used via `x_ref_terminal`.
#
# `a`…`h` are `nothing` when absent: all of them for Det, `b`, `c`, `h` for SOOC.
#
# `grid_ref` (see _model_setup!) gives the oracles the node times and references; the
# horizon is `model[:T_var]` when free.
function _add_helper_constraints!(model, fun::Funcs, grid_ref, params,
    a, b, g, c, h;
    path::Symbol=:tracing,
    x_ref=nothing,   # AD ref state  (oracle only)
    u_ref=nothing,   # AD ref control (oracle only)
    x_ref_terminal=nothing)   # AD ref state for phi oracle

    x = model[:x]
    nx, N = size(x)

    (; f_fun, A_fun, B_fun, G_fun, C_fun, H_fun,
        idxA_var, idxB_var, idxG_var, idxC_var, idxH_var) = fun

    # ---------------------------------------------------------
    # :tracing path 
    # ---------------------------------------------------------
    if path == :tracing
        @info "Helper constraints: :tracing path"
        u = model[:u]
        t = model[:t]
        xr = model[:xr]
        # one f_fun call per node (not per entry): its rows share the cse'd subexpressions
        F = [f_fun(x[:, j], u[:, j], t[j], xr[:, j], params) for j in 1:N]
        JuMP.@expression(model, ẋ[i=1:nx, j=1:N], F[j][i])
        !isnothing(a) && JuMP.@constraint(model, [j = 1:N],
            A_fun(x[:, j], u[:, j], t[j], xr[:, j], params)[idxA_var] .== a[:, j])
        !isnothing(g) && JuMP.@constraint(model, [j = 1:N],
            G_fun(x[:, j], u[:, j], t[j], xr[:, j], params)[idxG_var] .== g[:, j])
        !isnothing(b) && JuMP.@constraint(model, [j = 1:N],
            B_fun(x[:, j], u[:, j], t[j], xr[:, j], params)[idxB_var] .== b[:, j])
        !isnothing(c) && JuMP.@constraint(model, [j = 1:N],
            C_fun(x[:, j], t[j], params)[idxC_var] .== c[:, j])
        !isnothing(h) && JuMP.@constraint(model, [j = 1:N],
            H_fun(x[:, j], t[j], params)[idxH_var] .== h[:, j])
        return nothing
    end

    # ---------------------------------------------------------
    # :oracle path (use of VectorNonlinearOracle)
    # ---------------------------------------------------------
    if path == :oracle
        @info "Helper constraints: :oracle path"

        JuMP.@variable(model, ℓ_cost[j=1:N])
        JuMP.@variable(model, ϕ_cost)
        JuMP.@variable(model, ẋ[i=1:nx, j=1:N])

        T_var = haskey(model, :T_var) ? model[:T_var] : nothing
        _build_oracle_constraints!(model, fun, grid_ref, params, a, b, g, c, h, ℓ_cost; T_var, x_ref, u_ref)
        _build_phi_oracle_constraint!(model, fun, grid_ref, params, ϕ_cost; T_var, x_ref=x_ref_terminal)
        return nothing
    end

    error("Unknown helper_path :$path — expected :tracing or :oracle")
end

#---------------------------------------#
#------- Dynamics Constraint Helpers ---#
#---------------------------------------#

# AUTOSCALE rows: each row of a scaled covariance block (P, S, Σ) divided by its scale `r`
# (on vech; exact, powers of two), so that its residual is in the units of the scaled
# variables. The schemes are linear in (Y, Ẏ): dividing both divides each row.
# `r === nothing`: the rows as they are.
_scale_rows(Y, r) = r === nothing ? Y : [y ./ r for y in Y]

# Pin vM == v (vech of a boundary covariance), divided by `r` as above when given.
_add_pin!(model, vM, v, r) =
    r === nothing ? JuMP.@constraint(model, vM .== v) : JuMP.@constraint(model, vM ./ r .== v ./ r)

# dy/dt = ẏ on the grid of the scheme `disc`, for each pair (Y, Ẏ) of `odes`: `Y[j]`, `Ẏ[j]`
# are the values at node j (vectors), `dt = dt_norm · T` the step (a mesh length for
# collocation). Rows are emitted ode by ode, or mesh by mesh for collocation.
function _add_ode_constraints!(model, odes, disc::Symbol, dt, colloc::Union{Nothing,OrthogonalCollocation};
    increment::Bool=false)
    if disc in (:euler, :euler_implicit, :trapz)
        for (Y, Ẏ) in odes
            N = length(Y)
            if disc == :trapz
                JuMP.@constraint(model, [j = 1:N-1], Y[j+1] .== Y[j] + 0.5dt * (Ẏ[j] + Ẏ[j+1]))
                continue
            end
            Ẏs = disc == :euler ? Ẏ[1:N-1] : Ẏ[2:N]   # explicit: slope at j, implicit: at j+1
            if increment
                JuMP.@constraint(model, [j = 1:N-1], Y[j+1] - Y[j] .== dt * Ẏs[j])
            else
                JuMP.@constraint(model, [j = 1:N-1], Y[j+1] .== Y[j] + dt * Ẏs[j])
            end
        end
    elseif is_colloc(disc)
        (; D, Nnodes, Nmeshes, w, get_col, get_range) = colloc
        ts = 0.5 * dt   # half-mesh scaling — Float or AffExpr
        for k in 1:Nmeshes
            col, rng = get_col(k), get_range(k)
            for (Y, Ẏ) in odes
                JuMP.@constraint(model, [j = 1:Nnodes],
                    sum(D[j, i] * Y[rng[i]] for i in 1:Nnodes+1) .== ts * Ẏ[col[j]])
            end
            # Gauss-Legendre: the mesh end is not a collocation point, closed by quadrature
            disc == :gausslegendre || continue
            for (Y, Ẏ) in odes
                JuMP.@constraint(model, Y[rng[end]] - Y[rng[1]] .== ts * sum(w[j] * Ẏ[col[j]] for j in 1:Nnodes))
            end
        end
    else
        error("Discretisation $(disc) not recognised.")
    end
    return nothing
end

# State dynamics dx/dt = ẋ (`increment`: see _add_ode_constraints!), and the pinning
# of the control left free by the scheme.
function _add_state_dynamics_and_pins!(model, disc::Symbol, dt, colloc::Union{Nothing,OrthogonalCollocation};
    increment::Bool=false)
    u = model[:u]
    _add_ode_constraints!(model, [(eachcol(model[:x]), eachcol(model[:ẋ]))], disc, dt, colloc; increment)
    if disc == :euler
        JuMP.@constraint(model, u[:, end-1] .== u[:, end])   # u_N is not used
    elseif disc == :euler_implicit
        JuMP.@constraint(model, u[:, 1] .== u[:, 2])         # u_1 is not used
    elseif is_colloc(disc)
        _pin_free_control!(model, u, colloc)
    end
    return nothing
end

# Pin only the grid nodes that are a collocation point of NO mesh (their control
# enters neither the dynamics nor the cost quadrature). A mesh's left node can be
# the previous mesh's last collocation point (forward Radau): that one is not free.
function _pin_free_control!(model, u, colloc::OrthogonalCollocation)
    (; Nmeshes, get_col, get_range) = colloc
    used = Set{Int}()
    for k in 1:Nmeshes
        union!(used, get_col(k))
    end
    for k in 1:Nmeshes
        left = first(get_range(k))
        left ∉ used && JuMP.@constraint(model, u[:, left] .== u[:, first(get_col(k))])
    end
    right = last(get_range(Nmeshes))
    right ∉ used && JuMP.@constraint(model, u[:, right] .== u[:, last(get_col(Nmeshes))])
end

#---------------------------------------#
#------- Objective Function Helpers ----#
#---------------------------------------#

# Running and terminal costs along the mean: the :oracle variables ℓ_cost, ϕ_cost,
# or the traced ℓ(x_j, u_j), ϕ(x_N).
function _node_costs(model, fun::Funcs, params)
    haskey(model, :ℓ_cost) && return model[:ℓ_cost], model[:ϕ_cost]
    x, u, t, xr = model[:x], model[:u], model[:t], model[:xr]
    return [fun.ℓ_fun(x[:, j], u[:, j], t[j], xr[:, j], params) for j in axes(x, 2)],
    fun.ϕ_fun(x[:, end], t[end], xr[:, end], params)
end

# Objective terminal + T·∫rv dτ, with the quadrature of the scheme on the grid
# normalised to [0, 1] (`rv[j]`: the running integrand at node j).
function _add_objective!(model, disc::Symbol, dt_norm, T_scale, rv, terminal,
    colloc::Union{Nothing,OrthogonalCollocation})
    N = length(rv)
    running = if disc == :euler
        sum(dt_norm * rv[j] for j in 1:N-1)
    elseif disc == :euler_implicit
        sum(dt_norm * rv[j+1] for j in 1:N-1)
    elseif disc == :trapz
        sum(0.5dt_norm * (rv[j] + rv[j+1]) for j in 1:N-1)
    elseif is_colloc(disc)
        (; w, Nnodes, Nmeshes, get_col) = colloc
        sum(w[j] * 0.5dt_norm * rv[get_col(k)[j]] for j in 1:Nnodes, k in 1:Nmeshes)
    else
        error("Discretisation $(disc) not recognised.")
    end
    JuMP.@objective(model, Min, terminal + T_scale * running)
    return nothing
end
