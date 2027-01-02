# =============================================================================
# model.jl --- objective callbacks and the ExaModel
# =============================================================================
#
# The objective is an ExaModels `ScalarNonlinearOracle`: `hess!` fills its
# Hessian block (ExaModels scales it by `obj_weight`), `hvp!` gives its product
# for `hprod!`.  Both run where the constraint oracle runs: on the device with
# `eval_on = :device`, on host threads otherwise; `adapt` is true only when a
# device model is evaluated on the host.

# ExaModels and MadNLP specialize on the types of their callbacks. Erase
# only the CPU engine type, dispatching once per bulk operation. Each model
# has its own scratch space, just like Engine.objbuf and Engine.ohbuf.
struct _CPUOracleContext{T}
    engine::Engine
    inside::Union{Nothing,Function}
    value::Base.RefValue{T}
    views::NTuple{3,Base.RefValue{_OracleView{T}}}
end

function _cpu_eval!(f::F, e::Engine, out, x, y) where F
    if y === nothing
        f(_cpu_unwrap(out), _cpu_unwrap(x), e)
    else
        f(_cpu_unwrap(out), _cpu_unwrap(x), _cpu_unwrap(y), e)
    end
    nothing
end
@inline function _cpu_call!(f::F, ctx, out, x, y=nothing) where F
    a, b, c = ctx.views
    _cpu_eval!(f, ctx.engine, _cpu_arg(a, out), _cpu_arg(b, x), _cpu_arg(c, y))
    out
end

# Return the scalar through a typed slot to avoid boxing it at the boundary.
function _cpu_value!(value::Base.RefValue{T}, e::Engine, inside, arg) where T
    x = _cpu_unwrap(arg)
    value[] = inside === nothing || inside(x) ? obj_val(x, e) : T(Inf)
    nothing
end
function _cpu_value(ctx, x)
    _cpu_value!(ctx.value, ctx.engine, ctx.inside, _cpu_arg(ctx.views[2], x))
    ctx.value[]
end

function _cpu_callbacks(e::Engine{T}, inside) where T
    ctx = _CPUOracleContext(e, inside, Ref(zero(T)), ntuple(_ -> Ref{_OracleView{T}}(), 3))
    (; res=(r, x) -> _cpu_call!(residual!, ctx, r, x),
       jac=(w, x) -> _cpu_call!(jacobian!, ctx, w, x),
       hess=(w, x, y) -> _cpu_call!(hessian!, ctx, w, x, y),
       obj=x -> _cpu_value(ctx, x),
       grad=(g, x) -> _cpu_call!(obj_grad!, ctx, g, x),
       obj_hess=(w, x) -> _cpu_call!(obj_hess!, ctx, w, x),
       hvp=(h, x, u) -> _cpu_call!(obj_hprod!, ctx, fill!(h, zero(T)), x, u))
end

# KA models (including host evaluation) keep their original concrete captures.
function _ka_callbacks(e::Engine{T}, inside) where T
    (; res=(r, x) -> residual!(r, x, e),
       jac=(w, x) -> jacobian!(w, x, e),
       hess=(w, x, y) -> hessian!(w, x, y, e),
       obj=inside === nothing ? (x -> obj_val(x, e)) : (x -> inside(x) ? obj_val(x, e) : T(Inf)),
       grad=(g, x) -> obj_grad!(g, x, e),
       obj_hess=(w, x) -> obj_hess!(w, x, e, one(T)),
       hvp=(h, x, u) -> obj_hprod!(fill!(h, zero(T)), x, u, e, one(T)))
end

"""
    build_model(engine; x_guess, u_guess, tf_guess, P_guess, S_guess, Σ_guess, L_guess) -> ExaModel

Bounds, start values and the ExaModel itself.

`x_guess`, `P_guess`, `S_guess`, `Σ_guess` are node-indexed (`nx x N`, `np x N`);
`u_guess` and `L_guess` are stage-indexed (`nu x (N-1)`, `nu x nx x (N-1)`).
Block `t` reads column `t+1` of `x`, `P`, and `Σ`, and column `t` of `u`, `S`,
and `L`. Column `N` of `S_guess` starts the tail. For `formulation=:covariance`,
gains are unbounded. Supplying `S_guess` or a start outside the closed-loop
Lyapunov domain throws `ArgumentError`.
Lifted variables are never taken from a guess: `_init_lifts!` recomputes them from
the `(x, u)` actually stored.
"""
function build_model(e::Engine; _chance=nothing, _state_constraints=nothing, _stages=StateStages(), guess...)
    sv, lv, uv = _initial_values(e; guess..., midpoint=false)
    # The ExaCore lives on `model_backend`, which decides where MadNLP and the
    # factorisation run.
    T = _eltype(e)
    core = e.model_backend === nothing ?
           ExaModels.ExaCore(T; concrete=Val(true)) :
           ExaModels.ExaCore(T; concrete=Val(true), backend=e.model_backend)
    core, vv = ExaModels.add_var(core, e.nvar;
        start=T === Float64 ? sv : T.(sv),
        lvar=T === Float64 ? lv : T.(lv),
        uvar=T === Float64 ? uv : T.(uv))
    core, con = ExaModels.add_con(core, e.ncon; lcon=zero(T), ucon=zero(T))
    # `adapt = Val(true)` when a device model is evaluated on the host: ExaModels
    # then hands the callbacks host copies and copies the values back.
    host_eval = e.backend === nothing && e.model_backend !== nothing
    inside = _covariance(e.prob) ? _closed_loop_domain(e) : nothing
    if inside !== nothing && !inside(T === Float64 ? sv : T.(sv))
        throw(ArgumentError("the start is outside the closed-loop domain: some stage has an " *
                            "eigenvalue of h*(A - B*L) with real part >= 1/2.  Start from smaller gains " *
                            "(L_guess) or a finer grid."))
    end
    cb = e.model_backend === nothing ? _cpu_callbacks(e, inside) : _ka_callbacks(e, inside)
    core, _ = ExaModels.add_eval(core, (con,), (vv,), cb.res;
        (jac!)=cb.jac,
        (jac_structure!)=(Ir, Jc) -> jac_structure!(Ir, Jc, e),
        (hess!)=cb.hess,
        (hess_structure!)=(Ir, Jc) -> hess_structure!(Ir, Jc, e),
        nnzj=e.nnzj, nnzh=e.nnzh, adapt=Val(host_eval))
    obj_rows = Int[]
    obj_cols = Int[]
    obj_hess_structure!(obj_rows, obj_cols, e)
    if !isnothing(_chance)
        if _chance.native
            # Native chance rows are all inequalities, ordered by event,
            # then by stage. A joint target contributes one final row.
            first_row = length(_stages.rows) + 1
            for block in _chance.blocks
                append!(_stages.rows, block.stages)
            end
            isnothing(_chance.region) || push!(_stages.rows, e.M)
            append!(_stages.slacks, view(_stages.rows, first_row:length(_stages.rows)))
            core = _add_chance_constraints(core,vv,_chance,host_eval)
        elseif !isnothing(e.backend) && !isnothing(_chance.region)
            _full_penalty!(_chance,sv)
            cb = _device_augmented_callbacks(cb,_chance,obj_rows,obj_cols,e.backend)
        else
            cb = _augmented_callbacks(cb,_chance,obj_rows,obj_cols)
        end
    end
    isnothing(_state_constraints) || (core = _add_state_constraints(core,vv,e,_state_constraints,_stages))
    has_obj_hess = !isempty(obj_rows)
    obj_oracle = ExaModels.ScalarNonlinearOracle(;
        nvar=e.nvar,
        f=cb.obj, (grad!)=cb.grad,
        (hess!)=has_obj_hess ? cb.obj_hess : nothing,
        (hvp!)=has_obj_hess ? cb.hvp : nothing,
        nnzh=length(obj_rows), hess_rows=obj_rows, hess_cols=obj_cols,
        adapt=Val(host_eval))
    core = ExaModels.objective(core, obj_oracle)
    # `prod = true` builds the KA extension's `prodhelper`, which MadNLP needs
    # (`jtprod!` for fixed variables) on any device backend, KA.CPU() included.
    mdl = ExaModels.ExaModel(core; prod=e.model_backend !== nothing)
    e.cache[] = (model=mdl, solver=nothing, last=nothing)
    mdl
end
