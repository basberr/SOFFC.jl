# Adapt the reduced oracle to ExaModels. Both build_model and the solver
# use this registration, including when the solver wraps the objective
# callbacks for exact curvature or secant updates.

# Keep the generated plant types out of the MadNLP specialization. Like
# _cpu_callbacks, dispatch once per vector operation and reuse view descriptors.
mutable struct Callback{T}
    f::Function
    const slots::NTuple{3,Base.RefValue{CT._OracleView{T}}}
    const value::Base.RefValue{T}
end
Callback(::Type{T},f::Callback{T}) where T = f
Callback(::Type{T},f) where T = Callback(f,ntuple(_->Ref{CT._OracleView{T}}(),3),Ref(zero(T)))
function invoke_callback!(f::F,o,x,y) where F
    if y === nothing
        f(CT._cpu_unwrap(o),CT._cpu_unwrap(x))
    else
        f(CT._cpu_unwrap(o),CT._cpu_unwrap(x),CT._cpu_unwrap(y))
    end
    nothing
end
function (cb::Callback)(o,x,y=nothing)
    a,b,c = cb.slots
    invoke_callback!(cb.f,CT._cpu_arg(a,o),CT._cpu_arg(b,x),CT._cpu_arg(c,y))
    o
end
function value!(f::F,v,x) where F
    v[] = f(CT._cpu_unwrap(x))
    nothing
end
function (cb::Callback)(x)
    value!(cb.f,cb.value,CT._cpu_arg(cb.slots[2],x))
    cb.value[]
end

function model(e, cb, meta, rows=nothing, stages=CT.StateStages())
    T = CT._eltype(e)
    core = Exa.ExaCore(T; concrete=Val(true))
    nv = length(meta.x0)
    core, v = Exa.add_var(core,nv; start=meta.x0,lvar=meta.lvar,uvar=meta.uvar)
    core, r = Exa.add_con(core,e.ncon; lcon=zero(T),ucon=zero(T))
    core, _ = Exa.add_eval(core,(r,),(v,),Callback(T,cb.res!); (jac!)=Callback(T,cb.jac!),
        (jac_structure!)=cb.J.pattern!, (hess!)=Callback(T,cb.hess!), (hess_structure!)=cb.H.pattern!,
        nnzj=length(cb.J.I),nnzh=length(cb.H.I))
    isnothing(rows) || (core = CT._add_state_constraints(core,v,e,rows,stages))
    has_obj_hess = !isempty(cb.O.I)
    cost = Exa.ScalarNonlinearOracle(; nvar=nv, f=Callback(T,cb.obj), (grad!)=Callback(T,cb.grad!),
        (hess!)=has_obj_hess ? Callback(T,cb.objh!) : nothing,
        nnzh=length(cb.O.I), hess_rows=cb.O.I, hess_cols=cb.O.J)
    Exa.ExaModel(Exa.objective(core,cost))
end
