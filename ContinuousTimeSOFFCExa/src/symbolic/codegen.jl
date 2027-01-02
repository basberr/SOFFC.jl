# Emit Julia expressions from Symbolics and compile the generated kernels
# for CPU or device evaluation.

# Where `codegen = :eval` puts its functions: a module of its own, so emitted
# names cannot collide with anything else.
module _Gen
    using Symbolics
    Symbolics.RuntimeGeneratedFunctions.init(@__MODULE__)
    Base.Experimental.@optlevel 0
end

"""
    _emit_expr(which, args...)

The raw `Expr` of `Symbolics.build_function(args...; expression=Val{true}, cse=true)`:
the scalar function, or its in-place (`:iip`) or out-of-place variant.
"""
function _emit_expr(which::Symbol, args...)
    r = Symbolics.build_function(args...; expression=Val{true}, cse=true)
    which === :scalar ? r : (which === :iip ? r[2] : r[1])
end

# Cast before constant folding. In particular, Symbolics can emit -1 * π,
# which promotes a Float32 expression to Float64 and fails on Metal.
_cast_literals(x::Union{Float64,AbstractIrrational}, ::Type{T}) where {T<:AbstractFloat} = T(x)
_cast_literals(x::QuoteNode, ::Type{T}) where {T<:AbstractFloat} =
    x.value isa Union{Float64,AbstractIrrational} ? QuoteNode(T(x.value)) : x
_cast_literals(x::Expr, ::Type{T}) where {T<:AbstractFloat} =
    Expr(x.head, map(a -> _cast_literals(a, T), x.args)...)
_cast_literals(x, ::Type{<:AbstractFloat}) = x

"""
    _compile_expr(expr, codegen::Symbol, ::Type{T}=Float64)

`:eval` gives a singleton function (isbits, so usable in a GPU kernel); `:rgf` a
RuntimeGeneratedFunction (callable across world ages, CPU only).
"""
function _compile_expr(expr, codegen::Symbol, ::Type{T}=Float64) where {T<:AbstractFloat}
    expr === nothing && return nothing
    ex = T === Float64 ? expr : _cast_literals(expr, T)
    codegen === :eval && return Base.eval(_Gen, ex)
    codegen === :rgf &&
        return Symbolics.RuntimeGeneratedFunctions.RuntimeGeneratedFunction(_Gen, _Gen, ex)
    error("codegen must be :rgf or :eval, got :$codegen")
end

"""
    materialize_node_code(ast::NodeAST, trace_key; codegen::Symbol=:eval, eltype::Type{<:AbstractFloat}=Float64) -> NodeCode

Compile the stored `Expr` trees: `:eval` gives isbits functions (GPU and CPU),
`:rgf` RuntimeGeneratedFunctions (CPU only).  `Float64` literals in the AST are
converted to `eltype` so `Float32` / Metal kernels contain no `Float64` constants.
"""
function materialize_node_code(ast::NodeAST, trace_key; codegen::Symbol=:eval,
    eltype::Type{<:AbstractFloat}=Float64)
    t0 = time()
    cc(ex) = _compile_expr(ex, codegen, eltype)
    t = ast.tail_ast
    tail = t === nothing ? nothing :
           TailCode(t.nv, t.nr, t.nin, cc(t.res_expr), cc(t.jac_expr), cc(t.hes_expr),
               t.jrow, t.jcol, t.hrow, t.hcol)
    o = ast.obj_ast
    obj = ObjectiveCode(cc(o.l_val_expr), cc(o.l_grad_expr), cc(o.l_hexpr),
        o.l_hrow, o.l_hcol, cc(o.phi_val_expr), cc(o.phi_grad_expr), cc(o.phi_hexpr),
        o.phi_hrow, o.phi_hcol)
    res! = cc(ast.res_expr)
    if ast.jac_expr isa NamedTuple
        codegen === :rgf || error("Factored moment kernels require CPU codegen=:rgf")
        jac!, hess! = _compile_moments(ast, cc, eltype)
    else
        jac!, hess! = cc(ast.jac_expr), cc(ast.hes_expr)
    end
    times = merge(ast.times, (materialize=time() - t0, strategy=codegen, eltype=eltype))
    NodeCode(ast.layout, res!, jac!, hess!, tail, obj, times, trace_key)
end
