# =============================================================================
# weights.jl --- Q, R and Qpsi: the second-order weights of the user's cost
# =============================================================================
#
# With l = x'Qx + 2x'Nu + u'Ru + ..., each weight is HALF a Hessian:
#
#     Q = 1/2 d2l/dx2   N = 1/2 d2l/dxdu   R = 1/2 d2l/du2   Qpsi = 1/2 d2phi/dx2
#
# exact for a quadratic cost, the local second-order weight otherwise.

"Is the cross weight `N` structurally nonzero?"
_has_cross(N) = any(v -> !_symzero(v), N)

"""
    _tr_weighted(W, pv, nx) -> Num

`tr(W P)` on `p = vech(P)`: `sum_i W_ii p_ii + 2 sum_{i>j} W_ij p_ij`, dropping
structurally zero coefficients.
"""
function _tr_weighted(W, pv, nx::Int)
    terms = Num[]
    k = 1
    for c in 1:nx, r in c:nx
        coef = r == c ? W[r, c] : 2 * W[r, c]
        _symzero(coef) || push!(terms, coef * pv[k])
        k += 1
    end
    isempty(terms) ? Num(0) : sum(terms)
end

"""
    _qf_sym(prob, xv, t=nothing, p=nothing) -> Matrix{Num}

THE terminal weight, symbolically: `data.Qf(x)` if it is a function, `data.Qf` if
it is a nonempty matrix, `1/2 d2phi/dx2` otherwise.  The same matrix is the
Riccati boundary `S_N` and the weight on `P_N` in the terminal cost.
"""
function _qf_sym(prob, xv, t=nothing, p=nothing)
    Qf = prob.data.Qf
    Qf isa Function && return collect(Num.(_u1(prob, Qf, xv, t, p)))
    isempty(Qf) || return Num.(Qf)
    Symbolics.hessian(_u1(prob, prob.phi, xv, t, p), xv) ./ 2
end

"""
    _qf_const(prob) -> Matrix{Float64} or nothing

`_qf_sym` as a constant, or `nothing` when it depends on the state, the time or a
parameter.  `nothing` is what makes `S_N` a variable (the tail): a moving weight
cannot be folded into the frozen boundary data.
"""
function _qf_const(prob)
    Qf = prob.data.Qf
    Qf isa AbstractMatrix && !isempty(Qf) && return copy(Qf)
    nx = prob.data.nx
    xv = Symbolics.variables(:xT, 1:nx)
    tT = Symbolics.variable(:tT)
    pv = _npar(prob) == 0 ? nothing :
         NamedTuple{keys(prob.data.params)}(Tuple(Symbolics.variables(:parT, 1:_npar(prob))))
    pv = _with_tf(prob.data, pv, tT)  # physical endpoint time equals the terminal clock
    Hf = Symbolics.simplify.(_qf_sym(prob, xv, tT, pv))
    vars = Set(Symbolics.value.(xv))
    push!(vars, Symbolics.value(tT))
    pv === nothing || union!(vars, Set(Symbolics.value.(collect(values(pv)))))
    _depends_on(Hf, vars) && return nothing
    [Float64(Symbolics.value(Hf[i, j])) for i in 1:nx, j in 1:nx]
end

"""
    _qf_at(prob, x, t=prob.data.T, p=prob.data.params) -> Matrix{Float64}

`_qf_sym` evaluated numerically at one state (start values, `complete_guess`).
"""
_qf_at(prob, x, t=prob.data.T, p=prob.data.params, code=nothing) =
    _qf_eval(prob, collect(float.(x)), t, _with_tf(prob.data, p, t), code)

"`_qf_sym` evaluated numerically, with the map arguments `t`, `p` used as given."
function _qf_eval(prob, xf, t, p, code=nothing)
    Qf = prob.data.Qf
    Qf isa AbstractMatrix && !isempty(Qf) && return copy(Qf)
    out = zeros(length(xf), length(xf))
    isnothing(code) && (code = _weight_code(prob))
    code.terminal!(out, xf, t, _point_args(p))
    out
end

"""
    gn_weight(r) -> Function

The Gauss-Newton terminal weight for a cost `phi(x) = ||r(x)||^2`, as a `Qf(x)`:

    Qf = gn_weight((x, t) -> g(x) .- x_ref)         # task-space target
    Qf = gn_weight((x, t) -> h(x))                  # terminal manifold h(x) = 0
    Qf = gn_weight((x, t, p) -> g(x) .- p.target)   # ... on a declared parameter

`r` takes the same trailing arguments as every other user function -- `(x, t)`,
or `(x, t, p)` when the problem declares `params`.  A one-argument `x -> ...` fails
inside the trace.

It returns `x -> J_r(x)' J_r(x)`, PSD at every `x`, whose kernel is the null space
of `J_r`: nothing is charged for moving along a terminal manifold.
"""
gn_weight(r) = _GNWeight(r)

struct _GNWeight{F} <: Function
    residual::F
end
function (w::_GNWeight)(x, rest...)
    J = _jac_any(w.residual, x, rest...)
    transpose(J) * J
end
# Let the residual choose the optional free-horizon argument, just like phi.
function _u1(prob, w::_GNWeight, x, t, p)
    J = _jac_any(z -> _u1(prob, w.residual, z, t, p), x)
    transpose(J) * J
end
_jac_any(r, x::AbstractVector{Num}, rest...) =
    Matrix(Symbolics.jacobian(collect(r(x, rest...)), x))
# Direct numeric calls to gn_weight outside a solve have no problem trace.
function _jac_any(r, x, rest...)
    z = Symbolics.variables(:x, 1:length(x))
    J = _jac_any(r, z, rest...)
    out = zeros(size(J))
    _point_function(J, z)(out, x)
    out
end

# A constant boundary is stored in the trace. A variable one is evaluated
# at the live initial state only to seed the backward sweep.
function _terminal_S(e, code=nothing)
    isnothing(e.code.fixed_Qf) || return e.code.fixed_Qf
    isnothing(code) && (code = _weight_code(e.prob, e.code.trace_key))
    _qf_at(e.prob, e.x0c, e.prob.data.T, params(e), code)
end
