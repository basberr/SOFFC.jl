# Host calculations use physical time and unscaled coefficients. A trial
# stage's clock can differ from its neighbours, so t and p.tf are inputs.
# Cache by the same symbolic trace as NodeCode, never by parameter values.
const _POINT_CODE = Dict{Any, Any}()
const _POINT_LOCK = ReentrantLock()

function _point_code(build, prob, trace)
    key = (; problem_name=prob.data.problem_name, trace, build)
    lock(_POINT_LOCK) do
        get!(_POINT_CODE, key) do
            d = prob.data
            x = Symbolics.variables(:x, 1:d.nx)
            u = Symbolics.variables(:u, 1:d.nu)
            t = Symbolics.variable(:t)
            par = _vars(:par, _npar(d) + _free_time(d))
            p = _npar(d) == 0 ? nothing : NamedTuple{keys(d.params)}(Tuple(par[1:_npar(d)]))
            p = _with_tf(d, p, _free_time(d) ? last(par) : nothing)
            build(prob, x, u, t, p, par)
        end
    end
end

_point_args(p) = isnothing(p) ? () : Tuple(values(p))
_point_function(values, args...) = _compile_expr(_emit_expr(:iip, values, args...), :rgf)

# Keep the generated function types out of the stage loops.
struct _WeightCode
    running!::Function
    terminal!::Function
end

function _weight_code(prob, x, u, t, p, par)
    Q, R = _auto_QR(prob, x, u, t, p)
    N = _cross_terms(prob) ? _auto_N(prob, x, u, t, p) : zeros(Num, length(x), length(u))
    H = [Q N; transpose(N) R]
    _WeightCode(_point_function(H, x, u, t, par), _point_function(_qf_sym(prob, x, t, p), x, t, par))
end

_weight_code(prob, trace=compute_trace_key(prob)) = _point_code(_weight_code, prob, trace)::_WeightCode

function _running_weights(code, x, u, t, p)
    nx = length(x)
    H = zeros(nx+length(u), nx+length(u))
    code.running!(H, x, u, t, _point_args(p))
    H[1:nx, 1:nx], H[nx+1:end, nx+1:end], H[1:nx, nx+1:end]
end

# J = ∂(f_rhs − M xdot)/∂x with xdot held fixed. This is also the
# numerator in the reduced midpoint drift linearisation.
function _drift_jacobian(f, M, x, xdot)
    r = isnothing(xdot) ? f : f - M*xdot
    Matrix(Symbolics.sparsejacobian(r, x))
end

struct _LiftCode
    drift!::Function
    input!::Function
    observation!::Union{Nothing, Function}
    noise!::Union{Nothing, Function}
end

function _lift_code(prob, x, u, t, p, par)
    d = prob.data
    f = collect(_u2(prob, prob.f_rhs, x, u, t, p))
    M = isnothing(prob.mass_matrix) ? nothing : Matrix(_u1(prob, prob.mass_matrix, x, t, p))
    xd = Symbolics.variables(:xd, 1:d.nx)
    J = _drift_jacobian(f, M, x, isnothing(M) ? nothing : xd)
    B = Matrix(Symbolics.sparsejacobian(f, u))
    C! = if _hasW(prob)
        C = Matrix(Symbolics.sparsejacobian(collect(_u1(prob, prob.g, x, t, p)), x))
        _point_function(C, x, t, par)
    end
    noise! = if _noise1(prob) && !isnothing(M) && d.nw > 0
        # M dG = dG_rhs − dM G. G is the already solved diffusion.
        G = Symbolics.variables(:G, 1:d.nx*d.nw)
        r = _u2(prob, prob.G_rhs, x, u, t, p) - M*reshape(G, d.nx, d.nw)
        gx, gu = _noise_jacobians(r, x, u)
        _point_function(vcat((vec(hcat(a, b)) for (a, b) in zip(gx, gu))...), x, u, t, par, G)
    end
    _LiftCode(_point_function(J, x, u, t, par, xd), _point_function(B, x, u, t, par), C!, noise!)
end

_lift_code(prob, trace=compute_trace_key(prob)) = _point_code(_lift_code, prob, trace)::_LiftCode

function _stage_code(prob, trace=compute_trace_key(prob))
    (; lift=_lift_code(prob, trace), weights=_hasW(prob) ? _weight_code(prob, trace) : nothing)
end
