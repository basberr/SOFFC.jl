# Generate kernels for the lifted dynamics and cost weights at one physical
# time. A trial stage's clock can differ from its neighbours, so t and p.tf
# are separate inputs.

function _build_point_code(build, prob)
    d = prob.data
    x = Symbolics.variables(:x, 1:d.nx)
    u = Symbolics.variables(:u, 1:d.nu)
    t = Symbolics.variable(:t)
    par = _vars(:par, _npar(d) + _free_time(d))
    p = _npar(d) == 0 ? nothing : NamedTuple{keys(d.params)}(Tuple(par[1:_npar(d)]))
    p = _with_tf(d, p, _free_time(d) ? last(par) : nothing)
    build(prob, x, u, t, p, par)
end

_point_function(values, args...) = _compile_expr(_emit_expr(:iip, values, args...), :rgf)

# Keep the generated function types out of the stage loops.
struct _WeightCode
    running!::Function
    terminal!::Function
end

function _weight_code(prob, x, u, t, p, par)
    l = _u2(prob, prob.l, x, u, t, p)
    Q, R, N = _cost_weights(l, x, u; cross=_cross_terms(prob))
    isnothing(N) && (N = zeros(Num, length(x), length(u)))
    H = [Q N; transpose(N) R]
    _WeightCode(_point_function(H, x, u, t, par), _point_function(_qf_sym(prob, x, t, p), x, t, par))
end

struct _LiftCode
    drift!::Function
    input!::Function
    observation!::Union{Nothing, Function}
    noise!::Union{Nothing, Function}
end

function _lift_code(prob, x, u, t, p, par)
    d = prob.data
    f, M = _drift_maps(prob, x, u, t, p)
    xd = Symbolics.variables(:xd, 1:d.nx)
    J, B = _drift_jacobians(f, M, x, u, isnothing(M) ? nothing : xd)
    C! = _hasW(prob) ? _point_function(_observation_jacobian(prob, x, t, p), x, t, par) : nothing
    noise! = if _noise1(prob) && !isnothing(M) && d.nw > 0
        # M dG = dG_rhs − dM G. G is the already solved diffusion.
        G = Symbolics.variables(:G, 1:d.nx*d.nw)
        rhs = _u2(prob, prob.G_rhs, x, u, t, p)
        gx, gu = _noise_jacobians(rhs, x, u, M, reshape(G, d.nx, d.nw))
        _point_function(vcat((vec(hcat(a, b)) for (a, b) in zip(gx, gu))...), x, u, t, par, G)
    end
    _LiftCode(_point_function(Matrix(J), x, u, t, par, xd), _point_function(Matrix(B), x, u, t, par), C!, noise!)
end
