# Evaluate generated dynamics, observation and cost kernels at a single
# physical state for initial guesses, trajectory checks and solution reports.

_point_args(p) = isnothing(p) ? () : Tuple(values(p))

_weight_code(prob, trace=compute_trace_key(prob)) = _point_code(_weight_code, prob, trace)::_WeightCode
_lift_code(prob, trace=compute_trace_key(prob)) = _point_code(_lift_code, prob, trace)::_LiftCode

function _stage_code(prob, trace=compute_trace_key(prob))
    (; lift=_lift_code(prob, trace), weights=_hasW(prob) ? _weight_code(prob, trace) : nothing)
end

function _running_weights(code, x, u, t, p)
    nx = length(x)
    H = zeros(nx+length(u), nx+length(u))
    code.running!(H, x, u, t, _point_args(p))
    H[1:nx, 1:nx], H[nx+1:end, nx+1:end], H[1:nx, nx+1:end]
end

_weight_Q(prob, x, u, t=0.0, p=prob.data.params, code=_weight_code(prob)) =
    first(_running_weights(code, x, u, t, _pnum(prob.data, p)))
_weight_R(prob, x, u, t=0.0, p=prob.data.params) =
    _running_weights(_weight_code(prob), x, u, t, _pnum(prob.data, p))[2]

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

# A constant boundary is stored in the trace. A variable one is evaluated
# at the live initial state only to seed the backward sweep.
function _terminal_S(e, code=nothing)
    isnothing(e.code.fixed_Qf) || return e.code.fixed_Qf
    isnothing(code) && (code = _weight_code(e.prob, e.code.trace_key))
    _qf_at(e.prob, e.x0c, e.prob.data.T, params(e), code)
end

# Direct numeric calls to gn_weight outside a solve have no problem trace.
function _jac_any(r, x, rest...)
    z = Symbolics.variables(:x, 1:length(x))
    J = _jac_any(r, z, rest...)
    out = zeros(size(J))
    _point_function(J, z)(out, x)
    out
end

function _mass_drift(prob, x, u, t, p)
    # All lifts at this point have the same left-hand side. Factor a private
    # copy once, and use the identity operator for ordinary dynamics.
    F = if prob.mass_matrix === nothing
        I
    else
        M = Matrix(float.(_u1(prob, prob.mass_matrix, x, t, p)))
        isdiag(M) ? Diagonal(M) : lu!(M)
    end
    fr = collect(float.(_u2(prob, prob.f_rhs, x, u, t, p)))
    (F, F \ fr)
end

"""
    _lift_mean(prob, x, u, t, p) -> (mass factorization, xdot, A)

The mean channel's lifting identities, solved numerically at one point:
`M xdot = f_rhs` and `M A = df_rhs/dx - T` with `T[:, j] = (dM/dx_j) xdot`.
"""
function _lift_mean(prob::AbstractOptimalControlProblem, x, u, t, p, code=_lift_code(prob))
    p = _pnum(prob.data, p)
    F, xdot = _mass_drift(prob, x, u, t, p)
    J = zeros(length(x), length(x))
    code.drift!(J, x, u, t, _point_args(p), xdot)
    (F, xdot, F \ J)
end

"""
    _init_node(prob, x, u [, t, p]) -> (xdot, A, B, G, C, W, Ri, JG, Q, N)

The lifted quantities solved numerically at one point, so the lifted variables
start consistent with the stored `(x, u)` instead of violating their rows by O(1).
`JG`: with noise_order = 1 and a mass matrix, the noise Jacobians
`(dG/dx, dG/du)` of `G = M^-1 G_rhs`, as `nx x (nx + nu) x nw`; else `nothing`.
"""
function _init_node(prob::AbstractOptimalControlProblem, x, u,
    t=0.0, p=prob.data.params, code=_stage_code(prob))
    d = prob.data
    p = _pnum(d, p)
    nx, nu, ny = d.nx, d.nu, d.ny
    par = _point_args(p)
    F, xdot, A = _lift_mean(prob, x, u, t, p, code.lift)
    B = zeros(nx, nu)
    code.lift.input!(B, x, u, t, par)
    B = F \ B
    G = _hasP(prob) ?
        F \ Matrix(float.(_u2(prob, prob.G_rhs, x, u, t, p))) : zeros(nx, d.nw)
    JG = nothing
    if !isnothing(code.lift.noise!)
        rhs = zeros(nx, (nx+nu)*d.nw)
        code.lift.noise!(vec(rhs), x, u, t, par, vec(G))
        JG = reshape(F \ rhs, nx, nx+nu, d.nw)
    end
    C, W, Ri = zeros(ny, nx), zeros(ny, ny), zeros(nu, nu)
    Q = N = nothing
    if _hasW(prob)
        code.lift.observation!(C, x, t, par)
        Hm = prob.H === nothing ? Matrix{Float64}(I, ny, ny) :
             Matrix(float.(_u1(prob, prob.H, x, t, p)))
        HH = Hm * transpose(Hm)
        prob.H === nothing || _check_HHt_pd(HH, ny, t, p)
        Q, Rw, N = _running_weights(code.weights, x, u, t, p)
        W = inv(HH + _eps_shift(HH) * I)
        Ri = inv(Rw + _eps_shift(Rw) * I)
    end
    (; xdot, A, B, G, C, W, Ri, JG, Q, N)
end
