# Physical stage coefficients. Full KKT prescales the descriptor rows before
# differentiation. Midpoint applies its clock factors afterwards. The host
# evaluates the same formulas in physical time with the current parameters.

function _drift_maps(prob, x, u, t, p)
    f = collect(_u2(prob, prob.f_rhs, x, u, t, p))
    M = isnothing(prob.mass_matrix) ? nothing : Matrix(_u1(prob, prob.mass_matrix, x, t, p))
    f, M
end

# M A = ∂x(f − M xdot), M B = ∂u f. Hold xdot fixed, so the state
# derivative includes the mass correction even when f itself is constant.
function _drift_jacobians(f, M, x, u, xdot)
    r = isnothing(xdot) ? f : f - M * xdot
    Symbolics.sparsejacobian(r, x), Symbolics.sparsejacobian(f, u)
end

_observation_jacobian(prob, x, t, p) =
    Matrix(Symbolics.sparsejacobian(collect(_u1(prob, prob.g, x, t, p)), x))

_observation_noise(prob, x, t, p) = isnothing(prob.H) ?
    Matrix{Float64}(I, prob.data.ny, prob.data.ny) : Matrix(_u1(prob, prob.H, x, t, p))

# Each diffusion column satisfies M dGₖ = dG_rhs,ₖ − dM Gₖ. Differentiate
# the maps before multiplying by Gₖ, which may contain explicit state entries
# on unlifted rows. Observation noise and ordinary dynamics have no dM term.
function _noise_jacobians(rhs, x, u, M=nothing, G=nothing)
    cols = axes(rhs, 2)
    Jx = [Num.(Symbolics.jacobian(rhs[:, k], x)) for k in cols]
    Ju = [isempty(u) ? zeros(Num, size(rhs, 1), 0) :
          Num.(Symbolics.jacobian(rhs[:, k], u)) for k in cols]
    if !isnothing(M)
        for j in eachindex(x)
            dM = Symbolics.derivative.(M, x[j])
            for k in cols
                Jx[k][:, j] .-= dM * G[:, k]
            end
        end
    end
    Jx, Ju
end

# Half the Hessian of the running cost. Open-loop moment equations need
# only Q. The report also checks R. Simplifying R determines whether its
# inverse can be folded into the full-KKT trace.
function _cost_weights(l, x, u; control=true, cross=false)
    Q = Symbolics.hessian(l, x) ./ 2
    R = control ? Symbolics.simplify.(Symbolics.hessian(l, u) ./ 2) : nothing
    N = cross ? Symbolics.simplify.(Symbolics.jacobian(Symbolics.gradient(l, x), u) ./ 2) : nothing
    Q, R, N
end

"""
    _inv_const(M) -> inv(M + _eps_shift(M)*I)

The inverse of a matrix that is constant along the trajectory (`H*H'`, `R`), for the
trace.  Numbers are inverted numerically; entries that depend on declared parameters
stay symbolic and are inverted by LU.  Never Symbolics' default `inv`: it expands
cofactors, O(n * n!) even when every entry is a number.
"""
function _inv_const(M)
    vals = Symbolics.value.(M)
    if all(v -> v isa Number, vals)
        A = Float64.(vals)
        return Num.(inv(A + _eps_shift(A) * I))
    end
    inv(M + _eps_shift(M) * I; laplace=false)
end

"""
    _check_posdef_or_warn(M, label) -> M

Warn when a CONSTANT matrix about to be inverted as `inv(M + _eps_shift(M)*I)` is not
safely positive definite: that inverse never errors, it silently puts ~1e12 / (mean
eigenvalue) on a missing direction.  Parameter-dependent matrices cannot be checked
at trace time.
"""
function _check_posdef_or_warn(M, label::String)
    vals = Symbolics.value.(M)
    all(v -> v isa Number, vals) || return M
    A = Float64.(vals)
    lo = eigmin(Symmetric(A))
    lo <= 1e-8 * max(1.0, maximum(abs, A)) && @warn(
        "$label is singular or not positive definite (smallest eigenvalue " *
        "$lo) -- inv($label + $_EPS*tr/n*I) will silently put ~1e12/(tr/n) on the missing " *
        "direction(s).  Check that every control (for R) / every output (for " *
        "H*H') is actually penalised / noisy in the cost or model you wrote.")
    M
end
