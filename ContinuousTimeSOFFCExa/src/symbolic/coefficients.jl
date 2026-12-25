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
