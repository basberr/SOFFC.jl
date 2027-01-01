# Recover physical matrices from scaled vech entries or Cholesky factors.
function _moment_matrices(v, scale, chol)
    if chol
        return [Symmetric(L*L') for L in (unvech(scale .* col) for col in eachcol(v))]
    end
    return [vech2symm(scale .* col) for col in eachcol(v)]
end

# Q, R and Nxu are the blocks of the half-Hessian of the stochastic cost.
function _covariance_cost(Q, R, Nxu, L, P, Σ)
    # Q can contain sparse nonlinear expressions while L'RL is dense quadratic.
    # Contract each block separately. Symmetry of Σ makes the cross terms equal.
    cost = dot(Q, P) + dot(Q, Σ) + dot(L'*R*L, Σ)
    return isnothing(Nxu) ? cost : cost - 2 * dot(Nxu*L, Σ)
end

# Use the same control grid and endpoint conventions for L and u.
function _explicit_feedback!(model, ini, disc, colloc, nx, observable)
    nu, N = size(ini.u)
    JuMP.@variable(model, gain[1:nu, 1:nx, 1:N])
    if observable
        _pin_controls!(model, reshape(gain, nu*nx, N), disc, colloc)
        JuMP.set_start_value.(gain, ini.L)
        disc in (:euler, :trapz, :gaussradau_backward) && JuMP.fix.(gain[:,:,1], 0.0)
    else
        # C ≡ 0 implies Σ ≡ 0. No gain affects the applied command.
        JuMP.fix.(gain, 0.0)
    end
    model[:L] = [gain[:,:,j] for j in 1:N]
    return model[:L]
end

function _estimate_flow!(model, A, B, L, Σ, KCP)
    F = [A[j] - B[j]*L[j] for j in eachindex(A)]
    flow = [vech(Symmetric(F[j]*Σ[j] + Σ[j]*F[j]' + KCP[j])) for j in eachindex(F)]
    model[:σ̇] = reduce(hcat, flow)
    return vech.(Σ), flow
end
