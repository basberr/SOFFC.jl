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
