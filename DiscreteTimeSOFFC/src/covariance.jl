# Recover physical matrices from scaled vech entries or Cholesky factors.
function _moment_matrices(v, scale, chol)
    if chol
        return [Symmetric(L*L') for L in (unvech(scale .* col) for col in eachcol(v))]
    end
    return [vech2symm(scale .* col) for col in eachcol(v)]
end

# Q, R and Nxu are the blocks of the half-Hessian of the stochastic cost.
function _covariance_cost(Q, R, Nxu, L, P, Σ)
    W = Q + L'*R*L
    if !isnothing(Nxu)
        NL = Nxu*L
        W = W - NL - NL'
    end
    return dot(Q, P) + dot(W, Σ)
end
