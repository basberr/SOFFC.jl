# The discrete adjoint pairs each Euler stage with S at the opposite endpoint.
# Keep the node grid intact for the terminal condition and stored solution.
function _riccati_stages(S, disc)
    N = length(S)
    disc === :euler && return S[min.(2:N+1, N)]
    disc === :euler_implicit && return S[max.(0:N-1, 1)]
    return S
end

# Extend the held gain to the unused endpoint, just like the nominal control.
function _hold_gain_endpoint!(L, disc)
    disc === :euler && copyto!(L[end], L[end-1])
    disc === :euler_implicit && copyto!(L[1], L[2])
    return nothing
end

# Nonlinear mixed curvature can give BS an abstract JuMP element type.
# In that case matrix multiplication cannot infer an additive zero.
function _riccati_product(A, B)
    isconcretetype(eltype(A)) && isconcretetype(eltype(B)) && return A * B
    return [sum(A[i,k] * B[k,j] for k in axes(A,2)) for i in axes(A,1), j in axes(B,2)]
end

# Eliminate feedback using the unconstrained regulator at the nominal trajectory.
function _riccati_feedback!(model, fun, params, S, B, R, mixed)
    (; invR_fun, i_nnzinvR) = fun
    x, u, t = model[:x], model[:u], model[:t]
    nu, N = size(u)
    if invR_fun !== nothing
        JuMP.@expression(model, invR[j=1:N],
            vec2spsymm(invR_fun(x[:, j], u[:, j], t[j], x[:, j], params), nu, i_nnzinvR))
    else
        JuMP.@variable(model, Ri[1:nu*(nu+1)÷2, 1:N])
        JuMP.@expression(model, invR[j=1:N], vech2symm(1.0 .* Ri[:, j]))
        # built outside the macro: mixed-degree sums inside it can overflow MutableArithmetics
        Rlyap = [vech(Matrix(R[j] * invR[j] + invR[j] * R[j])) for j in 1:N]
        JuMP.@constraint(model, [j = 1:N], Rlyap[j] .== vech(Matrix(2.0I, nu, nu)))
    end
    BS = [B[j]'*S[j] for j in 1:N]
    if mixed !== nothing
        BS = [BS[j] + mixed[j]' for j in 1:N]
    end
    model[:L] = [_riccati_product(invR[j], BS[j]) for j in 1:N]
    return model[:L], BS
end

function _regulator_flow!(model, A, S, Q, BS, L)
    # Backward Riccati flow, including both mixed curvature terms through BS.
    dS = [vech(Symmetric(_riccati_product(BS[j]', L[j]) - A[j]'*S[j] - S[j]*A[j] - Q[j])) for j in eachindex(S)]
    model[:ṡ] = reduce(hcat, dS)
    return vech.(model[:S]), dS
end
