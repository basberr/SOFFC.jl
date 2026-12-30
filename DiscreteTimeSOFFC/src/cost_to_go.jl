# Discrete regulator and expected cost after eliminating feedback by stationarity.
function _add_regulator!(model, N, mixed, scale)
    A, B, Q, R, S, L, V = (model[k] for k in (:A, :B, :Q, :R, :S, :L, :V))
    for j in 1:N-1
        BS = B[j]' * S[j+1]
        gain = BS * A[j]
        flow = Q[j] + A[j]' * S[j+1] * V[j]
        if !isnothing(mixed)
            gain = gain + mixed[j]'
            flow = flow - mixed[j] * L[:,:,j]
        end
        JuMP.@constraint(model, (BS * B[j] + R[j]) * L[:,:,j] .== gain)
        _add_pin!(model, vech(S[j]), vech(flow), scale)
    end
end

function _regulator_cost(model, N, P0, mixed)
    A, B, S, L, P, GG = (model[k] for k in (:A, :B, :S, :L, :P⁺, :GG))
    correction = tr(S[1]*P0)
    for j in 1:N-1
        gain = L[:,:,j]
        correction += dot(S[j+1], B[j]*gain*P[j]*A[j]' + GG[j])
        isnothing(mixed) || (correction += dot(P[j], mixed[j]*gain))
    end
    return correction
end
