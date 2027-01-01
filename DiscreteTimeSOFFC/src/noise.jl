# Process and observation noise covariances for the JuMP formulations.
# Compile column derivatives at fixed mean on the first noise_order=1 build.
function _lazy_noise_jacobians(G, H, M, x, u, args...; cse)
    return Base.OncePerProcess{NamedTuple}() do
        _noise_jacobians(G, H, M, x, u, args...; cse)
    end
end

function _noise_jacobians(G, H, M, x, u, args...; cse)
    vars = (x, u, args...)
    mass = isnothing(M) ? nothing : _build_rgf(vec(M), vars...; cse)
    # For implicit dynamics, M dG = dG_rhs - (dM) G. Hold the lifted G fixed.
    lifted = isnothing(M) ? nothing : Symbolics.variables(:noise, 1:size(G,1), 1:size(G,2))
    function columns(E, z, implicit)
        maps = []
        for k in axes(E,2)
            implicit && all(iszero, E[:,k]) && continue
            col = implicit ? E[:,k] - M * lifted[:,k] : E[:,k]
            J = Symbolics.sparsejacobian(collect(col), z)
            dropzeros!(J)
            isempty(J.nzval) && continue
            inputs = implicit ? (vars..., lifted) : vars
            push!(maps, (_build_rgf(J.nzval, inputs...; cse), nnz_indices(J)))
        end
        return maps
    end
    return (; mass, process=columns(G, [x;u], !isnothing(M)), sensor=columns(H, x, false))
end

# The nominal products also serve SOOC and additive noise channels.
_noise_covariance(E) = E * E'

function _sensor_covariance(maps, H, P, Σ, args...)
    HH = _noise_covariance(H)
    for (f, idx) in maps.sensor
        D = vec2spmat(f(args...), size(H,1), size(P,1), idx)
        HH = HH + D*(P+Σ)*D'
    end
    return HH
end

function _process_covariance(model, maps, G, P, Σ, L, args...)
    GG = _noise_covariance(G)
    nx, nu = size(P,1), size(L,1)
    M = isnothing(maps.mass) ? nothing : reshape(maps.mass(args...), nx, nx)
    for (f, idx) in maps.process
        values = isnothing(M) ? f(args...) : f(args..., G)
        J = vec2spmat(values, nx, nx+nu, idx)
        if !isnothing(M) && isnothing(model)
            J = M \ Matrix(J)
        elseif !isnothing(M)
            D = JuMP.@variable(model, [1:nx, 1:nx+nu])
            JuMP.@constraint(model, M*D .== J)
            push!(get!(Vector, model.ext, :noise_starts), (D, M, J))
            J = D
        end
        # With δu = -L δx̂, feedback changes the derivative acting on Σ only.
        Dx = J[:,1:nx]
        F = Dx - J[:,nx+1:end]*L
        GG = GG + Dx*P*Dx' + F*Σ*F'
    end
    return GG
end

# Process noise enters the N-1 transitions. Sensor noise enters all N node updates.
function _feedback_noise!(model, fun, noise_order, G, H, dt, params)
    maps = noise_order == 1 ? fun.noise_maps() : nothing
    x, u, t = model[:x], model[:u], model[:t]
    P⁺, L = model[:P⁺], model[:L]
    Σ⁺ = isnothing(maps) ? nothing : model[:Σ⁺]
    args(j) = (x[:,j], u[:,j], t[j], x[:,j], dt, params)
    N = length(H)

    GG = isnothing(maps) || isempty(maps.process) ? [_noise_covariance(G[j]) for j in 1:N-1] :
        [_process_covariance(model, maps, G[j], P⁺[j], Σ⁺[j], L[:,:,j], args(j)...) for j in 1:N-1]
    HH = isnothing(maps) || isempty(maps.sensor) ? _noise_covariance.(H) :
        [_sensor_covariance(maps, H[j], P⁺[j], Σ⁺[j], args(j)...) for j in 1:N]
    return GG, HH
end
