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

# The continuous filter uses the process covariance and the observation precision.
function _feedback_noise!(model, fun, noise_order, G, H, params)
    maps = noise_order == 1 ? fun.noise_maps() : nothing
    x, u, t = model[:x], model[:u], model[:t]
    P, L = model[:P], model[:L]
    Σ = isnothing(maps) ? nothing : model[:CovΣ]
    args(j) = (x[:,j], u[:,j], t[j], x[:,j], params)
    N, ny = length(H), size(first(H), 1)

    GG = isnothing(maps) || isempty(maps.process) ? _noise_covariance.(G) :
        [_process_covariance(model, maps, G[j], P[j], Σ[j], L[j], args(j)...) for j in 1:N]

    # Reuse the compiled inverse only when no sensor correction is needed.
    nominal_H = isnothing(maps) || isempty(maps.sensor)
    if nominal_H && !isnothing(fun.invHH_fun)
        JuMP.@expression(model, invHH[j=1:N],
            vec2spsymm(fun.invHH_fun(x[:, j], t[j], x[:, j], params), ny, fun.i_nnzinvHH))
        return GG, invHH
    end
    nominal_H || (model[:sensor_maps] = maps)
    HH = nominal_H ? _noise_covariance.(H) :
        [_sensor_covariance(maps, H[j], P[j], Σ[j], args(j)...) for j in 1:N]
    return GG, _lift_sensor_precision!(model, HH)
end

# For V = HHᵀ (including any corrections), enforce V W + W V = 2I with W symmetric.
function _lift_sensor_precision!(model, HH)
    N, ny = length(HH), size(first(HH), 1)
    JuMP.@variable(model, HHi[1:ny*(ny+1)÷2, 1:N])
    JuMP.@expression(model, invHH[j=1:N], vech2symm(1.0 .* HHi[:, j]))
    V = Matrix.(HH)
    residual = [vech(Matrix(V[j] * invHH[j] + invHH[j] * V[j])) for j in 1:N]
    JuMP.@constraint(model, [j = 1:N], residual[j] .== vech(Matrix(2.0I, ny, ny)))
    return invHH
end
