# Stabilise the forearm at the upright equilibrium.
function costs(x, u, t, p)
    # Track angle and angular velocity. The two sensory states are unpenalised.
    xᵣ = [0.0, 0.0]
    Δx = x[1:2] - xᵣ

    Q = Diagonal([10.0, 1.0])
    R = I

    ℓ = Δx' * Q * Δx + u' * R * u
    ϕ = 0.0

    return ℓ, ϕ
end
