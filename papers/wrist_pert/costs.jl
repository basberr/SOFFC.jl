# Track the same wrist movement that sets the muscle equilibrium in dynamics.
function costs(x, u, t, p)
    (; thold, hsmooth) = p
    θᵣ, θ̇ᵣ = wrist_target(t, p)
    xᵣ = [θᵣ, θ̇ᵣ]
    Δx = x[1:2] - xᵣ

    Q = Diagonal([250.0, 10.0])
    Qhold = Diagonal([10000.0, 0.0])
    R = I

    # Increase accuracy smoothly around thold. The angle reference continues
    # to move during the hold, so the wrist can follow the tail of the reach.
    whold = 0.5 * (1 + tanh((t - thold) / hsmooth))

    ℓ = Δx' * Q * Δx + u' * R * u + whold * (Δx' * Qhold * Δx)
    ϕ = 0.0

    return ℓ, ϕ
end
