# Minimum-jerk hand movement expressed in joint angles and angular velocities.
function arm_target(t, p)
    (; l₁, l₂, T) = p
    cart0, cartf = arm_endpoints()
    return minjerk2(cart0, cartf, t, T; l₁, l₂)
end

function costs(x, u, t, p)
    xᵣ = arm_target(t, p)
    Δx = x[1:4] - xᵣ          # shoulder and elbow angles, then velocities
    a = x[5:10]              # six muscle activations

    Q = Diagonal([1e4, 1e4, 1e2, 1e2])
    Qf = Q
    R = I

    # Activation and control effort contribute only during the movement.
    ℓ = Δx' * Q * Δx + a' * a + u' * R * u
    ϕ = Δx' * Qf * Δx

    return ℓ, ϕ
end
