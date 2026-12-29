# The two sensory channels observe the forearm angle with different delays.
function outputs(x, t, p)
    (; η1, η2, δ) = p
    θ_prop, θ_vis = x[3:4]

    # Proprioception followed by vision.
    g = [θ_prop, θ_vis]

    # Observation noise amplitudes. The covariance per unit time is H * H'.
    H = diagm([η1 / sqrt(δ), η2 / sqrt(δ)])

    return g, H
end
