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

# Full-information limit as δ → ∞. All four states have small observation noise.
function outputs_fullinfo(x, t, p)
    g = copy(x)
    H = diagm(fill(p.ηf, length(x)))
    return g, H
end

# Full-observation sweep adds the undelayed angle and angular velocity.
function outputs_fullobs(x, t, p)
    (; ηp, ηv, η1, η2, δ) = p
    g = copy(x)
    H = diagm([ηp, ηv, η1, η2] ./ sqrt(δ))
    return g, H
end
