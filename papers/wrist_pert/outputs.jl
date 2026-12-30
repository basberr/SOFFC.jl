# Delayed proprioceptive and visual observations of the wrist.
function outputs(x, t, p)
    (; η1, η2, η3) = p
    θ_prop, θ_vis, θ̇_prop = x[7:9]

    g = [θ_prop, θ_vis, θ̇_prop]

    # Independent noise on proprioceptive angle, visual angle and proprioceptive velocity.
    H = diagm([η1, η2, η3])

    return g, H
end
