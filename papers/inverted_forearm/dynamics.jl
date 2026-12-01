#############################################
###         Dynamics functions            ###
#############################################

function dynamics(s, u, t, ξ, xᵣ; ocp)

    (; dim, par) = ocp
    (; visc, stiff, grav, lc, ma, m5pound, le, J, σₐ, umin, umax, ρ1, ρ2, ω1, ω2, kn, ks, kv) = par
    (; nx, nw, nξ) = dim

    k = (ma * grav * lc + m5pound * grav * le)

    θ, θ̇, zθ_prop, zθ_vis = s[1], s[2], s[3], s[4]

    ũ = sat.(u; umin=umin, umax=umax)
    u₁, u₂ = ũ[1], ũ[2]

    # Drift term
    f = zeros(typeof(t), nx)
    f .= vcat(θ̇,
        (kn * (u₁ - u₂) - ks * (u₁ + u₂) * θ - kv * (u₁ + u₂) * θ̇ - visc * θ̇ - stiff * θ + k * sin(θ)) / J,
        (θ - zθ_prop) / ρ1, # observed variables
        (θ - zθ_vis) / ρ2, # observed variables
        zeros(nξ) # external randomness parameter
    )

    # Diffusion term
    G = zeros(typeof(t), nx, nw) # 4 x 3 matrix ...
    # additive noise
    G[2, 1] = σₐ
    G[3, 2] = ω1 # additional noise on the observed delayed proprioception
    G[4, 3] = ω2 # additional noise on the observed delayed vision

    return f, G
end

#----- Misc functions -----#

function sat(u; umin=0.0, umax=1.0, ϵ=0.01)

    fabs(x) = √(x^2 + ϵ^2)

    return (umin + umax) / 2 + (fabs(u - umin) - fabs(u - umax)) / 2

end


