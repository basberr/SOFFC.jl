#############################################
###         Cost functions                ###
#############################################

function costs(s, u, t, ξ, xᵣ; ocp)

    (; set) = ocp

    (; R, Q, Qf) = set

    x = vcat(s, ξ)

    ℓ = (x - xᵣ)' * Q * (x - xᵣ) + u' * R * u
    ϕ = (x - xᵣ)' * Qf * (x - xᵣ)

    return ℓ, ϕ

end