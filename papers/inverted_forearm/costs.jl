#############################################
###         Cost functions                ###
#############################################

function costs(s, u, t, ξ, xᵣ; ocp)

    (; set) = ocp

    (; Q, Qf, R) = set

    x = vcat(s, ξ)

    ℓ = (x - xᵣ)' * Q * (x - xᵣ) + u' * R * u
    ϕ = (x - xᵣ)' * Qf * (x - xᵣ)

    return ℓ, ϕ
end