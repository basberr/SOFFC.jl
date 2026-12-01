#############################################
###         Cost functions                ###
#############################################

function costs(s, u, t, ξ, xᵣ; ocp)

    (; set, par) = ocp
    (; Q, Qf, R) = set

    x = vcat(s, ξ)

    whold = 0.5 * (1 + tanh((t - par.thold) / par.hsmooth)) # smooth ramp of the end-accuracy weight, centred at thold

    # end-accuracy ramp on the distance to the reference (not to θf): the plan follows the smooth reference tail into the
    # target (θf - θᵣ = 4° at thold, 0.1° at T) instead of braking hard at thold; gains still rise at thold
    ℓ = (x - xᵣ)' * Q * (x - xᵣ) + u' * R * u + whold * (x - xᵣ)' * Qf * (x - xᵣ)

    # terminal cost 
    ϕ = 0.0

    return ℓ, ϕ
end


