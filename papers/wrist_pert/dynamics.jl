#############################################
###         Dynamics functions            ###
#############################################

function dynamics(x, u, t, par)
    # ds = f(s,u,t,ξ)dt + G(s,u,t)dw
    # returns f and G

    nx, nw = length(x), 7
    (; J, b, σₐ, σₘ, ρ_prop, ρ_vis, ω, γa, γe) = par

    # Unpack arguments
    θ, θ̇, a₁, a₂, e₁, e₂, θ_prop, θ_vis, θ̇_prop = x

    # Saturated muscle input ∈ (0, 1): the command after feedback stays in range (the plan has u ∈ [0, 1])
    u₁, u₂ = sat(u[1]), sat(u[2])

    # External disturbance
    τₑ = externaltorque(t, x[end], par)

    # Muscle torque
    τₘ = muscletorque(x, wrist_target(t, par), par)

    # Drift term
    f = zeros(typeof(t), nx)
    f .= vcat(θ̇,
        (τₘ - b * θ̇ + τₑ) / J,
        (e₁ - a₁) / γa,
        (e₂ - a₂) / γa,
        (u₁ - e₁) / γe, # excitation filter u → e (time constant γe): EMG = e
        (u₂ - e₂) / γe,
        (θ - θ_prop) / ρ_prop,
        (θ - θ_vis) / ρ_vis,
        (θ̇ - θ̇_prop) / ρ_prop, # delayed proprioceptive velocity (spindle-like), same lag as the position
        0.0 # external random force field
    )

    # Diffusion term (noise on the command, entering ė through 1/γe like the command itself)
    G = zeros(typeof(t), nx, nw)
    G[5, 1] = σₐ / γe # additive noise at control level
    G[5, 2] = σₘ * u₁ / γe # multiplicative noise at control level
    G[6, 3] = σₐ / γe # additive noise at control level
    G[6, 4] = σₘ * u₂ / γe # multiplicative noise at control level
    G[7, 5] = ω # sensory integration noise on the proprioceptive position lag state
    G[8, 6] = ω # and on the visual one
    G[9, 7] = ω # and on the proprioceptive velocity lag state

    return f, G
end


# Muscle torque with activation-dependent viscoleastic properties
function muscletorque(s, xᵣ, par)
    (; kn, ks, kd) = par
    # Unpack arguments
    θ, θ̇, a₁, a₂ = s[1], s[2], s[3], s[4]
    θᵣ = xᵣ[1] # muscle equilibrium along the reference
    τ = kn * (a₁ - a₂) - ks * (a₁ + a₂) * (θ - θᵣ) - kd * (a₁ + a₂) * θ̇
    return τ
end

# 50 ms torque step starting at the crossing time tpert (half amplitude exactly there, as in the
# experiment where the step is triggered when the wrist reaches the trigger angle): centre tpert + width/2
const PULSE_WIDTH = 0.05
const PULSE_SMOOTH = 0.005 # edge smoothing of the push (s), in the planning model and the plant

function externaltorque(t, ξ, par)
    (; tpert, Apert) = par
    τₑ = ξ * Apert / 2 * (tanh((t - tpert) / PULSE_SMOOTH) - tanh((t - (tpert + PULSE_WIDTH)) / PULSE_SMOOTH)) # external disturbance torque
    return τₑ
end

#----- Misc functions -----#

function sat(u; umin=0.0, umax=1.0, ϵ=0.01)
    fabs(x) = √(x^2 + ϵ^2)
    return (umin + umax) / 2 + (fabs(u - umin) - fabs(u - umax)) / 2
    #return u
end

function minjerk_asym(x0, xf, t, tf; a=2, b=3)
    # beta-shaped velocity profile ∝ τ^a (1-τ)^b (a or b integer), peak at τ = a/(a+b); a = b = 2 is minimum jerk.
    # Held at xf (zero velocity) after tf. Position: ∫₀^τ u^a (1-u)^b du, expanding the factor with the integer
    # exponent: (1-u)^b = Σ C(b,k)(-u)^k, or u^a = (1 - (1-u))^a
    τ = min(t / tf, 1.0)
    P(τ) = isinteger(b) ?
           sum(binomial(Int(b), k) * (-1)^k * τ^(a + k + 1) / (a + k + 1) for k in 0:Int(b)) :
           sum(binomial(Int(a), k) * (-1)^k * (1 - (1 - τ)^(b + k + 1)) / (b + k + 1) for k in 0:Int(a))
    B = P(1.0)                                                    # beta function B(a+1, b+1)
    s = P(τ) / B                                                  # regularized incomplete beta I_τ(a+1, b+1)
    x = x0 + (xf - x0) * s
    ẋ = (xf - x0) / tf * τ^a * (1 - τ)^b / B
    return x, ẋ
end

# Desired position and velocity also determine the muscle equilibrium.
wrist_target(t, p) = minjerk_asym(p.θ0, p.θf, t, p.Tr; a=2.5, b=9)
