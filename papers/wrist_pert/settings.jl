function build_settings(dim, par)
    (; nu, nx, nξ) = dim
    ns = nx - nξ

    (; θ0, θf) = par

    # Bounds on u
    u_min = zeros(nu)
    u_max = ones(nu)

    # Bounds on states: s = [θ, θ̇, a₁, a₂, e₁, e₂, zθ_prop, zθ_vis, zθ̇_prop]
    θlo, θhi = θ0 - deg2rad(15), θf + deg2rad(15) # angle bounds relative to the start and end positions
    x_min = [θlo, -10, 0, 0, 0, 0, θlo, θlo, -10, -Inf]
    x_max = [θhi, 10, 1.0, 1.0, 1.0, 1.0, θhi, θhi, 10, Inf]

    # Initial & final states
    a₁0, a₂0 = 0.05, 0.05 # initial activations...
    x0 = [θ0, 0.0, a₁0, a₂0, a₁0, a₂0, θ0, θ0, 0.0, 0.0] # mean
    # The last state is the push indicator. Plan around the unperturbed movement.
    P0 = p -> diagm([fill(1e-8, ns); p.α * (1 - p.α)])

    # Filename params
    symb = (:α, :ρ_prop, :ρ_vis, :tpert, :Apert)

    return (; u_min, u_max, x_min, x_max, x0, P0, symb)
end
