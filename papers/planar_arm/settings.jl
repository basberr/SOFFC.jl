function build_settings(dim, par)

    (; nx, nu) = dim
    (; l₁, l₂) = par

    # Bounds on u
    u_min = zeros(nu)
    u_max = ones(nu)

    # Bounds on states
    x_min = [-π, 0, -10, -10, zeros(2nu)..., -π, 0]
    x_max = [π, π, 10, 10, ones(2nu)..., π, π]

    nq = 2 # number of degrees of freedom of the arm

    # Initial & final states 
    cart0, cartf = arm_endpoints()
    q0 = inv_kin(cart0, (; l₁, l₂))
    q̇0 = zeros(nq)
    a0 = find_a0(q0, q̇0, dim, par)
    x0 = vcat(q0, q̇0, a0, a0, q0)
    P0 = 1e-6 * eye(nx)

    qf = inv_kin(cartf, (; l₁, l₂))
    q̇f = zeros(nq)
    xf = vcat(qf, q̇f, fill(NaN, 2nu), fill(NaN, nq))

    # Filename params
    symb = (:ρ, :η, :σₐ, :σₘ, :Apert, :T)

    return (; u_min, u_max, x_min, x_max, x0, P0, xf, symb)
end
