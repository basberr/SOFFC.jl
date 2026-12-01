function build_settings(dim, par)

    (; ns, nu) = dim
    (; l₁, l₂) = par

    # Bounds on u
    umin = 0.0 * ones(nu)
    umax = 1.0 * ones(nu)

    # Bounds on states
    smin = [-π, 0, -10, -10, zeros(2nu)..., -π, 0]
    smax = [π, π, 10, 10, ones(2nu)..., π, π]

    nq = 2 # number of degrees of freedom of the arm

    # Initial & final states 
    cart0 = [0.0, 0.30]
    q0 = inv_kin(cart0, (; l₁=l₁, l₂=l₂))
    q̇0 = zeros(nq)
    a0 = find_a0(q0, q̇0, dim, par)
    s0 = vcat(q0, q̇0, a0, a0, q0)
    P0 = 1e-6 * diagm(ones(ns))

    cartf = [0.0, 0.55]
    qf = inv_kin(cartf, (; l₁=l₁, l₂=l₂))
    q̇f = zeros(nq)
    sf = vcat(qf, q̇f, fill(NaN, 2nu), fill(NaN, nq))

    # Reference trajectory 
    ref = (t, tf) -> [minjerk2(cart0, cartf, t, tf; l₁=par.l₁, l₂=par.l₂)..., zeros(2nu)..., zeros(nq)...]

    # Define those matrices if quadratic cost 
    R = diagm(ones(nu))
    Q = diagm([1e4, 1e4, 1e2, 1e2, ones(nu)..., zeros(nu)..., zeros(nq)...])
    Qf = diagm([1e4, 1e4, 1e2, 1e2, zeros(nu)..., zeros(nu)..., zeros(nq)...])

    # Filename params
    symb = (:ρ, :η, :σₐ, :σₘ, :Apert, :T)

    return Settings(dim; umin=umin, umax=umax,
        smin=smin, smax=smax, s0=s0, P0=P0, sf=sf,
        ref=ref, Q=Q, Qf=Qf, R=R, symb=symb)

end
