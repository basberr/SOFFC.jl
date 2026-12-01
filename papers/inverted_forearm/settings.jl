function build_settings(dim, par)

    (; nx, nu, nu, ns) = dim

    (; umin, umax) = par

    # Bounds on u
    umin = repeat([umin], nu)
    umax = repeat([umax], nu)

    # Bounds on states
    smin = [deg2rad(-15), -10, deg2rad(-15), deg2rad(-15)]
    smax = [deg2rad(15), 10, deg2rad(15), deg2rad(15)]

    # Initial & final states
    s0 = zeros(ns) # mean initial state
    P0 = 1e-6 * diagm(ones(nx)) # initial covariance

    # Cost functions 
    R = diagm(ones(nu))
    Q = 10 * diagm([1, 0.1, 0.0, 0.0])
    Qf = zeros(nx, nx)

    # Filename params
    symb = (:η1, :ρ1, :η2, :ρ2, :δ, :T)

    return Settings(dim; umin=umin, umax=umax,
        smin=smin, smax=smax,
        s0=s0, P0=P0,
        Q=Q, Qf=Qf, R=R, symb=symb)

end
