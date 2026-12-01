function build_settings(dim, par)

    (; N, nx, nu, nξ, nc, nu, ns) = dim

    (; θ0, θf, T, Tr) = par

    #--- Settings 
    # ξ = 1 if pushed (probability α), 0 otherwise (see externaltorque)
    μ = (p) -> [0.0] # the planned mean is the unperturbed movement
    Σ = (p) -> [p.α - p.α^2;;] # variance of ξ

    # Bounds on u
    umin = 0.0 * ones(nu)
    umax = 1.0 * ones(nu)

    # Bounds on states: s = [θ, θ̇, a₁, a₂, e₁, e₂, zθ_prop, zθ_vis, zθ̇_prop]
    θlo, θhi = θ0 - deg2rad(15), θf + deg2rad(15) # angle bounds relative to the start and end positions
    smin = [θlo, -10, 0, 0, 0, 0, θlo, θlo, -10]
    smax = [θhi, 10, 1.0, 1.0, 1.0, 1.0, θhi, θhi, 10]

    # Initial & final states
    a₁0, a₂0 = 0.05, 0.05 # initial activations...
    s0 = [θ0, 0.0, a₁0, a₂0, a₁0, a₂0, θ0, θ0, 0.0] # mean
    P0 = 1e-8 * eye(ns) # covariance on real state

    # Reference trajectory (θ, θ̇): asymmetric minjerk-like velocity ∝ τ^2.5 (1 - τ)⁹ similar to experimental data
    ref = (t, _) -> [minjerk_asym(θ0, θf, tnum(t), Tr; a=2.5, b=9)..., 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # Cost functions
    r = 1.0 # global cost rescaling
    R = diagm(ones(nu))
    Q = 500.0 * diagm([1.0, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    Qf = 10000.0 * diagm([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Filename params
    symb = (:α, :ρ_prop, :ρ_vis, :tpert, :Apert)

    return Settings(dim; umin=umin, umax=umax,
        smin=smin, smax=smax,
        s0=s0, P0=P0, μ=μ, Σ=Σ, ref=ref,
        Q=Q, Qf=Qf, R=R, r=r, symb=symb)

end

#---- Reference xᵣ: asymmetric minimum jerk (settings.jl) ----#
# the NLP passes the time as a JuMP expression of the parameter T, which the reference cannot compare: it is
# evaluated first (T is fixed)
tnum(t) = t isa DiscreteTimeSOFFC.JuMP.AbstractJuMPScalar ? DiscreteTimeSOFFC.JuMP.value(DiscreteTimeSOFFC.JuMP.parameter_value, t) : t
