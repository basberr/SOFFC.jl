#############################################
###         Dynamics functions            ###
#############################################

function dynamics(x, u, t, par)
    # dx = f(x,u,t)dt + G(x,u,t)dW

    nx, nw = length(x), 8
    (; σₐ, σₘ, ρ, γ, ω1, ω2) = par # unpack tuple

    # Internal saturation of u 
    ũ = sat.(u)

    q₁, q₂, q̇₁, q̇₂, a₁, a₂, a₃, a₄, a₅, a₆, e₁, e₂, e₃, e₄, e₅, e₆, zq₁, zq₂ = x # arm's state

    u₁, u₂, u₃, u₄, u₅, u₆ = ũ

    q̈ = rigidbodydynamics(x, ũ, t, par)

    q̈₁, q̈₂ = q̈

    # Drift
    f = zeros(typeof(t), nx)
    f[1] = q̇₁
    f[2] = q̇₂
    f[3] = q̈₁
    f[4] = q̈₂

    f[5] = (e₁ - a₁) / γ
    f[6] = (e₂ - a₂) / γ
    f[7] = (e₃ - a₃) / γ
    f[8] = (e₄ - a₄) / γ
    f[9] = (e₅ - a₅) / γ
    f[10] = (e₆ - a₆) / γ

    f[11] = (u₁ - e₁) / γ
    f[12] = (u₂ - e₂) / γ
    f[13] = (u₃ - e₃) / γ
    f[14] = (u₄ - e₄) / γ
    f[15] = (u₅ - e₅) / γ
    f[16] = (u₆ - e₆) / γ

    f[17] = (q₁ - zq₁) / ρ
    f[18] = (q₂ - zq₂) / ρ

    # Diffusion
    G = zeros(typeof(t), nx, nw)
    for k = 11:16
        G[k, k-10] = σₐ + σₘ * ũ[k-10] # additive noise
    end
    G[17, 7] = ω1 # additional noise on the observed delayed position
    G[18, 8] = ω2 # additional noise on the observed delayed position


    return f, G
end


#---------------------------------------------
# Helper functions 
#---------------------------------------------
function muscleforce(s, u, par)

    (; k0, k, b0, b, r1, r2, r3, r4, r5, r6, a1, a2, a3, a4, a5, a6, a7, a8,
        lml01, lml02, lml03, lml04, lml05, lml06) = par

    # Moment arm matrix
    A = [a1 a2 0 0 a5 a6;
        0 0 a3 a4 a7 a8]'

    lml0 = [lml01, lml02, lml03, lml04, lml05, lml06]

    nu = size(u)

    # Extract joint variables
    q₁, q₂, q̇₁, q̇₂, a₁, a₂, a₃, a₄, a₅, a₆, e₁, e₂, e₃, e₄, e₅, e₆, zq₁, zq₂ = s

    a = vcat(a₁, a₂, a₃, a₄, a₅, a₆)
    q = [q₁, q₂]
    q̇ = [q̇₁, q̇₂]

    Ku = (k0 * ones(nu) + diagm(k * ones(nu)) * a)
    Bu = (b0 * ones(nu) + diagm(b * ones(nu)) * a)

    lru = diagm([r1, r2, r3, r4, r5, r6]) * a

    l = -A * q
    l̇ = -A * q̇

    fₘ = Ku .* (lru - lml0 - l) - Bu .* l̇

    return fₘ

end

function muscletorque(s, u, par)

    (; a1, a2, a3, a4, a5, a6, a7, a8) = par

    # Moment arm matrix
    A = [a1 a2 0 0 a5 a6;
        0 0 a3 a4 a7 a8]'

    fₘ = muscleforce(s, u, par)

    # Muscle torques
    τₘ = -A' * fₘ

    return τₘ

end

function coriolistorque(s, par)

    (; m₁, m₂, lg₁, lg₂, l₁, l₂) = par

    q₁, q₂, q̇₁, q̇₂, a₁, a₂, a₃, a₄, a₅, a₆, e₁, e₂, e₃, e₄, e₅, e₆, zq₁, zq₂ = s

    τc = m₂ * l₁ * lg₂ * sin(q₂) * [-2*q̇₂ -q̇₂; q̇₁ 0] * [q̇₁, q̇₂]

    return τc

end

function externaltorque(s, t, par)

    q₁, q₂, q̇₁, q̇₂, a₁, a₂, a₃, a₄, a₅, a₆, zq₁, zq₂ = s

    (; l₁, l₂, Apert) = par

    # divergent force field? 
    mx = l₁ * cos(q₁) + l₂ * cos(q₁ + q₂)
    Fₑ = Apert * [mx, 0.0]

    # Jacobian of fwd kinematics
    J = [-l₂*sin(q₁ + q₂)-l₁*sin(q₁) -l₂*sin(q₁ + q₂);
        l₂*cos(q₁ + q₂)+l₁*cos(q₁) l₂*cos(q₁ + q₂)]

    # Torque created by the external force field
    τₑ = J' * Fₑ

    return τₑ

end

function massmatrix(q, par)

    (; m₁, m₂, lg₁, lg₂, I₁, I₂, l₁, l₂) = par

    q₁, q₂ = q

    M = [I₁+I₂+l₁^2*m₂+2l₁*lg₂*m₂*cos(q₂) I₂+l₁*lg₂*m₂*cos(q₂);
        I₂+l₁*lg₂*m₂*cos(q₂) I₂]

    return M

end

function rigidbodydynamics(s, u, t, par)

    q₁, q₂, q̇₁, q̇₂, a₁, a₂, a₃, a₄, a₅, a₆, e₁, e₂, e₃, e₄, e₅, e₆, zq₁, zq₂ = s # arm's state

    q = [q₁, q₂]

    τₘ = muscletorque(s, u, par)

    # Inverse of mass matrix
    #M = massmatrix(q, par)
    M⁻¹ = inv(massmatrix(q, par))

    # Coriolis/centripetal torque
    τc = coriolistorque(s, par)

    # External torque
    τe = externaltorque(s, t, par)

    # 2-dof arm's dynamics
    q̈ = M⁻¹ * (τₘ + τe - τc) #M \ (τₘ + τe - τc) 

    return q̈

end

function fwd_kin(q, par)

    q₁, q₂ = q
    (; l₁, l₂) = par

    return [l₁ * cos(q₁) + l₂ * cos(q₁ + q₂), l₁ * sin(q₁) + l₂ * sin(q₁ + q₂)]
end

function inv_kin(c, par)

    x, y = c
    (; l₁, l₂) = par

    r = sqrt(x^2 + y^2)

    alpha = acos((l₁^2 + l₂^2 - r^2) / (2 * l₁ * l₂))
    beta = acos((r^2 + l₁^2 - l₂^2) / (2 * l₁ * r))
    q₁ = atan(y, x) - beta
    q₂ = pi - alpha

    return [q₁, q₂]

end

function get_acc(q, q̇, q̈, par)

    (; l₁, l₂) = par
    q₁, q₂ = q
    q̇₁, q̇₂ = q̇
    q̈₁, q̈₂ = q̈

    mxddot = -l₁ * (q̈₁ * sin(q₁) + q̇₁^2 * cos(q₁)) - l₂ * ((q̈₁ + q̈₂) * sin(q₁ + q₂) + (q̇₁ + q̇₂)^2 * cos(q₁ + q₂))
    myddot = l₁ * (q̈₁ * cos(q₁) - q̇₁^2 * sin(q₁)) + l₂ * ((q̈₁ + q̈₂) * cos(q₁ + q₂) - (q̇₁ + q̇₂)^2 * sin(q₁ + q₂))

    return [mxddot, myddot]
end

function sat(u; umin=0.0, umax=1.0, ϵ=0.01)

    fabs(x) = √(x^2 + ϵ^2)

    return (umin + umax) / 2 + (fabs(u - umin) - fabs(u - umax)) / 2
    #return u # better convergence without the saturation

end

#------- Misc functions ------#
# Cartesian start and goal (m) shared by the boundary conditions and tracking cost.
arm_endpoints() = ((0.0, 0.30), (0.0, 0.55))

function minjerk1(x0, xf, t, tf)

    x = x0 + (x0 - xf) * (15 * (t / tf)^4 - 6 * (t / tf)^5 - 10 * (t / tf)^3)
    ẋ = (x0 - xf) * (60 * t^3 / tf^4 - 30 * t^4 / tf^5 - 30 * t^2 / tf^3)
    #ẍ = (x0 - xf) * (180 * t^2 / tf^4 - 120 * t^3 / tf^5 - 60 * t / tf^3)

    return x, ẋ #, ẍ

end

function minjerk2(x0, xf, t, tf; l₁=nothing, l₂=nothing)

    x1f, x2f = xf
    x10, x20 = x0

    x1, x1dot = minjerk1(x10, x1f, t, tf)
    x2, x2dot = minjerk1(x20, x2f, t, tf)

    if isnothing(l₁) # angular jerk

        return vcat(x1, x2, x1dot, x2dot)

    else # cartesian jerk

        par = (; l₁=l₁, l₂=l₂)
        q₁, q₂ = inv_kin([x1, x2], par)

        detJ = (l₁ * cos(q₁) + l₂ * cos(q₁ + q₂)) * l₂ * sin(q₁ + q₂) + (-l₁ * sin(q₁) - l₂ * sin(q₁ + q₂)) * l₂ * cos(q₁ + q₂)

        J⁻¹ = [l₂*cos(q₁ + q₂) l₂*sin(q₁ + q₂);
            -l₁*cos(q₁)-l₂*cos(q₁ + q₂) -l₁*sin(q₁)-l₂*sin(q₁ + q₂)] ./ detJ

        q̇₁, q̇₂ = J⁻¹ * [x1dot, x2dot]

        return vcat(q₁, q₂, q̇₁, q̇₂)

    end

end

function compute_handtraj(xrun, l₁, l₂)

    N = size(xrun, 2)

    xhand = zeros(2, N)
    vhand = zeros(2, N)

    for j = 1:N

        q₁ = xrun[1, j]
        q₂ = xrun[2, j]
        q̇₁ = xrun[3, j]
        q̇₂ = xrun[4, j]
        xhand[1, j] = l₁ * cos(q₁) + l₂ * cos(q₁ + q₂)
        xhand[2, j] = l₁ * sin(q₁) + l₂ * sin(q₁ + q₂)
        vhand[1, j] = -l₁ * q̇₁ * sin(q₁) - l₂ * (q̇₁ + q̇₂) * sin(q₁ + q₂)
        vhand[2, j] = l₁ * q̇₁ * cos(q₁) + l₂ * (q̇₁ + q̇₂) * cos(q₁ + q₂)

    end

    return xhand, vhand

end

function find_a0(q0, q̇0, dim, par)

    (; nu, nξ, nx) = dim

    function my_obj(a)
        return sum(a .^ 2)
    end

    function my_con(a)
        x = vcat(q0, q̇0, a..., zeros(nξ), zeros(nx))
        tau0 = muscletorque(x, zeros(nu), par)
        return tau0
    end

    model = JuMP.Model(Ipopt.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_attribute(model, "sb", "yes")
    JuMP.set_attribute(model, "bound_relax_factor", 0.0)
    JuMP.@variable(model, 0.0 ≤ a[1:nu] ≤ 1.0)
    JuMP.@objective(model, Min, my_obj(a))
    JuMP.@constraint(model, my_con(a) .== 0.0)
    JuMP.optimize!(model)
    JuMP.assert_is_solved_and_feasible(model)

    aopt = JuMP.value.(a)

    return aopt

end
