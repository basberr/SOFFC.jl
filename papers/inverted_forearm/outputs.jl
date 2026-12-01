
function outputs(s, t, ξ; ocp)

    (; dim, par, set) = ocp
    (; ns, ny, nn) = dim
    (; η1, η2, δ) = par

    # y = g(x) + H(x)*η
    g = zeros(typeof(t), ny)
    g .= 1.0s[end-1:end] # observe delayed pos 

    # observation noise matrix (covariance is H*H')
    H = zeros(typeof(t), ny, nn)
    H[1, 1] = η1 / sqrt(δ)
    H[2, 2] = η2 / sqrt(δ)

    return g, H

end
