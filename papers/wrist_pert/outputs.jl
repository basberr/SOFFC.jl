
function outputs(s, t, ξ; ocp)

    (; par, dim) = ocp
    (; ny, nn) = dim
    (; η1, η2, η3) = par

    # y = g(x) + H(x)*η
    g = zeros(typeof(t), ny)
    g .= 1.0s[[7, 8, 9]] # delayed position (prop, vis) and delayed proprioceptive velocity

    # observation noise matrix (covariance is H*H')
    H = zeros(typeof(t), ny, nn)
    H[1, 1] = 1.0η1 # proprioception
    H[2, 2] = 1.0η2 # vision
    H[3, 3] = 1.0η3 # proprioceptive velocity

    return g, H

end
