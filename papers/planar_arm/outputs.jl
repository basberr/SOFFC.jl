function outputs(s, t, ξ; ocp)

    (; par, dim, set) = ocp
    (; ny, nn) = dim
    (; η) = par

    # y = g(x) + H(x)*η
    g = zeros(typeof(t), ny) 
    g[1:ny] .= s[end-ny+1:end] # observe position only

    # observation noise matrix (covariance is H*H')
    H = zeros(typeof(t), ny, nn) 
    H[1,1] = 1.0 
    H[2,2] = 1.0 
    H *= η
    
    return g, H

end


