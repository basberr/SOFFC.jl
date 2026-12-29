# Observe the delayed shoulder and elbow angles.
function outputs(x, t, p)
    (; η) = p
    zq₁, zq₂ = x[end-1:end]

    g = [zq₁, zq₂]

    # Independent observation noise with the same amplitude at both joints.
    H = diagm([η, η])

    return g, H
end
