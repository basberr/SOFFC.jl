"""
    _closed_loop_domain(engine) -> (v -> Bool) or nothing

The domain of `formulation=:covariance`.  Stage b's Σ row is the Lyapunov equation
`G Σ + Σ G' = Σ_b + h P C'WC P` with `G = I/2 - h(A - B L)` (the NLP's gain variables
hold -L).  Σ is positive
semidefinite when every eigenvalue of `G` has a positive real part.  Outside that
region the row still has a solution, an indefinite Σ, and the objective is
unbounded below.  The test reads `G` from the Σ rows' own Jacobian block, where
the scaling appears as the similarity `D⁻¹ G D`.  The objective MadNLP sees is `Inf`
outside the domain, so its filter rejects such a trial point and the line search
backs off.  Device evaluation uses a batched matrix sign test
and reduces one Boolean per stage. The CPU uses LAPACK eigenvalues.

With `noise_order = 1` the P rows read Σ (and W reads P + Σ): an indefinite Σ or P at
an infeasible iterate makes the multiplicative noise negative, the cost lower and
`E[HH']` singular, and the IPM runs off into that region.  Feasible points have them
PSD, so the domain there also asks every stage's P and P + Σ (the state covariance) to
be PSD within max(1e-8, 8eps(T)) times their trace. Σ alone is near rank-deficient in the early
stages (h P C'WC P, rank ny), so the optimum sits on that boundary and a test on it
would reject most Newton steps.
"""
function _closed_loop_domain(e::Engine)
    c, nx, M = e.code, e.nx, e.M
    I, J = Int[], Int[]
    jac_structure!(I, J, e)
    q = zeros(Int, nx, nx)                    # vech position of (i, k)
    for (n, (r, cc)) in enumerate((r, cc) for cc in 1:nx for r in cc:nx)
        q[r, cc] = q[cc, r] = n
    end
    oSr = nx + (e.hasP ? e.npx : 0)
    # G[i, k] is the entry of row (i, k) in column (k, k), halved on the diagonal
    want = Dict{Tuple{Int,Int},Tuple{Int,Int,Int}}()
    for b in 1:M, k in 1:nx, i in 1:nx
        want[((b - 1) * e.nrow + oSr + q[i, k], (b - 1) * e.nnode + c.oS + q[k, k])] = (i, k, b)
    end
    ent = [Tuple{Int,Int,Int}[] for _ in 1:M]
    for n in eachindex(I)
        hit = get(want, (I[n], J[n]), nothing)
        hit === nothing || push!(ent[hit[3]], (n, hit[1], hit[2]))
    end
    isnothing(e.backend) || return _device_domain(e,ent)
    T = _eltype(e)
    vals = zeros(T, e.nnzj)
    G = zeros(nx, nx)
    psd = _noise1(e.prob)
    np = e.npx
    buf = zeros(np)
    buf2 = zeros(np)
    function psd_ok(X)
        all(isfinite, X) || return false
        eigmin(Symmetric(X)) >= -_psd_shift(T,tr(X))
    end
    function inside(v)
        if psd
            sP, sS = scales_P(e), scales_S(e)     # read each time: set_scales! may move them
            for b in 1:M
                o = (b - 1) * e.nnode
                @inbounds for k in 1:np
                    buf[k] = sP[k] * v[o+c.oP+k]
                    buf2[k] = sS[k] * v[o+c.oS+k]
                end
                Pb = unpack_P(buf, nx)
                (psd_ok(Pb) && psd_ok(Pb + unpack_P(buf2, nx))) || return false
            end
        end
        jacobian!(vals, v, e)
        for b in 1:M
            fill!(G, 0.0)
            for (n, i, k) in ent[b]
                G[i, k] += i == k ? vals[n] / 2 : vals[n]
            end
            all(isfinite, G) || return false
            minimum(real, eigvals!(G)) > 0 || return false
        end
        true
    end
    inside
end
