using Test
using LinearAlgebra
using Random, Statistics
using ContinuousTimeSOFFC
import JuMP

# Alias for brevity — avoids polluting Main with internal symbols
const CT = ContinuousTimeSOFFC

@testset "Diagonal feedback weights with symbolic parameters" begin
    dim = Dimensions(N=5, ns=1, nu=11, nw=1, ny=1)
    dyn(s, u, t, ξ, xr; ocp) = ([sum(u)], [0.2;;])
    cost(s, u, t, ξ, xr; ocp) = (ocp.par.rho * sum(abs2, u), s[1]^2)
    out(s, t, ξ; ocp) = (copy(s), [ocp.par.eta;;])
    settings = Settings(dim; T=1.0, symb=(:rho, :eta))
    ocp = Ocp(dim, (rho=2.0, eta=0.5), settings)
    fun = build_funcs(dyn, cost, out, ocp)
    @test fun.i_nnzinvR == [CartesianIndex(i, i) for i in 1:11]
    for (rho, eta) in ((2.0, 0.5), (4.0, 0.25))
        p = CT.get_par_array(Ocp(dim, (; rho, eta), settings).par)
        @test fun.invR_fun([0.0], zeros(11), 0.0, [0.0], p) ≈ fill(inv(rho), 11)
        @test fun.invHH_fun([0.0], 0.0, p) ≈ [inv(eta^2)]
    end
end

@testset "Deferred SOFFC setup with a restricted mass matrix" begin
    dim = Dimensions(N=5, ns=1, nu=1, nw=1, ny=1)
    dyn(s, u, t, ξ, xr; ocp) = ([u[1]], [0.2;;], [s[1] - 1e-6;;])
    cost(s, u, t, ξ, xr; ocp) = (s[1]^2 + u[1]^2, s[1]^2)
    out(s, t, ξ; ocp) = (copy(s), [1.0;;])
    ocp = Ocp(dim, (;), Settings(dim; T=1.0, s0=[2.0], smin=[1.0]))
    @test build_soffc(ocp, build_funcs(dyn, cost, out, ocp)).lqg === nothing
end

# ============================================================
#  Helpers
# ============================================================

"""Return a random n×n symmetric positive-definite matrix."""
function rand_spd(n::Int; scale=1.0)
    A = randn(n, n)
    return Symmetric(A * A' + scale * I)
end

"""Return a random lower-triangular matrix with positive diagonal."""
function rand_ltri(n::Int)
    L = LowerTriangular(randn(n, n))
    for i in 1:n; L[i,i] = abs(L[i,i]) + 0.1; end
    return Matrix(L)
end


# ============================================================
#  1. Dimension helpers
# ============================================================

@testset "get_dims" begin
    nx, nc = CT.get_dims(3, 2)
    @test nx == 5
    @test nc == 5 * 6 ÷ 2          # 15

    nx2, nc2 = CT.get_dims(0, 4)
    @test nx2 == 4
    @test nc2 == 10
end


# ============================================================
#  2. vech / unvech roundtrip
# ============================================================

@testset "vech / unvech" begin
    for n in [1, 2, 3, 5]
        L = LowerTriangular(rand(n, n))
        c = vech(Matrix(L))
        @test length(c) == n * (n + 1) ÷ 2
        L2 = unvech(c)
        @test L2 ≈ Matrix(L)

        # unvech ∘ vech is identity on lower-triangular matrices
        @test vech(L2) ≈ c
    end

    # Known 2×2 case
    M = [1.0 0.0; 2.0 3.0]
    @test vech(M) ≈ [1.0, 2.0, 3.0]
    @test unvech([1.0, 2.0, 3.0]) ≈ M
end


# ============================================================
#  3. vech2symm
# ============================================================

@testset "vech2symm" begin
    for n in [2, 3, 4]
        P = rand_spd(n)
        # vech of lower triangle of P
        L = Matrix(LowerTriangular(P))
        c = vech(L)
        S = CT.vech2symm(c)
        # Result must be symmetric
        @test issymmetric(Matrix(S))
        # Lower-triangle entries must match
        @test S[1, 1] ≈ L[1, 1]
        @test S[2, 1] ≈ L[2, 1]
        @test S[1, 2] ≈ L[2, 1]   # symmetry
    end
end


# ============================================================
#  4. idiag
# ============================================================

@testset "idiag" begin
    for n in [1, 2, 3, 4, 5]
        idx = idiag(n)
        nc  = n * (n + 1) ÷ 2
        @test length(idx) == n
        @test minimum(idx) >= 1
        @test maximum(idx) <= nc

        # Check that the diagonal entries of a known matrix are recovered
        L  = LowerTriangular(diagm(Float64.(1:n)))
        c  = vech(Matrix(L))
        @test c[idx] ≈ Float64.(1:n)
    end
end


# ============================================================
#  5. eye
# ============================================================

@testset "eye" begin
    @test eye(3) ≈ I(3)
    @test eye(Float32, 4) ≈ Matrix{Float32}(I, 4, 4)
    @test eltype(eye(Float32, 3)) == Float32
end


# ============================================================
#  6. make_psd
# ============================================================

@testset "make_psd" begin
    A = [1.0 2.0; 2.0 -5.0]     # indefinite
    P = CT.make_psd(A)
    @test issymmetric(Matrix(P))
    @test minimum(eigvals(Matrix(P))) >= 0.0

    B = rand_spd(4)
    @test CT.make_psd(B) ≈ B  atol=1e-10
end


# ============================================================
#  7. Covariance helpers: _psd_min, check_psd,
#      psd_to_chol / chol_to_psd roundtrip, mat_to_vech
# ============================================================

@testset "_psd_min" begin
    nx, nc = CT.get_dims(2, 1)   # nx=3, nc=6
    cmin = fill(-Inf, nc)
    cmin[idiag(nx)[2]] = 0.5     # a variance bound set by the user is kept
    lb = CT._psd_min(cmin, 1e-6, nx)
    @test lb[idiag(nx)] == [1e-6, 0.5, 1e-6]
    @test all(lb[setdiff(1:nc, idiag(nx))] .== -Inf) && cmin[idiag(nx)[1]] == -Inf
end

@testset "check_psd" begin
    for n in [2, 3]
        P    = rand_spd(n)
        col  = vech(Matrix(P))
        psol = hcat(col, col)
        @test CT.check_psd(psol)
    end

    # Not PSD — warning is expected
    bad = vech([-1.0 0.0; 0.0 -1.0])
    @test_logs (:warn,) !CT.check_psd(reshape(bad, :, 1))
end

@testset "psd_to_chol / chol_to_psd roundtrip" begin
    n  = 3
    nc = n*(n+1)÷2
    N  = 5
    Ps  = [rand_spd(n; scale=0.5) for _ in 1:N]
    mat = CT.mat_to_vech(Ps)              # drop nc
    @test size(mat) == (nc, N)

    ϵmin     = 1e-6
    chol_mat = CT.psd_to_chol(mat, ϵmin) # drop nc
    @test size(chol_mat) == (nc, N)

    psd_mat  = CT.chol_to_psd(chol_mat)  # drop nc
    @test psd_mat ≈ mat  atol=1e-8
end




# ============================================================
#  9. Collocation point generators
# ============================================================

@testset "get_collocation_points" begin
    for N in [2, 3, 5]
        τ_gl, w_gl = CT.get_collocation_points(N; type=:gausslegendre)
        @test length(τ_gl) == N
        @test length(w_gl) == N
        @test sum(w_gl) ≈ 2.0  atol=1e-12   # weights sum to 2 on [-1,1]
        @test all(-1.0 .< τ_gl .< 1.0)

        τ_gr, w_gr = CT.get_collocation_points(N; type=:gaussradau)
        @test length(τ_gr) == N
        @test sum(w_gr) ≈ 2.0  atol=1e-12
        @test τ_gr[end] ≈ 1.0  atol=1e-12   # Radau includes right endpoint
    end

    @test_throws ArgumentError CT.get_collocation_points(3; type=:unknown)
end

@testset "get_differentiation_matrix" begin
    for N in [2, 3, 4]
        τ, _ = CT.get_collocation_points(N; type=:gausslegendre)
        D    = CT.get_differentiation_matrix(τ)
        @test size(D) == (N, N+1)

        # Row sums must vanish (differentiation of constants = 0)
        @test all(abs.(sum(D, dims=2)) .< 1e-10)

        # Differentiating f(τ) = τ (linear) must give slope 1 everywhere
        pts     = vcat(-1.0, τ)
        f_prime = D * pts
        @test f_prime ≈ ones(N)  atol=1e-10
    end
end


# ============================================================
#  10. Time mapping
# ============================================================

@testset "time2tau / tau2time roundtrip" begin
    t0, tf = 0.3, 2.7
    for t in range(t0, tf; length=11)
        τ  = CT.time2tau(t, t0, tf)
        t2 = CT.tau2time(τ, t0, tf)
        @test t2 ≈ t  atol=1e-12
        @test -1.0 <= τ <= 1.0
    end
    @test CT.time2tau(t0, t0, tf) ≈ -1.0
    @test CT.time2tau(tf, t0, tf) ≈  1.0
    @test CT.timescale(t0, tf) ≈ (tf - t0) / 2.0
end


# ============================================================
#  11. integrate_cost (Euler, trapz, Gauss)
# ============================================================

@testset "integrate_cost" begin
    # Integrate f(t) = t² from 0 to 1 → exact = 1/3
    N     = 100
    ts    = range(0.0, 1.0; length=N) |> collect
    integ = ts .^ 2

    euler_val    = CT.integrate_cost(integ, ts, :euler)
    trapz_val    = CT.integrate_cost(integ, ts, :trapz)
    implicit_val = CT.integrate_cost(integ, ts, :euler_implicit)

    @test abs(trapz_val - 1/3) < 1e-4     # O(dt²) accurate
    @test euler_val    < 1/3              # Euler under-integrates t²
    @test implicit_val > 1/3             # implicit over-integrates t²
end

@testset "gauss_integrate_cost – exact polynomial" begin
    # Gauss-Legendre with Nnodes nodes is exact for polynomials of degree ≤ 2*Nnodes-1.
    # Test: integrate t^3 from 0 to 1 → exact = 1/4.
    Nnodes = 3; Nmeshes = 4
    colloc = OrthogonalCollocation(Nnodes, Nmeshes; type=:gausslegendre)
    T = 1.0
    _, tv = CT.collocation_times(colloc, T)
    integ = tv .^ 3
    val   = CT.gauss_integrate_cost(integ, [0.0, T], colloc)
    @test abs(val - 0.25) < 1e-12
end


# ============================================================
#  12. prune_colloc_array
# ============================================================

@testset "prune_colloc_array" begin
    Nnodes = 2; Nmeshes = 3
    colloc = OrthogonalCollocation(Nnodes, Nmeshes; type=:gausslegendre)
    N = colloc.N
    v = collect(1.0:N)

    get_start = k -> colloc.get_range(k)[1]   # first index of mesh k

    pruned = CT.prune_colloc_array(v, get_start, Nmeshes)
    @test length(pruned) == N - Nmeshes

    M        = repeat(v', 2, 1)
    pruned_M = CT.prune_colloc_array(M, get_start, Nmeshes)
    @test size(pruned_M, 2) == N - Nmeshes
end


# ============================================================
#  13. Interpolation utilities
# ============================================================

@testset "create_interp / get_interp" begin
    t_data = collect(0.0:0.1:1.0)
    nrows  = 3
    # Linear data: row i is f(t) = (i+1)*t
    x_mat  = Float64[(i+1) * t for i in 1:nrows, t in t_data]

    for tp in (:linear, :cubicspline)
        itps = CT.create_interp(t_data, x_mat; type=tp)
        @test length(itps) == nrows

        # Scalar query
        v = CT.get_interp(itps, 0.5)
        @test v ≈ [(i+1)*0.5 for i in 1:nrows]  atol=1e-6

        # Vector query
        ts = [0.25, 0.75]
        M  = CT.get_interp(itps, ts)
        @test size(M) == (nrows, 2)
        @test M[:, 1] ≈ [(i+1)*0.25 for i in 1:nrows]  atol=1e-6
        @test M[:, 2] ≈ [(i+1)*0.75 for i in 1:nrows]  atol=1e-6
    end

    @test_throws ArgumentError CT.create_interp(t_data, x_mat; type=:unknown)
end

@testset "interp (2-D and 3-D)" begin
    t  = collect(0.0:0.5:2.0)   # 5 points
    ti = collect(0.0:0.1:2.0)   # 21 points

    # 2-D: x[i,k] = i * t[k]
    x2d = Float64[i * t[k] for i in 1:3, k in 1:5]
    xi  = CT.interp(t, x2d, ti; type=:linear)
    @test size(xi) == (3, length(ti))
    @test xi[2, :] ≈ 2.0 .* ti  atol=1e-10

    # 3-D: shape (2, 2, 5), all slices equal to t[k]
    x3d = zeros(2, 2, 5)
    for k in 1:5; x3d[:, :, k] .= t[k]; end
    xi3 = CT.interp(t, x3d, ti; type=:linear)
    @test size(xi3) == (2, 2, length(ti))
    @test xi3[1, 1, :] ≈ ti  atol=1e-10
end


# ============================================================
#  14. OrthogonalCollocation struct
# ============================================================

@testset "OrthogonalCollocation struct" begin
    for (Nnodes, Nmeshes, tp) in [(2, 3, :gausslegendre),
                                   (3, 4, :gausslegendre),
                                   (2, 3, :gaussradau)]
        colloc = OrthogonalCollocation(Nnodes, Nmeshes; type=tp)

        @test colloc.Nnodes  == Nnodes
        @test colloc.Nmeshes == Nmeshes
        @test length(colloc.w) == Nnodes
        @test length(colloc.τ) == Nnodes

        # time_coeffs ∈ [0, 1]
        @test minimum(colloc.time_coeffs) >= -1e-12
        @test maximum(colloc.time_coeffs) <=  1.0 + 1e-12

        # collocation_times
        T = 2.5
        dt, tv = CT.collocation_times(colloc, T)
        @test dt ≈ T / Nmeshes
        @test tv ≈ T .* colloc.time_coeffs

        # get_col and get_range return consistent index ranges
        for k in 1:Nmeshes
            cols = colloc.get_col(k)
            rng  = colloc.get_range(k)
            @test length(cols) == Nnodes
            @test issubset(Set(cols), Set(rng))
        end
    end

    @test_throws ArgumentError OrthogonalCollocation(2, 3; type=:unknown)
end


# ============================================================
#  14b. Collocation differentiation matrices are consistent
# ============================================================

@testset "Collocation defect consistency" begin
    # Exactly-sampled smooth function: the collocation defect must vanish at the
    # scheme's order. Every variable (S included) is collocated on the forward grid.
    g(t)  = exp(-0.7t) * cos(1.3t) + 0.2t^2
    dg(t) = -0.7exp(-0.7t)*cos(1.3t) - 1.3exp(-0.7t)*sin(1.3t) + 0.4t

    # Max |defect| / ts over all meshes, i.e. error at the derivative level.
    function defect(Nnodes, Nmeshes, type, T)
        c = OrthogonalCollocation(Nnodes, Nmeshes; type=type)
        _, t = CT.collocation_times(c, T)
        ts   = 0.5 * T / Nmeshes
        V, V̇, D = g.(t), dg.(t), c.D
        maximum(abs(sum(D[j,i] * V[c.get_range(k)[i]] for i in 1:Nnodes+1) -
                    ts * V̇[c.get_col(k)[j]])
                for k in 1:Nmeshes, j in 1:Nnodes) / ts
    end

    T = 2.0
    for type in (:gausslegendre, :gaussradau, :gaussradau_backward), Nnodes in (2, 3)
        e_coarse = defect(Nnodes, 8,  type, T)
        e_fine   = defect(Nnodes, 32, type, T)
        # Refining 4x must gain at least ~Nnodes orders (allow slack for
        # pre-asymptotic behaviour).
        @test e_fine < e_coarse / 4.0^(Nnodes - 0.5)
        @test e_fine < 1e-2   # loose sanity bound (Nnodes=2 is only 2nd order)
    end
end


# ============================================================
#  14c. Gauss-Radau grids (:gaussradau / :gaussradau_backward)
# ============================================================

@testset "Gauss-Radau grids" begin
    for Nnodes in (1, 2, 3, 5)
        cf = OrthogonalCollocation(Nnodes, 4; type=:gaussradau)
        cb = OrthogonalCollocation(Nnodes, 4; type=:gaussradau_backward)

        # Both mesh node lists span the full interval, endpoints included.
        for c in (cf, cb)
            @test length(c.τ_disc) == Nnodes + 1
            @test c.τ_disc[1]   ≈ -1.0
            @test c.τ_disc[end] ≈  1.0
            @test length(c.colloc_pos) == Nnodes
        end
        # Right-inclusive vs left-inclusive collocation positions.
        @test cf.colloc_pos == 2:Nnodes+1
        @test cb.colloc_pos == 1:Nnodes
        # The two node sets are mirror images, hence so are the time grids.
        @test cb.τ_disc ≈ -reverse(cf.τ_disc)
        @test cb.time_coeffs ≈ reverse(1 .- cf.time_coeffs)
        @test cb.w ≈ reverse(cf.w)

        # D must differentiate exactly on its own node list, both directions.
        for c in (cf, cb)
            for d in 0:Nnodes
                v  = c.τ_disc .^ d
                dv = d == 0 ? zeros(Nnodes) : d .* (c.τ_disc[c.colloc_pos] .^ (d-1))
                @test c.D * v ≈ dv atol=1e-10
            end
        end
        # get_col must select exactly the collocation positions of each mesh.
        for c in (cf, cb), k in 1:c.Nmeshes
            @test collect(c.get_col(k)) == collect(c.get_range(k))[c.colloc_pos]
        end
    end

    # Nnodes = 1 reduces each orientation to a one-step Euler scheme:
    # D = [-0.5 0.5] with ts = dt/2 gives v2 - v1 = dt*f(v_colloc), so the
    # forward (right-inclusive) node gives backward Euler and vice versa.
    cf1 = OrthogonalCollocation(1, 4; type=:gaussradau)
    cb1 = OrthogonalCollocation(1, 4; type=:gaussradau_backward)
    @test cf1.D ≈ [-0.5 0.5] && cf1.colloc_pos == 2:2   # implicit (backward) Euler
    @test cb1.D ≈ [-0.5 0.5] && cb1.colloc_pos == 1:1   # explicit (forward)  Euler

    # Gauss-Legendre is symmetric, so it has a single grid and stays :forward.
    for Nnodes in (2, 3, 5)
        a = OrthogonalCollocation(Nnodes, 4; type=:gausslegendre)
        b = OrthogonalCollocation(Nnodes, 4; type=:gausslegendre)
        @test a.D == b.D && a.time_coeffs == b.time_coeffs && a.w == b.w
        @test b.direction == :forward
    end

    @test_throws ArgumentError OrthogonalCollocation(3, 4; type=:sideways)
end


# ============================================================
#  15. Dimensions struct
# ============================================================

@testset "Dimensions" begin
    dim = Dimensions(N=10, ns=4, nξ=2, nu=2, ny=3, nw=2, nn=3)
    @test dim.N  == 10
    @test dim.ns == 4
    @test dim.nξ == 2
    @test dim.nx == 6           # ns + nξ
    @test dim.nc == 6*7÷2      # 21
    @test dim.ny == 3
    @test dim.nu == 2
    @test dim.Nmeshes == 10    # defaults to N
    @test dim.Nnodes  == 1

    # ny ≠ nn must throw
    @test_throws AssertionError Dimensions(N=5, ns=2, nξ=1, nu=1, ny=2, nw=1, nn=3)

    # N < 2 must throw (every time-grid quantity divides by N-1)
    @test_throws AssertionError Dimensions(N=1, ns=2, nξ=1, nu=1, ny=2, nw=1, nn=2)

    # Custom Nmeshes / Nnodes
    dim2 = Dimensions(N=10, ns=3, nξ=1, nu=2, ny=2, nw=2, nn=2, Nmeshes=5, Nnodes=3)
    @test dim2.Nmeshes == 5
    @test dim2.Nnodes  == 3
end


# ============================================================
#  16. Settings struct defaults
# ============================================================

@testset "Settings defaults" begin
    dim = Dimensions(N=5, ns=3, nξ=1, nu=2, ny=2, nw=1, nn=2)
    set = Settings(dim)

    @test length(set.umin) == 2    # nu
    @test length(set.s0min) == 3 && length(set.s0max) == 3   # ns
    @test size(set.P0)     == (3, 3)
    @test size(set.Q)      == (4, 4)   # nx × nx
    @test size(set.Qf)     == (4, 4)
    @test size(set.R)      == (2, 2)   # nu × nu
    @test isnan(set.T)
    @test set.r == 1.0

    # Custom values
    set2 = Settings(dim; T=3.0, umin=[-1.0, -2.0], umax=[1.0, 2.0])
    @test set2.T    == 3.0
    @test set2.umin == [-1.0, -2.0]
    @test set2.umax == [1.0,   2.0]

    # r is stored correctly when passed explicitly
    set3 = Settings(dim; r=5.0)
    @test set3.r == 5.0
end


# ============================================================
#  17. Ocp constructor and parameter access
# ============================================================

@testset "Ocp parameter access" begin
    dim = Dimensions(N=5, ns=2, nξ=1, nu=1, ny=2, nw=1, nn=2)
    set = Settings(dim; T=1.0)
    par = (mass=1.5, gravity=9.81)
    ocp = Ocp(dim, par, set)

    # Integer parameters are stored as Float64 (Bool flags kept), so set_par! can
    # give them a non-integer value
    ocpi = Ocp(dim, (k=15, flag=true), set)
    @test ocpi.par.k === 15.0 && ocpi.par.flag === true
    ocpi.par = ContinuousTimeSOFFC.update_par(ocpi.par; k=15.5)
    @test ocpi.par.k == 15.5

    @test ocp.T       == 1.0
    @test ocp.mass    == 1.5
    @test ocp.gravity ≈ 9.81
    @test ocp.ϵmin    == 1e-6   # required_par default

    # Tmin / Tmax fall back to T when not set
    @test ocp.Tmin == 1.0
    @test ocp.Tmax == 1.0

    # free_time should be false when Tmin == Tmax
    @test !CT.free_time(ocp)

    # Free-time mode
    set_ft = Settings(dim; T=1.0, Tmin=0.5, Tmax=2.0)
    ocp_ft = Ocp(dim, par, set_ft)
    @test CT.free_time(ocp_ft)

    # Error: Tmin/Tmax in Params is forbidden
    @test_throws ErrorException Ocp(dim, merge(par, (Tmin=0.5,)), set)
    @test_throws ErrorException Ocp(dim, merge(par, (Tmax=2.0,)), set)

    # Warning: T defined in both Params and Settings
    set_T = Settings(dim; T=2.0)
    @test_logs (:warn,) Ocp(dim, merge(par, (T=3.0,)), set_T)

    # Error: free-time mode + T in Params simultaneously
    @test_throws ErrorException Ocp(dim, merge(par, (T=1.0,)), set_ft)
end


# ============================================================
#  18. Parameter utilities
# ============================================================

@testset "Parameter utilities" begin
    dim = Dimensions(N=5, ns=2, nξ=1, nu=1, ny=2, nw=1, nn=2)
    set = Settings(dim; T=1.0, symb=(:mass,))
    par = (mass=1.0,)
    ocp = Ocp(dim, par, set)

    arr = CT.get_par_array(ocp.par)
    @test 1.0 in arr   # mass = 1.0 is present

    # gen_filename
    fname = CT.gen_filename((:mass,), ocp.par, 10)
    @test occursin("mass=1.0", fname)
    @test occursin("N=10",     fname)
end

@testset "shorten" begin
    @test shorten(3.14159265) == 3.142                 # 4 significant digits
    @test shorten(deg2rad(0.012)) == 0.0002094         # small values keep their digits
    @test shorten(0.0) == 0.0
end


# ============================================================
#  19. Solution structs
# ============================================================

@testset "Solution" begin
    dim = Dimensions(N=8, ns=2, nξ=1, nu=2, ny=2, nw=1, nn=2)
    for S in (DetSolution, SoocSolution, SoffcSolution)
        sol = S(dim; T=2.0)
        @test sol isa AbstractSolution
        @test size(sol.x) == (dim.nx, 8)
        @test size(sol.u) == (dim.nu, 8)
        @test length(sol.t) == 8
        @test sol.t[1]   ≈ 0.0
        @test sol.t[end] ≈ 2.0
        @test sol.T == 2.0
    end
    @test size(SoocSolution(dim).p) == (dim.nc, 8)
    s = SoffcSolution(dim)
    @test size(s.p) == size(s.s) == (dim.nc, 8)
    @test s.σ === nothing
    @test !hasproperty(DetSolution(dim), :p)
end


# ============================================================
#  20. Saveload smoke tests (via tempdir)
# ============================================================

@testset "saveload – SOOC save and reload" begin
    olddir = CT.DIR_REF[]
    mktempdir() do tmpdir
        CT.set_directories(tmpdir)
        fname = joinpath(tmpdir, "iniguess", "test_sooc.jld2")

        xopt  = randn(2, 10)
        popt  = randn(3, 10)
        uopt  = randn(2, 10)
        tsopt = collect(range(0.0, 1.0; length=10))

        saveload(fname; xopt, uopt, tsopt, popt)
        @test isfile(fname)

        x2, u2, t2, p2 = saveload(fname)
        @test x2 ≈ xopt
        @test p2 ≈ popt
        @test u2 ≈ uopt
        @test t2 ≈ tsopt
    end
    CT.DIR_REF[] = olddir   # do not leave it on the deleted temp dir
end

@testset "saveload – SOFFC roundtrip" begin
    olddir = CT.DIR_REF[]
    mktempdir() do tmpdir
        CT.set_directories(tmpdir)
        fname = joinpath(tmpdir, "iniguess", "test_soffc.jld2")

        xopt  = randn(4, 10); uopt  = randn(2, 10)
        tsopt = collect(range(0.0, 1.0; length=10))
        Kopt  = randn(4, 2, 10); Lopt = randn(2, 4, 10)
        sopt  = randn(6, 10);  popt = randn(6, 10);  σopt = randn(6, 10)

        saveload(fname; xopt, uopt, tsopt, isSoffc=true,
                        Kopt=Kopt, Lopt=Lopt, sopt=sopt, popt=popt, σopt=σopt)
        x2, u2, t2, K2, L2, s2, p2, σ2 = saveload(fname; isSoffc=true)
        @test x2 ≈ xopt
        @test p2 ≈ popt
        @test K2 ≈ Kopt
        @test σ2 ≈ σopt
    end
    CT.DIR_REF[] = olddir   # do not leave it on the deleted temp dir
end


# ============================================================
#  21. Settings – s0/sf boundary condition fields
# ============================================================

@testset "Settings – s0/sf boundary fields" begin
    dim = Dimensions(N=5, ns=2, nξ=1, nu=1, ny=2, nw=1, nn=2)

    # Defaults: free (±Inf)
    set = Settings(dim)
    @test all(set.s0min .== -Inf) && all(set.s0max .== Inf)
    @test all(set.sfmin .== -Inf) && all(set.sfmax .== Inf)
    @test length(set.s0min) == 2 && length(set.s0max) == 2   # ns
    @test length(set.sfmin) == 2 && length(set.sfmax) == 2

    # s0 shortcut → equality bounds
    set = Settings(dim; s0=[0.5, 1.0, 0.0])
    @test set.s0min == [0.5, 1.0, 0.0]
    @test set.s0max == [0.5, 1.0, 0.0]

    # sf shortcut → equality bounds
    set = Settings(dim; sf=[0.1, 0.2, 0.3])
    @test set.sfmin == [0.1, 0.2, 0.3]
    @test set.sfmax == [0.1, 0.2, 0.3]

    # s0min/s0max stored correctly
    set = Settings(dim; s0min=[0.3, -1.0, 0.0], s0max=[0.7, 1.0, 0.5])
    @test set.s0min == [0.3, -1.0, 0.0]
    @test set.s0max == [0.7,  1.0, 0.5]

    # sfmin/sfmax stored correctly
    set = Settings(dim; sfmin=[-0.1, -0.2, -0.3], sfmax=[0.1, 0.2, 0.3])
    @test set.sfmin == [-0.1, -0.2, -0.3]
    @test set.sfmax == [ 0.1,  0.2,  0.3]

    # NaN in s0 → free in that dimension (backward compat)
    set = Settings(dim; s0=[NaN, 1.0, NaN])
    @test isnan(set.s0min[1]) && isnan(set.s0max[1])
    @test set.s0min[2] == 1.0 && set.s0max[2] == 1.0

    # Mixing s0 with s0min/s0max raises an error
    @test_throws ErrorException Settings(dim; s0=[0.5, 0.5, 0.5], s0min=[0.3, 0.3, 0.3])
    @test_throws ErrorException Settings(dim; s0=[0.5, 0.5, 0.5], s0max=[0.7, 0.7, 0.7])
    @test_throws ErrorException Settings(dim; sf=[0.0, 0.0, 0.0], sfmin=[-0.1, -0.1, -0.1])
    @test_throws ErrorException Settings(dim; sf=[0.0, 0.0, 0.0], sfmax=[ 0.1,  0.1,  0.1])
end


# ============================================================
#  22. BoundaryConditions – NLP constraints enforced
# ============================================================

function _bc_dynamics(s, u, t, ::Any, ::Any; ocp)
    (; σ) = ocp.par
    (; nx, nw) = ocp.dim
    f = zeros(typeof(t), nx);  f[1] = u[1] - u[2] * s[1] + s[1]
    G = zeros(typeof(t), nx, nw);  G[1, 1] = σ
    return f, G
end

function _bc_costs(s, u, ::Any, ξ, ::Any; ocp)
    (; Q, Qf, R) = ocp.set
    x = vcat(s, ξ)
    return x'*Q*x + u'*R*u, x'*Qf*x
end

function _bc_outputs(s, ::Any, ::Any; ocp)
    (; η) = ocp.par;  (; ny, nn) = ocp.dim
    g = zeros(eltype(s), ny);  g[1] = s[1]
    H = zeros(eltype(s), ny, nn);  H[1, 1] = η
    return g, H
end

@testset "BoundaryConditions – NLP" begin
    using Logging: global_logger, ConsoleLogger, Warn
    global_logger(ConsoleLogger(stderr, Warn))

    par  = (σ=1.0, T=1.0, η=1.0)
    dim  = Dimensions(N=51, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1, Nmeshes=10, Nnodes=5)
    base = (umin=[-10, 0], umax=[10, 10], smin=[-10.0], smax=[10.0],
            Q=diagm(ones(dim.nx)), Qf=diagm(ones(dim.nx)), symb=(:T,))

    function make_soffc(; kw...)
        set   = Settings(dim; base..., kw...)
        ocp   = Ocp(dim, par, set)
        fun   = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, ocp)
        sooc = build_sooc(ocp, fun, JuMPBackend(; discretization=:trapz); problem_name="bc_test_ct")
        solve!(sooc; print_iter=false)
        return sooc
    end

    # s0 equality: initial state pinned
    soffc = make_soffc(s0=[0.5])
    @test soffc.sol.x[1, 1] ≈ 0.5 atol=1e-6

    # s0min==s0max gives same result as s0
    soffc2 = make_soffc(s0min=[0.5], s0max=[0.5])
    @test soffc2.sol.x[1, 1] ≈ soffc.sol.x[1, 1] atol=1e-6

    # s0min/s0max box: initial state within bounds
    soffc = make_soffc(s0min=[0.3], s0max=[0.7])
    @test 0.3 - 1e-6 ≤ soffc.sol.x[1, 1] ≤ 0.7 + 1e-6

    # sf equality: terminal state pinned
    soffc = make_soffc(s0=[0.5], sf=[0.0])
    @test soffc.sol.x[1, end] ≈ 0.0 atol=1e-4

    # sfmin/sfmax box: terminal state within bounds
    soffc = make_soffc(s0=[0.5], sfmin=[-0.1], sfmax=[0.1])
    @test -0.1 - 1e-6 ≤ soffc.sol.x[1, end] ≤ 0.1 + 1e-6

    # Function-valued boxes: the bounds are JuMP parameter expressions, which a JuMP
    # interval constraint rejects (one-sided rows instead; an infinite side is skipped).
    soffc = make_soffc(s0min=p -> [0.3p.η], s0max=p -> [0.7p.η], sfmin=p -> [-0.1p.η], sfmax=p -> [Inf])
    @test 0.3 - 1e-6 ≤ soffc.sol.x[1, 1] ≤ 0.7 + 1e-6
    @test soffc.sol.x[1, end] ≥ -0.1 - 1e-6
end

@testset "Collocation – only controls of no collocation point are pinned" begin
    using Logging: global_logger, ConsoleLogger, Warn
    global_logger(ConsoleLogger(stderr, Warn))
    par = (σ=1.0, T=1.0, η=1.0)
    # Nnodes = 1: forward Radau is implicit Euler, one collocation point per mesh.
    # Its mesh left ends (k ≥ 2) are the previous mesh's collocation point, so
    # only u at t = 0 is free; pinning every left end made u constant.
    dim = Dimensions(N=21, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1, Nmeshes=20, Nnodes=1)
    set = Settings(dim; s0=[1.0], umin=[-10, 0], umax=[10, 10],
                   Q=diagm(ones(dim.nx)), Qf=diagm(ones(dim.nx)))
    ocp = Ocp(dim, par, set)
    fun = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, ocp)
    ncons(m) = JuMP.num_constraints(m; count_variable_in_set_constraints=false)
    res = Dict{Symbol,Any}()
    for disc in (:gaussradau, :gaussradau_backward, :euler_implicit)
        us = build_sooc(ocp, fun, JuMPBackend(; discretization=disc); problem_name="pin_test_ct_$disc")
        solve!(us; print_iter=false)
        res[disc] = us
    end
    fwd, bwd, ie = res[:gaussradau], res[:gaussradau_backward], res[:euler_implicit]
    @test -(extrema(fwd.sol.u[1, 2:end])...) < -0.1          # u varies along the horizon
    @test fwd.sol.u[:, 1] ≈ fwd.sol.u[:, 2]                   # the only pin: u at t = 0
    @test ncons(fwd.mod) == ncons(bwd.mod)                     # one pinned node each
    @test fwd.cost ≈ ie.cost rtol = 1e-6                       # Radau IIA, s = 1 ≡ implicit Euler
end

@testset "simulate! – fix_bounds projects the state" begin
    using Logging: global_logger, ConsoleLogger, Warn
    global_logger(ConsoleLogger(stderr, Warn))
    # The cost pulls s to 0, so the mean sits on smin = 0.4 and the noise pushes about
    # half of the samples below it: fix_bounds must keep the state (recorded, and as
    # integrated) inside the box, which clamping only the f/G argument did not.
    par = (σ=1.0, T=1.0, η=1.0)
    dim = Dimensions(N=51, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    set = Settings(dim; s0=[0.5], smin=[0.4], smax=[10.0], umin=[-10, 0], umax=[10, 10],
                   Q=diagm(ones(dim.nx)), Qf=diagm(ones(dim.nx)))
    ocp = Ocp(dim, par, set)
    fun = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, ocp)
    bk  = JuMPBackend(; discretization=:trapz)
    us  = build_sooc(ocp, fun, bk; problem_name="fixb_test_ct");  solve!(us; print_iter=false)
    so  = build_soffc(ocp, fun, bk; problem_name="fixb_test_ct");  solve!(so; init=us.sol, print_iter=false)
    for prob in (us, so)
        free = Traj(prob; n=40);  simulate!(free, prob)
        @test any(<(0.4 - 1e-3), free.xs[1, :, :])            # the bound is crossed without it
        traj = Traj(prob; n=40);  simulate!(traj, prob; fix_bounds=true)
        @test all(≥(0.4 - 1e-12), traj.xs[1, :, :])
        @test all(isfinite, traj.costs)
    end

    # The projection acts on the integrator state, not only on the record: with
    # ẋ = −1 from 0.5 and lower bound 0, each step restarts from 0 (exact clamping)
    for method in (:em, :implicit_em, :trapz, :issem)
        z = [0.5]
        z_next = similar(z)
        for k in 1:50
            @test ContinuousTimeSOFFC._sde_step!(z_next, z, (y, _) -> [-1.0], (y, _) -> zeros(1, 1),
                k, 0.02, [0.0], method)
            z .= clamp.(z_next, 0.0, Inf)
        end
        @test z[1] ≈ 0.0 atol = 1e-12      # −0.5 without the projection
    end

    # :issem evaluates diffusion at the start state z_k (matching StochasticDiffEq.ISSEM):
    # dz = -z dt + z dW with z_0 = 1, h = 1, dW = 0.2 -> z* = 0.5, z_1 = 0.5 + 1.0 * 0.2 = 0.7
    z_next = [0.0]
    @test ContinuousTimeSOFFC._sde_step!(z_next, [1.0], (y, _) -> -y, (y, _) -> reshape(y, 1, 1),
        1, 1.0, [0.2], :issem)
    @test z_next[1] ≈ 0.7 atol = 1e-12

    # Implicit SDE step must reject an unsolvable implicit equation even when the Newton step Δ
    # shrinks below tol: f(y) = y + 2 + tanh(1e12 * (y - 1)) with h = 1, z_0 = 0 gives z_pred = 1,
    # r(1) = -2, r'(1) = -1e12, Δ = 2e-12 <= tol, yet |r(z_next)| ≈ 1.04 (no real root exists).
    for method in (:implicit_em, :issem)
        @test !ContinuousTimeSOFFC._sde_step!(z_next, [0.0],
            (y, _) -> [y[1] + 2.0 + tanh(1e12 * (y[1] - 1.0))],
            (y, _) -> zeros(1, 1), 1, 1.0, [0.0], method)
    end

    # Adaptive ODE solver (Det's Rodas5P): the clamped drift is smooth, so the
    # steps grow past the output grid and the state overshoots the bound before the
    # projection runs; the dtmax cap keeps the overshoot within one output step
    SB, ODER = ContinuousTimeSOFFC.SciMLBase, ContinuousTimeSOFFC.ODER
    cb   = ContinuousTimeSOFFC._clamp_state_cb(1:1, [0.0], [Inf])
    pre  = Float64[]
    rec  = SB.DiscreteCallback((u, t, integ) -> true, integ -> push!(pre, integ.u[1]);
                               save_positions=(false, false))
    odep = SB.ODEProblem((du, u, p, t) -> (du .= -1.0), [0.05], (0.0, 1.0))
    for (kw, lim) in (((;), -0.1), (ContinuousTimeSOFFC._proj_dtmax(true, 0.01), -0.01 - 1e-12))
        empty!(pre)
        SB.solve(odep, ODER.Rodas5P(); saveat=0.01, reltol=1e-8, abstol=1e-10,
                 callback=SB.CallbackSet(rec, cb), kw...)
        kw == (;) ? (@test minimum(pre) < lim) : (@test minimum(pre) ≥ lim)
    end
    traj = Traj(us; n=10);  simulate!(traj, us; fix_bounds=true, adaptive=true)
    @test all(≥(0.4 - 1e-12), traj.xs[1, :, :])

    # With inactive bounds, fix_bounds=false and fix_bounds=true must step on
    # the exact same grid and match bit-for-bit under the same RNG seed.
    set_wide = Settings(dim; s0=[0.5], smin=[-100.0], smax=[100.0], umin=[-100, 0], umax=[100, 100],
                        Q=diagm(ones(dim.nx)), Qf=diagm(ones(dim.nx)))
    ocp_w = Ocp(dim, par, set_wide)
    fun_w = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, ocp_w)
    so_w  = build_soffc(ocp_w, fun_w, bk; problem_name="fixb_wide_ct")
    solve!(so_w; init=us.sol, print_iter=false)
    tr_f = Traj(so_w; n=1)
    tr_t = Traj(so_w; n=1)
    Random.seed!(1234); simulate!(tr_f, so_w; fix_bounds=false)
    Random.seed!(1234); simulate!(tr_t, so_w; fix_bounds=true)
    @test tr_f.xs ≈ tr_t.xs atol = 1e-12
    @test tr_f.us ≈ tr_t.us atol = 1e-12
end


# ============================================================
#  23. Global cost rescaling (r)
# ============================================================

@testset "Global cost rescaling r" begin
    using Logging: global_logger, ConsoleLogger, Warn
    global_logger(ConsoleLogger(stderr, Warn))

    par  = (σ=1.0, T=1.0, η=1.0)
    dim  = Dimensions(N=51, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1, Nmeshes=10, Nnodes=5)
    base = (s0=[0.5], umin=[-10, 0], umax=[10, 10], smin=[-10.0], smax=[10.0],
            Q=diagm(ones(dim.nx)), Qf=diagm(ones(dim.nx)), symb=(:T,))

    function make_r(r_val)
        set   = Settings(dim; base..., r=r_val)
        ocp   = Ocp(dim, par, set)
        fun   = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, ocp)
        sooc = build_sooc(ocp, fun, JuMPBackend(; discretization=:trapz); problem_name="r_test_ct")
        solve!(sooc; print_iter=false)
        return sooc
    end

    α = 3.0
    s1 = make_r(1.0)
    sα = make_r(α)

    # Optimal trajectory must be identical (uniform scaling leaves the argmin unchanged)
    @test s1.sol.x ≈ sα.sol.x  atol=1e-4
    @test s1.sol.p ≈ sα.sol.p  atol=1e-4

    # Optimal cost must scale proportionally with r
    @test sα.cost ≈ α * s1.cost  rtol=1e-4
end


# ============================================================
#  24. Scheme-exact discrete Riccati and iniguess rollout
# ============================================================

@testset "Scheme-exact Riccati & Iniguess Rollout" begin
    # Test across all collocations and single-step schemes
    schemes = [:euler, :euler_implicit, :trapz, :gaussradau, :gausslegendre, :gaussradau_backward]

    par = (σ=0.5, T=1.0, η=0.1)
    dim = Dimensions(N=21, ns=2, nξ=0, nu=1, ny=2, nw=2, nn=2, Nmeshes=5, Nnodes=4)

    function dyn2(s, u, t, ξ, xᵣ; ocp)
        x1, x2 = s[1], s[2]
        f = [-x1 + u[1], -2.0*x2 + 0.1*x1^2]
        G = [0.1 0.0; 0.0 0.1]
        return f, G
    end

    function cost2(s, u, t, ξ, xᵣ; ocp)
        ℓ = 0.5 * u[1]^2 + s[1]^2 + s[2]^2
        ϕ = s[1]^2 + 2.0*s[2]^2
        return ℓ, ϕ, 0.0, 0.0
    end

    function out2(s, t, ξ; ocp)
        return s, 0.1 * diagm(ones(2))
    end

    set = Settings(dim;
        s0=[0.5, -0.2], umin=[-5.0], umax=[5.0],
        smin=[-10.0, -10.0], smax=[10.0, 10.0],
        Q=diagm([1.0, 1.0]), Qf=diagm([2.0, 2.0]), R=[0.5;;],
        P0=1e-3*diagm(ones(2)), T=1.0)

    ocp = Ocp(dim, par, set)
    fun = build_funcs(dyn2, cost2, out2, ocp)

    for disc in schemes
        soffc = build_soffc(ocp, fun, JuMPBackend(; discretization=disc);
                            problem_name="exact_lqg_$(disc)")

        # 1. build_iniguess with :ode_exact
        build_iniguess(soffc, [0.1]; method=:ode_exact)
        @test all(isfinite, soffc.ini.u)
        @test all(isfinite, soffc.ini.x)
        @test all(isfinite, soffc.ini.p)
        @test all(isfinite, soffc.ini.s)

        # 2. solve!(lqg) with :ode_exact
        solve!(soffc.lqg; lqg_method=:ode_exact, colloc=soffc.colloc)
        @test all(all(isfinite, P) for P in soffc.lqg.P)
        @test all(all(isfinite, S) for S in soffc.lqg.S)
        @test all(all(isfinite, K) for K in soffc.lqg.K)
        @test all(all(isfinite, L) for L in soffc.lqg.L)

    end

end

@testset "SOOC control guess falls back to the continuous ODE" begin
    # The second trapezoidal step for x' = x² has no real solution on this grid.
    # The continuous solution x(t) = 1/(1-t) is finite over the full horizon.
    dim = Dimensions(N=3, ns=1, nu=1, nw=1)
    ocp = Ocp(dim, (;), Settings(dim; T=0.75, s0=[1.0]))
    dyn(s, u, t, ξ, xr; ocp) = ([s[1]^2], [0.1;;])
    cost(s, u, t, ξ, xr; ocp) = (s[1]^2 + u[1]^2, s[1]^2)
    sooc = build_sooc(ocp, build_funcs(dyn, cost, ocp), JuMPBackend(discretization=:trapz))
    @test_logs (:warn, r"Scheme-exact mean integration diverged for trapz") match_mode=:any build_iniguess(sooc, 0.0)
    @test sooc.ini.x[1, :] ≈ 1 ./ (1 .- sooc.ini.t) rtol=1e-5
end

@testset "Initial Guess Bounds Clamping and Rodas5P / ode_exact parity" begin
    par = (T=1.0,)
    dim = Dimensions(N=21, ns=2, nξ=0, nu=1, ny=2, nw=2, nn=2, Nmeshes=5, Nnodes=4)

    function dyn(s, u, t, ξ, xᵣ; ocp)
        # Drift moves state rapidly positive
        f = [s[1] + 10.0 * u[1], s[2] + 5.0 * u[1]]
        G = [0.2 0.0; 0.0 0.2]
        return f, G
    end

    function cost(s, u, t, ξ, xᵣ; ocp)
        ℓ = 0.5 * u[1]^2 + s[1]^2 + s[2]^2
        ϕ = s[1]^2 + s[2]^2
        return ℓ, ϕ, 0.0, 0.0
    end

    function out(s, t, ξ; ocp)
        return s, 0.1 * diagm(ones(2))
    end

    # Restrictive bounds
    smin_b = [-0.2, -0.2]
    smax_b = [0.2, 0.2]
    umin_b = [-1.0]
    umax_b = [1.0]
    cmin_b = [-0.05, -0.05, -0.05]
    cmax_b = [0.05, 0.05, 0.05]

    set = Settings(dim;
        s0=[0.0, 0.0], umin=umin_b, umax=umax_b,
        smin=smin_b, smax=smax_b,
        cmin=cmin_b, cmax=cmax_b,
        Q=diagm([1.0, 1.0]), Qf=diagm([1.0, 1.0]), R=[1.0;;],
        P0=1e-3 * diagm(ones(2)), T=1.0)

    ocp = Ocp(dim, par, set)
    fun = build_funcs(dyn, cost, out, ocp)

    # Test both :ode (Rodas5P) and :ode_exact paths
    for m in (:ode, :ode_exact)
        sooc = build_sooc(ocp, fun, JuMPBackend(; discretization=:trapz))
        # Provide control far outside bounds
        build_iniguess(sooc, [100.0]; method=m)

        # 1. Controls are clamped
        @test all(sooc.ini.u .<= umax_b[1] + 1e-12)
        @test all(sooc.ini.u .>= umin_b[1] - 1e-12)

        # 2. States are clamped
        for j in 1:size(sooc.ini.x, 2)
            @test smin_b[1] - 1e-12 <= sooc.ini.x[1, j] <= smax_b[1] + 1e-12
            @test smin_b[2] - 1e-12 <= sooc.ini.x[2, j] <= smax_b[2] + 1e-12
        end

        # 3. Covariances in sooc.ini.p are clamped
        cov_min_expected = copy(cmin_b)
        cov_min_expected[CT.idiag(2)] .= max.(0.0, cov_min_expected[CT.idiag(2)])
        for j in 1:size(sooc.ini.p, 2)
            for i in 1:3
                @test cov_min_expected[i] - 1e-12 <= sooc.ini.p[i, j] <= cmax_b[i] + 1e-12
            end
        end

        # 4. SOFFC build_iniguess
        soffc = build_soffc(ocp, fun, JuMPBackend(; discretization=:trapz))
        build_iniguess(soffc, [100.0]; method=m)

        for j in 1:size(soffc.ini.p, 2)
            for i in 1:3
                @test cov_min_expected[i] - 1e-12 <= soffc.ini.p[i, j] <= cmax_b[i] + 1e-12
                @test cov_min_expected[i] - 1e-12 <= soffc.ini.s[i, j] <= cmax_b[i] + 1e-12
            end
        end
    end
end

# ============================================================
#  32. Chance bounds, aliases, and iniguess pipeline
# ============================================================

@testset "Chance bounds and iniguess pipeline" begin
    dim = Dimensions(N=11, ns=2, nξ=0, nu=1, ny=1, nw=1, nn=1)
    par = (;)
    set = Settings(dim;
        s0=[0.0, 0.0], umin=[-1.0], umax=[1.0],
        smin=[-5.0, -5.0], smax=[5.0, 5.0],
        Q=diagm([1.0, 1.0]), Qf=diagm([1.0, 1.0]), R=[1.0;;],
        P0=1e-3 * diagm(ones(2)), T=1.0)

    dyn(s, u, t, ξ, xr; ocp) = ([s[2]; u[1]], [0.0; 0.1;;])
    cost(s, u, t, ξ, xr; ocp) = (u[1]^2 + s[1]^2, s[1]^2, 0.0, 0.0)
    out(s, t, ξ; ocp) = ([s[1]], [0.05;;])

    ocp = Ocp(dim, par, set)
    fun = build_funcs(dyn, cost, out, ocp)

    # 1. From the backend (JuMPBackend(; chance_bounds))
    soffc1 = build_soffc(ocp, fun, JuMPBackend(; chance_bounds=true))
    @test soffc1.chance_bounds == true

    soffc2 = build_soffc(ocp, fun, JuMPBackend(; chance_bounds=:state))
    @test soffc2.chance_bounds == :state

    soffc2.chance_bounds = false
    @test soffc2.chance_bounds == false

    # 2. build_iniguess pipeline from a solution (LQG completion around x, u)
    t_dummy = collect(range(0.0, 1.0; length=dim.N))
    sol_dummy = SoocSolution(zeros(dim.nx, dim.N), zeros(dim.nu, dim.N), zeros(dim.nc, dim.N), t_dummy, 1.0)
    build_iniguess(soffc1, sol_dummy)
    @test all(isfinite, soffc1.ini.p)
    @test all(isfinite, soffc1.ini.s)
    @test !isnothing(soffc1.ini.σ)  # since chance_bounds=true

    # From a deterministic solution (no covariance at all):
    sol_det = DetSolution(zeros(dim.nx, dim.N), zeros(dim.nu, dim.N), t_dummy, 1.0)
    build_iniguess(soffc1, sol_det)
    @test all(isfinite, soffc1.ini.p)
    @test all(isfinite, soffc1.ini.s)
end

@testset "is_solved and uncomputed Σ" begin
    par = (σ=1.0, T=1.0, η=1.0)
    dim = Dimensions(N=21, ns=1, nξ=0, nu=2, ny=1, nw=1, nn=1)
    set = Settings(dim; s0=[0.5], umin=[-10, 0], umax=[10, 10], smin=[-10.0], smax=[10.0],
                   Q=diagm(ones(dim.nx)), Qf=diagm(ones(dim.nx)))
    ocp = Ocp(dim, par, set)
    fun = build_funcs(_bc_dynamics, _bc_costs, _bc_outputs, ocp)
    b   = JuMPBackend(; discretization=:trapz)
    det = build_det(ocp, fun, b);  soffc = build_soffc(ocp, fun, b)
    @test !is_solved(det) && !is_solved(soffc)            # before the first solve!
    solve!(det; init=0.0, print_iter=false)
    @test is_solved(det)
    @test_logs (:warn, r"ITERATION_LIMIT") match_mode=:any solve!(det; init=0.0, max_iter=1, print_iter=false)
    @test !is_solved(det)                                  # last iterate only
    solve!(soffc; init=det.sol, print_iter=false)
    @test is_solved(soffc)
    @test all(M -> all(isnan, M), soffc.lqg.Σ)            # no chance_bounds: Σ not computed
end

@testset "simulate! – default cost uses the NLP's nominal curvature" begin
    # ϕ = s² + s⁴ around a mean at 0: the NLP sees Qf(0) = 1 (the s⁴ curvature vanishes
    # there). The default estimate must match the NLP cost; the original cost adds
    # exactly E[s_N⁴] on the same sampled paths (the running cost u² is quadratic, ū = 0).
    par = (σ=0.5, η=0.1, T=1.0)
    dim = Dimensions(N=101, ns=1, nξ=0, nu=1, ny=1, nw=1, nn=1)
    set = Settings(dim; s0=[0.0], smin=[-10.0], smax=[10.0], P0=fill(0.04, 1, 1), Q=zeros(1, 1), Qf=ones(1, 1), R=ones(1, 1))
    ocp = Ocp(dim, par, set)
    q_dyn(s, u, t, ::Any, ::Any; ocp) = ([u[1]], (G = zeros(typeof(t), 1, 1); G[1, 1] = ocp.par.σ; G))
    q_costs(s, u, ::Any, ξ, ::Any; ocp) = (u[1]^2, s[1]^2 + s[1]^4)
    q_outs(s, ::Any, ::Any; ocp) = ([s[1]], (H = zeros(eltype(s), 1, 1); H[1, 1] = ocp.par.η; H))
    fun = build_funcs(q_dyn, q_costs, q_outs, ocp)
    det = build_det(ocp, fun, JuMPBackend(; discretization=:trapz));  solve!(det; init=0.0, print_iter=false)
    so  = build_soffc(ocp, fun, JuMPBackend(; discretization=:trapz)); solve!(so; init=det.sol, print_iter=false)
    @test is_solved(so)
    Random.seed!(7); t1 = Traj(so; n=4000); c_def, cost_std = simulate!(t1, so)
    Random.seed!(7); t2 = Traj(so; n=4000); c_true, _ = simulate!(t2, so; cost_approx=false)
    @test cost_std ≈ std(t1.costs)
    @test abs(c_def - so.cost) < 5cost_std / sqrt(t1.n)
    @test c_true - c_def ≈ mean(t2.xs[1, end, :] .^ 4) rtol=1e-8
end

@testset "Initial uncertainty and Monte Carlo cost standard deviation" begin
    mod = ContinuousTimeSOFFC
    for P in (diagm([1e-14, 1e-10]), diagm([0.0, 1e-14]), [1.0 1.0; 1.0 1.0])
        F = mod._initial_factor(P)
        @test F * F' ≈ P
    end
    μ, cost_std = mod._cost_stats([1., 3., NaN], [true, true, false])
    @test μ == 2.0 && cost_std ≈ sqrt(2.0)
    @test mod._cost_stats([3.0], [true]) == (3.0, 0.0)
    @test all(isnan, mod._cost_stats([NaN], [false]))
end

@testset "LQG ODE integration status" begin
    t = collect(0.0:0.25:1.0)
    mats = fill([1.0;;], length(t))
    lqg = CT.Lqg(t, mats, mats, mats, mats, mats, mats, mats, [1.0;;], [1.0;;], :trapz)
    solve!(lqg; lqg_method=:ode, chance_bounds=true)
    @test isfinite(lqg.cost) && all(isfinite, lqg.Σ[end])
    prob = CT.SciMLBase.ODEProblem((du, u, p, t) -> (du .= u), [1.0], (0.0, 1.0))
    failed = CT.SciMLBase.solve(prob, CT.ODER.Rodas5P(); dt=0.01, maxiters=1)
    @test_throws "Control Riccati integration failed" CT._check_lqg_integration(failed, "Control Riccati")
end
