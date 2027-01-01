import Random, JuMP, SparseArrays
using Test, LinearAlgebra, ContinuousTimeSOFFC

@testset "Named tuple inputs" begin
    dim = (; N=5, nx=2, nu=1)
    args = (; T=1.0, dynamics=(x,u,t,p) -> [x[2], u[1]],
        costs=(x,u,t,p) -> (sum(abs2, u), sum(abs2, x)))
    prob = build_problem(; dim, args...)
    @test prob.dim isa ContinuousTimeSOFFC.Dimensions
    @test prob.dim.nw == prob.dim.ny == prob.dim.nn == prob.dim.nξ == 0
    @test prob.dim.ns == 2 && prob.dim.nc == 3
    @test prob.dim.idx_s == 1:2 && isempty(prob.dim.idx_ξ)
    @test all(k -> k ∉ names(ContinuousTimeSOFFC), (:Dimensions, :Parameters, :AbstractParams))
    for par in ((;), nothing)
        other = build_problem(; dim, par, args...)
        @test other.par == prob.par
    end
    for bad in (nothing, (5, 2, 1), prob.dim, (; nx=2, nu=1), (; N=5, nu=1),
                (; N=5, nx=2), (; dim..., typo=1), (; dim..., nn=0),
                (; dim..., N=5.0), (; dim..., nw=true))
        @test_throws ArgumentError build_problem(; dim=bad, args...)
    end
    @test_throws ArgumentError build_problem(; dim, args..., par=Dict(:σ => 0.1))
    @test_throws ArgumentError build_problem(; dim, args..., par=())
    noisy(x,u,t,p) = ([x[2], u[1]], [0.0; 0.1;;])
    observe(x,t,p) = ([x[1]], [1.0;;])
    @test_throws DimensionMismatch build_problem(; dim, args..., dynamics=noisy)
    @test_throws DimensionMismatch build_problem(; dim, args..., outputs=observe)
    @test_throws DimensionMismatch build_problem(; dim=(; dim..., nw=2), args..., dynamics=noisy)
    @test_throws DimensionMismatch build_problem(; dim=(; dim..., ny=2), args..., outputs=observe)
    @test_throws DimensionMismatch build_problem(; dim=(; dim..., ny=1), args...,
        outputs=(x,t,p) -> ([x[1]], ones(1,2)))
    @test prob.dim.Nmeshes == dim.N && prob.dim.Nnodes == 1
    @test_throws ArgumentError build_problem(; dim=(; dim..., Nmeshes=0), args...)
    @test_throws ArgumentError build_problem(; dim=(; dim..., Nnodes=0), args...)
end

@testset "Public problem API" begin
    dim = (; N=11, nx=2, nξ=1, nu=1, nw=1, ny=1)
    dynamics(x,u,t,p) = ([u[1] + x[2], 0.0], [p.σ; 0.0;;])
    costs(x,u,t,p) = error("The mean-aware signature should take precedence")
    costs(x,u,t,p,x̄) = ((x[1] - x̄[1])^2 + u[1]^2, (x[1] - t/p.T)^2)
    outputs(x,t,p,x̄) = ([x[1] - x̄[1]], [1.0;;])
    args = (; dim, dynamics, costs, outputs, T=1.0, par=(; σ=1))
    initial = zeros(2)
    prob = build_problem(; args..., problem_name="toy", x0=initial,
        P0=p -> diagm([p.σ, 0.0]), u_min=[0.0], u_max=p -> [p.σ])
    @test prob isa Problem
    @test occursin("toy", repr(prob)) && length(repr(prob)) < 300
    @test prob.par.σ === 1.0
    @test prob.T == prob.par.T == 1.0
    @test prob.cost_scale == 1.0
    @test prob.dim.idx_s == 1:1 && prob.dim.idx_ξ == 2:2
    @test prob.dim.nn == prob.dim.ny == 1
    @test prob.x_min == fill(-Inf, 2)
    @test prob.x0_min == prob.x0_max == zeros(2)
    @test prob.u_max == [1.0]
    @test hasproperty(prob, :P0)
    @test prob.fun.uses_mean
    @test prob.xf === nothing
    @test_throws ArgumentError prob.u_min[1] = -1.0
    @test_throws ArgumentError prob.x0 .= 1.0
    @test_throws ArgumentError prob.P0[1, 1] = 0.0
    @test copy(prob.P0) == diagm([1.0, 0.0])
    initial[1] = 2.0
    # The deviation vanishes at the nominal state but its curvature survives.
    x = [2.0, 0.0]
    inputs = (x, [0.0], 0.0, x, ContinuousTimeSOFFC.get_par_array(prob.par))
    @test iszero(prob.fun.ℓ_fun(inputs...))
    @test only(prob.fun.Q_fun(inputs...)) ≈ 1.0
    sensor_inputs = (x, 0.0, x, inputs[end])
    @test iszero(only(prob.fun.g_fun(sensor_inputs...)))
    @test only(prob.fun.C_fun(sensor_inputs...)) ≈ 1.0
    deter, sooc, soffc = build_det(prob), build_sooc(prob), build_soffc(prob)
    @test deter.data === sooc.data === soffc.data === prob.data
    @test deter.fun === sooc.fun === soffc.fun === prob.fun
    @test_throws ArgumentError set_par!(deter; σ=-1.0)
    @test prob.par.σ === 1.0 && prob.u_max == [1.0]
    @test_throws ArgumentError set_par!(prob; bad=0.0)
    set_par!(prob; σ=0.25, T=2.0)
    @test prob.T == 2.0 && prob.u_max == [0.25]
    @test prob.x0 == zeros(2) && prob.u_min == [0.0]
    @test sooc.data.bounds.P0 == diagm([0.25, 0.0])
    @test soffc.data.par.σ == 0.25
    @test_throws DimensionMismatch build_problem(; args..., x0=[1.0])
    @test_throws ArgumentError build_problem(; args..., P0=[1.0 0.1; 0.1 1.0])
    @test_throws ArgumentError build_problem(; args..., P0=diagm([1.0, -0.1]))
    @test_throws ArgumentError build_problem(; args..., dynamics=identity)
    @test_throws ArgumentError build_problem(; args..., costs=identity)
    @test_throws ArgumentError build_problem(; args..., outputs=identity)
    @test_throws ArgumentError build_problem(; args..., costs=(x,u,t,p) -> (0.0, u[1]^2))
    @test_throws DimensionMismatch build_problem(; args..., outputs=(x,t,p)->(x,[1.0;;]))
    @test_throws ArgumentError build_problem(; args..., cost_scale=0.0)
    @test_throws ArgumentError build_problem(; args..., par=(; T=2.0, σ=1.0))
    broken(x,u,t,p) = error("error inside dynamics")
    @test_throws "error inside dynamics" build_problem(; args..., dynamics=broken)
    @test_throws DimensionMismatch build_sooc(prob; P_min=zeros(1,1))
    @test_throws ArgumentError build_soffc(prob; S_min=ones(2,2), S_max=zeros(2,2))
    draw(values, idx, ξ0) = ContinuousTimeSOFFC._initial_sampler(prob.dim, x, zeros(2,2), 2, values, idx, ξ0)
    @test draw(nothing, nothing, [0.1 0.2])(nothing, 2) == [2.0, 0.2]
    @test draw([3.0], [1], nothing)(nothing, 1) == [3.0, 0.0]
    @test_throws ArgumentError draw([1.0], [1], [1.0])
    @test_throws ArgumentError draw([1.0,2.0], [1,1], nothing)
    @test_throws DimensionMismatch draw([1.0], nothing, nothing)
end

@testset "Parameter-free deterministic model" begin
    prob = build_problem(; dim=(; N=9, nx=1, nu=1), T=1.0,
        dynamics=(x,u,t,p) -> [u[1]], costs=(x,u,t,p) -> (u[1]^2, 0.0),
        x0=[0.0], xf=[1.0])
    @test !prob.fun.uses_mean
    deter = build_det(prob)
    solve!(deter; init=0.0, print_iter=false)
    @test is_solved(deter)
    @test deter.sol.x[1,end] ≈ 1.0
end

@testset "Parameter updates and matrix bounds" begin
    prob = build_problem(; dim=(; N=9, nx=1, nu=1, nw=1, ny=1), T=1.0,
        par=(; a=1.0), x0=p -> [p.a], P0=[0.01;;],
        dynamics=(x,u,t,p) -> ([u[1]], [0.1;;]),
        costs=(x,u,t,p) -> (x[1]^2 + u[1]^2, x[1]^2),
        outputs=(x,t,p) -> (x, [1.0;;]))
    sooc = build_sooc(prob; P_max=[0.1;;])
    @test_throws ArgumentError build_soffc(prob; S_max=[5.0;;], Σ_max=[1.0;;])
    riccati = build_soffc(prob; S_max=[5.0;;])
    soffc = build_soffc(prob; P_max=[0.1;;], Σ_max=[1.0;;])
    @test riccati.formulation == :cost_to_go
    @test soffc.formulation == :covariance
    for q in (sooc, riccati, soffc)
        solve!(q; init=0.0, print_iter=false)
        @test is_solved(q)
        @test q.sol.x[1,1] ≈ 1.0
    end
    @test maximum(riccati.sol.s) <= 5.0
    @test soffc.sol.σ !== nothing && isnothing(soffc.sol.s)
    @test soffc.sol.L ≈ stack(soffc.lqg.L)
    @test JuMP.value.(soffc.mod[:σ]) .* soffc.scale_p ≈ soffc.sol.σ
    @test iszero(soffc.sol.σ[:,1])
    @test JuMP.lower_bound(soffc.mod[:σ][1,2]) == 0
    @test_throws ArgumentError solve!(soffc, JuMPBackend(formulation=:cost_to_go))
    solve!(sooc; init=0.0, chol=true, print_iter=false)
    @test is_solved(sooc) && maximum(sooc.sol.p) <= 0.1
    solve!(soffc; init=0.0, chol=true, print_iter=false)
    @test is_solved(soffc) && maximum(soffc.sol.σ) <= 1.0
    @test iszero(soffc.sol.σ[:,1])
    @test (JuMP.value.(soffc.mod[:σ]) .* soffc.scale_p).^2 ≈ soffc.sol.σ
    set_par!(prob; a=0.5)
    solve!(sooc; init=0.0, print_iter=false)
    @test is_solved(sooc)
    @test sooc.sol.x[1,1] ≈ 0.5
end

@testset "Trial horizon in running and terminal costs" begin
    # At u=0, J(T) = T²/2 + (T-3)² has its unique minimum at T=2.
    prob = build_problem(; dim=(; N=9, nx=1, nu=1), x0=[0.0],
        T=1.0, T_min=0.5, T_max=4.0, dynamics=(x,u,t,p) -> [u[1]],
        costs=(x,u,t,p) -> (u[1]^2 + p.T/2, (p.T - 3)^2))
    for helper_path in (:tracing, :oracle)
        deter = build_det(prob, JuMPBackend(; helper_path))
        solve!(deter; init=0.0, print_iter=false)
        @test is_solved(deter)
        @test deter.sol.T ≈ 2.0 atol=1e-5
        @test deter.cost ≈ 3.0 atol=1e-5
        @test prob.T == 1.0
    end
end

@testset "Parameter validation and structural updates" begin
    args = (; dim=(; N=6, nx=1, nu=1, ny=1), T=1.0,
        dynamics=(x,u,t,p) -> [u[1]], costs=(x,u,t,p) -> (u[1]^2, x[1]^2),
        outputs=(x,t,p) -> (x, [1.0;;]), x0=p -> [p.a > 0 ? 1.0 : NaN])
    prob = build_problem(; args..., par=(; a=1.0))
    for invalid in ((ϵmin=0.0,), (κ=-1.0,), (κ=Inf,))
        @test_throws ArgumentError build_problem(; args..., par=merge((a=1.0,), invalid))
        @test_throws ArgumentError set_par!(prob; a=0.0, invalid...)
        @test prob.par.a == 1 && prob.x0 == [1.0]
    end
    @test_throws ArgumentError build_sooc(prob; P_max=[-1.0;;])
    @test_throws ArgumentError build_soffc(prob; S_max=[-1.0;;])
    @test_throws ArgumentError build_soffc(prob; Σ_max=[-1.0;;])
    @test_throws ArgumentError build_soffc(prob; Σ_min=[1e-6;;])
    bounded_Σ = build_soffc(prob; Σ_max=[1.0;;])
    @test !bounded_Σ.chance_bounds
    @test ContinuousTimeSOFFC._needs_covariance(bounded_Σ)
    @test build_soffc(prob; Σ_max=[Inf;;]).chance_bounds == false
    q = build_det(prob)
    solve!(q; init=0.0, print_iter=false)
    for a in (0.0, 1.0)
        x = q.mod[:x]
        set_par!(prob; a)
        solve!(q; init=0.0, print_iter=false)
        @test is_solved(q) && q.mod[:x] !== x
        @test q.sol.x[1, 1] ≈ a atol=1e-5
    end
end

@testset "Active physical covariance limit" begin
    # P(T) = 0.01 + ∫u² dt. The unconstrained u = 1 exceeds the cap.
    prob = build_problem(; dim=(; N=9, nx=1, nu=1, nw=1),
        T=1.0, x0=[0.0], P0=[0.01;;], dynamics=(x,u,t,p) -> ([u[1]], [u[1];;]),
        costs=(x,u,t,p) -> ((u[1]-1)^2, 0.0))
    q = build_sooc(prob; P_max=[0.26;;])
    for chol in (false, true)
        solve!(q; init=0.4, autoscale=true, chol, print_iter=false)
        @test is_solved(q)
        @test q.sol.p[1, end] ≈ 0.26 atol=1e-5
    end
end

@testset "Mean-dependent dynamics and singular initial covariance" begin
    args = (; dim=(; N=7, nx=2, nξ=1, nu=1, nw=1), T=1.0,
        x0=[1.0, 0.0], P0=diagm([0.0, 0.01]),
        costs=(x,u,t,p,x̄) -> ((x[1]-x̄[1])^2 + u[1]^2, x[1]^2))
    dyn(x,u,t,p,x̄) = ([u[1] + x̄[1] - x[1], 0.0], [0.1; 0.0;;])
    mass(x,u,t,p,x̄) = (dyn(x,u,t,p,x̄)..., [2.0 0.0; 0.0 1.0])
    for (dynamics, helper_path) in ((dyn, :tracing), (dyn, :oracle), (mass, :oracle))
        prob = build_problem(; args..., dynamics)
        q = build_sooc(prob, JuMPBackend(; helper_path))
        traj = Traj(q; n=4)
        @test_throws ErrorException simulate!(traj, q)
        solve!(q; init=0.0, chol=true, print_iter=false)
        @test is_solved(q)
        samples = [0.1 0.2 0.3 0.4]
        Random.seed!(21)
        simulate!(traj, q; x0=samples, x0_idx=[2])
        @test traj.xs[1, 1, :] == fill(q.sol.x[1, 1], 4)
        @test traj.xs[2, 1, :] == vec(samples)
        first_run = copy(traj.xs)
        Random.seed!(21)
        simulate!(traj, q; ξ0=samples)
        @test traj.xs == first_run
    end
end

@testset "Free horizon inputs and warm starts" begin
    args = (; dim=(; N=6,nx=1,nu=1), T=1.0, T_min=0.5, T_max=4.0,
        x0=[0.0], dynamics=(x,u,t,p) -> [u[1]],
        costs=(x,u,t,p) -> (u[1]^2 + t + p.T^2, (p.T-3)^2))
    @test_throws ArgumentError build_problem(; args..., T_min=0.0)
    @test_throws ArgumentError build_problem(; args..., u_max=p -> [p.T])
    prob = build_problem(; args...)
    for helper_path in (:tracing, :oracle)
        q = build_det(prob, JuMPBackend(; helper_path))
        for guess in (1.5, 2.5)
            build_iniguess(q, zeros(1,6), zeros(1,6), collect(range(0, guess; length=6)))
            solve!(q; print_iter=false)
            @test is_solved(q)
            @test JuMP.start_value(q.mod[:T_var]) == guess
        end
        if helper_path == :oracle
            # At node 3 the second residual is ℓ_aux - (u² + τT + T²).
            refs = JuMP.all_constraints(q.mod, Vector{JuMP.VariableRef}, JuMP.MOI.VectorNonlinearOracle{Float64})
            oracle = only(o for o in (JuMP.constraint_object(c).set for c in refs) if length(o.l) > 1)
            z = zeros(oracle.input_dimension)
            z[end] = 1.5
            μ = zeros(length(oracle.l))
            μ[6] = 1.0
            J = zeros(length(oracle.jacobian_structure))
            H = zeros(length(oracle.hessian_lagrangian_structure))
            oracle.eval_jacobian(J, z)
            oracle.eval_hessian_lagrangian(H, z, μ)
            @test J[only(findall(==((6, length(z))), oracle.jacobian_structure))] ≈ -(2/5 + 2z[end])
            @test H[only(findall(==((length(z), length(z))), oracle.hessian_lagrangian_structure))] ≈ -2
        end
    end
end

@testset "Feedback formulation and first-order noise" begin
    args = (; dim=(;N=11, nx=1, nu=1, ny=1, nw=1), T=1.0, x0=[0.0], P0=[0.03;;],
        dynamics=(x,u,t,p) -> ([u[1]-0.25x[1]], [0.25+0.04x[1]+0.03u[1];;]),
        outputs=(x,t,p) -> (x, [0.2+0.02x[1];;]),
        costs=(x,u,t,p) -> (u[1]^2+0.2x[1]^2+0.2x[1]*u[1], 6*(x[1]-1.6)^2))
    base = JuMPBackend(cross_terms=true)
    ric = JuMPBackend(base; formulation=:cost_to_go)
    @test_throws ArgumentError JuMPBackend(formulation=:unknown)
    @test_throws ArgumentError JuMPBackend(noise_order=2)
    @test_throws ArgumentError JuMPBackend(ric; noise_order=1)
    prob = build_problem(; args...)
    @test !isnothing(prob.fun.N_fun)
    @test !hasproperty(prob.fun.user_fun, :N_fun)
    @test !hasproperty(prob.fun.user_fun, :noise_maps)
    q = build_soffc(prob, base)
    @test base.formulation === :auto && q.formulation === :cost_to_go
    @test build_soffc(prob, JuMPBackend(base; chance_bounds=true)).formulation === :covariance
    @test build_soffc(prob, JuMPBackend(base; noise_order=1)).formulation === :covariance
    for event in ((; path=(x,t,p)->x[1], path_max=2., chance_path=true),
                  (; terminal=(xf,T,p)->xf[1], terminal_max=2., chance_terminal=true),
                  (; target=InRegion((x,t,p)->x[1], Interval(-2,2); probability=0.95)))
        bounded = build_problem(; args..., event...)
        @test build_soffc(bounded, base).formulation === :covariance
        @test_throws ArgumentError build_soffc(bounded, ric)
    end
    opts = (; print_iter=false, save_inifile=false, tol=1e-8)
    solve!(q; init=0.6, opts...)
    @test is_solved(q)
    J = q.cost
    # The same mean and mixed cost should recover the Riccati gain.
    seed = build_soffc(prob, JuMPBackend(base; formulation=:covariance))
    build_iniguess(seed, q.sol.x, q.sol.u, q.sol.t)
    @test seed.ini.L ≈ q.sol.L atol=1e-6
    solve!(q, JuMPBackend(base; formulation=:covariance); iterative=true, opts...)
    @test is_solved(q) && isnothing(q.sol.s) && !isnothing(q.sol.σ)
    @test q.sol.L ≈ stack(q.lqg.L)
    @test q.cost ≈ J rtol=1e-6
    samples = reshape([0., 2., 4.], 1, 1, 3)
    gains = ContinuousTimeSOFFC._gain_start([0., 1., 2.], samples, 0.:0.5:2.)
    @test vec(gains) ≈ [0., 2., 2., 3., 4.]
    saved_L = copy(q.sol.L)
    solve!(q, JuMPBackend(base; noise_order=1); init=q.sol, opts...)
    # Check the starting point, independently of whether the NLP repairs it.
    ini = q.ini
    @test ini.L ≈ saved_L
    h = 0.1
    P, Σ, L, K = vec(ini.p), vec(ini.σ), vec(ini.L), vec(ini.K)
    @test Σ[1] == 0
    for j in 2:11
        G = 0.25 + 0.04 * ini.x[j] + 0.03 * ini.u[j]
        HH = (0.2 + 0.02 * ini.x[j])^2 + 0.02^2*(P[j] + Σ[j])
        GG = G^2 + 0.04^2*P[j] + (0.04 - 0.03L[j])^2*Σ[j]
        @test JuMP.start_value(q.mod[:HHi][1,j]) ≈ inv(HH)
        @test K[j]*HH ≈ P[j] atol=1e-9
        @test P[j] - P[j-1] ≈ h*(GG - (0.5 + K[j])*P[j]) atol=1e-9
        @test Σ[j] - Σ[j-1] ≈ h*(K[j]*P[j] - (0.5 + 2L[j])*Σ[j]) atol=1e-9
    end
    @test is_solved(q)
    @test q.cost ≈ 3.54492315758 rtol=1e-6
    @test all(isfinite, q.sol.L)
    maps = prob.fun.noise_maps()
    @test length(maps.process) == length(maps.sensor) == 1
    @test maps === prob.fun.noise_maps()

    @testset "Complete covariance starts on build and update" begin
        noisy = JuMPBackend(base; noise_order=1)
        fresh = build_soffc(prob, noisy)
        build_iniguess(fresh, 0.6)
        switched = build_soffc(prob, base)
        build_iniguess(switched, 0.6; chance_bounds=false)
        solve!(switched, noisy; opts...)
        @test is_solved(switched)
        @test switched.ini.σ ≈ fresh.ini.σ
        @test switched.ini.p ≈ fresh.ini.p

        # Partial starts may contain a gain but no estimate covariance.
        old = switched.ini
        model = switched.mod
        for form in (build_soffc(prob, noisy), switched)
            form.ini = ContinuousTimeSOFFC.Iniguess(old.x, old.u, old.t, old.a, old.b,
                old.c, old.g, old.h; old.K, old.L, old.s, old.p)
            solve!(form; opts...)
            @test is_solved(form)
            @test form.ini.σ ≈ fresh.ini.σ
        end
        @test switched.mod === model
    end

    @test q.autoscale === true
    @test isfinite(first(simulate!(Traj(q; n=4), q; cost_approx=true)))
    solve!(q, ric; iterative=true, opts...)
    @test is_solved(q) && q.formulation === :cost_to_go
    @test q.cost ≈ J rtol=1e-6
end

@testset "Euler feedback and LQG cost" begin
    # Time-dependent coefficients expose a shift to the wrong end of an interval.
    prob = build_problem(; dim=(; N=11, nx=1, nu=1, nw=1, ny=1), T=1.0, x0=[0.3], P0=[0.045;;],
        dynamics=(x,u,t,p) -> ([(0.1+0.35t)*x[1] + (1+0.45t)*u[1]], [0.22+0.08t;;]),
        outputs=(x,t,p) -> ([(1+0.25t)*x[1]], [0.35+0.09t;;]),
        costs=(x,u,t,p) -> ((1+0.35t)*u[1]^2 + (0.2+0.6t)*x[1]^2, 1.2*(x[1]-1.6)^2))

    for disc in (:euler, :euler_implicit)
        ric, cov = map((:cost_to_go, :covariance)) do form
            q = build_soffc(prob, JuMPBackend(discretization=disc, formulation=form))
            solve!(q; init=0.6, tol=1e-9, print_iter=false)
            @test is_solved(q)
            q
        end
        @test ric.cost ≈ cov.cost atol=1e-8
        # The first explicit gain is immaterial because Σ₁ = 0.
        @test ric.sol.L[:,:,2:end] ≈ cov.sol.L[:,:,2:end] atol=1e-5
        N = prob.dim.N
        i, j = disc === :euler ? (N, N-1) : (1, 2)
        @test ric.sol.L[:,:,i] == ric.sol.L[:,:,j]

        lqg = build_lqg(ric)
        solve!(lqg; chance_bounds=true)
        @test stack(lqg.L) ≈ ric.sol.L atol=1e-7
        # Independently integrate the expected quadratic cost of the forward rollout.
        (; tspan, P, Σ, Q, Qf, R, L) = lqg
        running = [dot(Q[k], P[k]+Σ[k]) + dot(L[k]'*R[k]*L[k], Σ[k]) for k in eachindex(P)]
        J = dot(Qf, P[end]+Σ[end]) + ContinuousTimeSOFFC.integrate_cost(running, tspan, disc)
        @test lqg.cost ≈ J atol=1e-9

        # A continuous ODE solve samples S at the coefficient time.
        solve!(lqg; lqg_method=:ode)
        (; C, H, S) = lqg
        running = [tr(Q[k]*P[k]) + tr(S[k]*P[k]*C[k]' / (H[k]*H[k]') * C[k]*P[k]) for k in eachindex(P)]
        @test lqg.cost ≈ tr(Qf*P[end]) + ContinuousTimeSOFFC.integrate_cost(running, tspan, disc)
    end
end

@testset "Nonlinear state curvature with a constant control weight" begin
    # A cart-pole angle penalty gives nonlinear Q and quadratic L'RL.
    model = JuMP.Model()
    JuMP.@variable(model, θ)
    JuMP.@variable(model, L[1:1, 1:2])
    Q = SparseArrays.sparse([2], [2], [cos(θ)], 2, 2)
    R = [0.5;;]
    P = [0.2 0.0; 0.0 0.3]
    Σ = [0.4 0.1; 0.1 0.5]
    gain = [0.3 -0.2]
    values = Dict(θ => 0.4, L[1] => gain[1], L[2] => gain[2])
    for mixed in (nothing, reshape([0.1, 0.2], 2, 1))
        expr = ContinuousTimeSOFFC._covariance_cost(Q, R, mixed, L, P, Σ)
        V = [Matrix{Float64}(I, 2, 2); -gain]
        state = diagm([0.0, cos(0.4)])
        N = something(mixed, zeros(2, 1))
        expected = tr(state * P) + tr(V' * [state N; N' R] * V * Σ)
        @test JuMP.value(v -> values[v], expr) ≈ expected
    end
end

@testset "Mass matrix and first-order noise" begin
    # The second diffusion column vanishes even though M depends on x.
    args = (; dim=(;N=7, nx=1, nu=1, ny=1, nw=2), T=1.0, x0=[0.0], P0=[0.03;;],
        outputs=(x,t,p) -> (x, [0.2+0.02x[1];;]),
        costs=(x,u,t,p) -> (u[1]^2+0.2x[1]^2+0.2x[1]*u[1], (x[1]-1)^2))
    function implicit(x,u,t,p)
        m = 1 + 0.1x[1]^2
        return [m*u[1]], [m*(0.1+0.03u[1]) 0.0], [m;;]
    end
    explicit(x,u,t,p) = ([u[1]], [0.1+0.03u[1] 0.0])
    backend = JuMPBackend(noise_order=1, cross_terms=true, helper_path=:oracle)
    opt = (; init=0.4, print_iter=false, tol=1e-8)
    q = build_soffc(build_problem(; args..., dynamics=implicit), backend)
    solve!(q; opt...)
    @test is_solved(q)
    @test length(q.fun.noise_maps().process) == 1
    @test length(q.mod.ext[:noise_starts]) == 7
    for (D, _, _) in q.mod.ext[:noise_starts]
        @test JuMP.start_value.(D) ≈ [0.0 0.03] atol=1e-10
    end
    reference = build_soffc(build_problem(; args..., dynamics=explicit), backend)
    solve!(reference; opt...)
    @test is_solved(reference)
    @test q.cost ≈ reference.cost atol=1e-6
end

@testset "Direct covariance solver defaults" begin
    prob = build_problem(; dim=(;N=6, nx=1, nu=1, ny=1, nw=1), T=1., x0=[0.], P0=[0.03;;],
        dynamics=(x,u,t,p) -> ([u[1]], [0.1;;]), outputs=(x,t,p) -> (x, [0.2;;]),
        costs=(x,u,t,p) -> (u[1]^2, (x[1]-1)^2))
    q = build_soffc(prob, JuMPBackend(optim=:madnlp, noise_order=1))
    solve!(q; init=0.4, print_iter=false, autoscale=:auto, tol=nothing)
    @test is_solved(q) && q.autoscale
    @test JuMP.unsafe_backend(q.mod).solver.opt.bound_push == 1e-8
    solve!(q; warm_start=false, print_iter=false)
    @test JuMP.unsafe_backend(q.mod).solver.opt.bound_push == 1e-2
end

@testset "Nonlinear state-control curvature" begin
    args = (; dim=(;N=9,nx=1,nu=1,ny=1,nw=1), T=1., x0=[0.], P0=[0.03;;],
        dynamics=(x,u,t,p) -> ([u[1]], [0.1;;]), outputs=(x,t,p) -> (x, [0.2;;]))
    for weight in (0.,0.05)
        prob = build_problem(; args..., costs=(x,u,t,p) ->
            ((1+weight*x[1]^2)*u[1]^2 + 0.2sin(x[1])*u[1] + x[1]^2, (x[1]-1)^2))
        backend = JuMPBackend(cross_terms=true)
        ref = build_soffc(prob, JuMPBackend(backend; formulation=:covariance))
        solve!(ref; init=0.3, tol=1e-8, print_iter=false)
        @test is_solved(ref)
        for chol in (false,true)
            ric = build_soffc(prob, JuMPBackend(backend; helper_path=chol ? :oracle : :tracing))
            solve!(ric; init=0.3, chol, tol=1e-8, print_iter=false)
            @test is_solved(ric) && ric.formulation === :cost_to_go
            @test haskey(ric.mod, :Ri) == !iszero(weight)
            @test ric.cost ≈ ref.cost atol=1e-6
        end
    end
end

@testset "Covariance completion after a nominal start" begin
    prob = build_problem(; dim=(;N=11,Nmeshes=5,Nnodes=2,nx=1,nu=1,ny=1,nw=1),
        T=1., x0=[0.], P0=[0.03;;], dynamics=(x,u,t,p) -> ([u[1]], [0.1;;]),
        outputs=(x,t,p) -> (x, [0.2+0.02x[1];;]),
        costs=(x,u,t,p) -> (u[1]^2 + 0.2x[1]*u[1]+x[1]^2, (x[1]-1)^2))
    q = build_soffc(prob)
    build_iniguess(q, 0.6; chance_bounds=false)
    backend = JuMPBackend(noise_order=1, cross_terms=true)
    solve!(q, backend; print_iter=false)
    @test is_solved(q)
    @test all(isfinite, q.ini.σ)
    @test all(isfinite, JuMP.start_value.(q.mod[:HHi]))
    radau = JuMPBackend(backend; discretization=:gaussradau_backward, helper_path=:oracle)
    solve!(q, radau; init=q.sol, chol=true, print_iter=false)
    @test is_solved(q)
    @test JuMP.fix_value(q.mod[:gain][1,1,1]) == 0
end
