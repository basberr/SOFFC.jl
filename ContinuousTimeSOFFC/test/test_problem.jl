import Random, JuMP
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
    soffc = build_soffc(prob; S_max=[5.0;;], Σ_max=[1.0;;])
    for q in (sooc, soffc)
        solve!(q; init=0.0, print_iter=false)
        @test is_solved(q)
        @test q.sol.x[1,1] ≈ 1.0
    end
    @test soffc.sol.σ !== nothing
    solve!(sooc; init=0.0, chol=true, print_iter=false)
    @test is_solved(sooc) && maximum(sooc.sol.p) <= 0.1
    solve!(soffc; init=0.0, chol=true, print_iter=false)
    @test is_solved(soffc) && maximum(soffc.sol.σ) <= 1.0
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
