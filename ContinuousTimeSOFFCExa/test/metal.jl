# Optional hardware test. Run in an environment with Metal, SparseDirectSolver,
# MadNLP 0.12, KernelAbstractions and the local ContinuousTimeSOFFCExa package.
using Test, Metal, SparseDirectSolver, KernelAbstractions, MadNLP
using ContinuousTimeSOFFCExa
include("plant.jl")
include("experiments/chance_constraints.jl")

@kernel function check_psd!(ok,X)
    i = @index(Global)
    A = view(X,:,:,i)
    shift = ContinuousTimeSOFFCExa._psd_shift(Float32,A[1,1]+A[2,2])
    ok[i] = ContinuousTimeSOFFCExa._device_psd!(A,shift)
end

@testset "Metal rank-one covariance domain" begin
    matrices = vec([Float32[a*a a*b; a*b b*b] for a in 1:64, b in 1:64])
    push!(matrices,Float32[81 45; 45 24])
    ok = Metal.zeros(Bool,length(matrices))
    X = Metal.MtlArray(stack(matrices))
    check_psd!(Metal.MetalBackend())(ok,X;ndrange=length(matrices))
    @test Array(ok) == [trues(length(matrices)-1);false]
end

@testset "Metal with host evaluation" begin
    @test Metal.functional()
    backend = Metal.MetalBackend()
    p = build_soffc(11)
    for method in (:reduced_kkt,:full_kkt)
        cpu = solve(p;method,eltype=Float32)
        gpu = solve(p;method,backend,eval_on=:host)
        @test cpu.status === gpu.status === :SOLVE_SUCCEEDED
        @test eltype(gpu.stats.solution) === Float32
        @test gpu.objective ≈ cpu.objective rtol=1e-4
        @test gpu.x ≈ cpu.x rtol=1e-3
        @test gpu.P ≈ cpu.P rtol=1e-3
        if method === :reduced_kkt
            base = gpu.engine.cache[].solver.kkt.linear_solver.base
            @test base.device_values isa Metal.MtlVector{Float32}
            @test gpu.stats.solution isa Vector{Float32}
        else
            @test gpu.stats.solution isa Metal.MtlVector{Float32}
        end
    end

    target = InRegion(ChanceExperiment.terminal,Interval(-Inf,0.))
    for method in (:reduced_kkt,:full_kkt)
        result = solve_chance(ChanceExperiment.integrator(21);method,backend,eval_on=:host,
            chance_terminal=target,terminal_probability=.95)
        @test result.status === :SOLVE_SUCCEEDED
        @test result.violation <= 1e-4
        @test result.objective ≈ ChanceExperiment.reference().J rtol=.02
    end
end

@testset "Metal solver selection" begin
    backend = Metal.MetalBackend()
    p = build_det(11)
    @test_throws "eval_on=:host or :auto" solve(p;method=:reduced_kkt,backend,eval_on=:device)
    for eval_on in (:host,:device)
        @test_throws "requires a CPU backend" solve(p;backend,eval_on,linear_solver=:sweeps)
    end
    # The default reduced route keeps MadNLP and the exact Hessian on the CPU.
    cpu = solve(p;method=:reduced_kkt,eltype=Float32)
    gpu = solve(p;method=:reduced_kkt,backend)
    @test gpu.stats.solution isa Vector{Float32}
    @test gpu.engine.cache[].solver.kkt.linear_solver.base.device_values isa Metal.MtlVector{Float32}
    @test gpu.status === cpu.status === :SOLVE_SUCCEEDED
    @test gpu.objective ≈ cpu.objective rtol=1e-4
end

@testset "Metal full KKT device evaluation" begin
    backend = Metal.MetalBackend()
    G(x,u,t) = reshape([0.,1.0+.01u[1]],2,1)
    cov = SOFFCProblem(plant_data(11),f_plant,G,g_plant,H_plant,ell_plant,phi_plant;
                       mass_matrix=M_plant,noise_order=1)
    for p in (build_sooc(11),build_soffc(11),cov)
        cpu = solve(p;eltype=Float32)
        gpu = solve(p;backend,eval_on=:device)
        @test gpu.stats.solution isa Metal.MtlVector{Float32}
        @test gpu.status === cpu.status === :SOLVE_SUCCEEDED
        @test gpu.objective ≈ cpu.objective rtol=2e-4
        @test gpu.P ≈ cpu.P rtol=2e-3
    end

    target = InRegion((x,t,p)->x[1],Interval(.2,1.))
    r = solve_chance(ChanceExperiment.integrator(11);backend,method=:full_kkt,eval_on=:device,
        chance_terminal=target,terminal_probability=.95,chance_path=ChanceExperiment.path,
        path_probability=.90)
    @test r.status === :SOLVE_SUCCEEDED
    @test r.violation <= 1e-4
    @test last(r.history).hit ≈ .95 atol=1e-4
end
