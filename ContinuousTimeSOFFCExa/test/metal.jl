# Optional hardware test. Run in an environment with Metal, SparseDirectSolver,
# MadNLP 0.12, KernelAbstractions and the local ContinuousTimeSOFFCExa package.
using Test, Metal, SparseDirectSolver, KernelAbstractions, MadNLP
using ContinuousTimeSOFFCExa
include("plant.jl")
include("experiments/chance_constraints.jl")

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

@testset "Metal reduced deterministic device evaluation" begin
    method = :reduced_kkt
    backend = Metal.MetalBackend()
    free = DetProblem(plant_data(11;Tmin=1.,Tmax=3.),f_plant,ell_plant,phi_plant;
                      mass_matrix=M_plant)
    # The free-time plant has two local minima. Start both backends in
    # the same basin so this test compares trajectories at the same minimum.
    for (p,tf_guess) in ((build_det(11),nothing),(free,2.95))
        cpu = solve(p;method,eltype=Float32,tf_guess)
        gpu = solve(p;method,backend,eval_on=:device,tf_guess)
        @test gpu.stats.solution isa Metal.MtlVector{Float32}
        @test gpu.engine.nominal.backend === backend
        @test gpu.status === cpu.status === :SOLVE_SUCCEEDED
        @test gpu.objective ≈ cpu.objective rtol=1e-4
        @test gpu.tf ≈ cpu.tf rtol=1e-3
        @test gpu.x ≈ cpu.x rtol=1e-3
        @test gpu.u ≈ cpu.u rtol=2e-3
        @test warm_state(gpu).x isa Vector
        for e in (cpu.engine,gpu.engine)
            update_boundary!(e;x0=[0.99,0.])
        end
        ref = resolve!(cpu.engine)
        warm = resolve!(gpu.engine)
        @test warm.status === ref.status === :SOLVE_SUCCEEDED
        @test warm.objective ≈ ref.objective rtol=1e-4
    end
end
