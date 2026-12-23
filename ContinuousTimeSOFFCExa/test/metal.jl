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
