using Test
using LinearAlgebra
using Random
using KernelAbstractions
using MadNLP
using ContinuousTimeSOFFCExa

include("plant.jl")
include("experiments/chance_constraints.jl")

@testset "ContinuousTimeSOFFCExa" verbose=true begin
    include("test_problems.jl")
    include("test_lifting.jl")
    include("test_solve.jl")
    include("test_scaling.jl")
    include("test_warmstart.jl")
    include("test_optional_blocks.jl")
    include("test_params.jl")
    include("test_live_data.jl")
    include("test_backend.jl")
    include("test_regressions.jl")
    include("test_costs.jl")
    include("test_covariance.jl")
    include("test_noise_order.jl")
    include("test_sweeps.jl")
    include("test_restoration.jl")
    include("test_float32.jl")
    include("test_reduced_chain.jl")
    include("test_reduced_kernels.jl")
    include("test_reduced.jl")
    include("test_reduced_grid.jl")
    include("test_free_covariance.jl")
    include("test_free_chance.jl")
    include("test_chance.jl")
    include("test_full_chance.jl")
    include("test_regions.jl")
    include("problems/double_cartpole.jl")
    if get(ENV, "SOFFC_PROBLEM_TESTS", "false") == "true"
        @testset "problems" begin
            for f in ("inverted_forearm.jl", "cartpole.jl")
                include(joinpath("problems", f))
            end
            include("problems/planar_arm.jl")
            PlanarArmProblem.runtests()
        end
    end
end
