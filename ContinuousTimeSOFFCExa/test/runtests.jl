using Test
using LinearAlgebra
using Random
using KernelAbstractions
using MadNLP
using ContinuousTimeSOFFCExa

include("plant.jl")
include("chance_problems.jl")

@testset "ContinuousTimeSOFFCExa" verbose=true begin
    include("test_problems.jl")
    include("test_initial_mean.jl")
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
    include("test_chance.jl")

    # The solver comparisons compile many additional problem and callback types.
    if get(ENV, "SOFFC_EXTENDED_TESTS", "false") == "true"
        @testset "Extended solver comparisons" begin
            include("test_float32_variants.jl")
            include("test_free_chance.jl")
            include("test_reduced_chance.jl")
            include("test_full_chance.jl")
            include("test_regions.jl")
        end
    end
end
