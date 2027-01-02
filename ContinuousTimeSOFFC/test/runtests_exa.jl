# Test the optional bridge from the repository root without a benchmark environment.
module ExaBridgeTests
using Test, ContinuousTimeSOFFC
import ContinuousTimeSOFFCExa

@testset "ContinuousTimeSOFFC and Exa" verbose=true begin
    original = ContinuousTimeSOFFC.DIR_REF[]
    try
        set_directories(mktempdir())
        Base.include(Module(:ExaBackendTests), joinpath(@__DIR__, "test_exa_backend.jl"))
        include("test_exa_reduced.jl")
        include("test_exa_chance.jl")
        include("test_exa_constraints.jl")
        include("test_boundary.jl")
        @testset "test_readme_soffc_exa.jl" begin
            m = Module(:ReadmeSoffcExa)
            Base.include(m, joinpath(@__DIR__, "test_readme_soffc_exa.jl"))
            @test is_solved(m.deter)
            @test is_solved(m.soffc)
        end
    finally
        set_directories(original)
    end
end
end
