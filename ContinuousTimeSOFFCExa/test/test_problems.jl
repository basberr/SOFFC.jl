# Problem construction: dimensions, kind, which second moments each kind
# carries, and the SOFFCProblem positional (g, H) API.

@testset "problem construction" begin
    d = plant_data(11)
    @test d.nx == 2 && d.nu == 1 && d.nw == 1 && d.ny == 1 && d.N == 11

    det = build_det(11)
    sooc = build_sooc(11)
    soffc = build_soffc(11)

    @test kind_of(det) === :det
    @test kind_of(sooc) === :sooc
    @test kind_of(soffc) === :soffc

    @test !ContinuousTimeSOFFCExa._hasP(det)
    @test ContinuousTimeSOFFCExa._hasP(sooc)
    @test ContinuousTimeSOFFCExa._hasP(soffc)
    @test !ContinuousTimeSOFFCExa._hasW(det)
    @test !ContinuousTimeSOFFCExa._hasW(sooc)
    @test ContinuousTimeSOFFCExa._hasW(soffc)

    # `g`/`H` positional; `H = nothing` still means the identity noise model,
    # it must simply be given rather than omitted.
    soffc_default_H = SOFFCProblem(plant_data(11), f_plant, G_plant, g_plant, nothing,
        ell_plant, phi_plant; mass_matrix=M_plant)
    @test soffc_default_H.H === nothing

    # `mass_matrix` stays an independently omittable keyword; `jg`, `Q`, `R` no
    # longer exist at all -- every one of them has exactly one mathematically
    # correct value given `g`/`l`, so the module always derives it.
    soffc_no_mass = SOFFCProblem(plant_data(11), f_plant, G_plant, g_plant, H_plant,
        ell_plant, phi_plant)
    @test soffc_no_mass.mass_matrix === nothing
    @test !hasproperty(soffc_no_mass, :jg)
    @test !hasproperty(soffc_no_mass, :Q)
    @test !hasproperty(soffc_no_mass, :R)
end

@testset "Packed symmetric indices" begin
    for n in (1, 2, 5)
        rows, cols, positions = ContinuousTimeSOFFCExa._vech_indices(n)
        @test issymmetric(positions)
        @test pack_vech(positions) == eachindex(rows)
        @test all(rows .>= cols)
        @test positions[CartesianIndex.(rows, cols)] == eachindex(rows)
    end
end
