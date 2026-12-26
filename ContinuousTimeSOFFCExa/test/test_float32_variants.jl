@testset "Float32 reduced KKT variants" begin
    cov = SOFFCProblem(plant_data(11),f_plant,(x,u,t)->reshape([0.,1.0+.01u[1]],2,1),
        g_plant,H_plant,ell_plant,phi_plant;mass_matrix=M_plant,noise_order=1)
    free = SOFFCProblem(plant_data(11;Tmin=1.,Tmax=3.),f_plant,G_plant,g_plant,H_plant,
        ell_plant,phi_plant;mass_matrix=M_plant)
    for (p,opts) in ((build_det(11),(;)), (build_sooc(11),(;)),
                     (build_soffc(11),(;hessian=:exact)), (free,(;)),
                     (cov,(;gain_policy=:eliminated)), (cov,(;gain_policy=:explicit)))
        check_reduced_float32(p; opts...)
    end
end

@testset "Float32 chance constraints" begin
    p = ChanceProblems.integrator(21)
    target = InRegion(ChanceProblems.terminal,Interval(-Inf,0.))
    for (method,linear_solver) in ((:reduced_kkt,:auto),(:full_kkt,:mumps),(:full_kkt,:sweeps))
        result = solve_chance(p;method,linear_solver,eltype=Float32,
            chance_terminal=target,terminal_probability=.95)
        @test result.status === :SOLVE_SUCCEEDED
        @test result.violation <= 1e-4
        @test eltype(result.solution.stats.solution) === Float32
        @test result.objective ≈ ChanceProblems.reference().J rtol=0.02
    end
end
