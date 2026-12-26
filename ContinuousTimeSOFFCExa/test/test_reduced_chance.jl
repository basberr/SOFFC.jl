@testset "Reduced KKT state chance constraints" begin
    ex = ChanceProblems

    @testset "Moving disk" begin
        r = ex.obstacle_solve(:eliminated,21)
        @test r.status == :SOLVE_SUCCEEDED
        @test r.violation <= 2e-6
        @test maximum(r.solution.x[2,:]) > .23

        # A small rebound after a large decrease need not imply oscillation.
        p,events = ex.obstacle_case(321)
        fine = solve_chance(p;events...,guess=ex.disk_start(321),gain_policy=:explicit,
                            substeps=3,tol=1e-7,max_iter=300)
        @test fine.status == :SOLVE_SUCCEEDED
        @test max(fine.residual,fine.price_residual,fine.violation) <= 1e-6
        @test fine.objective ≈ 1.29336 atol=1e-4
    end

    @testset "Fixed initial margin within tolerance" begin
        p = ex.integrator(9)
        p.data.P0 .= 0
        # The variance floor gives a small positive, immutable margin.
        path(x,t,p) = x[1] - 4t
        for policy in (:eliminated,:explicit), update in (:auto,:anderson,:coupled)
            r = solve_chance(p; chance_path=path,path_probability=.8,gain_policy=policy,
                             chance_update=update,max_outer=3,warm_start=true,
                             x_guess=zeros(1,9),u_guess=zeros(1,8))
            @test r.status === :SOLVE_SUCCEEDED
            @test length(r.history) == 1
            @test 0 < r.margins[1] <= 1e-6
            @test iszero(r.multipliers[1]) && iszero(r.price_residual)
        end
        @test_throws ArgumentError solve_chance(p;chance_path=path,path_probability=.95)
    end

    @testset "Feedback-sensitive path bound" begin
        # The lower bound is initially feasible. Later, the growing estimate
        # variance activates it and the feedback response can reverse the update.
        p = ex.integrator(21)
        r = solve_chance(p; chance_path=(x,t,p)->-x[1]-.25, path_probability=.95,
            gain_policy=:eliminated, substeps=3,
            tol=1e-7, chance_tol=2e-6, max_iter=150)
        @test r.status == :SOLVE_SUCCEEDED
        @test max(r.violation,r.residual,r.price_residual) <= 2e-6
        @test first(r.history).update === :lagged
        @test any(h -> h.update === :anderson && h.inner_tol > 1e-7, r.history)
        @test last(r.history).inner_tol == r.solution.engine.cache[].solver.opt.tol == 1e-7
        s = r.solution
        @test psd_report(s).ok
        expected = @. -s.x - .25 + ex.κ * sqrt(s.P + s.Σ + 1e-12)
        @test r.margins ≈ vec(expected) atol=1e-10
        @test maximum(r.multipliers) > .1
    end

    @testset "Chance solves" begin
        p = ex.integrator(21)
        ref = ex.reference()
        @test_throws ArgumentError solve_chance(build_soffc(11);chance_path=ex.path)
        @test_throws ArgumentError solve_chance(p)
        @test_throws ArgumentError solve_chance(p;chance_bounds=true)
        @test_throws ArgumentError solve_chance(p;chance_terminal=ex.terminal)
        @test_throws ArgumentError solve_chance(p;chance_terminal=InRegion(ex.terminal,Interval(-Inf,0.)),terminal_probability=[.95])
        @test_throws ArgumentError solve_chance(p;chance_path=ex.path,path_probability=1.)
        @test_throws DimensionMismatch solve_chance(p;chance_path=ex.path,path_probability=[.9,.95])
        @test_throws ArgumentError solve_chance(p;chance_path=ex.path,gain_policy=:eliminated,L_lb=zeros(1,1))
        opts = (;chance_terminal=InRegion(ex.terminal,Interval(-Inf,0.)),terminal_probability=.95,tol=1e-7,
                chance_tol=2e-6,substeps=3,max_iter=150)
        @test_throws ArgumentError solve_chance(p;chance_path=ex.terminal)
        # Both mean inequalities hold. Only the second tail fails at t=0.
        bounds(x,t,p) = [x[1]-1, -x[1]-.15]
        for method in (:reduced_kkt,:full_kkt)
            @test_throws "component 2, probability 0.95, margin" solve_chance(p;
                method,chance_path=bounds,path_probability=[.9,.95])
        end
        inactive = solve_chance(p;chance_path=(x,t,p)->saturation(x[1])-2.,gain_policy=:eliminated)
        @test inactive.status == :SOLVE_SUCCEEDED
        @test all(iszero,inactive.multipliers)
        @test length(inactive.history) == 1
        @test inactive.objective ≈ inactive.solution.objective
        limited = solve_chance(p;opts...,max_outer=1)
        @test limited.status == :OUTER_LIMIT
        @test limited.solution.status == :SOLVE_SUCCEEDED
        @test_throws "use solve_chance" resolve!(limited.solution.engine)
        @test limited.violation > opts.chance_tol
        for gain_policy in (:eliminated,:explicit)
            r = solve_chance(p;opts...,gain_policy)
            s = r.solution
            @test r.status == :SOLVE_SUCCEEDED
            @test r.violation <= opts.chance_tol
            @test only(r.margins) ≈ .2-s.x[end]+ex.κ*sqrt(s.P[end]+s.Σ[end]+1e-12) atol=1e-10
            @test only(r.multipliers) ≈ ref.μ atol=.002
            @test r.objective ≈ ref.J atol=.0002
            @test s.x[end] ≈ ref.m atol=.0004
            @test s.Σ[end] ≈ ref.Σ atol=.0001
            @test s.L[end] > 4
            mixed = solve_chance(p;opts...,gain_policy,chance_update=:anderson)
            @test mixed.status == :SOLVE_SUCCEEDED
            @test mixed.objective ≈ r.objective atol=5e-6
            @test only(mixed.multipliers) ≈ ref.μ atol=.002
            @test max(mixed.residual,mixed.price_residual) <= opts.chance_tol
            @test all(h -> h.penalty == 10., mixed.history)
            if gain_policy === :eliminated
                @test s.engine.nvar == s.engine.nominal.nvar
                @test only(s.nlp.L(1.)) ≈ ref.w atol=.01
                @test only(s.nlp.S(1.)) ≈ only(s.nlp.L(1.))
                @test only(s.nlp.S(.999)) ≈ only(s.nlp.L(.999)) atol=5e-4
            end
            both = solve_chance(p;opts...,gain_policy,chance_path=ex.path,path_probability=.95)
            @test both.status == :SOLVE_SUCCEEDED
            @test both.objective > r.objective
            @test length(both.margins) == 22
            @test maximum(both.margins) <= opts.chance_tol
            @test maximum(both.multipliers[1:end-1]) > 0
            @test both.multipliers[end] > 0
            coupled = solve_chance(p;opts...,gain_policy,chance_path=ex.path,
                path_probability=.95,chance_update=:coupled)
            @test coupled.status == :SOLVE_SUCCEEDED
            @test coupled.objective ≈ both.objective atol=1e-5
            first_order = solve_chance(ex.integrator(21;order=1);opts...,gain_policy,
                chance_path=ex.path,path_probability=.95)
            @test first_order.status == :SOLVE_SUCCEEDED
            @test first_order.violation <= opts.chance_tol
            @test first_order.objective ≈ .3527 atol=.0003
        end
    end
end
