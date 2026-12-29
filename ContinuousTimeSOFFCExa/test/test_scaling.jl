# Scaling: the exact power-of-two congruence, and the envelope extension that
# widens it using an LQG (Newton-Sylvester Riccati) trajectory.

@testset "autoscale!: unit scales on a fresh engine" begin
    prob = build_soffc(11)

    # Automatic scaling happens in build_solver, after the guess is available.
    e0 = Engine(prob)
    @test all(==(1.0), scales_P(e0))
    @test all(==(1.0), scales_S(e0))

    e = Engine(prob)
    sc = autoscale!(e; target=:both)
    @test all(x -> x > 0 && isfinite(x), sc.sP)
    @test all(x -> x > 0 && isfinite(x), sc.sS)
    # Every scale factor is a power of two (possibly negative): an exponent
    # shift, exact in floating point.
    @test all(x -> isinteger(log2(x)), sc.sP)
    @test scales_P(e) == sc.sP
    @test scales_S(e) == sc.sS

    # `target = :none` COMPUTES nothing for either block -- it is not a reset:
    # `set_scales!` only ever WRITES a block it is given, so a block target
    # leaves out (here, both) simply keeps whatever was last installed.
    sc0 = autoscale!(e; target=:none)
    @test sc0.sP === nothing && sc0.sS === nothing
    @test scales_P(e) == sc.sP   # unchanged from the :both call above
    @test scales_S(e) == sc.sS
end

@testset "autoscale selects moment blocks and preserves the others" begin
    prob = build_soffc(11)
    ref = autoscale!(Engine(prob))
    initial_P, initial_S = fill(4.0, 3), fill(0.5, 3)
    for (mode, expected_P, expected_S) in ((:P, ref.sP, initial_S), (:S, initial_P, ref.sS),
                                          (true, ref.sP, ref.sS), (false, initial_P, initial_S))
        e = Engine(prob)
        set_scales!(e; sP=initial_P, sS=initial_S)
        build_solver(prob; engine=e, autoscale=mode)
        @test scales_P(e) == expected_P
        @test scales_S(e) == expected_S
    end
end

@testset "Removed scaling keywords give migration guidance" begin
    prob = build_soffc(11)
    e = Engine(prob)
    for option in ((; scale_P=true), (; scale_S=false))
        @test_throws "Use autoscale" autoscale!(e; option...)
        for method in (:full_kkt, :reduced_kkt)
            @test_throws "Use autoscale" solve(prob; method, option...)
            @test_throws "Use autoscale" build_solver(prob; method, option...)
            @test_throws "Use autoscale" solve_chance(prob; method, option...)
        end
    end
    @test all(isone, scales_P(e)) && all(isone, scales_S(e))
end

@testset "autoscale!: envelope widens, never narrows" begin
    prob = build_soffc(21)
    sol_det = solve(build_det(21); linear_solver=:mumps, max_iter=200, tol=1e-8,
        print_level=MadNLP.ERROR)
    guess = complete_guess(prob, states(sol_det), controls(sol_det))

    e1 = Engine(prob)
    boundary = autoscale!(e1; target=:both)
    e2 = Engine(prob)
    envelope = autoscale!(e2; target=:both, P_guess=guess.P, S_guess=guess.S)

    # `_envelope_diag` takes a componentwise MAX against the boundary value, so
    # the resulting scale can only be >= the boundary-only one at every entry.
    @test all(envelope.sP .>= boundary.sP)
    @test all(envelope.sS .>= boundary.sS)

    # An all-zero trajectory changes nothing: max(boundary, 0) == boundary.
    e3 = Engine(prob)
    flat = autoscale!(e3; target=:both, P_guess=zeros(size(guess.P)),
        S_guess=zeros(size(guess.S)))
    @test flat.sP == boundary.sP
    @test flat.sS == boundary.sS
end

@testset "autoscale=true, end to end: SOLVES to the same answer as unscaled" begin
    # Scaling is an exact change of variables: the solve must not move.
    N = 21
    prob = build_soffc(N)

    sol_plain = solve(prob; linear_solver=:mumps, max_iter=200, tol=1e-8,
        print_level=MadNLP.ERROR, autoscale=false)
    @test sol_plain.status == :SOLVE_SUCCEEDED

    sol_scaled = solve(prob; linear_solver=:mumps, max_iter=200, tol=1e-8,
        print_level=MadNLP.ERROR, autoscale=true)
    @test sol_scaled.status == :SOLVE_SUCCEEDED

    # Reported in physical units either way.
    @test isapprox(sol_scaled.objective, sol_plain.objective; rtol=1e-5)
    @test isapprox(states(sol_scaled), states(sol_plain); rtol=1e-4, atol=1e-6)
    @test isapprox(controls(sol_scaled), controls(sol_plain); rtol=1e-4, atol=1e-6)
    @test isapprox(psdstates_cov(sol_scaled, N), psdstates_cov(sol_plain, N);
        rtol=1e-3, atol=1e-8)

    r = psd_report(sol_scaled)
    @test r.ok
end

@testset "Full KKT automatic solver and moment scales" begin
    ct = ContinuousTimeSOFFCExa
    p = build_soffc(11)
    s = solve(p)
    @test s.status == :SOLVE_SUCCEEDED
    @test s.engine.cache[].solver.kkt.linear_solver isa ct.SweepSolver
    ref = autoscale!(Engine(p))
    @test scales_P(s.engine) == ref.sP != ones(3)
    @test scales_S(s.engine) == ref.sS != ones(3)
    @test build_solver(build_sooc(11)).kkt.linear_solver isa ct.SweepSolver
    @test is_mumps(build_solver(build_det(11)).kkt.linear_solver)
    @test is_mumps(build_solver(p; nlp_scaling=true).kkt.linear_solver)
    e = Engine(p)
    @test is_mumps(build_solver(p; engine=e, linear_solver=:mumps).kkt.linear_solver)
    @test all(isone, scales_P(e)) && all(isone, scales_S(e))
    plain = solve(p; method=:full_kkt, autoscale=false)
    @test plain.status == :SOLVE_SUCCEEDED
    @test all(isone, scales_P(plain.engine)) && all(isone, scales_S(plain.engine))
    restarted = solve(p; warm=warm_state(plain))
    @test restarted.status == :SOLVE_SUCCEEDED
    @test all(isone, scales_P(restarted.engine)) && all(isone, scales_S(restarted.engine))
    set_scales!(e; sP=fill(4.,3))
    build_solver(p; engine=e)
    @test scales_P(e) == fill(4.,3)
end

@testset "set_scales!: explicit factors round-trip" begin
    prob = build_soffc(11)
    e = Engine(prob)
    np = ContinuousTimeSOFFCExa._np(2)
    sP = fill(4.0, np)
    sS = fill(0.5, np)
    set_scales!(e; sP=sP, sS=sS)
    @test scales_P(e) == sP
    @test scales_S(e) == sS
    @test_throws Exception set_scales!(e; sP=fill(-1.0, np))
end

@testset "_scale_from_diag: negligible diagonals are left unscaled" begin
    sfd = ContinuousTimeSOFFCExa._scale_from_diag
    @test sfd([1e-60, 1.0], 2)[1] == 1.0                                  # noise ≤ rtol·max
    @test sfd([1e-5, 1.0], 2)[1] == 2.0^round(log2(sqrt(1e-5)))           # small but real
    @test sfd([0.0, 4.0], 2) == [1.0, 2.0] && all(==(1.0), sfd([0.0, 0.0], 2))
    @test sfd([NaN, 1.0], 2)[1] == 1.0 && sfd([Inf, 1.0], 2)[1] == 1.0
end

@testset "Scale changes and per-solve restart state" begin
    ct = ContinuousTimeSOFFCExa
    p = build_soffc(11)
    sol = solve(p; linear_solver=:sweeps, autoscale=false)
    e = sol.engine
    ca = e.cache[]
    r = ca.solver.intermediate_callback
    S = ct._unwrap_ls(ca.solver.kkt.linear_solver)
    r.tried = r.accepted = 1000
    r.last_k = 1
    S.cnt.nsolve = 1000
    set_scales!(e; sP=scales_P(e))
    @test e.cache[] === ca
    again = resolve!(e)
    @test again.status == :SOLVE_SUCCEEDED
    @test restoration_stats(e).tried == restoration_stats(e).accepted == 0
    @test r.last_k < 0 && sweep_stats(e).solves < 1000
    @test_throws ErrorException set_scales!(e; sP=fill(4.,3), sS=zeros(3))
    @test all(isone, scales_P(e)) && e.cache[] !== nothing
    set_scales!(e; sP=fill(4.,3))
    @test_throws ErrorException resolve!(e)
    @test_throws ErrorException warm_state(e)
    rebuilt = solve(p; engine=e, autoscale=false)
    @test rebuilt.P ≈ sol.P rtol=1e-5
    set_scales!(e; sS=[1.,2.,1.])
    @test_throws ArgumentError build_solver(p; engine=e, linear_solver=:sweeps)
    @test is_mumps(build_solver(p; engine=e).kkt.linear_solver)
end
