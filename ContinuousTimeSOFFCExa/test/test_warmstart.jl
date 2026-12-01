# complete_guess: shape, the boundary pin, PSD projection, and that a solve from
# it needs fewer iterations than one with P/S left at their defaults.

@testset "complete_guess: shape and boundary" begin
    prob = build_soffc(21)
    sol_det = solve(build_det(21); linear_solver=:mumps, max_iter=200, tol=1e-8,
        print_level=MadNLP.ERROR)
    guess = complete_guess(prob, states(sol_det), controls(sol_det))

    @test size(guess.P) == (3, 21)   # np = nx(nx+1)/2 = 3, N = 21
    @test size(guess.S) == (3, 21)
    # P is pinned at P0 at the initial node; nothing upstream of it may move it.
    @test guess.P[:, 1] == pack_vech(Matrix(prob.data.P0))

    # A :det problem carries no second moments: complete_guess is a no-op that
    # still returns something `solve(...; guess=...)` can consume, so one call
    # site serves every kind without branching on it.
    g_det = complete_guess(build_det(21), states(sol_det), controls(sol_det))
    @test isempty(g_det.P) && isempty(g_det.S)
    @test g_det.x == guess.x   # same mean trajectory either way
end

@testset "complete_guess: PSD projection" begin
    prob = build_soffc(21)
    sol_det = solve(build_det(21); linear_solver=:mumps, max_iter=200, tol=1e-8,
        print_level=MadNLP.ERROR)
    guess = complete_guess(prob, states(sol_det), controls(sol_det); project=true)
    for t in axes(guess.P, 2)
        @test eigmin(unpack_P(guess.P[:, t], 2)) >= -1e-10
    end
    for t in axes(guess.S, 2)
        @test eigmin(unpack_P(guess.S[:, t], 2)) >= -1e-10
    end
end

@testset "complete_guess: converges in far fewer iterations than the P/S-blind guess" begin
    prob = build_soffc(21)
    sol_det = solve(build_det(21); linear_solver=:mumps, max_iter=200, tol=1e-8,
        print_level=MadNLP.ERROR)
    guess = complete_guess(prob, states(sol_det), controls(sol_det))

    sol_good = solve(prob; guess=guess, linear_solver=:mumps, max_iter=500,
        tol=1e-8, print_level=MadNLP.ERROR)
    # `guess = sol_det` has no P/S: they stay at their (bad) defaults.
    sol_blind = solve(prob; guess=sol_det, linear_solver=:mumps, max_iter=500,
        tol=1e-8, print_level=MadNLP.ERROR)

    @test sol_good.status == :SOLVE_SUCCEEDED
    @test sol_good.iter < sol_blind.iter
end
