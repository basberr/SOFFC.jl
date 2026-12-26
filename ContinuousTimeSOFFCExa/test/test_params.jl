# Declared scalar parameters: one symbolic trace serves a whole sweep.  Values live
# in the engine's parameter vector, which both the constraint kernels and the
# objective read, so `update_params!` must move both -- `ru` below appears only in
# the cost, `kk` only in the dynamics.

const PAR_N = 15

par_data(; kw...) = ProblemData(; problem_name="test_plant_par", nx=2, nu=1, nw=1,
    ny=1, N=PAR_N, T=2.0, x0=[1.0, 0.0], P0=1e-4 * Matrix(1.0I, 2, 2),
    params=(kk=3.0, ru=0.1), x_lb=[-10.0, -10.0], x_ub=[10.0, 10.0],
    u_lb=[-50.0], u_ub=[50.0], kw...)

# The parameterised forms of the shared plant: `kk` is the spring the dynamics
# feel, `ru` the control weight the COST feels, so one of each channel.
M_par(x, t, p) = M_plant(x, t)
f_par(x, u, t, p) = [x[2], u[1] - p.kk * x[1] - PLANT_c * x[2]]
G_par(x, u, t, p) = G_plant(x, u, t)
g_par(x, t, p) = g_plant(x, t)
H_par(x, t, p) = H_plant(x, t)
ell_par(x, u, t, p) = 10.0 * x[1]^2 + 1.0 * x[2]^2 + p.ru * u[1]^2
phi_par(x, t, p) = phi_plant(x, t)

build_par() = SOFFCProblem(par_data(), f_par, G_par, g_par, H_par, ell_par, phi_par;
    mass_matrix=M_par)

@testset "parameters: traced symbolically, derivatives exact" begin
    prob = build_par()
    @test ContinuousTimeSOFFCExa._npar(prob) == 2
    d = check_derivatives(prob)
    @test d.ok
    @test d.jac_relerr < 1e-10
    @test d.hess_relerr < 1e-10
    # The parameters sit in the kernel's parameter vector after [dtau | tau],
    # and `params` reads them back by name.
    @test ContinuousTimeSOFFCExa.params(d.engine) == (kk=3.0, ru=0.1)
end

@testset "update_params!: one trace, a whole sweep, no rebuild" begin
    prob = build_par()
    e = Engine(prob)
    sol1 = solve(prob; engine=e, linear_solver=:mumps, max_iter=300, tol=1e-8,
        print_level=MadNLP.ERROR)
    @test sol1.status == :SOLVE_SUCCEEDED

    update_params!(e; kk=12.0)
    @test ContinuousTimeSOFFCExa.params(e) == (kk=12.0, ru=0.1)
    sol2 = resolve!(e)
    @test sol2.status == :SOLVE_SUCCEEDED
    # A stiffer spring is cheaper to hold at the origin from x0 = [1, 0].
    @test sol2.objective != sol1.objective

    # THE CHECK THAT MATTERS: the swept parameter reaches the OBJECTIVE too, not
    # only the constraint kernels.  `ru` appears nowhere in the dynamics, so if
    # `update_params!` wrote only the engine's Ref the objective would not move
    # at all.
    update_params!(e; kk=3.0, ru=10.0)
    sol3 = resolve!(e)
    @test sol3.status == :SOLVE_SUCCEEDED
    @test sol3.objective > sol1.objective

    # Re-tracing the same problem AT the swept values must land on what the
    # swept engine reports -- that is what says the sweep is the same problem.
    prob_ref = SOFFCProblem(par_data(; params=(kk=3.0, ru=10.0)), f_par, G_par,
        g_par, H_par, ell_par, phi_par; mass_matrix=M_par)
    sol_ref = solve(prob_ref; linear_solver=:mumps, max_iter=300, tol=1e-8,
        print_level=MadNLP.ERROR)
    @test isapprox(sol3.objective, sol_ref.objective, rtol=1e-6)

    @test_throws Exception update_params!(e; nosuch=1.0)
end

@testset "parameter VALUES are not part of the cache key; NAMES are" begin
    k1 = ContinuousTimeSOFFCExa.compute_cache_key(build_par())
    # Same equations, different values: the AST is parametric in them, so it is
    # reusable and the key must not change.
    p2 = SOFFCProblem(par_data(; params=(kk=99.0, ru=7.0)), f_par, G_par, g_par,
        H_par, ell_par, phi_par; mass_matrix=M_par)
    @test ContinuousTimeSOFFCExa.compute_cache_key(p2) == k1
    # Different NAMES are a different trace: the functions are traced against a
    # NamedTuple built from them.
    p3 = SOFFCProblem(par_data(; params=(kk=3.0, other=0.1)), f_par, G_par, g_par,
        H_par, (x, u, t, p) -> 10.0 * x[1]^2 + x[2]^2 + p.other * u[1]^2, phi_par;
        mass_matrix=M_par)
    @test ContinuousTimeSOFFCExa.compute_cache_key(p3) != k1
end

@testset "solve(prob; engine = e) uses prob's parameter values" begin
    opts = (; linear_solver=:mumps, max_iter=300, tol=1e-8, print_level=MadNLP.ERROR)
    e = Engine(build_par())
    solve(build_par(); engine=e, opts...)
    stiff = SOFFCProblem(par_data(; params=(kk=12.0, ru=0.1)), f_par, G_par, g_par,
        H_par, ell_par, phi_par; mass_matrix=M_par)
    s_reuse = solve(stiff; engine=e, opts...)
    @test ContinuousTimeSOFFCExa.params(e) == (kk=12.0, ru=0.1)
    @test isapprox(s_reuse.objective, solve(stiff; opts...).objective; rtol=1e-8)
end

@testset "solve_continuation: along a parameter, one engine, the direct optimum" begin
    prob = build_par()
    opts = (; linear_solver=:sweeps, max_iter=300, tol=1e-8, print_level=MadNLP.ERROR)
    sols = solve_continuation(prob, :kk => [3.0, 6.0, 12.0]; opts...)
    @test length(sols) == 3
    @test all(s -> s.status == :SOLVE_SUCCEEDED, sols)
    @test all(s -> s.engine === sols[1].engine, sols)          # nothing traced again
    @test ContinuousTimeSOFFCExa.params(sols[3].engine) == (kk=12.0, ru=0.1)
    direct = solve(SOFFCProblem(par_data(; params=(kk=12.0, ru=0.1)), f_par, G_par, g_par, H_par,
        ell_par, phi_par; mass_matrix=M_par); opts...)
    @test isapprox(sols[3].objective, direct.objective; rtol=1e-6)
    # NamedTuple steps change several parameters; a function builds the problems itself
    s2 = solve_continuation(prob, [(; kk=6.0), (; kk=12.0, ru=0.1)]; opts...)
    @test isapprox(s2[end].objective, direct.objective; rtol=1e-6)
    mk(k) = SOFFCProblem(par_data(; params=(kk=k, ru=0.1)), f_par, G_par, g_par, H_par, ell_par,
        phi_par; mass_matrix=M_par)
    s3 = solve_continuation(mk, [6.0, 12.0]; init=0.0, reuse=false, opts...)
    @test isapprox(s3[end].objective, direct.objective; rtol=1e-6)
    @test_throws ErrorException solve_continuation(prob, :nosuch => [1.0]; opts...)
end

@testset "resolve!: a warm restart picks its barrier from the restart point's KKT error" begin
    CTE = ContinuousTimeSOFFCExa
    opts = (; linear_solver=:sweeps, max_iter=300, tol=1e-8, print_level=MadNLP.ERROR)
    e = Engine(build_par())
    solve(build_par(); engine=e, opts...)
    ips = e.cache[].solver
    mu_user = ips.opt.barrier.mu_init
    # the same problem again: already optimal, nothing to do
    @test resolve!(e).iter == 0
    # a nearby problem: a barrier below mu_init, no more iterations than MadNLP's
    # restart, the same optimum, and the user's mu_init left as it was
    # (the helper runs a zero-iteration pass, which resets MadNLP's barrier and status:
    # a converged state is restored after each direct call)
    update_params!(e; kk=3.03)
    bm = ips.opt.barrier.mu_min
    μ = CTE._warm_barrier(ips)
    @test bm <= μ < mu_user
    @test μ == clamp(min(max(ips.inf_pr, ips.inf_du), MadNLP.get_inf_compl(ips)), bm, mu_user)
    @test μ < max(ips.inf_pr, ips.inf_du)
    update_params!(e; kk=3.0); resolve!(e; warm_barrier=false)
    update_params!(e; kk=3.03)
    near = resolve!(e)
    @test near.status == :SOLVE_SUCCEEDED
    @test ips.opt.barrier.mu_init == mu_user
    update_params!(e; kk=3.0); resolve!(e; warm_barrier=false)
    update_params!(e; kk=3.03)
    cold = resolve!(e; warm_barrier=false)
    @test near.iter <= cold.iter
    @test isapprox(near.objective, cold.objective; rtol=1e-6)
    # a far one (a KKT error above mu_init): MadNLP's own mu_init
    update_params!(e; kk=3.0); resolve!(e; warm_barrier=false)
    update_params!(e; kk=300.0)
    @test CTE._warm_barrier(ips) == mu_user
    # and not after a solve that did not converge (the helper left that status)
    @test ips.status == MadNLP.MAXIMUM_ITERATIONS_EXCEEDED
    @test CTE._warm_barrier(ips) === nothing
end

@testset "solve_continuation: a step on the same engine is a warm resolve!" begin
    prob = build_par()
    opts = (; linear_solver=:sweeps, max_iter=300, tol=1e-8, print_level=MadNLP.ERROR)
    a = solve_continuation(prob, :kk => [3.0, 3.3, 3.6]; opts...)
    ips = a[1].engine.cache[].solver
    b = solve_continuation(prob, :kk => [3.0, 3.3, 3.6]; reuse=false, opts...)
    @test b[1].engine.cache[].solver !== nothing
    @test all(s -> s.status == :SOLVE_SUCCEEDED, a)
    @test a[3].engine.cache[].solver === ips                   # the solver was kept
    @test all(isapprox(x.objective, y.objective; rtol=1e-6) for (x, y) in zip(a, b))
    @test a[2].iter + a[3].iter <= b[2].iter + b[3].iter
end

@testset "WarmState: a new solve from a saved point, multipliers and barrier" begin
    opts = (; linear_solver=:sweeps, max_iter=300, tol=1e-8, print_level=MadNLP.ERROR)
    sol = solve(build_par(); opts..., autoscale=true)
    ws = warm_state(sol)
    @test ws isa WarmState && ws.mu > 0 && length(ws.y) > 0
    io = IOBuffer(); ContinuousTimeSOFFCExa.Serialization.serialize(io, ws); seekstart(io)
    ws2 = ContinuousTimeSOFFCExa.Serialization.deserialize(io)      # plain data
    @test ws2.x == ws.x && ws2.y == ws.y && ws2.sP == ws.sP
    # the same problem on a new engine: already optimal, in the saved scales
    again = solve(build_par(); warm=ws2, opts...)
    @test again.status == :SOLVE_SUCCEEDED && again.iter == 0
    @test isapprox(again.objective, sol.objective; rtol=1e-10)
    @test scales_P(again.engine) == ws.sP
    # a neighbouring problem: fewer iterations than from the primal solution alone
    near = SOFFCProblem(par_data(; params=(kk=3.03, ru=0.1)), f_par, G_par, g_par, H_par,
        ell_par, phi_par; mass_matrix=M_par)
    w = solve(near; warm=ws, opts...)
    c = solve(near; guess=sol, opts..., autoscale=true)
    @test w.status == :SOLVE_SUCCEEDED
    @test isapprox(w.objective, c.objective; rtol=1e-6)
    @test w.iter <= c.iter
    # another horizon is refused; so is the state of a solve that did not converge
    other = SOFFCProblem(par_data(; N=31, params=(kk=3.0, ru=0.1)), f_par, G_par, g_par, H_par,
        ell_par, phi_par; mass_matrix=M_par)
    @test_throws ErrorException solve(other; warm=ws, opts...)
    bad = solve(build_par(); opts..., max_iter=1)
    @test_throws ErrorException warm_state(bad)
end
