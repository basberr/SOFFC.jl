# The device code path (KA kernels, :eval codegen, the `_at` SVector) run on
# `KernelAbstractions.CPU()`: it must be the same problem as the Polyester path.

@testset "gpu_readiness: :eval kernels are isbits, :rgf are not" begin
    prob = build_soffc(15)
    e_eval = Engine(prob; backend=KernelAbstractions.CPU(), codegen=:eval)
    r = gpu_readiness(e_eval)
    @test r.ready
    @test r.all_kernels_isbits
    @test r.strategy === :eval
    @test r.step_isbits

    # The CPU default is :rgf, whose RuntimeGeneratedFunctions carry their body
    # as a field and so can never be a kernel argument.  That is the whole reason
    # `codegen` exists, and `gpu_readiness` is what says so out loud.
    r_rgf = gpu_readiness(Engine(prob))
    @test !r_rgf.all_kernels_isbits
    @test r_rgf.strategy === :rgf

    # KA.CPU() compiles its kernels like a device from KA 0.10 (PoCL), so `:rgf`
    # is refused there; before, it ran them as Julia code and allowed it.
    if ContinuousTimeSOFFCExa._KA_CPU_COMPILES
        @test_throws ErrorException Engine(prob; backend=KernelAbstractions.CPU(),
            codegen=:rgf)
    else
        @test Engine(prob; backend=KernelAbstractions.CPU(), codegen=:rgf) isa Engine
    end
    # :auto picks the strategy from the backend, which is the thing a caller
    # should never have to get right by hand.
    @test gpu_readiness(Engine(prob; backend=KernelAbstractions.CPU())).strategy === :eval
end

@testset "KA backend reproduces the Polyester oracle exactly" begin
    prob = build_soffc(15)
    e_poly = Engine(prob)
    e_ka = Engine(prob; backend=KernelAbstractions.CPU(), codegen=:eval)

    # Same layout, entry for entry.
    @test e_ka.nvar == e_poly.nvar && e_ka.ncon == e_poly.ncon
    @test e_ka.nnzj == e_poly.nnzj && e_ka.nnzh == e_poly.nnzh

    v = ContinuousTimeSOFFCExa._probe_point(e_poly)
    y = randn(Random.MersenneTwister(7), e_poly.ncon)

    rp, rk = zeros(e_poly.ncon), zeros(e_ka.ncon)
    Base.invokelatest(residual!, rk, v, e_ka)
    residual!(rp, v, e_poly)
    @test rp == rk

    jp, jk = zeros(e_poly.nnzj), zeros(e_ka.nnzj)
    Base.invokelatest(jacobian!, jk, v, e_ka)
    jacobian!(jp, v, e_poly)
    @test jp == jk

    hp, hk = zeros(e_poly.nnzh), zeros(e_ka.nnzh)
    Base.invokelatest(hessian!, hk, v, y, e_ka)
    hessian!(hp, v, y, e_poly)
    @test hp == hk
end

@testset "a KA solve lands on the Polyester optimum" begin
    prob = build_soffc(15)
    # `solve` carries the `invokelatest` that makes `:eval` code safe to call.
    sol_ka = solve(prob; backend=KernelAbstractions.CPU(), linear_solver=:mumps,
        max_iter=300, tol=1e-8, print_level=MadNLP.ERROR)
    sol_p = solve(prob; linear_solver=:mumps, max_iter=300, tol=1e-8,
        print_level=MadNLP.ERROR)
    @test sol_ka.status == :SOLVE_SUCCEEDED
    @test sol_ka.objective == sol_p.objective
    @test states(sol_ka) == states(sol_p)
end

# formulation = :covariance with first-order noise on the device code path: the
# closed-loop domain guard runs there too (Jacobian on the device, tests on the host);
# without it the NLP is unbounded below outside the domain and the KA solve ran off
# to -79073.  Engine and solve in one block: the noise-1 start's generated-code calls
# are world-age safe (codegen = :eval).
@testset "covariance, noise_order = 1, on the KA backend" begin
    d = ProblemData(nx=2, nu=1, nw=2, ny=1, N=41, T=1.0, x0=[0.0, 0.0], P0=1e-4 * Matrix(I, 2, 2))
    fk(x, u, t) = [x[2], u[1] - 0.5 * x[2]]
    lk(x, u, t) = 0.1 * u[1]^2
    phik(x, t) = 10 * (x[1] - 1)^2 + x[2]^2
    gk(x, t) = [x[1]]
    Gk(x, u, t) = [0 0; (0.05 + 0.5 * u[1]) (0.3 * x[1])]
    Hk(x, t) = reshape([0.02 + 0 * x[1]], 1, 1)
    pk = SOFFCProblem(d, fk, Gk, gk, Hk, lk, phik; formulation=:covariance, noise_order=1)
    ek = Engine(pk; backend=KernelAbstractions.CPU(), codegen=:eval)
    @test ContinuousTimeSOFFCExa._closed_loop_domain(ek) !== nothing
    # Compare backends from the same converged mean trajectory. MUMPS can
    # reach its iteration limit from the default start on this problem.
    p0 = SOFFCProblem(d, fk, Gk, gk, Hk, lk, phik; formulation=:covariance, noise_order=0)
    s0 = solve(p0; linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    @test s0.status == :SOLVE_SUCCEEDED
    sk = solve(pk; engine=ek, guess=s0, linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    sh = solve(pk; guess=s0, linear_solver=:mumps, tol=1e-9, print_level=MadNLP.ERROR)
    @test sk.status == :SOLVE_SUCCEEDED
    @test sh.status == :SOLVE_SUCCEEDED
    @test psd_report(sk).ok && psd_report(sh).ok
    @test sk.objective ≈ sh.objective rtol=1e-10
    @test restoration_stats(ek).gain_start.converged
end
