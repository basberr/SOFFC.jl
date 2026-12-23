# The device code path (KA kernels, :eval codegen, the `_at` SVector) run on
# `KernelAbstractions.CPU()`: it must be the same problem as the Polyester path.

@testset "gpu_readiness: :eval kernels are isbits, :rgf are not" begin
    prob = build_soffc(15)
    e_eval = Engine(prob; backend=KernelAbstractions.CPU(), eval_on=:device, codegen=:eval)
    r = gpu_readiness(e_eval)
    @test r.ready
    @test r.all_kernels_isbits
    @test r.strategy === :eval
    @test r.step_isbits

    @test r.eval_on === :device
    o = e_eval.code.obj
    @test all(isbits, (o.l_val, o.l_grad!, o.l_hess!, o.phi_val, o.phi_grad!, o.phi_hess!))
    model = Base.invokelatest(build_model, e_eval)
    ev, obj = only(model.evals), only(model.scalar_oracles)
    for f in (ev.f!, ev.jac!, ev.hess!, obj.f, obj.grad!, obj.hess!, obj.hvp!)
        @test typeof(e_eval) in fieldtypes(typeof(f))
    end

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
    @test resolve!(ek).status == :SOLVE_SUCCEEDED
    @test isnothing(restoration_stats(ek).gain_start)
end

@testset "CPU oracle types and model isolation" begin
    # Change the dynamics function, the problem kind and the grid. This also
    # changes the generated code and the sparsity pattern behind the callbacks.
    f_alt(x,u,t) = [x[2], u[1] - x[1] - 0.1x[2]]
    p = SOOCProblem(plant_data(13), f_alt, G_plant, ell_plant, phi_plant)
    q = build_soffc(11)
    e, d = Engine(p), Engine(q)
    @test typeof(e) !== typeof(d)
    s = build_solver(p; engine=e, guess=complete_guess(p,0.0), autoscale=true, linear_solver=:mumps)
    t = build_solver(q; engine=d, guess=complete_guess(q,0.0), autoscale=true, linear_solver=:mumps)
    @test typeof(e.cache[].model) === typeof(d.cache[].model)
    @test typeof(s) === typeof(t)
    # Both owners remain live. Solving in reverse order catches shared captures.
    for (solver, eng) in ((t,d), (s,e))
        stats = MadNLP.solve!(solver)
        @test stats.status == MadNLP.SOLVE_SUCCEEDED
        res = zeros(eng.ncon)
        residual!(res, stats.solution, eng)
        @test norm(res, Inf) < 1e-6
    end
end

# A warmed comparison against the same kernels with the original concrete
# captures. Polyester itself can allocate a fixed amount per threaded batch.
function callback_bytes(f::F, args::A) where {F,A}
    f(args...)
    @allocated for _ in 1:16
        f(args...)
    end
end

@testset "CPU oracle allocation overhead" begin
    ct = ContinuousTimeSOFFCExa
    for T in (Float32, Float64)
        e = Engine(build_soffc(15); eltype=T)
        m = build_model(e)
        ev, obj = only(m.evals), only(m.scalar_oracles)
        direct = ct._ka_callbacks(e, nothing)
        for views in (false, true)
            # Use an offset for views so the test also checks indexing.
            buf(v) = views ? view(vcat(zero(T), v), 2:length(v)+1) : v
            x, y = buf(m.meta.x0), buf(ones(T, e.ncon))
            g, j = buf(zeros(T, e.nvar)), buf(zeros(T, e.nnzj))
            w, h = buf(zeros(T, e.nnzh)), buf(zero(e.ohbuf))
            for (f, ref, args) in ((obj.f, direct.obj, (x,)),
                                   (obj.grad!, direct.grad, (g,x)),
                                   (obj.hess!, direct.obj_hess, (h,x)),
                                   (obj.hvp!, direct.hvp, (g,x,x)),
                                   (ev.f!, direct.res, (y,x)),
                                   (ev.jac!, direct.jac, (j,x)),
                                   (ev.hess!, direct.hess, (w,x,y)))
                expected = copy(ref(args...))
                @test f(args...) == expected
                callback_bytes(f, args)
                callback_bytes(ref, args)
                stable = minimum(callback_bytes(f, args) for _ in 1:3)
                original = minimum(callback_bytes(ref, args) for _ in 1:3)
                @test stable <= original
            end
        end
    end
end

@testset "Reduced CPU callback types and allocations ($T)" for T in (Float32,Float64)
    # Exercise the outer function barrier separately from the threaded
    # moment kernels. Each callback must own its value and view slots.
    wrap(f) = ContinuousTimeSOFFCExa.Midpoint.Callback(T,f)
    firstval = wrap(x -> x[1])
    lastval = wrap(x -> x[end])
    copyval = wrap((o,x) -> copyto!(o,x))
    addval = wrap((o,x,y) -> (o .= x .+ y))
    @test typeof(firstval.f) !== typeof(lastval.f)
    @test typeof(firstval) === typeof(lastval) === typeof(copyval) === typeof(addval)
    for views in (false,true)
        buf(v) = views ? view(vcat(zero(T),v),2:length(v)+1) : v
        x,y,o = buf(T[3,5]),buf(T[2,4]),buf(zeros(T,2))
        @test firstval(x) == 3.
        @test lastval(y) == 4.
        @test firstval(y) == 2.
        @test copyval(o,x) == x
        @test addval(o,x,y) == x+y
        for (f,args) in ((firstval,(x,)),(copyval,(o,x)),(addval,(o,x,y)))
            @test callback_bytes(f,args) == 0
        end
    end
end

@testset "Reduced midpoint device oracle" begin
    CT = ContinuousTimeSOFFCExa
    method = :reduced_kkt
    backend = KernelAbstractions.CPU()
    free = DetProblem(plant_data(11;Tmin=1.,Tmax=3.),f_plant,ell_plant,phi_plant;
                      mass_matrix=M_plant)
    @test_throws "requires a backend" Engine(free;method,eval_on=:device)
    @test_throws "stochastic reduced" Engine(build_soffc(11);method,backend,eval_on=:device)
    for p in (build_det(11),free)
        cpu = Engine(p;method,eltype=Float32)
        dev = Engine(p;method,eltype=Float32,backend,eval_on=:device)
        @test_throws "evaluation mode mismatch" solve(p;method,engine=dev,eval_on=:host)
        a,b = CT._reduced_model(cpu),CT._reduced_model(dev)
        rng = Random.MersenneTwister(32)
        v = a.meta.x0 + 0.1f0*randn(rng,Float32,cpu.nvar)
        y = randn(rng,Float32,cpu.ncon)
        for e in (cpu,dev)
            update_boundary!(e;x0=[0.8,0.1])
        end
        a.nominal.sync!()
        b.nominal.sync!()
        function evaluate(cb)
            (cb.obj(v),cb.grad!(similar(v),v),cb.res!(similar(y),v),
             cb.jac!(similar(v,length(cb.J.I)),v),
             cb.hess!(similar(v,length(cb.H.I)),v,y),
             cb.objh!(similar(v,length(cb.O.I)),v))
        end
        reference = evaluate(a.cb)
        result = Base.invokelatest(evaluate,b.cb)
        KernelAbstractions.synchronize(backend)
        for (x,z) in zip(reference,result)
            @test x ≈ z rtol=2f-5 atol=1f-6
        end
        # Repeated coordinates from adjacent stages must add in both directions.
        function dense(s,entries,m,n)
            A = zeros(Float32,m,n)
            for (i,j,z) in zip(s.I,s.J,entries)
                A[i,j] += z
            end
            A
        end
        n = cpu.nvar
        J = dense(a.cb.J,reference[4],cpu.ncon,n)
        H = Symmetric(dense(a.cb.H,reference[5],n,n),:L)
        O = Symmetric(dense(a.cb.O,reference[6],n,n),:L)
        x = randn(rng,Float32,n)
        model = Base.invokelatest(build_model,dev)
        Exa = CT.ExaModels
        jx,jty,hx = similar(y),similar(v),similar(v)
        Base.invokelatest(Exa.jprod_nln!,model,v,x,jx)
        Base.invokelatest(Exa.jtprod_nln!,model,v,y,jty)
        Base.invokelatest(Exa.hprod!,model,v,y,x,hx;obj_weight=0.3f0)
        KernelAbstractions.synchronize(backend)
        @test jx ≈ J*x rtol=2f-5
        @test jty ≈ J'*y rtol=2f-5
        @test hx ≈ (H+0.3f0*O)*x rtol=2f-5
    end
end
