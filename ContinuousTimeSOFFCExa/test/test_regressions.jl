# Regression tests for the audit fixes, and the model-level Lagrangian Hessian
# (the objective block ExaModels would otherwise leave at zero).

using SparseArrays
const CT = ContinuousTimeSOFFCExa
const NLPModels = CT.ExaModels.NLPModels

free_prob(N) = SOFFCProblem(plant_data(N; T=2.0, Tmin=1.0, Tmax=4.0), f_plant, G_plant,
    g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant)
tail_prob(N; kw...) = SOFFCProblem(plant_data(N; Qf=gn_weight((x, t) -> [sin(x[1]) - 0.5]), kw...),
    f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant)

@testset "code= must match the problem trace" begin
    prob = build_soffc(15)
    code = build_node_code(prob; use_cache=false)
    @test Engine(build_soffc(31; T=3.0); code=code) isa Engine     # other N, T: fine
    @test_throws ErrorException Engine(free_prob(15); code=code)
    @test_throws ErrorException Engine(tail_prob(15); code=code)

    drift(x, u, t) = f_plant(x, u, t) .+ [0.0, 1.0]
    wrong_plant = SOFFCProblem(prob.data, drift, G_plant, g_plant, H_plant,
        ell_plant, phi_plant; mass_matrix=M_plant)
    @test_throws ErrorException solve(wrong_plant; code=code)

    time_cost(x, u, t) = ell_plant(x, u, t) + t
    wrong_cost = SOFFCProblem(prob.data, f_plant, G_plant, g_plant, H_plant,
        time_cost, phi_plant; mass_matrix=M_plant)
    @test_throws ErrorException Engine(wrong_cost; code=code)

    other_weight = SOFFCProblem(plant_data(15; Qf=Matrix(1.0I, 2, 2)),
        f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant)
    @test_throws ErrorException Engine(other_weight; code=code)

    untracked = NodeCode(code.layout, code.res!, code.jac!, code.hess!, code.tail,
        code.obj, code.times)
    @test_throws ErrorException Engine(prob; code=untracked)
end

@testset "cached NodeCode retains parameter provenance" begin
    f(x, u, t, p) = f_plant(x, u, t)
    l(x, u, t, p) = ell_plant(x, u, t)
    phi(x, t, p) = phi_plant(x, t)
    make_prob(name, p) = DetProblem(ProblemData(; problem_name=name,
        nx=2, nu=1, nw=0, N=11, T=2.0, x0=[1.0, 0.0], P0=zeros(2, 2), params=p),
        f, l, phi)
    prob = make_prob("test_code_provenance", (a=1.0, b=2.0))
    mktempdir() do dir
        code = build_node_code(prob; cache_dir=dir)
        @test build_node_code(prob; cache_dir=dir) === code
        @test pop!(CT._SESSION_CODE, (CT.compute_cache_key(prob), :rgf, Float64)) === code
        @test isfile(CT.cache_filepath(prob; cache_dir=dir))
        cached = build_node_code(prob; cache_dir=dir)
        @test cached !== code && cached.times.defining == code.times.defining
        moved = make_prob("another_problem_name", (a=5.0, b=10.0))
        @test Engine(moved; code=cached).code === cached
        @test_throws ErrorException Engine(make_prob("reordered", (b=2.0, a=1.0)); code=cached)
    end
end

@testset "trace fingerprints include every map entry" begin
    original = collect(1:40_000)
    changed = copy(original)
    changed[5000] = -1
    @test CT._trace_map_hash(original) != CT._trace_map_hash(changed)
end

@testset "engine= must be built for the problem passed in" begin
    e = Engine(build_soffc(21))
    dm = ProblemData(; problem_name="test_plant", nx=2, nu=1, nw=1, ny=1, N=21, T=2.0,
        x0=[2.0, 0.0], P0=1e-4 * Matrix(1.0I, 2, 2),
        x_lb=[-10.0, -10.0], x_ub=[10.0, 10.0], u_lb=[-50.0], u_ub=[50.0])
    moved = SOFFCProblem(dm, f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant;
        mass_matrix=M_plant)
    # another initial condition fits the engine, and is copied into it
    @test build_solver(moved; engine=e) isa MadNLP.MadNLPSolver
    @test e.x0c == [2.0, 0.0]
    @test build_solver(build_soffc(21); engine=e) isa MadNLP.MadNLPSolver   # rebuilt, equal
    @test e.x0c == [1.0, 0.0]
    # any other difference does not
    other = SOFFCProblem(plant_data(21; u_ub=[40.0]), f_plant, G_plant, g_plant, H_plant,
        ell_plant, phi_plant; mass_matrix=M_plant)
    @test_throws ErrorException build_solver(other; engine=e)
end

@testset "plain-number G_rhs with a prescaled mass row traces" begin
    Mc(x, t=0.0) = Matrix{eltype(x)}(Diagonal([1.0, 2.0]))
    fc(x, u, t=0.0) = [x[2], u[1] - 3.0 * x[1] - 0.5 * x[2]]
    c = build_node_code(SOOCProblem(plant_data(11), fc, G_plant, ell_plant, phi_plant;
        mass_matrix=Mc); use_cache=false)
    @test isempty(c.liftrows)
end

@testset "input sizes are checked" begin
    base = (; problem_name="x", nx=2, nu=1, nw=1, ny=1, N=11, T=2.0)
    @test_throws ErrorException ProblemData(; base..., x0=[1.0, 0.0], P0=zeros(3, 3))
    @test_throws ErrorException ProblemData(; base..., x0=[1.0], P0=zeros(2, 2))
    @test_throws ErrorException ProblemData(; base..., x0=[1.0, 0.0], P0=zeros(2, 2),
        x_lb=[-1.0])
    @test_throws DimensionMismatch pack_vech(zeros(3, 2))
end

@testset "a scalar P_guess works with autoscale" begin
    sol = solve(build_soffc(15); P_guess=1e-4, autoscale=true, linear_solver=:mumps,
        max_iter=300, tol=1e-8, print_level=MadNLP.ERROR)
    @test sol.status == :SOLVE_SUCCEEDED
end

@testset "clear_cache! matches whole problem names" begin
    dir = mktempdir()
    for f in ("planar_soffc_aa.jls", "planar_arm_soffc_bb.jls", "notes.txt")
        touch(joinpath(dir, f))
    end
    redirect_stdout(devnull) do
        clear_cache!("planar"; cache_dir=dir)
    end
    @test sort(readdir(dir)) == ["notes.txt", "planar_arm_soffc_bb.jls"]
end

@testset "the generator fingerprint sees code under a docstring" begin
    dir = mktempdir()
    src(body, doc) = "\"\"\"\n$doc\n\"\"\"\nfunction f(x)\n    # comment\n    $body\nend\n"
    fp(body, doc) = (p = joinpath(dir, "g.jl"); write(p, src(body, doc));
        CT._code_fingerprint(p))
    @test fp("x + 1", "doc") != fp("x - 1", "doc")
    @test fp("x + 1", "doc") == fp("x + 1", "other doc")
end

@testset "complete_guess carries its main docstring" begin
    @test occursin("COMPLETE a partial guess", string(@doc complete_guess))
end

@testset "tail starts consistent with the clamped x_N" begin
    e = Engine(tail_prob(15; xf=[0.2, NaN]))
    mdl = Base.invokelatest(build_model, e)
    r = zeros(e.ncon)
    residual!(r, copy(mdl.meta.x0), e)
    @test maximum(abs, r[e.rtail+1:e.rtail+e.npx]) < 1e-12
end

@testset "Linear objective with an empty Hessian" begin
    d = ProblemData(nx=1, nu=1, nw=0, N=5, T=1., x0=[0.], P0=zeros(1,1),
                    u_lb=[-1.], u_ub=[1.])
    p = DetProblem(d, (x,u,t)->[u[1]], (x,u,t)->0., (x,t)->-x[1])
    for method in (:full_kkt, :reduced_kkt)
        s = solve(p; method, init=0., tol=1e-8)
        @test s.status === :SOLVE_SUCCEEDED
        @test s.objective ≈ -1. atol=1e-6
    end
end

@testset "model Hessian = constraint Hessian + σ objective Hessian" begin
    for (lbl, mk) in (("host", p -> Engine(p)),
        ("KA", p -> Engine(p; backend=KernelAbstractions.CPU())),
        ("host eval", p -> Engine(p; backend=KernelAbstractions.CPU(), eval_on=:host)))
        e = mk(tail_prob(15))
        mdl = Base.invokelatest(build_model, e)
        rng = Random.MersenneTwister(1)
        x = mdl.meta.x0 .+ 0.01 .* randn(rng, e.nvar)
        y = randn(rng, e.ncon)
        σ = 0.7
        rows, cols = Base.invokelatest(NLPModels.hess_structure, mdl)
        H = Base.invokelatest(NLPModels.hess_coord, mdl, x, y; obj_weight=σ)
        Ic, Jc = Int[], Int[]
        hess_structure!(Ic, Jc, e)
        hv = zeros(e.nnzh)
        Base.invokelatest(hessian!, hv, x, y, e)
        Io, Jo = Int[], Int[]
        CT.obj_hess_structure!(Io, Jo, e)
        ho = Base.invokelatest(CT.obj_hess!, zeros(length(Io)), x, e, 1.0)
        n = e.nvar
        ref = sparse(Ic, Jc, hv, n, n) + σ .* sparse(Io, Jo, ho, n, n)
        @test norm(sparse(rows, cols, H, n, n) - ref) <= 1e-12 * max(1.0, norm(ref))
        v = randn(rng, n)
        Hv = Base.invokelatest(NLPModels.hprod, mdl, x, y, v; obj_weight=σ)
        Hs = ref + transpose(ref) - Diagonal(ref)
        @test norm(Hv - Hs * v) <= 1e-12 * max(1.0, norm(Hs * v))
        # The objective oracle runs where the constraints do: it takes the model's
        # arrays as they are, unless a device model is evaluated on the host.
        @test mdl.scalar_oracles[1].adapt === Val(lbl == "host eval")
    end
end

@testset "the mass matrix must be symmetric positive definite" begin
    # Not symmetric: refused when traced.
    Mns(x, t=0.0) = [1.0 0.0; 0.1*x[1] (2.0 + x[1]^2)]
    @test_throws ErrorException build_node_code(SOOCProblem(plant_data(11), f_plant,
        G_plant, ell_plant, phi_plant; mass_matrix=Mns); use_cache=false)
    # Symmetric but not positive definite at x0: refused by the Engine.
    Mneg(x, t=0.0) = [1.0 0.0; 0.0 -(2.0 + x[1]^2)]
    @test_throws ErrorException Engine(SOOCProblem(plant_data(11), f_plant, G_plant,
        ell_plant, phi_plant; mass_matrix=Mneg); use_cache=false)
end

@testset "a closure capturing a value is another problem for the engine" begin
    # `make(k)` gives ONE closure type for every k, and the engine's trace holds k as
    # a constant: reusing it for another k used to solve the first k's dynamics.
    make(k) = SOOCProblem(plant_data(15),
        (x, u, t) -> [x[2], u[1] - k * x[1] - PLANT_c * x[2]], G_plant, ell_plant, phi_plant)
    opts = (; linear_solver=:mumps, max_iter=300, tol=1e-8, print_level=MadNLP.ERROR)
    p3, p12 = make(3.0), make(12.0)
    @test typeof(p3) == typeof(p12)
    e = Engine(p3)
    @test_throws ErrorException build_solver(p12; engine=e)
    @test build_solver(make(3.0); engine=e) isa MadNLP.MadNLPSolver     # equal captures
    # solve_continuation gives such a step an engine of its own
    sols = solve_continuation(make, [3.0, 12.0]; opts...)
    @test sols[2].engine !== sols[1].engine
    @test isapprox(sols[2].objective, solve(p12; opts...).objective; rtol=1e-6)
end

@testset "constant inverses are regularised relative to their scale" begin
    # a precise sensor: H*H' ~ 1e-13, well conditioned.  The former absolute shift
    # (1e-12 I) changed its inverse by tens of percent, i.e. capped the sensor precision.
    M = [2e-13 1e-14; 1e-14 3e-13]
    W = Float64.(CT.Symbolics.value.(CT._inv_const(M)))
    @test isapprox(W, inv(M); rtol=1e-10)
    @test !isapprox(inv(M + 1e-12 * I), inv(M); rtol=0.1)    # what the old shift did
    # parameter-dependent entries: the same relative shift, symbolically
    CT.Symbolics.@variables a
    Ws = CT._inv_const([a 0; 0 3a])
    Wn = Float64.(CT.Symbolics.value.(CT.Symbolics.substitute.(Ws, Ref(Dict(a => 2e-13)))))
    @test isapprox(Wn, inv([2e-13 0; 0 6e-13]); rtol=1e-10)
    # a zero matrix stays invertible (the eps^2 floor) and the shift scales with M
    @test all(isfinite, Float64.(CT.Symbolics.value.(CT._inv_const(zeros(2, 2)))))
    @test CT._eps_shift(1e6 * Matrix(1.0I, 3, 3)) ≈ 1e-6
end
