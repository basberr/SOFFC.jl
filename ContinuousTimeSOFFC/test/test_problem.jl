using Test, ContinuousTimeSOFFC

@testset "Compiled problem" begin
    dims() = Dimensions(N=5, ns=1, nu=1, nw=1, ny=1)
    dynamics(s, u, t, ξ, xr; ocp) = ([u[1] - s[1]], [ocp.par.σ;;])
    costs(s, u, t, ξ, xr; ocp) = (s[1]^2 + u[1]^2, s[1]^2)
    outputs(s, t, ξ; ocp) = (copy(s), [0.1;;])
    par = Parameters(σ=1, T=2)
    opts = (; s0=[0.0], Q=[2.0;;])
    dim = dims()
    set = Settings(; opts...)
    prob = build_problem(; dim, par, set, dynamics, costs, outputs, problem_name="toy", cse=false)
    @test_throws UndefKeywordError build_problem(; dim, par, dynamics, costs)

    @testset "Interactive summaries" begin
        for text in (repr(prob), repr(MIME"text/plain"(), prob))
            @test all(occursin(label, text) for label in
                ("toy", "N=5", "ns=1", "nu=1", "outputs=true", "σ"))
            @test length(text) < 200
            @test !occursin("RuntimeGeneratedFunction", text)
        end
        @test repr(Settings()) == "Settings()"
        @test repr(Settings(T=1.0, s0=[0.0])) == "Settings(T=1.0, s0=[0.0])"
        @test length(repr(MIME"text/plain"(), Settings(P0=zeros(100, 100)))) < 100
    end

    @testset "Deferred settings" begin
        spec = Settings(T=1.0, s0=[0.0])
        @test spec.T == 1.0
        @test spec.s0 == [0.0]
        @test propertynames(spec) == (:T, :s0)
        @test !hasproperty(spec, :P0)
        @test_throws ArgumentError spec.P0
        resolved = Ocp(dim, Parameters(), spec)
        @test resolved.T == spec.T
        @test resolved.set.s0min == spec.s0
        @test resolved.set.P0 == Settings(dim).P0
        @test_throws "Q must" Ocp(dim, par, Settings(Q=zeros(2, 2)))
    end

    # The lower-level API remains the reference for defaults and compilation.
    old = Ocp(dims(), (σ=1, T=2), Settings(dims(); opts...))
    fun = build_funcs(dynamics, costs, outputs, old)
    @test prob isa CompiledProblem
    @test prob.ocp.par == old.par
    @test prob.ocp.par.σ === 1.0
    @test prob.ocp.set.Q == old.set.Q
    @test prob.ocp.set.P0 == old.set.P0
    @test prob.ocp.set.umax == old.set.umax
    args = ([0.1], [0.2], 0.0, [0.0], ContinuousTimeSOFFC.get_par_array(old.par))
    @test prob.fun.f_fun(args...) ≈ fun.f_fun(args...)
    @test prob.fun.G_fun(args...) ≈ fun.G_fun(args...)

    backend = JuMPBackend(optim=:madnlp)
    for build in (build_det, build_sooc, build_soffc)
        cfg = build(prob, backend)
        @test cfg isa typeof(build(old, fun, backend))
        @test cfg.problem_name == "toy"
        @test cfg.backend === backend
        @test cfg.ocp === prob.ocp
        @test cfg.fun === prob.fun
    end
    deter = build_det(prob; problem_name="other")
    @test deter.problem_name == "other"
    @test set_par!(prob; σ=0.25) === prob
    @test deter.ocp.par.σ == 0.25
    set_par!(deter; σ=0.5)
    @test prob.ocp.par.σ == 0.5
    @test_throws ErrorException set_par!(prob; unknown=1)

    @testset "Basic and mixed callbacks" begin
        dyn(x, u, t, p) = ([u[1] - x[1]], [p.σ;;])
        loss(x, u, t, p) = (x[1]^2 + u[1]^2, x[1]^2)
        obs(x, t, p) = (copy(x), [0.1;;])
        basic = build_problem(; dim, par, set, dynamics=dyn, costs=loss, outputs=obs)
        sensor_args = ([0.1], 0.0, args[end])
        for field in (:f_fun, :G_fun, :A_fun, :ℓ_fun, :Q_fun)
            @test getproperty(basic.fun, field)(args...) ≈ getproperty(fun, field)(args...)
        end
        for field in (:g_fun, :H_fun, :C_fun)
            @test getproperty(basic.fun, field)(sensor_args...) ≈ getproperty(fun, field)(sensor_args...)
        end
        set_par!(basic; σ=0.25)
        updated = ContinuousTimeSOFFC.get_par_array(basic.ocp.par)
        @test basic.fun.G_fun(args[1:end-1]..., updated) ≈ 0.25 .* fun.G_fun(args...)

        # Uncertain parameters are part of x, distinct from the tunable p.
        aug = Dimensions(N=5, ns=1, nξ=1, nu=1, nw=1, ny=1)
        aug_dyn(x, u, t, p) = ([x[2] * u[1], zero(t)], [p.σ; zero(t);;])
        aug_obs(x, t, p; kw...) = ([x[1] + x[2]], [p.σ;;])
        mixed = build_problem(; dim=aug, par, set, dynamics=aug_dyn, costs, outputs=aug_obs)
        @test mixed.fun.user_fun.costs === costs
        x = [0.1, 0.4]
        @test mixed.fun.f_fun(x, [0.5], 0.0, zeros(2), args[end]) ≈ [0.2, 0.0]
        @test mixed.fun.g_fun(x, 0.0, args[end]) ≈ [0.5]
        @test prob.fun.user_fun.outputs === outputs

        # A reference takes precedence over four arguments. A keyword splat alone
        # must not turn a basic callback into a general one.
        track_dyn(x, u, t, p) = error("missing reference")
        track_dyn(x, u, t, p, xᵣ; kw...) = ([u[1] + x[2] + p.σ * (xᵣ[1] - x[1]), zero(t)], [p.σ; zero(t);;])
        track_cost(x, u, t, p, xᵣ) = ((x[1] - xᵣ[1])^2 + u[1]^2, p.σ * (x[1] - xᵣ[1])^2)
        tracking = build_problem(; dim=aug, par, set, dynamics=track_dyn, costs=track_cost, outputs=aug_obs)
        xᵣ = [0.3, 0.0]
        inputs = (x, [0.5], 0.0, xᵣ, args[end])
        @test tracking.fun.f_fun(inputs...) ≈ [1.1, 0.0]
        @test tracking.fun.ℓ_fun(inputs...) ≈ 0.29
        @test tracking.fun.ϕ_fun(x, 0.0, xᵣ, updated) ≈ 0.25 * 0.04

        # Stored callbacks also read the current parameters after an update.
        set_par!(tracking; σ=0.25)
        maps = tracking.fun.user_fun
        @test maps.dynamics([0.1], [0.5], 0.0, [0.4], xᵣ; ocp=tracking.ocp)[2][1, 1] == 0.25
        @test maps.outputs([0.1], 0.0, [0.4]; ocp=tracking.ocp)[2] == [0.25;;]

        # Prefer the general form and propagate errors from its body.
        broken(x, u, t, p) = dyn(x, u, t, p)
        broken(s, u, t, ξ, xr; ocp, kw...) = error("inside dynamics")
        @test_throws "inside dynamics" build_problem(; dim, par, set, dynamics=broken, costs)
        @test_throws ArgumentError build_problem(; dim, par, set, dynamics=identity, costs)
        @test_throws ArgumentError build_problem(; dim, par, set, dynamics, costs=identity)
        @test_throws ArgumentError build_problem(; dim, par, set, dynamics, costs, outputs=identity)
    end

    initial_state(dim, p) = Settings(s0=fill(p.σ, dim.ns))
    data = Parameters(σ=0.2, T=2.0)
    @test_throws ArgumentError build_problem(; dim, par=data, set=initial_state, dynamics, costs)
    open = build_problem(; dim, par=data, set=initial_state(dim, data), dynamics, costs, xref_mean=true)
    @test open.fun.xref_mean
    @test build_det(open) isa Det
    @test build_sooc(open) isa Sooc
    @test_throws "outputs" build_soffc(open)
    set_par!(open; σ=0.4)
    @test open.ocp.set.s0min == [0.2]

    # No model parameters are needed for a fixed noise amplitude.
    fixed_noise(s, u, t, ξ, xr; ocp) = ([u[1] - s[1]], [0.1;;])
    ready = Settings(dims(); T=1.0, Tmin=0.5, Tmax=2.0)
    free = build_problem(; dim=dims(), set=ready, dynamics=fixed_noise, costs)
    @test free.ocp.set === ready
    @test free.ocp.par == Ocp(dim, Parameters(), ready).par
    @test occursin("outputs=false", repr(free))
    @test build_det(free) isa Det
    @test ContinuousTimeSOFFC.free_time(free.ocp)
    @test_throws "Free-time" build_problem(; dim=dims(), par, set=ready, dynamics, costs)
    @test_throws "Q must" build_problem(; dim=dims(), par, set=Settings(Q=zeros(2, 2)), dynamics, costs)
end
