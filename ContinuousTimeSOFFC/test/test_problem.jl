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
    det = build_det(prob; problem_name="other")
    @test det.problem_name == "other"
    @test set_par!(prob; σ=0.25) === prob
    @test det.ocp.par.σ == 0.25
    set_par!(det; σ=0.5)
    @test prob.ocp.par.σ == 0.5
    @test_throws ErrorException set_par!(prob; unknown=1)

    initial_state(dim, p) = Settings(s0=fill(p.σ, dim.ns))
    open = build_problem(; dim=dims(), par=(σ=0.2, T=2.0), set=initial_state,
        dynamics, costs, xref_mean=true)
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
    @test_throws ArgumentError build_problem(; dim=dims(), par, set=(d, p) -> nothing, dynamics, costs)
end
