# restoration.jl: at MadNLP's restoration entry the flow rows are re-solved (P and S
# at the current (x, u); then x rolled out from x0 under u as well), and the point is
# kept if it passes MadNLP's own test for leaving restoration.

const CTE_ = ContinuousTimeSOFFCExa

# Device vectors allow a bulk host transfer but may forbid scalar indexing.
struct _BulkOnly <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(v::_BulkOnly) = size(v.data)
Base.Array(v::_BulkOnly) = copy(v.data)
Base.getindex(::_BulkOnly, ::Int) = error("scalar indexing")

struct _CountingCallback <: MadNLP.AbstractUserCallback
    n::Base.RefValue{Int}
end
(cb::_CountingCallback)(solver, mode) = (cb.n[] += 1; true)

_res(e, v) = (c = zeros(e.ncon); residual!(c, v, e); c)
_nlp_x(ips) = Array(MadNLP.primal(MadNLP.get_x(ips)))

"""
    _newton_riccati(res, jhat, X0; rtol, maxit) -> (X, converged)

Solve ONE implicit collocation step of a matrix Riccati flow, `X = Xref +- dt *
flow(X)`, by Newton.  The correction solves the Sylvester equation
`L D + D L' = -res`, `L = I/2 - Ahat`, with `Ahat = jhat(X)` the step's
closed-loop matrix; a backtracking line search on `norm(res)` keeps it stable.
"""
function _newton_riccati(res, jhat, X0; rtol::Float64=1e-11, maxit::Int=60)
    X = X0
    tol = rtol * max(1.0, norm(X0))
    nR = norm(res(X))
    for _ in 1:maxit
        nR <= tol && return (X, true)
        L = Matrix(0.5I, size(X)) .- jhat(X)
        D = try
            sylvester(L, Matrix(transpose(L)), res(X))
        catch
            return (X, false)
        end
        all(isfinite, D) || return (X, false)
        alpha, moved = 1.0, false
        for _ in 1:25
            Xn = X .+ alpha .* D
            Xn = (Xn .+ transpose(Xn)) ./ 2
            nn = norm(res(Xn))
            if isfinite(nn) && nn < nR
                X, nR, moved = Xn, nn, true
                break
            end
            alpha /= 2
        end
        moved || break
    end
    (X, nR <= tol)
end

# the variables of the P/S blocks and the tail, and the rows that go with them
function _flow_sets(e)
    L = CTE_.sweep_layout(e)
    vz = reduce(vcat, collect.(vcat(L.vP, L.vS)); init=Int[])
    rz = reduce(vcat, collect.(vcat(L.rP, L.rS)); init=Int[])
    append!(vz, L.vT); append!(rz, L.rT)
    vz, rz .- L.nvar
end

@testset "restoration: the projection solves the flow rows" begin
    cases = [
        "soffc" => () -> build_soffc(21),
        "sooc" => () -> build_sooc(21),
        "soffc, tail" => () -> SOFFCProblem(plant_data(21; Qf=gn_weight((x, t) -> [x[1], x[2]])),
            f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant),
        "soffc, free horizon" => () -> SOFFCProblem(plant_data(21; Tmin=1.5, Tmax=3.0),
            f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant),
    ]
    for (name, mk) in cases
        @testset "$name" begin
            sol = solve(mk(); linear_solver=:mumps, tol=1e-10, print_level=MadNLP.ERROR)
            @test sol.status == :SOLVE_SUCCEEDED
            e = sol.engine
            v0 = _nlp_x(e.cache[].solver)
            vz, rz = _flow_sets(e)
            rng = MersenneTwister(7)
            # P and S off by up to 20%: their rows break, the others hold
            w = copy(v0)
            w[vz] .*= 1 .+ 0.2 .* (2 .* rand(rng, length(vz)) .- 1)
            @test norm(_res(e, w)[rz], Inf) > 1e-4
            p, nfell = CTE_._project_flows(e, w; roll=false)
            @test nfell == 0
            @test norm(_res(e, p), Inf) <= 1e-8
            @test isapprox(p, v0; rtol=1e-6)
            if e.code.ntf > 0
                host, _ = CTE_._project_flows(e, _BulkOnly(w); roll=false)
                @test host ≈ p
            end
            # the mean off as well: rolled out from x0 under the same controls
            c = e.code
            for t in 1:e.M, k in 1:e.nx
                w[(t-1)*e.nnode+c.ox+k] += 1e-2 * randn(rng)
            end
            p, nfell = CTE_._project_flows(e, w; roll=true)
            @test nfell == 0
            @test norm(_res(e, p), Inf) <= 1e-8
            @test isapprox(p, v0; rtol=1e-6)
        end
    end
end

@testset "One diffusion evaluation per stage for each covariance trajectory" begin
    calls = Threads.Atomic{Int}(0)
    function diffusion(x, u, t)
        eltype(x) === Float64 && Threads.atomic_add!(calls, 1)
        reshape([0.0, 1 + 0.1u[1]], 2, 1)
    end
    p = SOFFCProblem(plant_data(21), f_plant, diffusion, g_plant, H_plant,
        ell_plant, phi_plant; mass_matrix=M_plant, noise_order=1)
    e = Engine(p)
    for u in (0.1, -0.2)
        calls[] = 0
        g = complete_guess(p, u)
        @test calls[] == e.M
        v = build_model(e; CTE_._guess_from(e, g)...).meta.x0
        for roll in (false, true)
            calls[] = 0
            w, nfell = CTE_._project_mean(e, v; roll)
            @test calls[] == e.M
            @test nfell == 0
            @test w ≈ v
        end
    end
end

@testset "restoration: a restoration entry goes back to the regular phase" begin
    for ls in (:sweeps, :mumps)
        ips = build_solver(build_soffc(21); linear_solver=ls, tol=1e-8, max_iter=6,
            print_level=MadNLP.ERROR)
        MadNLP.solve!(ips)                     # a few iterations: a barrier, a filter
        th_iterate = MadNLP.get_theta(ips)
        r = ips.intermediate_callback
        @test r isa CTE_._Restorer
        e = r.e
        x = MadNLP.get_x(ips)
        v = MadNLP.primal(x)
        vz, _ = _flow_sets(e)
        rng = MersenneTwister(11)
        v[vz] .*= 1 .+ 0.3 .* (2 .* rand(rng, length(vz)) .- 1)
        MadNLP.eval_cons_wrapper!(ips, MadNLP.get_c(ips), x)
        th0 = MadNLP.get_theta(ips)
        @test th0 > 100 * th_iterate
        @test MadNLP.robust!(ips) == MadNLP.REGULAR
        # only the P/S rows were re-solved: what is left is the iterate's own y part
        @test MadNLP.get_theta(ips) <= th_iterate + 1e-9
        rs = restoration_stats(e)
        @test rs.tried == 1 && rs.accepted == 1
        # straight back: MadNLP's own restoration's turn (nothing projected)
        @test CTE_._structural_restore!(ips, r) === nothing
        rs = restoration_stats(e)
        @test rs.tried == 1 && rs.accepted == 1
    end
end

@testset "restoration: installed with P only, user callback kept, opt-out" begin
    n = Ref(0)
    sol = solve(build_soffc(21); linear_solver=:sweeps, tol=1e-8, print_level=MadNLP.ERROR,
        intermediate_callback=_CountingCallback(n))
    @test sol.status == :SOLVE_SUCCEEDED
    @test n[] >= sol.iter
    r = sol.engine.cache[].solver.intermediate_callback
    @test r isa CTE_._Restorer && r.inner isa _CountingCallback
    @test restoration_stats(sol.engine).tried == 0
    ips = build_solver(build_soffc(21); structural_restoration=false, print_level=MadNLP.ERROR)
    @test ips.intermediate_callback isa MadNLP.NoUserCallback
    ips = build_solver(build_det(21); print_level=MadNLP.ERROR)
    @test !(ips.intermediate_callback isa CTE_._Restorer)
end

@testset "projection kernels, in-place Riccati, Schur" begin
    # A descriptor projection evaluates the physical weights directly. Check
    # all of the resulting moment rows against the full, scaled NLP.
    cases = [
        "soffc" => () -> build_soffc(21),
        "soffc, autoscale" => () -> build_soffc(21),
        "soffc, tail" => () -> SOFFCProblem(plant_data(21; Qf=gn_weight((x, t) -> [x[1], x[2]])),
            f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant),
        "soffc, free horizon" => () -> SOFFCProblem(plant_data(21; Tmin=1.5, Tmax=3.0),
            f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant; mass_matrix=M_plant),
        # a cost that is not quadratic in x: Q depends on the state
        "soffc, quartic cost" => () -> SOFFCProblem(plant_data(21), f_plant, G_plant, g_plant, H_plant,
            (x, u, t) -> ell_plant(x, u, t) + 0.3 * x[1]^4, phi_plant; mass_matrix=M_plant),
    ]
    for (name, mk) in cases
        @testset "$name" begin
            sol = solve(mk(); linear_solver=:mumps, tol=1e-8, print_level=MadNLP.ERROR,
                autoscale=occursin("autoscale", name))
            e = sol.engine
            v = _nlp_x(e.cache[].solver)
            vz, rz = _flow_sets(e)
            w = copy(v)
            w[vz] .*= 1.1
            projected, nfell = CTE_._project_flows(e, w; roll=false)
            @test nfell == 0 && norm(_res(e, projected)[rz], Inf) <= 1e-8
            @test isapprox(projected, v; rtol=1e-6)
        end
    end
    # the whole linearisation from the compiled Jacobian and residual, where the model
    # allows it (no lifted row, C, W, R constant): equal to the native one, and the
    # projection with it equal to the projection without
    nomass = [
        "soffc" => () -> SOFFCProblem(plant_data(21), f_plant, G_plant, g_plant, H_plant, ell_plant, phi_plant),
        "sooc" => () -> SOOCProblem(plant_data(21), f_plant, G_plant, ell_plant, phi_plant),
        "soffc, free horizon, autoscale" => () -> SOFFCProblem(plant_data(21; Tmin=1.5, Tmax=3.0), f_plant,
            G_plant, g_plant, H_plant, ell_plant, phi_plant),
    ]
    for (name, mk) in nomass
        @testset "compiled linearisation: $name" begin
            sol = solve(mk(); linear_solver=:mumps, tol=1e-8, print_level=MadNLP.ERROR,
                autoscale=occursin("autoscale", name))
            e = sol.engine
            v = _nlp_x(e.cache[].solver)
            X, U, _, _, _ = CTE_._unflatten(e, v)
            c = e.code
            M = e.M
            dts = c.ntf > 0 ? [v[(t-1)*e.nnode+c.otf+1] / M for t in 1:M] : fill(CTE_.nominal_step(e.prob.data), M)
            p = CTE_._npar(e.prob.data) == 0 ? e.prob.data.params : CTE_.params(e)
            lin = CTE_._stage_lin(e, v, X, U, dts, p, scales_P(e), scales_S(e))
            @test lin !== nothing && CTE_._STAGE_LIN[e.cache].ok
            for t in 1:M
                _, A, B, G, C0, W0, R0 = CTE_._init_node(e.prob, X[:, t+1], U[:, t], t * dts[t], p)
                @test isapprox(lin.As[t], A; rtol=1e-9, atol=1e-11)
                @test isapprox(lin.GGs[t], G * G'; rtol=1e-9, atol=1e-11)
                if e.hasW
                    @test isapprox(lin.BRs[t], B * R0 * B'; rtol=1e-9, atol=1e-11)
                    @test isapprox(lin.CWs[t], C0' * W0 * C0; rtol=1e-9, atol=1e-11)
                end
            end
            w = copy(v)
            vz, _ = _flow_sets(e)
            w[vz] .*= 1 .+ 0.2 .* (2 .* rand(MersenneTwister(9), length(vz)) .- 1)
            pc, _ = CTE_._project_flows(e, w; roll=false)
            CTE_._STAGE_LIN[e.cache].ok = false                    # the native path
            pn, _ = CTE_._project_flows(e, w; roll=false)
            @test isapprox(pc, pn; rtol=1e-9, atol=1e-11)
            @test norm(_res(e, pc), Inf) <= 1e-8
        end
    end
    # a mass matrix lifts rows: not this path
    em = solve(build_soffc(21); linear_solver=:mumps, tol=1e-8, print_level=MadNLP.ERROR).engine
    vm = _nlp_x(em.cache[].solver)
    Xm, Um, _, _, _ = CTE_._unflatten(em, vm)
    if em.code.nxd > 0
        @test CTE_._stage_lin(em, vm, Xm, Um, fill(CTE_.nominal_step(em.prob.data), em.M), nothing,
            scales_P(em), scales_S(em)) === nothing
    end
    # one implicit Riccati step, in place, against the allocating Newton it replaces
    rng = MersenneTwister(3)
    n = 6
    A = randn(rng, n, n) - 2I
    B = randn(rng, n, 2); Mq = B * B'
    G = randn(rng, n, n); Cst = G * G'
    X0 = Matrix(1.0I, n, n)
    dt = 0.05
    flow(Z) = A * Z .+ Z * A' .- Z * Mq * Z .+ Cst
    Xref, ok = _newton_riccati(Z -> Z .- X0 .- dt .* flow(Z), Z -> dt .* (A .- Z * Mq), X0)
    W = CTE_._RicWork(n)
    @test ok && CTE_._riccati_step!(W, X0, dt, A, Mq, Cst)
    @test isapprox(W.X, Xref; rtol=1e-9)             # both to the step's tolerance
    @test norm(W.X .- X0 .- dt .* flow(W.X)) <= 1e-10
    @test (@allocated CTE_._riccati_step!(W, X0, dt, A, Mq, Cst)) < 2_000
    @test CTE_._riccati_newton!(W, X0, dt, A, Mq, Cst)
    @test W.X ≈ Xref rtol=1e-9
    # a chain of stiff steps with coefficients that move from one stage to the next: the
    # same roots as Newton's (a Schur form kept ACROSS stages can land on another root)
    Xa = Matrix(1.0I, n, n); Xb = copy(Xa)
    W2 = CTE_._RicWork(n)
    for t in 1:40
        At = A .+ 0.5 .* randn(rng, n, n)
        Bt = 30 .* randn(rng, n, 2); Mt = Bt * Bt'
        Ct = Cst + 100.0 * t * I
        fl(Z) = At * Z .+ Z * At' .- Z * Mt * Z .+ Ct
        Xn_, okn = _newton_riccati(Z -> Z .- Xa .- dt .* fl(Z), Z -> dt .* (At .- Z * Mt), Xa)
        @test okn && CTE_._riccati_step!(W2, Xb, dt, At, Mt, Ct)
        Xa = Xn_; Xb = copy(W2.X)
        @test isapprox(Xb, Xa; rtol=1e-8)
    end
    # the Schur form on a kept work space is LAPACK's own
    F = randn(rng, 9, 9)
    ws = CTE_._SchurWork(9)
    T = copy(F)
    @test CTE_._schur!(ws, T)
    sf = schur(F)
    @test T == sf.T && ws.vs == sf.Z
    @test (@allocated CTE_._schur!(ws, copyto!(T, F))) == 0
end
