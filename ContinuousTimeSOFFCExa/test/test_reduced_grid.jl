@testset "Reduced moment grid on restart" begin
    # P' = -P²/η², S = 1. The innovation integral is exactly P₀ - P(T),
    # so the objective including the terminal term must be P₀.
    d = ProblemData(nx=1,nu=1,nw=1,ny=1,N=11,T=1.,x0=[0.],P0=ones(1,1),params=(;η=1.))
    f(x,u,t,p) = [0.0]
    G(x,u,t,p) = zeros(1,1)
    g(x,t,p) = [x[1]]
    H(x,t,p) = fill(p.η,1,1)
    l(x,u,t,p) = u[1]^2
    phi(x,t,p) = x[1]^2
    prob = SOFFCProblem(d,f,G,g,H,l,phi)
    method = :reduced_kkt
    for opts in ((;), (;hessian=:exact), (;gain_policy=:eliminated), (;gain_policy=:explicit))
        q = haskey(opts,:gain_policy) ? SOFFCProblem(d,f,G,g,H,l,phi;noise_order=1) : prob
        s = solve(q;method,opts...)
        e = s.engine
        solver = e.cache[].solver
        original = diff(s.nlp.nodes)
        @test original[1] == 1
        update_params!(e;η=0.01)
        r = resolve!(e)
        @test r.status == :SOLVE_SUCCEEDED
        @test 32 < diff(r.nlp.nodes)[1] <= 16_384
        @test r.objective ≈ 1.0 rtol=0.01
        @test r.P[1,end] ≈ 1/10001 rtol=1e-8
        @test e.cache[].solver === solver
        @test diff(s.nlp.nodes) == original
        tape = e.cache[].a.w
        @test resolve!(e).objective ≈ r.objective
        @test e.cache[].a.w === tape
        update_boundary!(e;P0=fill(1e-4,1,1))
        mild = resolve!(e)
        @test diff(mild.nlp.nodes) == original
        @test mild.objective ≈ 1e-4 rtol=0.01
    end
    counts = fill(2,10)
    fixed = solve(prob;method,substeps=counts)
    update_params!(fixed.engine;η=0.01)
    @test diff(resolve!(fixed.engine).nlp.nodes) == counts
end

@testset "Fast terminal Riccati transient" begin
    # P = 1 and S(t) = 1 / (1 + 100²(1 - t)). Only the regulator has
    # a boundary transient. The running cost is the integral of S.
    d = ProblemData(nx=1,nu=1,nw=1,ny=1,N=11,T=1.,x0=[0.],P0=ones(1,1))
    f(x,u,t) = [100u[1]]
    G(x,u,t) = ones(1,1)
    g(x,t) = [x[1]]
    H(x,t) = ones(1,1)
    l(x,u,t) = u[1]^2
    phi(x,t) = x[1]^2
    prob = SOFFCProblem(d,f,G,g,H,l,phi)
    s = solve(prob;method=:reduced_kkt)
    counts = diff(s.nlp.nodes)
    @test s.status == :SOLVE_SUCCEEDED
    @test all(<=(32),counts[1:end-1])
    @test 32 < counts[end] <= 16_384
    # Check the quadrature on the selected grid independently of the
    # remaining integration error relative to the continuous solution.
    t = s.nlp.P.t
    S = @. 1 / (1 + 100^2*(1-t))
    integral = sum(diff(t) .* (S[1:end-1] .+ S[2:end]))/2
    @test s.objective - 1 ≈ integral atol=1e-12
    @test s.objective - 1 ≈ log1p(100^2)/100^2 rtol=0.02

    # B = 0 at the last midpoint and 100 at the preceding one. The same
    # transient now occurs one interval earlier, where the cap is 32.
    early(x,u,t) = [1000*(0.95-t)*u[1]]
    shifted = SOFFCProblem(d,early,G,g,H,l,phi)
    a = ContinuousTimeSOFFCExa.Midpoint.problem(shifted;exact=false)
    @test a.counts[end-1:end] == [32,1]
end
