@testset "Reject nonfinite Padé trials and reuse the workspace" begin
    mp = ContinuousTimeSOFFCExa.Midpoint
    for T in (Float32,Float64)
        w = (;chunk=[mp.flow_storage(1,T)],failed=[false])
        function trial(a)
            mp.moment_chunks!(w) do _,flow
                mp.refresh_flow!(flow,one(T),fill(a,1,1),zeros(T,1,1),ones(T,1,1))
            end
        end
        @test !trial(floatmax(T))
        @test trial(one(T))
        @test all(isfinite,only(w.chunk).E)
    end
end

@testset "Padé adjoint precision and allocations" begin
    function adjoint_sample(T)
        rng = MersenneTwister(31)
        n = 18
        work = (;Z=zeros(T,2n,n),delta=zeros(T,2n,n),tmp=zeros(T,n,n))
        flow = (;T=T.(randn(rng,2n,2n)), E=T.(randn(rng,2n,2n)))
        X,Ω = T.(randn(rng,n,n)),T.(randn(rng,n,n))
        A,D,W = ntuple(_->zeros(T,n,n),3)
        step!() = ContinuousTimeSOFFCExa.Midpoint.graph_add!(work,A,D,W,flow,X,Ω,T(0.01))
        step!()
        bytes = @allocated step!()
        (;bytes,weights=[A D W])
    end
    single = adjoint_sample(Float32)
    @test single.weights ≈ adjoint_sample(Float64).weights rtol=2e-6
    # Mixed-precision mul! coefficients cause allocations in every substep.
    @test single.bytes == 0
end

@testset "Reduced mass solves and pullbacks" begin
    mp = ContinuousTimeSOFFCExa.Midpoint
    rng = MersenneTwister(17)
    n = 6
    for rows in (Int[], [2], [1,4,6], collect(1:n))
        M = Matrix{Float64}(I,n,n)
        R = randn(rng,length(rows),length(rows))
        M[rows,rows] += R'*R
        fac = mp.lu_storage(length(rows))
        mp.factor_mass!(fac,M,rows)
        jm = zeros(n,n)
        work = (;mass=mp.mass_work(rows,n,n+3),blocks=(jm,))
        expected = zeros(n,n)
        for width in (n+3,2,n)
            B = randn(rng,n,width)
            Y = mp.mass_solve!(fac,copy(B),work)
            @test Y ≈ M \ B
            Γ = randn(rng,n,width)
            bar = copy(Γ)
            mp.mass_pullback!(work,fac,bar,Y)
            @test bar ≈ M' \ Γ
            expected .-= (M' \ Γ)*Y'
            @test jm[rows,rows] ≈ expected[rows,rows]
        end
        W = randn(rng,n,n)
        Z = mp.mass_solve!(fac',copy(W),work)
        mp.mass_solve!(fac',Z',work)
        @test Z ≈ M' \ W / M
    end

    # The nominal trace prescales a constant diagonal. The moment trace
    # must still divide by it, even with no lifted derivatives.
    for (mass,rows) in ((nothing,Int[]), ((x,t)->[1. 0.; 0. 3.],[2]))
        p = SOFFCProblem(plant_data(5),f_plant,G_plant,g_plant,H_plant,ell_plant,phi_plant;
                         mass_matrix=mass)
        a = mp.problem(p;exact=false,substeps=ones(Int,4))
        @test isempty(a.e.code.liftrows)
        @test a.k.mass_rows == rows
        @test vec(first(a.w.r.nodes).c.G) ≈ [0., isnothing(mass) ? 1. : 1/3]
    end
end

@testset "Observation products match a dense Riccati step" begin
    mp = ContinuousTimeSOFFCExa.Midpoint
    rng = MersenneTwister(154)
    n,h = 8,0.01
    for y in (2,4,7)
        C = randn(rng,y,n)
        H = randn(rng,y,y)
        WC = (H*H'+I) \ C
        D = C'*WC
        Q = Matrix{Float64}(I,n,n)
        P,S = [randn(rng,n,n) for _ in 1:2]
        P,S = P*P',S*S'
        tmp = zeros(n,n)
        @test mp.innovation!(similar(tmp),(;C,WC,D),P,tmp) ≈ P*D*P
        # With identity graph denominators the two half sources add
        # directly and the terminal contribution to the filter is S.
        r = (;nodes=[(;c=(;C,WC,D,Q))],dt=[h],allP=[P,P],allS=[S,S],
             U=[mp.lu_storage(n)],V=[mp.lu_storage(n)])
        w = (;r,seq=[zeros(n,n) for _ in 1:6],lp=[similar(tmp)],ls=[similar(tmp)],
             chunk=[(;x=similar(tmp),y=similar(tmp),tmp)])
        @test mp.feedback_cost(w) ≈ dot(S,P)+h*(dot(Q,P)+dot(S,P*D*P))
        mp.adjoints!(w)
        @test w.seq[5] ≈ S+h*(Q+D*P*S+S*P*D)
        @test w.seq[6] ≈ h*P*D*P
    end
end
