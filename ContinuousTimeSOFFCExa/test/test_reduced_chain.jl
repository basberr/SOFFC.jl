using SparseArrays

@testset "Reduced block factorization" begin
    mp = ContinuousTimeSOFFCExa.Midpoint
    layout = (;n=4,nvar=2,M=2,nnode=1,nrow=1)
    # Stage indices are (1,3) and (2,4). The full matrix stays invertible
    # when the first stage becomes singular on the second factorization.
    A = SparseMatrixCSC{Float64,Int32}(sparse([3. 0 0 0; 1 2 0 0; 0 1 -1 0; 1 0 1 -3]))
    B = mp.ChainSolver(A,layout,3)
    for pivot in (3.,0.,4.)
        A[1,1] = pivot
        K = Symmetric(Matrix(A),:L)
        MadNLP.factorize!(B)
        @test B.use_fallback == iszero(pivot)
        λ = eigvals(K)
        @test MadNLP.inertia(B) == (count(>(0),λ),0,count(<(0),λ))
        X = reshape(collect(1.:8.),4,2)
        ref = K \ X
        for x in eachcol(X)
            MadNLP.solve_linear_system!(B,x)
        end
        @test X ≈ ref
        for rank in (3,1,2)
            U = reshape(collect(1.:2rank),2,rank)
            Z = [U;zeros(2,rank)]
            expected = K \ Z
            mp.solve_updates!(B,Z,U)
            @test Z ≈ expected
        end
    end
    @test B.nfallback == 1
end

@testset "Reduced SR1 with changing rank" begin
    mp = ContinuousTimeSOFFCExa.Midpoint
    layout = (;n=4,nvar=2,M=2,nnode=1,nrow=1)
    A = SparseMatrixCSC{Float64,Int32}(sparse([3. 0 0 0; 1 2 0 0; 0 1 -1 0; 1 0 1 -3]))
    base = mp.ChainSolver(A,layout,3)
    basis = [0.1 0.3 -0.5; 0.4 -0.2 0.8]
    B = mp.Solver(base,4,2)
    # Wrong inertia both before the first update and after a valid one.
    for (pivot,rank) in ((-3.,2),(3.,0),(3.,3),(-3.,3),(3.,1),(3.,2),(3.,0),(3.,3))
        A[1,1] = pivot
        B.U = view(basis,:,1:rank)
        MadNLP.factorize!(B)
        @test B.active == (pivot > 0 ? rank : 0)
        K = Matrix(Symmetric(Matrix(A),:L))
        pivot > 0 && (K[1:2,1:2] .+= B.U*B.U')
        for rhs in ([3.,1.,-2.,1.],[-1.,4.,5.,0.])
            @test MadNLP.solve_linear_system!(B,copy(rhs)) ≈ K \ rhs
        end
    end
end

# A residual-triggered sparse retry can change the reported inertia.
mutable struct _RetryBase <: MadNLP.AbstractLinearSolver{Float64}
    retried::Bool
end
MadNLP.factorize!(b::_RetryBase) = (b.retried=false)
MadNLP.inertia(b::_RetryBase) = b.retried ? (1,0,3) : (2,0,2)
MadNLP.solve_linear_system!(b::_RetryBase,x::Vector{Float64}) = (b.retried=true; x)

@testset "Reduced SR1 checks the final factorization" begin
    mp = ContinuousTimeSOFFCExa.Midpoint
    B = mp.Solver(_RetryBase(false),4,2)
    B.U = view(ones(2,1),:,1:1)
    MadNLP.factorize!(B)
    @test B.base.retried && B.active == 0
end

@testset "Reduced SR1 forgets invalid samples" begin
    mp = ContinuousTimeSOFFCExa.Midpoint
    B = mp.Solver(_RetryBase(false),4,2)
    nominal = (;grad! = (o,x)->fill!(o,0.), O=(;I=Int[]))
    cb = (;grad! = (o,x)->copyto!(o,x), objh! = (o,x)->fill!(o,0.), O=nominal.O)
    wrapped, reset! = mp.secant_callbacks((;cb,nominal),Ref(B),2,2)
    sample(x) = wrapped.objh!(Float64[],[0.,x])
    sample(0.)
    sample(1.)
    @test size(B.U,2) == 1
    sample(NaN)
    @test isempty(B.U)
    sample(2.)
    @test isempty(B.U)
    sample(3.)
    @test size(B.U,2) == 1
    reset!()
    sample(4.)
    @test isempty(B.U)
end

@testset "Newton refinement preserves the operator after a failed correction" begin
    mp = ContinuousTimeSOFFCExa.Midpoint
    # Primal block [1 2; 2 1]. The first RHS has positive curvature, the
    # second has negative curvature and forces the projected CG fallback.
    layout = (;n=4,nvar=2,M=2,nnode=1,nrow=1)
    A = SparseMatrixCSC{Float64,Int32}(spdiagm([1.,1.,-1.,-1.]))
    base = mp.ChainSolver(A,layout)
    blocks = [mp.MomentBlock([i],ones(1,1)) for i in 1:2]
    flows = [mp.MomentFlow(1,1) for _ in 1:2]
    flows[1].B[1] = 1.
    flows[2].C[1] = 2.
    nk = mp.NewtonKrylov(blocks,[1],[1,2],flows,mp.FeedbackStep{Float64}[],zeros(1,0),
        ntuple(_->zeros(1,1),5),ntuple(_->zeros(4),6),true,false,false,0,0)
    B = mp.Solver(base,4,2)
    B.newton = nk
    MadNLP.factorize!(B)
    rhs = [1.,1.,0.,0.]
    x = MadNLP.solve_linear_system!(B,copy(rhs))
    @test x ≈ rhs/3
    correction = [1.,-1.,0.,0.]
    y = MadNLP.solve_linear_system!(B,copy(correction))
    @test y == correction && nk.active && nk.fallbacks == 1
    @test mp.coupling!(copy(x),nk,x) ≈ rhs
    @test mp.coupling!(copy(y),nk,y) ≈ -correction
    # Before any successful solve a fresh factorization can drop the coupling.
    MadNLP.factorize!(B)
    MadNLP.solve_linear_system!(B,copy(correction))
    @test !nk.active && nk.fallbacks == 2
end
