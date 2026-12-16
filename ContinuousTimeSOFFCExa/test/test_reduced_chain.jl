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
    B = mp.Solver(base,4,view(basis,:,1:0),0,zeros(4,0),mp.lu_storage(0),Float64[],nothing)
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
