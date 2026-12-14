using SparseArrays

@testset "Reduced block factorization" begin
    mp = ContinuousTimeSOFFCExa.Midpoint
    layout = (;n=4,nvar=2,M=2,nnode=1,nrow=1)
    # Stage indices are (1,3) and (2,4). The full matrix stays invertible
    # when the first stage becomes singular on the second factorization.
    A = SparseMatrixCSC{Float64,Int32}(sparse([3. 0 0 0; 1 2 0 0; 0 1 -1 0; 1 0 1 -3]))
    B = mp.ChainSolver(A,layout)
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
    end
    @test B.nfallback == 1
end
