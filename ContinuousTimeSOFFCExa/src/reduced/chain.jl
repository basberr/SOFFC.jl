# Endpoint averaging couples both primal and dual rows to the previous
# node. Store the chain in reverse time so the lower link E_i has
# columns in the next time step. Keep only its active columns.
struct ChainStage
    indices::Vector{Int}
    diagonal::Vector{NTuple{3,Int}}
    link::Vector{NTuple{3,Int}}
    cols::Vector{Int}
    D::Matrix{Float64}
    piv::Vector{LinearAlgebra.BlasInt}
    E::Matrix{Float64}
    W::Matrix{Float64}
    rhs::Vector{Float64}
    tmp::Vector{Float64}
end

mutable struct ChainSolver <: CT.AbstractBlockTridiagSolver
    csc::SparseMatrixCSC{Float64,Int32}
    stages::Vector{ChainStage}
    work::Vector{Float64}
    update::Matrix{Float64}
    rhs_buf::Vector{Float64}
    res_buf::Vector{Float64}
    abs_buf::Vector{Float64}
    in_pos::Int
    in_zero::Int
    in_neg::Int
    use_fallback::Bool
    fallback::Any
    nfallback::Int
end

function ChainSolver(A,L)
    n,M = L.n,L.M
    size(A) == (n,n) && n == L.nvar+M*L.nrow && L.nvar-M*L.nnode in (0,1) ||
        throw(ArgumentError("unexpected reduced KKT dimensions"))
    indices = [vcat((i-1)*L.nnode .+ (1:L.nnode),
                    L.nvar+(i-1)*L.nrow .+ (1:L.nrow)) for i in 1:M]
    # The extra clock tf_0 appears only in the first clock equality.
    L.nvar > M*L.nnode && push!(indices[1],L.nvar)
    reverse!(indices)
    stage, pos = zeros(Int,n), zeros(Int,n)
    for i in 1:M, (j,k) in enumerate(indices[i])
        stage[k],pos[k] = i,j
    end
    diag = [NTuple{3,Int}[] for _ in 1:M]
    links = [NTuple{3,Int}[] for _ in 1:M]
    for j in 1:n, k in nzrange(A,j)
        r = rowvals(A)[k]
        a,b = stage[r],stage[j]
        if a == b
            lo,hi = minmax(pos[r],pos[j])
            push!(diag[a],(k,hi,lo))
        elseif a == b+1
            push!(links[a],(k,pos[r],pos[j]))
        elseif b == a+1
            push!(links[b],(k,pos[j],pos[r]))
        else
            throw(ArgumentError("KKT entry ($r,$j) couples nonadjacent stages"))
        end
    end
    stages = map(1:M) do i
        cols = sort!(unique(last.(links[i])))
        link = [(k,r,searchsortedfirst(cols,c)) for (k,r,c) in links[i]]
        d,m = length(indices[i]),length(cols)
        ChainStage(indices[i],diag[i],link,cols,zeros(d,d),zeros(LinearAlgebra.BlasInt,d),
                   zeros(d,m),zeros(d,m),zeros(d),zeros(m))
    end
    m = maximum(s->length(s.cols),stages)
    ChainSolver(A,stages,zeros(CT._dsytrf_lwork(maximum(length,indices))),zeros(m,m),
                zeros(n),zeros(n),zeros(n),0,0,0,false,nothing,0)
end

MN.introduce(::ChainSolver) = "Block-tridiagonal midpoint solver"

function MN.factorize!(B::ChainSolver)
    B.use_fallback = false
    B.in_pos = B.in_zero = B.in_neg = 0
    values = nonzeros(B.csc)
    for s in B.stages
        fill!(s.D,0.)
        for (k,r,c) in s.diagonal
            s.D[r,c] = values[k]
        end
        for (k,r,c) in s.link
            s.E[r,c] = values[k]
        end
    end
    # Eliminate from the initial node so tight terminal bounds do not
    # propagate through the Schur updates. Reuse W_i = D_i \ E_i for
    # every SR1 column and every iterative refinement solve.
    for i in reverse(eachindex(B.stages))
        s = B.stages[i]
        CT._dsytrf!(s.D,s.piv,B.work) == 0 || return CT._activate_fallback!(B)
        p,z,q = CT._bk_inertia(s.D,s.piv)
        z == 0 || return CT._activate_fallback!(B)
        B.in_pos += p
        B.in_neg += q
        isempty(s.cols) && continue
        LAPACK.sytrs!('L',s.D,s.piv,copyto!(s.W,s.E))
        m = length(s.cols)
        mul!(view(B.update,1:m,1:m),transpose(s.E),s.W)
        D = B.stages[i-1].D
        for c in 1:m, r in c:m
            D[s.cols[r],s.cols[c]] -= B.update[r,c]
        end
    end
    B
end

function solve_chain!(B::ChainSolver,x)
    for s in B.stages
        copyto!(s.rhs,view(x,s.indices))
    end
    for i in reverse(eachindex(B.stages))
        s = B.stages[i]
        if !isempty(s.cols)
            mul!(s.tmp,transpose(s.W),s.rhs)
            prev = B.stages[i-1].rhs
            for (j,c) in enumerate(s.cols)
                prev[c] -= s.tmp[j]
            end
        end
        LAPACK.sytrs!('L',s.D,s.piv,s.rhs)
    end
    for (i,s) in enumerate(B.stages)
        if !isempty(s.cols)
            copyto!(s.tmp,view(B.stages[i-1].rhs,s.cols))
            mul!(s.rhs,s.W,s.tmp,-1.,1.)
        end
        copyto!(view(x,s.indices),s.rhs)
    end
    x
end

function MN.solve_linear_system!(B::ChainSolver,x::AbstractVector{Float64})
    B.use_fallback && return CT._solve_fallback!(B,x)
    copyto!(B.rhs_buf,x)
    solve_chain!(B,x)
    # Large bound diagonals can amplify cancellation in the Schur updates.
    # Refine with the same factors before retrying with the sparse solver.
    for attempt in 1:3
        err = CT._sym_csc_berr(B.csc,x,B.rhs_buf,B.res_buf,B.abs_buf)
        err <= 1e-9 && return x
        (attempt == 3 || !isfinite(err)) && break
        x .+= solve_chain!(B,B.res_buf)
    end
    CT._activate_fallback!(B)
    CT._solve_fallback!(B,copyto!(x,B.rhs_buf))
end
