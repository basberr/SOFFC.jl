# Factor and solve a KKT system with variable block sizes as a chain of coupled time stages.

# Endpoint averaging couples both primal and dual rows to the previous
# node. Store the chain in reverse time so the lower link E_i has
# columns in the next time step. Keep only its active columns.
struct ChainStage{T}
    indices::Vector{Int}
    diagonal::Vector{NTuple{3,Int}}
    link::Vector{NTuple{3,Int}}
    cols::Vector{Int}
    D::Matrix{T}
    piv::Vector{LinearAlgebra.BlasInt}
    E::Matrix{T}
    W::Matrix{T}
    rhs::Matrix{T}
    tmp::Matrix{T}
end

mutable struct ChainSolver{T} <: AbstractBlockTridiagSolver{T}
    csc::SparseMatrixCSC{T,Int32}
    stages::Vector{ChainStage{T}}
    work::Vector{T}
    update::Matrix{T}
    rhs_buf::Vector{T}
    res_buf::Vector{T}
    abs_buf::Vector{T}
    in_pos::Int
    in_zero::Int
    in_neg::Int
    use_fallback::Bool
    fallback::Any
    nfallback::Int
end

# The sweep preconditioner removes the moment variables and rows. Its
# remaining indices still refer to the original KKT order through original.
function ChainSolver(A,L,nrhs=1; original=1:L.n)
    T = eltype(A)
    n,M = length(original),L.M
    size(A) == (n,n) || throw(DimensionMismatch("unexpected chain dimensions"))
    events = hasproperty(L,:events) ? L.events : StateStages()
    nv = L.nvar - length(events.slacks)
    nr = L.n - length(events.rows)
    indices = [Int[] for _ in 1:M]
    for (j,k) in enumerate(original)
        stage = if k <= M*L.nnode
            cld(k,L.nnode)
        elseif k <= nv
            k in L.vT ? M : 1  # terminal weight, or initial clock and mean
        elseif k <= L.nvar
            events.slacks[k-nv]
        elseif k <= nr
            min(M,cld(k-L.nvar,L.nrow))
        else
            events.rows[k-nr]
        end
        push!(indices[max(1,stage)],j)
    end
    if 0 in events.rows
        # Fold the chain into (1,M), (2,M-1), ... so the mixed endpoint
        # Hessian and boundary multipliers are local to the first pair.
        for i in 1:fld(M,2)
            append!(indices[i], indices[M+1-i])
        end
        resize!(indices,cld(M,2))
        M = length(indices)
    end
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
        ChainStage(indices[i],diag[i],link,cols,zeros(T,d,d),zeros(LinearAlgebra.BlasInt,d),
                   zeros(T,d,m),zeros(T,d,m),zeros(T,d,nrhs),zeros(T,m,nrhs))
    end
    m = maximum(s->length(s.cols),stages)
    ChainSolver(A,stages,zeros(T,_sytrf_lwork(T,maximum(length,indices))),zeros(T,m,m),
                zeros(T,n),zeros(T,n),zeros(T,n),0,0,0,false,nothing,0)
end

MadNLP.introduce(::ChainSolver) = "Block-tridiagonal stage solver"

function MadNLP.factorize!(B::ChainSolver)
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
        _sytrf!(s.D,s.piv,B.work) == 0 || return _activate_fallback!(B)
        p,z,q = _bk_inertia(s.D,s.piv)
        z == 0 || return _activate_fallback!(B)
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

# Use GEMV for one right-hand side and GEMM for SR1 columns.
chain_buffer(A,x::AbstractVector) = view(A,:,1)
chain_buffer(A,x::AbstractMatrix) = view(A,:,axes(x,2))
chain_rows(x::AbstractVector,idx) = view(x,idx)
chain_rows(x::AbstractMatrix,idx) = view(x,idx,:)

function solve_chain!(B::ChainSolver,x)
    for s in B.stages
        copyto!(chain_buffer(s.rhs,x),chain_rows(x,s.indices))
    end
    for i in reverse(eachindex(B.stages))
        s = B.stages[i]
        rhs = chain_buffer(s.rhs,x)
        if !isempty(s.cols)
            tmp = chain_buffer(s.tmp,x)
            mul!(tmp,transpose(s.W),rhs)
            prev = B.stages[i-1].rhs
            for k in axes(x,2), (j,c) in enumerate(s.cols)
                prev[c,k] -= tmp[j,k]
            end
        end
        LAPACK.sytrs!('L',s.D,s.piv,rhs)
    end
    for (i,s) in enumerate(B.stages)
        rhs = chain_buffer(s.rhs,x)
        if !isempty(s.cols)
            tmp = chain_buffer(s.tmp,x)
            copyto!(tmp,chain_rows(chain_buffer(B.stages[i-1].rhs,x),s.cols))
            mul!(rhs,s.W,tmp,-1,1)
        end
        copyto!(chain_rows(x,s.indices),rhs)
    end
    x
end

# Scalar solves and batched SR1 updates use the same backward error test.
_chain_error(B, x) = _sym_csc_berr(B.csc, x, B.rhs_buf, B.res_buf, B.abs_buf)
_chain_tol(B) = max(1e-9, 32eps(eltype(B.csc)))

function MadNLP.solve_linear_system!(B::ChainSolver{T},x::AbstractVector{T}) where T
    B.use_fallback && return _solve_fallback!(B,x)
    copyto!(B.rhs_buf,x)
    solve_chain!(B,x)
    # Large bound diagonals can amplify cancellation in the Schur updates.
    # Refine with the same factors before retrying with the sparse solver.
    for attempt in 1:3
        err = _chain_error(B,x)
        err <= _chain_tol(B) && return x
        (attempt == 3 || !isfinite(err)) && break
        x .+= solve_chain!(B,B.res_buf)
    end
    _activate_fallback!(B)
    _solve_fallback!(B,copyto!(x,B.rhs_buf))
end
