# Offload the reduced sparse linear system to a device solver while keeping
# nonlinear evaluations on the host.

# Send the sparsity pattern once, then only values and right-hand sides.
struct DeviceSolver{T,V,S} <: MN.AbstractLinearSolver{T}
    values::Vector{T}
    device_values::V
    rhs::V
    inner::S
end

function DeviceSolver(A,backend,nvar,logger)
    upload(x) = copyto!(CT.KA.allocate(backend,eltype(x),length(x)),x)
    nz = upload(nonzeros(A))
    D = MN._get_sparse_csc(size(A),upload(A.colptr),upload(A.rowval),nz)
    ls = CT._ls(CT._is_metal(backend) ? :sds : :cudss)
    opt = MN.default_options(ls)
    if CT._is_metal(backend)
        opt.n_primal = nvar
        opt.n_dual = size(A,1)-nvar
    end
    inner = CT._make_linear_solver(ls,D;opt,logger)
    DeviceSolver(nonzeros(A),nz,similar(nz,size(A,1)),inner)
end

function MN.factorize!(B::DeviceSolver)
    copyto!(B.device_values,B.values)
    MN.factorize!(B.inner)
    B
end

function MN.solve_linear_system!(B::DeviceSolver,x::Vector)
    copyto!(B.rhs,x)
    MN.solve_linear_system!(B.inner,B.rhs)
    copyto!(x,B.rhs)
end

MN.inertia(B::DeviceSolver) = MN.inertia(B.inner)
MN.introduce(B::DeviceSolver) = MN.introduce(B.inner)
