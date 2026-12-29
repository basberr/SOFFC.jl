# Compute a real Schur decomposition in place with reusable LAPACK workspace.

# `LinearAlgebra.schur` / `LAPACK.gees!` allocate their eigenvalue vectors, the Schur
# vectors and a work array on every call, and query the work size each time, for the
# 2M blocks of every sweep factorisation and the Newton steps of every flow
# projection.  The same LAPACK routine (dgees), on a work space made once.
struct _SchurWork{T<:LinearAlgebra.BlasReal}
    n::Int
    wr::Vector{T}; wi::Vector{T}
    vs::Matrix{T}                             # the Schur vectors Z of the last call
    work::Vector{T}
    sdim::Vector{LinearAlgebra.BlasInt}; info::Base.RefValue{LinearAlgebra.BlasInt}
    F::Matrix{T}                              # a matrix to decompose in place
    st::Vector{Int}; sz::Vector{Int}          # block starts and sizes, for the callers
end
function _SchurWork(::Type{T}, n::Int) where {T<:LinearAlgebra.BlasReal}
    ws = _SchurWork{T}(n, zeros(T, n), zeros(T, n), zeros(T, n, n), zeros(T, 1),
        zeros(LinearAlgebra.BlasInt, 1), Ref{LinearAlgebra.BlasInt}(0),
        zeros(T, n, n), zeros(Int, n), zeros(Int, n))
    _gees!(ws, ws.F, LinearAlgebra.BlasInt(-1))                 # the work size
    resize!(ws.work, max(Int(ws.work[1]), 3n, 1))
    ws
end
_SchurWork(n::Int) = _SchurWork(Float64, n)
for (fn, T) in ((:dgees_, Float64), (:sgees_, Float32))
    @eval function _gees!(ws::_SchurWork{$T}, A::Matrix{$T}, lwork::LinearAlgebra.BlasInt)
        n = ws.n
        ccall((LinearAlgebra.BLAS.@blasfunc($fn), LinearAlgebra.libblastrampoline), Cvoid,
            (Ref{UInt8}, Ref{UInt8}, Ptr{Cvoid}, Ref{LinearAlgebra.BlasInt},
                Ptr{$T}, Ref{LinearAlgebra.BlasInt}, Ptr{LinearAlgebra.BlasInt}, Ptr{$T},
                Ptr{$T}, Ptr{$T}, Ref{LinearAlgebra.BlasInt}, Ptr{$T},
                Ref{LinearAlgebra.BlasInt}, Ptr{Cvoid}, Ref{LinearAlgebra.BlasInt}, Clong, Clong),
            'V', 'N', C_NULL, n, A, max(1, n), ws.sdim, ws.wr, ws.wi, ws.vs, max(1, n), ws.work,
            lwork, C_NULL, ws.info, 1, 1)
        ws.info[] == 0
    end
end
"`A` (n x n, dense) becomes its real Schur form `T`, the vectors `Z` go to `ws.vs`: `A = Z T Z'`.  `false` if LAPACK failed."
function _schur!(ws::_SchurWork{T}, A::Matrix{T}) where {T<:LinearAlgebra.BlasReal}
    size(A) == (ws.n, ws.n) || throw(DimensionMismatch("Schur work space for n = $(ws.n), matrix $(size(A))"))
    ws.n == 0 && return true
    _gees!(ws, A, LinearAlgebra.BlasInt(length(ws.work)))
end
