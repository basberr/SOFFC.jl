# =============================================================================
# utils.jl --- code generation (:rgf vs :eval) and the vech packing
# =============================================================================

# Where `codegen = :eval` puts its functions: a module of its own, so emitted
# names cannot collide with anything else.
module _Gen
    using Symbolics
    Symbolics.RuntimeGeneratedFunctions.init(@__MODULE__)
    Base.Experimental.@optlevel 0
end

"""
    _emit_expr(which, args...)

The raw `Expr` of `Symbolics.build_function(args...; expression=Val{true}, cse=true)`:
the scalar function, or its in-place (`:iip`) or out-of-place variant.
"""
function _emit_expr(which::Symbol, args...)
    r = Symbolics.build_function(args...; expression=Val{true}, cse=true)
    which === :scalar ? r : (which === :iip ? r[2] : r[1])
end

# Cast before constant folding. In particular, Symbolics can emit -1 * π,
# which promotes a Float32 expression to Float64 and fails on Metal.
_cast_literals(x::Union{Float64,AbstractIrrational}, ::Type{T}) where {T<:AbstractFloat} = T(x)
_cast_literals(x::QuoteNode, ::Type{T}) where {T<:AbstractFloat} =
    x.value isa Union{Float64,AbstractIrrational} ? QuoteNode(T(x.value)) : x
_cast_literals(x::Expr, ::Type{T}) where {T<:AbstractFloat} =
    Expr(x.head, map(a -> _cast_literals(a, T), x.args)...)
_cast_literals(x, ::Type{<:AbstractFloat}) = x

"""
    _compile_expr(expr, codegen::Symbol, ::Type{T}=Float64)

`:eval` gives a singleton function (isbits, so usable in a GPU kernel); `:rgf` a
RuntimeGeneratedFunction (callable across world ages, CPU only).
"""
function _compile_expr(expr, codegen::Symbol, ::Type{T}=Float64) where {T<:AbstractFloat}
    expr === nothing && return nothing
    ex = T === Float64 ? expr : _cast_literals(expr, T)
    codegen === :eval && return Base.eval(_Gen, ex)
    codegen === :rgf &&
        return Symbolics.RuntimeGeneratedFunctions.RuntimeGeneratedFunction(_Gen, _Gen, ex)
    error("codegen must be :rgf or :eval, got :$codegen")
end

# -----------------------------------------------------------------------------
# vech: the lower triangle, column-major -- how P and S are carried everywhere.
# -----------------------------------------------------------------------------

"""
    pack_vech(P) -> Vector

The lower triangle of a symmetric `P`, column-major.
"""
function pack_vech(P::AbstractMatrix)
    nx = LinearAlgebra.checksquare(P)
    v = Vector{eltype(P)}(undef, _np(nx))
    i = 1
    @inbounds for c in 1:nx, r in c:nx
        v[i] = P[r, c]
        i += 1
    end
    v
end

"""
    unpack_P(v, nx) -> Matrix

The full symmetric `nx x nx` matrix from its `vech`; inverse of `pack_vech`.
"""
function unpack_P(v::AbstractVector, nx::Int)
    length(v) == _np(nx) || throw(DimensionMismatch(
        "vech of length $(length(v)) does not fit an $nx x $nx matrix"))
    P = Matrix{eltype(v)}(undef, nx, nx)
    i = 1
    @inbounds for c in 1:nx, r in c:nx
        P[r, c] = v[i]
        P[c, r] = v[i]
        i += 1
    end
    P
end

# Map both (i,j) and (j,i) to their common packed position.
_vech_positions(nx::Int) = unpack_P(1:_np(nx), nx)

# The Lyapunov solves also need the inverse map, from packed entry to (row, column).
function _vech_indices(nx::Int)
    positions = _vech_positions(nx)
    rows = Vector{Int}(undef, _np(nx))
    cols = similar(rows)
    for c in 1:nx, r in c:nx
        k = positions[r, c]
        rows[k], cols[k] = r, c
    end
    rows, cols, positions
end

"Positions of the diagonal entries inside a vech."
function _diag_vech(nx::Int)
    idx = Vector{Int}(undef, nx)
    k = 1
    for c in 1:nx
        idx[c] = k
        k += nx - c + 1
    end
    idx
end

# The NLP stores L*D when Σ = D*Σ_scaled*D. A row broadcasts across actuators
# and stages, and works with symbolic kernel parameters as well as numeric scales.
_gain_column_scales(sΣ, nx) = reshape(sqrt.(sΣ[_diag_vech(nx)]), 1, nx)

"""
    _eps_shift(M) -> _EPS * tr(M)/n + _EPS^2

The diagonal shift that regularises the inverse of a symmetric positive
(semi)definite `M` (`H*H'`, `R`): RELATIVE to the scale of `M` (its mean
eigenvalue `tr(M)/n`), so a small but well-conditioned `M` is inverted almost
exactly -- an absolute `1e-12*I` changed `inv(H*H')` by 84% at `H*H' ~ 2e-13`, i.e.
silently capped the sensor precision.  The `_EPS^2` floor keeps `M = 0` invertible.
Works on numbers and on parameter-dependent symbolic entries alike.
"""
_eps_shift(M) = _EPS * sum(M[i, i] for i in axes(M, 1)) / size(M, 1) + _EPS^2

"""
    _inv_const(M) -> inv(M + _eps_shift(M)*I)

The inverse of a matrix that is constant along the trajectory (`H*H'`, `R`), for the
trace.  Numbers are inverted numerically; entries that depend on declared parameters
stay symbolic and are inverted by LU.  Never Symbolics' default `inv`: it expands
cofactors, O(n * n!) even when every entry is a number.
"""
function _inv_const(M)
    vals = Symbolics.value.(M)
    if all(v -> v isa Number, vals)
        A = Float64.(vals)
        return Num.(inv(A + _eps_shift(A) * I))
    end
    inv(M + _eps_shift(M) * I; laplace=false)
end

"""
    _check_posdef_or_warn(M, label) -> M

Warn when a CONSTANT matrix about to be inverted as `inv(M + _eps_shift(M)*I)` is not
safely positive definite: that inverse never errors, it silently puts ~1e12 / (mean
eigenvalue) on a missing direction.  Parameter-dependent matrices cannot be checked
at trace time.
"""
function _check_posdef_or_warn(M, label::String)
    vals = Symbolics.value.(M)
    all(v -> v isa Number, vals) || return M
    A = Float64.(vals)
    lo = eigmin(Symmetric(A))
    lo <= 1e-8 * max(1.0, maximum(abs, A)) && @warn(
        "$label is singular or not positive definite (smallest eigenvalue " *
        "$lo) -- inv($label + $_EPS*tr/n*I) will silently put ~1e12/(tr/n) on the missing " *
        "direction(s).  Check that every control (for R) / every output (for " *
        "H*H') is actually penalised / noisy in the cost or model you wrote.")
    M
end

# -----------------------------------------------------------------------------
# A real Schur form without garbage
# -----------------------------------------------------------------------------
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
