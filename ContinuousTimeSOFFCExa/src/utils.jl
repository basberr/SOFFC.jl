# Pack symmetric matrices and compute the scales and diagonal shifts used by both methods.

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
