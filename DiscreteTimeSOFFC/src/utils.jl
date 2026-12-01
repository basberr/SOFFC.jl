"""
Utility functions for augmented state estimation, interpolation,
and optimization problem management.
"""

#---------------------------------------#
#---------- Dimension Helpers ----------#
#---------------------------------------#

"""
    get_dims(ns, nξ) -> (nx, nc)

Return the dimensions of augmented states.

# Arguments
- `ns::Int`: number of states
- `nξ::Int`: number of exogenous variables

# Returns
- `nx`: total state dimension (`ns + nξ`)
- `nc`: number of lower-triangular elements (`nx*(nx+1)÷2`)
"""
function get_dims(ns::Int, nξ::Int)
    nx = ns + nξ
    nc = (nx * (nx + 1)) ÷ 2
    return nx, nc
end

#---------------------------------------#
#--------- Matrix / Vector Ops ---------#
#---------------------------------------#

"""
    vech2symm(x) -> Symmetric

Convert a half-vectorisation vector to a symmetric matrix.
"""
function vech2symm(x::AbstractVector{T}) where T
    raw = (sqrt(1 + 8length(x)) - 1) / 2
    n   = round(Int, raw)
    @assert abs(raw - n) < 1e-9  "vech2symm: input length $(length(x)) is not a triangular number n(n+1)/2"
    M  = Matrix{T}(undef, n, n)
    k  = 0
    for j in 1:n, i in j:n
        k += 1
        M[i,j] = M[j,i] = x[k]
    end
    return Symmetric(M)
end

"""
    eye([T=Float64,] n) -> Matrix

Return an `n×n` identity matrix of element type `T` (mirrors MATLAB's `eye`).
"""
eye(T::Type, n::Int) = diagm(ones(T, n))
eye(n::Int)          = diagm(ones(n))

# Stack a vector of equally-sized matrices into an `r x c x length(v)` array
# (3-D arrays pass through unchanged).
stack_to_3d(v::AbstractArray{<:Real,3}) = v
stack_to_3d(v::Vector{<:AbstractMatrix}) = reshape(reduce(hcat, v), size(v[1], 1), size(v[1], 2), length(v))

"""
    idiag(n) -> Vector{Int}

Return the linear indices of the diagonal elements inside a half-vectorised
lower-triangular vector of an `n×n` matrix.
"""
idiag(n::Int) = [(i - 1) * n - (i - 2) * (i - 1) ÷ 2 + 1 for i in 1:n]

"""
    vech(L) -> Vector

Return the column-wise lower-triangular (half-vectorisation) of matrix `L`.

# Examples
```julia-repl
julia> vech([1 2; 2 3])
3-element Vector{Int64}: [1, 2, 3]
```
"""
function vech(L::AbstractMatrix{T}) where {T}
    n  = LinearAlgebra.checksquare(L)
    nc = n * (n + 1) ÷ 2
    c  = Vector{T}(undef, nc)
    k  = 0
    @inbounds for j in 1:n, i in j:n
        k    += 1
        c[k]  = L[i, j]
    end
    return c
end

"""
    unvech(c) -> Matrix

Reconstruct a lower-triangular matrix from its half-vectorisation `c`.
"""
function unvech(c::AbstractVector{T}) where {T}
    ns2 = length(c)
    raw = (sqrt(1 + 8ns2) - 1) / 2
    n   = round(Int, raw)
    @assert abs(raw - n) < 1e-9  "unvech: input length $ns2 is not a triangular number n(n+1)/2"
    L   = zeros(T, n, n)
    k   = 0
    @inbounds for j in 1:n, i in j:n
        k      += 1
        L[i, j] = c[k]
    end
    return L
end

#---------------------------------------#
#---------- Autoscale Helpers ----------#
#---------------------------------------#
#
# Support for `autoscale` (see `build_soffc`/`build_jump_model`): a per-state-
# component power-of-two scale, congruent onto vech, used to rewrite the P/S
# covariance decision variables as O(1) quantities. The change of variables is
# exact in floating point because every factor is a power of two — an exponent
# shift, never a rounding operation. 

"""
    _vech_rowcol(n) -> Vector{Tuple{Int,Int}}

Return, for each position `k` of a length-`n(n+1)/2` half-vectorisation, the
`(row, col)` pair of the `n×n` matrix it corresponds to — in the exact order
`vech`/`unvech` use (`for j in 1:n, i in j:n`), so a scale built from this
mapping applies at the right vech position without re-deriving the layout.
"""
function _vech_rowcol(n::Int)
    nc = n * (n + 1) ÷ 2
    rc = Vector{Tuple{Int,Int}}(undef, nc)
    k = 0
    @inbounds for j in 1:n, i in j:n
        k += 1
        rc[k] = (i, j)
    end
    return rc
end

"""
    _scale_from_diag(diag_vals, nx; rtol=1e-6) -> Vector{Float64}

Per-state-component scale `e_i = 2^round(log2(sqrt(diag_vals_i)))`, i.e. the
power of two nearest `sqrt(diag_vals_i)`. A component that is zero, non-finite or
negligible — at most `rtol` times the largest finite diagonal value, e.g. the
numerically vanishing `S` diagonal of a state that does not affect the cost — maps
to `1.0`: that state component is left unscaled rather than normalised to noise (a
factor that tiny would blow up any later guess in which the component matters). An
entirely degenerate `diag_vals` gives all ones. The exponent is clamped to `±60` so
a pathological input (e.g. `P0` with a `1e-300` entry) cannot manufacture an overflow.
"""
function _scale_from_diag(diag_vals::AbstractVector{<:Real}, nx::Int; rtol::Real=1e-6)
    d = max.(float.(diag_vals), 0.0)
    dmax = maximum(x -> isfinite(x) ? x : 0.0, d; init=0.0)
    dmax > 0 || return ones(nx)
    e = [isfinite(x) && x > rtol * dmax ? sqrt(x) : 1.0 for x in d]
    return [2.0^clamp(round(log2(x)), -60, 60) for x in e]
end

"""
    _vech_outer(e, nx) -> Vector{Float64}

Symmetric outer product of the per-component scale `e` onto vech: position
`k` (mapping to matrix entry `(r,c)`) gets `e[r] * e[c]`. This is the variable
scale for a non-Cholesky covariance block — the congruence `X = D X̃ D` with
`D = diag(e)`, written on `vech(X)`.
"""
function _vech_outer(e::AbstractVector{<:Real}, nx::Int)
    rc = _vech_rowcol(nx)
    return [e[r] * e[c] for (r, c) in rc]
end

"""
    _vech_row(e, nx) -> Vector{Float64}

Row-only scale of `e` onto vech: position `k` (mapping to `(r,c)`) gets
`e[r]`. This is the variable scale for a Cholesky FACTOR `vech(L)`: the
congruence `X = D X̃ D` corresponds to `L = D L̃` (row index only), since
`D L̃ L̃' D = D X̃ D = X`.
"""
function _vech_row(e::AbstractVector{<:Real}, nx::Int)
    rc = _vech_rowcol(nx)
    return [e[r] for (r, c) in rc]
end

"""
    _envelope_diag(boundary_diag, guess_vech, nx) -> Vector{Float64}

Componentwise max of `boundary_diag` (the physical diagonal at the pinned
boundary — `P0` for `P`, `Qf` for `S`) and the largest value each diagonal
component reaches across the guess trajectory `guess_vech` (`ini.p` or
`ini.s`, vech format, `nc × N`: LQG-derived for a SOFFC, the open-loop `P`
for a SOOC). `P0`/`Qf` alone can badly
under-represent how large `P`/`S` actually get away from the boundary they
pin (`P` grows forward from a possibly tiny `P0`; `S`, though it usually
stays close to `Qf`, is not guaranteed to). Taking the max only ever makes
the resulting scale *larger* (never smaller), which only ever pulls the
scaled variable's magnitude down, never up — so this cannot make the
boundary-node guarantee `_scale_from_diag` provides any weaker, only
tighter. `guess_vech === nothing` (no guess available) falls back to the
boundary value alone.
"""
function _envelope_diag(boundary_diag::AbstractVector{<:Real}, guess_vech, nx::Int)
    isnothing(guess_vech) && return boundary_diag
    envelope = vec(maximum(@view(guess_vech[idiag(nx), :]), dims=2))
    return max.(boundary_diag, envelope)
end

"""
    vec2mat(v, n, m, i_nnz) -> Matrix

Build an `n×m` matrix whose non-zero entries (at `CartesianIndex` `i_nnz`)
are filled from vector `v`.
"""
function vec2mat(v::AbstractVector, n::Int, m::Int, i_nnz; fallback::Type = Float64)
    w = isempty(v) ? fallback[] : identity.(v)
    M = zeros(eltype(w), n, m)
    M[i_nnz] .= w
    return M
end

"""
    vec2spmat(v, n, m, i_nnz) -> SparseMatrixCSC

Build an `n×m` sparse matrix whose non-zero entries (at `CartesianIndex` `i_nnz`)
are filled from vector `v`.
"""
function vec2spmat(v::AbstractVector, n::Int, m::Int, i_nnz; fallback::Type = Float64)
    w = isempty(v) ? fallback[] : identity.(v)
    M = spzeros(eltype(w), n, m)
    M[i_nnz] .= w
    return M
end

"""
    vec2symm(v, n, i_nnz) -> Symmetric

Build an `n×n` dense `Symmetric` matrix from a lower-triangular nzval vector `v`
(entries at `CartesianIndex` `i_nnz`, lower triangle only).
"""
function vec2symm(v::AbstractVector, n::Int, i_nnz; fallback::Type = Float64)
    w = isempty(v) ? fallback[] : identity.(v)
    M = zeros(eltype(w), n, n)
    for (k, idx) in enumerate(i_nnz)
        M[idx] = w[k]
        idx[1] != idx[2] && (M[idx[2], idx[1]] = w[k])
    end
    return Symmetric(M)
end

"""
    vec2spsymm(v, n, i_nnz) -> SparseMatrixCSC

Build an `n×n` sparse symmetric matrix from a lower-triangular nzval vector `v`
(entries at `CartesianIndex` `i_nnz`, lower triangle only).
"""
function vec2spsymm(v::AbstractVector, n::Int, i_nnz; fallback::Type = Float64)
    w = isempty(v) ? fallback[] : identity.(v)
    M = spzeros(eltype(w), n, n)
    for (k, idx) in enumerate(i_nnz)
        M[idx] = w[k]
        idx[1] != idx[2] && (M[idx[2], idx[1]] = w[k])
    end
    return M
end

"""
    make_psd(A [, epsilon]) -> Symmetric

Project a symmetric matrix `A` onto the cone of positive semi-definite
matrices by replacing negative eigenvalues with `epsilon`.

# Arguments
- `A::AbstractMatrix{T}`: square real matrix (symmetrised internally)
- `epsilon::T`: eigenvalue floor (default `1e-8`)
"""
function make_psd(A::AbstractMatrix{T}, epsilon::T=T(1e-8)) where {T<:Real}
    S         = (A + A') / 2
    F         = eigen(S)
    λ_clamped = max.(F.values, epsilon)
    return Symmetric(F.vectors * Diagonal(λ_clamped) * F.vectors')
end

"""
    fix_psd_cols(M [, epsilon]) -> Matrix

Apply `make_psd` column-wise to a matrix `M` whose columns are
half-vectorised symmetric matrices (`vech` format), returning a new
matrix of the same size with all covariances projected onto the PSD cone.
"""
function fix_psd_cols(M::AbstractMatrix{T}, epsilon::T=T(1e-8)) where {T<:Real}
    out = similar(M)
    for (j, col) in enumerate(eachcol(M))
        out[:, j] .= vech(make_psd(vech2symm(col), epsilon))
    end
    return out
end

# Type piracy, deliberate: JuMP.NonlinearExpr has no Base.copy method, which
# breaks SparseArrays' sparse-transpose materialization (ftranspose/halfperm!)
# whenever a folded constant/parameter entry is nonlinear in the parameters
# (e.g. `1/γ`) and later needs `'` as part of a larger product — this package
# transposes the assembled matrices all over the Riccati recursions
# (`G[j]*G[j]'`, `A[j]'*S[j+1]`, `B[j]'`, `C[j]'`, `H[j]*H[j]'`).
# NonlinearExpr is never mutated in place once built (unlike AffExpr/QuadExpr,
# which MutableArithmetics mutates for efficiency), so returning the same
# object is safe.
# ContinuousTimeSOFFC defines the same identity for the concrete
# `JuMP.NonlinearExpr`; this signature is deliberately different (any variable
# type), so loading both packages (e.g. through SOFFC) does not overwrite a
# method, which Julia refuses during precompilation.  Both are identity, so
# whichever dispatch picks, the behaviour is the same.
# TODO: remove this type piracy!
Base.copy(e::JuMP.GenericNonlinearExpr{V}) where {V<:JuMP.AbstractVariableRef} = e


"""
    classify_entries(exprs, fixed_syms) -> (idx_var, idx_fix)

Classify each entry of `exprs` (typically the `nzval` of a sparse symbolic
Jacobian) as either `:fix` (no dependence on any symbol outside `fixed_syms` —
covers both literal constants and parameter-only entries) or `:varying`
(depends on state, control, or time). Returns the two disjoint sets of
integer positions into `exprs`, preserving relative order.

`fixed_syms` must contain the tunable parameters **and the symbolic step
`dt`**: this package's Jacobians come from the stepped map `x + f·dt`, so
almost every entry carries a `dt` factor, and `dt = T/(N-1)` is node-invariant
(built from the `T` JuMP parameter in `build_jump_model`). Omitting `dt` would
classify nearly everything as `:varying` and defeat the folding entirely.
The node-varying time `t = (j-1)·dt` is deliberately *not* fixed, so
`t`-dependent entries stay `:varying`.
"""
function classify_entries(exprs::AbstractVector, fixed_syms)
    fixed_set = Set(fixed_syms)
    idx_var = Int[]
    idx_fix = Int[]
    for (k, e) in enumerate(exprs)
        vs = Symbolics.get_variables(e)
        (isempty(vs) || issubset(vs, fixed_set)) ? push!(idx_fix, k) : push!(idx_var, k)
    end
    return idx_var, idx_fix
end

"""
    assemble_spmat(v_var, i_var, v_fix, i_fix, n, m) -> SparseMatrixCSC

Build an `n×m` sparse matrix by splicing two nzval vectors at disjoint sets of
`CartesianIndex` positions: `v_var` (JuMP-traced, typically state/control-
dependent entries) at `i_var`, and `v_fix` (constant or parameter-only
entries, evaluated once from `params`/`dt` alone) at `i_fix`. Used by the
constant-folding (`helper_path == :tracing`) path in `build_jump_model` so
constant/parameter entries never need their own decision variable or tracing
constraint.

Sparsity is load-bearing: structural zeros must stay implicit so downstream
matrix products (`A*P*A'`, `G*G'`, ...) do not accumulate zero-coefficient
terms into the traced expressions. The mixed numeric/parameter/variable
element type also makes `JuMP.value` broadcasting over these matrices
unreliable, so solution read-back must not value them directly.
"""
function assemble_spmat(v_var::AbstractVector, i_var, v_fix::AbstractVector, i_fix,
                        n::Int, m::Int; fallback::Type = Float64)
    w_var = isempty(v_var) ? fallback[] : identity.(v_var)
    w_fix = isempty(v_fix) ? fallback[] : identity.(v_fix)
    T = promote_type(eltype(w_var), eltype(w_fix))
    M = spzeros(T, n, m)
    isempty(i_var) || (M[i_var] .= w_var)
    isempty(i_fix) || (M[i_fix] .= w_fix)
    return M
end

"""
    nnz_indices(A::SparseMatrixCSC) -> Vector{CartesianIndex{2}}

Return the `CartesianIndex` of every stored (non-zero) entry in `A`, in
column-major order (matching Julia's CSC storage).

# Example
```julia
A = sparse([1, 2, 2], [1, 1, 3], [1.0, 2.0, 3.0], 3, 3)
nnz_indices(A)  # [CartesianIndex(1,1), CartesianIndex(2,1), CartesianIndex(2,3)]
```
"""
function nnz_indices(A::SparseMatrixCSC)
    I = rowvals(A)
    J = [j for j in 1:size(A,2) for _ in nzrange(A,j)]
    CartesianIndex.(I, J)
end


#----------------------------------------------------#
#----------- Covariance and Cholesky Utils ----------#
#----------------------------------------------------#

"""
    _psd_min(cmin, ϵmin, nx) -> Vector

Lower bounds of a vech-stored PSD matrix (P, S or Σ) from the element bounds `cmin`,
with the diagonal floored at `ϵmin`: a larger diagonal bound set by the user is kept.
"""
function _psd_min(cmin, ϵmin, nx)
    lb, d = copy(cmin), idiag(nx)
    lb[d] .= max.(lb[d], ϵmin)
    return lb
end

"""
    check_psd(psol; tol=1e-8) -> Bool

Return `true` if every column of `psol` (interpreted as a half-vectorised
covariance) yields a positive semi-definite matrix.
Emits a warning identifying the first failing column.
"""
function check_psd(psol; tol::Float64=1e-8)
    for (k, p) in enumerate(eachcol(psol))
        P       = vech2symm(p)
        min_eig = minimum(eigvals(P))
        if min_eig < -tol
            @warn "Covariance is not PSD at column $k (min eigenvalue = $min_eig)"
            return false
        end
    end
    return true
end

"""
    psd_to_chol(mat_vech, ϵmin) -> Matrix

Convert a (nc × N) matrix of half-vectorised symmetric PSD matrices (one per column) into
half-vectorised (nc × N) matrix of Cholesky factors, flooring eigenvalues at `ϵmin²` to ensure
strict positive definiteness.
"""
function psd_to_chol(mat_vech, ϵmin)
    out = similar(mat_vech)
    for (j, col) in enumerate(eachcol(mat_vech))
       out[:, j] .= vech(cholesky(make_psd(vech2symm(col), ϵmin^2)).L)
    end
    return out
end

""" 
    chol_to_psd(mat) -> Matrix (nc × N)
Convert a (nc × N) matrix of half-vectorised Cholesky factors 
into a (nc × N) matrix of half-vectorised PSD matrices
"""
function chol_to_psd(mat_vech)
    out = similar(mat_vech)
    for (j, col) in enumerate(eachcol(mat_vech))
        L = unvech(col)
        out[:, j] .= vech(L * L')
    end
    return out
end
""" 
    mat_to_vech(mats) -> Matrix (nc × N)
Convert a vector of (nx × nx) matrices into a (nc × N) matrix of half-vectorised elements
"""
function mat_to_vech(mats)
    nc  = length(vech(mats[1]))
    out = Matrix{eltype(mats[1])}(undef, nc, length(mats))
    for (j, M) in enumerate(mats)
        out[:, j] .= vech(M)
    end
    return out
end

#---------------------------------------#
#---------- Interpolation Utils --------#
#---------------------------------------#

# Internal helper – selects an interpolation constructor from a Symbol.
function _itp_type(type::Symbol)
    type == :linear          && return LinearInterpolation
    type == :cubicspline     && return CubicSpline
    type == :quadraticspline && return QuadraticSpline
    type == :akima           && return AkimaInterpolation
    throw(ArgumentError("Unknown interpolation type: $type. " *
                        "Choose :linear, :cubicspline, :quadraticspline, or :akima."))
end

"""
    interp(t, x, ti; type=:cubicspline) -> Array

Interpolate a row-wise time-series array `x` sampled at times `t` to a new
time grid `ti`.

# Supported shapes of `x`
- `Matrix` `(nrows × length(t))` → returns `(nrows × length(ti))`
- `3-D Array` `(r × c × length(t))` → returns `(r × c × length(ti))`
- `Vector{<:AbstractArray}` (one array per time step) → shape inferred

# Arguments
- `type::Symbol`: interpolation method (`:linear`, `:cubicspline`, `:quadraticspline`, `:akima`)
"""
function interp(t, x, ti; type::Symbol=:cubicspline)
    itp_ctor = _itp_type(type)

    if isa(x, AbstractArray) && ndims(x) == 2 # 2-D Array case
        N      = length(ti)
        rows   = size(x, 1)
        result = zeros(rows, N)
        for i in 1:rows
            obj          = itp_ctor(x[i, :], t;
                                    extrapolation_left=ExtrapolationType.Constant,
                                    extrapolation_right=ExtrapolationType.Constant)
            result[i, :] .= obj.(ti)
        end
        return result

    elseif isa(x, AbstractArray) && ndims(x) == 3 # 3-D Array case
        rows, cols, _ = size(x)
        N      = length(ti)
        result = zeros(rows, cols, N)
        for j in axes(x, 2)
            result[:, j, :] .= interp(t, x[:, j, :], ti; type)
        end
        return result

    elseif isa(x, Vector{<:AbstractArray}) # Vector of 1-D or 2-D Arrays case
        if isa(x[1], AbstractVector)
            rows  = length(x[1])
            x_mat = reshape(reduce(hcat, x), rows, :)
            return interp(t, x_mat, ti; type)
        else
            rows, cols = size(x[1])
            x_3d       = stack_to_3d(x)
            return interp(t, x_3d, ti; type)
        end

    else
        throw(ArgumentError("Unsupported data shape for `interp`. " *
                            "Expected 2-D/3-D Array or Vector{<:AbstractArray}."))
    end
end

"""
    create_interp(t_data, x_mat; type=:linear) -> Vector of interpolators

Return one interpolator per row of `x_mat`, evaluated with constant
extrapolation outside the data range.
"""
function create_interp(t_data, x_mat; type::Symbol=:linear)
    itp_ctor = _itp_type(type)
    rows     = size(x_mat, 1)
    return [itp_ctor(x_mat[i, :], t_data;
                     extrapolation=ExtrapolationType.Constant) for i in 1:rows]
end

"""
    get_interp(interpolators, t) -> Vector or Matrix

Evaluate an array of interpolators at scalar or vector time `t`.

Returns a `Vector` if `t` is a scalar, or a `(nrows × length(t))` `Matrix`
if `t` is a vector.
"""
function get_interp(interpolators, t)
    if t isa Number
        return [itp(t) for itp in interpolators]
    else
        n_itp = length(interpolators)
        n_t   = length(t)
        result = Matrix{Float64}(undef, n_itp, n_t)
        @inbounds for i in 1:n_itp
            itp = interpolators[i]
            @inbounds for j in 1:n_t
                result[i, j] = itp(t[j])
            end
        end
        return result
    end
end

#---------------------------------------#
#---------- Parameter / Struct ---------#
#---------------------------------------#

"""
    shorten(var) -> Real

Round `var` to 4 significant digits.
"""
shorten(var::T) where {T<:Real} = round(var; sigdigits=4)

"""
    get_par_array(par [; sym=false]) -> Vector

Return all field values of `par` as a flat array.
If `sym=true`, return symbolic Symbolics.jl variables instead.
"""
function get_par_array(par::T; sym::Bool=false) where {T<:AbstractParams}

    p_names = propertynames(par)    
    if sym
        return Symbolics.Num[Symbolics.variable(f) for f in p_names]
    else
        return [getproperty(par, f) for f in p_names]
    end
end

function update_par(p::T; kwargs...) where {T <: AbstractParams}
    old_data = getfield(p, :data)
    new_updates = values(kwargs)
    return T(merge(old_data, new_updates))
end


"""
    add_symbolic_variables(args...) -> variables

Create symbolic Symbolics.jl variables.

# Example
```julia
x, c = add_symbolic_variables((:x, 2), (:c, 3))
```
"""
function add_symbolic_variables(args...)
    out = []
    for (var, dim) in args
        push!(out, [Symbolics.variable(var, i) for i in 1:dim])
    end
    return length(out) == 1 ? only(out) : out
end


"""
    gen_filename(listSymbols, par, N) -> String

Build a canonical filename suffix from a list of parameter symbols,
their values in `par`, and the horizon `N`.
"""
function gen_filename(list_symbols, par::AbstractParams, N::Int)

    parts = [
        "$(s)=$(round(getproperty(par, s), digits=4))" 
        for s in list_symbols if haskey(par, s)
    ]
    prefix = isempty(parts) ? "" : join(parts, "_") * "_"
    return prefix * "N=$(N)"
end

"""
    get_filename(det) -> String
    get_filename(sooc) -> String
    get_filename(soffc) -> String

Return the canonical file path for caching / loading a solution
(`<problem_name>_<symb values>_N=<N>_<det|sooc|soffc>.jld2` in `iniguess/`).
The bi-level weight `βsooc` is left out of the SOFFC file name.
"""
get_filename(det::Det) = _inifile_path(det.problem_name, det.ocp, "det")
get_filename(sooc::Sooc) = _inifile_path(sooc.problem_name, sooc.ocp, "sooc")
get_filename(soffc::Soffc) = _inifile_path(soffc.problem_name, soffc.ocp, "soffc";
    symb=Tuple(s for s in soffc.ocp.set.symb if s !== :βsooc))

_inifile_path(problem_name, ocp, kind; symb=ocp.set.symb) =
    DIR_REF[] * "/iniguess/$(problem_name)_" *
    gen_filename(symb, ocp.par, ocp.dim.N) * "_$(kind).jld2"

"""
    field_positions(par) -> Dict{Symbol, Int}

Return a mapping from each field name of `par` to its ordinal position.
"""
function field_positions(par::AbstractParams)
    return Dict{Symbol, Int}(
        name => i for (i, name) in enumerate(propertynames(par))
    )
end

function update_par(par::AbstractParams, new_vals::AbstractVector)
    ks = propertynames(par)
    new_data = NamedTuple{ks}(Tuple(new_vals))
    return Params(new_data) 
end


"""
    set_par!(det | sooc | soffc; kwargs...)

Update one or more tunable parameters by keyword, e.g.
`set_par!(soffc; η=0.05, T=0.8)`. Errors if a name does not exist in `Params`.

Problems built from the same `ocp` share it: `set_par!` on one of them changes
the parameters of all of them (e.g. a `Det` used as the guess of a `Soffc`; the open-loop problem of the
bi-level approximation has its own copy).

The next `solve!` picks the new values up **without rebuilding the JuMP model**:
they are pushed into the live JuMP `Parameter`s.
Changing `:T` also reflows the time grid — `dt = T/(N-1)`, the node times and the
reference trajectory are recomputed on every solver callback.

Only the *structure* fixed at build time (equality-vs-box constraint types,
sparsity patterns, the helper-variable layout) cannot react; changing that
requires a rebuild via `reset_model!`.
The chance-constraint margin `κ` is also read at build time: after `set_par!(soffc; κ=...)`, call `reset_model!(soffc)` before the next `solve!`.
"""
function set_par!(prob::Union{Det,Sooc,Soffc}; kwargs...)
    ocp = prob.ocp
    for key in keys(kwargs)
        if !haskey(ocp.par, key)
            error("Parameter :$key does not exist in Params. " * "Available: $(keys(ocp.par))")
        end
    end
    ocp.par = update_par(ocp.par; kwargs...)
    return prob
end

function Base.getproperty(ocp::Ocp, s::Symbol)
    # Internal Safety: If Julia asks for the actual struct fields, give them up.
    if s === :par
        return getfield(ocp, :par)
    elseif s === :set
        return getfield(ocp, :set)
    elseif s === :dim
        return getfield(ocp, :dim)
    end

    # Direct Access via par first (priority)
    p = getfield(ocp, :par)
    haskey(p, s) && return getproperty(p, s)

    # Direct Access via set otherwise (if not in par)
    s_obj = getfield(ocp, :set)
    hasproperty(s_obj, s) && return getproperty(s_obj, s)

    error("Parameter :$s not found in Params or Settings.")
end

#---------------------------------------#
#---------- Model Management -----------#
#---------------------------------------#

"""
    reset_model!(det | sooc | soffc)

Empty the JuMP model(s) stored in the given struct (for a `Soffc`, also the one
of its bi-level open-loop problem), freeing all variables and constraints.
"""
function reset_model!(prob::Union{Det,Sooc,Soffc})
    JuMP.empty!(prob.mod)
    prob isa Soffc && prob.sooc !== nothing && JuMP.empty!(prob.sooc.mod)
    return prob
end

"""
    _resolve(field, par)

`Settings` fields `μ` and `Σ` can be given either as a plain fixed value or as a
function `(par) -> value`. Resolve either form against `par` (a concrete
`Params`, or a live `par_jump` built from JuMP `Parameter`s — see the model
builders).
"""
_resolve(field, par) = field isa Function ? field(par) : field

"""
    _xr(fun, ref, x̄, t, T)
    _xr_traj(fun, ref, X̄, ts, T)

The reference `xᵣ` passed to the compiled maps at time `t`: `ref(t, T)`, or with
`xref_mean` the mean state `x̄` itself (a JuMP variable column in the NLP, the
nominal mean in simulations). `_xr_traj` does the same column by column.
"""
_xr(fun::Funcs, ref, x̄, t, T) = fun.xref_mean ? x̄ : ref(t, T)
_xr_traj(fun::Funcs, ref, X̄, ts, T) =
    fun.xref_mean ? X̄ : reduce(hcat, [ref(ts[j], T) for j in eachindex(ts)])

#---------------------------------------#
#-------- Initial Guess Helpers --------#
#---------------------------------------#

"""
    _fits_problem(dim, xopt, uopt, K=nothing) -> Bool

Whether a solution loaded from a warm-start file fits the problem: `nx` states,
`nu` controls and, for a SOFFC file, `nx × ny` Kalman gains. A file of another
problem can be picked up (same `problem_name`, or the nearest-file fallback of
`saveload`): it is then ignored with a warning. `false` also when nothing was loaded.
"""
function _fits_problem(dim::Dimensions, xopt, uopt, K=nothing)
    xopt === nothing && return false
    ksize(K) = K isa AbstractArray{<:Any,3} ? (size(K, 1), size(K, 2)) : size(first(K))
    fits = size(xopt, 1) == dim.nx && size(uopt, 1) == dim.nu &&
           (K === nothing || ksize(K) == (dim.nx, dim.ny))
    fits || @warn "Ignoring the warm-start file loaded above: it has $(size(xopt, 1)) states and " *
                  "$(size(uopt, 1)) controls$(K === nothing ? "" : ", gains of size $(ksize(K))"), " *
                  "the problem has nx = $(dim.nx), nu = $(dim.nu)$(K === nothing ? "" : ", ny = $(dim.ny)")."
    return fits
end

"""
    update_iniguess(soffc)

Rebuild `soffc.ini` from a saved solution: the SOFFC file if there is one, else
the SOOC or Det file of the same problem (completed by an LQG solve), else the
current guess (if none, `solve!` then uses the default one).
"""
function update_iniguess(soffc::Soffc)
    xopt, uopt, tsopt, Kopt, Lopt, sopt, popt, σopt =
        saveload(get_filename(soffc); isSoffc=true, prefix=soffc.problem_name)
    if _fits_problem(soffc.ocp.dim, xopt, uopt, Kopt)
        @info "Soffc solution loaded from file."
        build_iniguess(soffc, xopt, uopt, tsopt; Kopt, Lopt, sopt, popt, σopt)
        return nothing
    end
    for kind in ("sooc", "det")
        xopt, uopt, tsopt, _ = saveload(_inifile_path(soffc.problem_name, soffc.ocp, kind);
            prefix=soffc.problem_name)
        if _fits_problem(soffc.ocp.dim, xopt, uopt)
            @info "Soffc initial guess from the $kind solution file + LQG completion."
            build_iniguess(soffc, xopt, uopt, tsopt)
            return nothing
        end
    end
    if _has_iniguess(soffc)
        @info "No saved solution found: completing the current guess with LQG."
        build_iniguess(soffc, soffc.ini.x, soffc.ini.u, soffc.ini.t)
    else
        @info "No saved solution found: initial guess from the default control guess."
    end
    return nothing
end

"""
    update_iniguess(det | sooc)

Load a previously saved solution of the same problem and kind, if available,
and populate `ini`.
"""
function update_iniguess(prob::Union{Det,Sooc})
    xopt, uopt, tsopt, popt = saveload(get_filename(prob); prefix=prob.problem_name)
    if _fits_problem(prob.ocp.dim, xopt, uopt)
        @info "$(nameof(typeof(prob))) solution loaded from file."
        prob isa Sooc ? build_iniguess(prob, xopt, uopt, tsopt; popt) :
                         build_iniguess(prob, xopt, uopt, tsopt)
    end
    return nothing
end

"""
Functions for building symbolic expressions, JuMP models, LQG matrices,
and initial guesses for the SOOC and SOFFC optimal control problems.
"""
#---------------------------------------#
#------- Symbolic RGF builders ---------#
#---------------------------------------#

"""
    CompiledFun

A compiled vector-valued map (see `_build_rgf`), holding both code forms that
`Symbolics.build_function` generates. Numeric arguments (`Float64`, AD duals, SCT
tracers, `Num`) use the in-place form writing into one freshly allocated vector:
the out-of-place form builds its output by splatting every entry, which becomes
dynamic, and 10–40× slower, beyond 32 entries. Other arguments (JuMP variables
and expressions, the `:tracing` path) use the out-of-place form, as their output
element type is not known in advance.
"""
struct CompiledFun{O,I} <: Function
    oop::O
    ip::I
    n::Int
end
(k::CompiledFun)(args...) = k.oop(args...)
function (k::CompiledFun)(x::AbstractVector{<:Real}, rest::Union{Real,AbstractVector{<:Real}}...)
    out = Vector{float(promote_type(eltype(x), map(eltype, rest)...))}(undef, k.n)
    k.ip(out, x, rest...)
    return out
end

"""
    _build_rgf(expr, args...; cse=true) -> CompiledFun

Compile the vector expression `expr` of the arguments `args` into a `CompiledFun`
(RuntimeGeneratedFunctions, serial codegen, CSE by default). SerialForm: the
MultithreadedForm cannot handle an empty output (e.g. Qf = 0) and would nest
threading inside the already-parallel per-node oracle.
"""
function _build_rgf(expr, args...; cse::Bool=true)
    fs = Symbolics.build_function(expr, args...; nanmath=false, cse=cse,
        parallel=Symbolics.SerialForm())
    return CompiledFun(@RuntimeGeneratedFunction(fs[1]), @RuntimeGeneratedFunction(fs[2]), length(expr))
end

# Splat helper for optional blocks: `vcat(_maybe(x)...)` drops a `nothing`.
_maybe(::Nothing) = ()
_maybe(x) = (x,)

"""
    _build_rgf_scalar(expr, args...; cse=true) -> RuntimeGeneratedFunction

Like `_build_rgf` but for scalar expressions where `build_function` returns
a single function (not a tuple).
"""
function _build_rgf_scalar(expr, args...; cse::Bool=true)
    return @RuntimeGeneratedFunction(
        Symbolics.build_function(expr, args...;
                                 nanmath=false, cse=cse,
                                 parallel=Symbolics.SerialForm())
    )
end

"""
    blkdiag(blocks...) -> Matrix

Assemble a block-diagonal matrix from the given matrices.
Useful for building mass matrices, e.g. `blkdiag(eye(4), MM, eye(13))`.
"""
function blkdiag(blocks::AbstractMatrix...)
    T   = promote_type(eltype.(blocks)...)
    m   = sum(size(b, 1) for b in blocks)
    n   = sum(size(b, 2) for b in blocks)
    out = Matrix{T}(undef, m, n)
    fill!(out, zero(T))
    row, col = 1, 1
    for b in blocks
        r, c = size(b)
        out[row:row+r-1, col:col+c-1] .= b
        row += r; col += c
    end
    return out
end

# Start value of the chance-constraint covariance Σ from a guess: the guess holds NaN
# when its LQG did not compute Σ (built with chance_bounds = false); start from 0 then.
function _σ_start(σ)
    (σ === nothing || all(isfinite, σ)) && return σ
    @info "The initial guess has no Σ (built without chance_bounds): Σ starts from 0."
    return zero(σ)
end
