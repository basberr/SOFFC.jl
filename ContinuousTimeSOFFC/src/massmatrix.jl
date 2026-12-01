# ─────────────────────────────────────────────────────────────────────────────
# Mass-matrix support for build_funcs.
#
# Handles the 3-output dynamics form  M(x)·ẋ = f_rhs(x,u) + G_rhs(x,u)·dW
# returned as (f_rhs, G_rhs, M) from the user's dynamics function.
#
# ─────────────────────────────────────────────────────────────────────────────

# ── SCT-safe factorisation helpers ───────────────────────────────────────────
# Tracers: return the matrix itself; subsequent solves go through the
# SCT-overloaded `\`, which conservatively makes outputs depend on all inputs
# (exactly the dense-mass-block pattern we expect). Numerics (Float64,
# ForwardDiff.Dual, …): cache a Cholesky of the SPD mass block. 
_mm_factorize(A::AbstractMatrix{<:SCT.AbstractTracer}) = A
_mm_factorize(A::AbstractMatrix) = cholesky(Symmetric(A))

_mm_ldiv(F::Cholesky, b) = F \ b          # cached factor solve
_mm_ldiv(A::AbstractMatrix, b) = A \ b    # tracer fallback: SCT-overloaded \

# In-place solve: modifies B. ldiv! for Cholesky; reassignment for SCT tracers.
_mm_ldiv_inplace!(F::Cholesky, B::AbstractVecOrMat) = ldiv!(F, B)
_mm_ldiv_inplace!(A::AbstractMatrix, B::AbstractVecOrMat) = (B .= A \ B)

"""
    _mm_check_symmetry(M_expr, nx)

Error unless `M_expr` is symbolically symmetric. The check uses
`Symbolics.simplify` on each mirrored difference.
"""
function _mm_check_symmetry(M_expr, nx)
    for i in 1:nx, j in i+1:nx
        iszero(Symbolics.simplify(M_expr[i, j] - M_expr[j, i])) && continue
        error("Mass-matrix dynamics require a symbolically symmetric M, but " *
              "M[$i,$j] ≠ M[$j,$i]. The ∂M/∂x correction and the block-diagonal " *
              "solver are only valid for symmetric M. Build M with identical " *
              "expressions in mirrored entries (e.g. via Symmetric or by sharing " *
              "the same Num in both positions).")
    end
    return nothing
end

"""
    _mm_check_arguments(M_expr, x, par_array)

Error unless `M_expr` depends on the state `x` and the parameters only. The
linearisation assumes it: A carries the ∂M/∂x correction, but B = M⁻¹∂f_rhs/∂u
has no ∂M/∂u term, so a control-dependent M would give a wrong B.
"""
function _mm_check_arguments(M_expr, x, par_array)
    allowed = Set(vcat(x, par_array))
    for idx in CartesianIndices(M_expr)
        extra = setdiff(Symbolics.get_variables(M_expr[idx]), allowed)
        isempty(extra) && continue
        error("The mass matrix M may depend on the state and the parameters only, " *
              "but M[$(idx[1]),$(idx[2])] depends on $(join(string.(extra), ", ")).")
    end
    return nothing
end

"""
    _mm_detect_structure(M_expr, nx) -> (identity_rows, mass_rows)

Classify each row of the symbolic matrix `M_expr` as an *identity row*
(exactly 1 on the diagonal, 0 elsewhere) or a *mass row* (part of the
non-trivial RBD block). Uses only symbolic zero-checks — no numerical
evaluation and no matrix inversion. Conservative: an entry that is zero only
through a non-obvious identity is treated as nonzero, which costs efficiency
but never correctness.
"""
function _mm_detect_structure(M_expr, nx)
    identity_row = [
        all(iszero(M_expr[i, j]) for j in 1:nx if j != i) && iszero(M_expr[i, i] - 1)
        for i in 1:nx
    ]
    identity_rows = findall(identity_row)
    mass_rows = findall(.!identity_row)
    return identity_rows, mass_rows
end

"""
    _mm_effective_sparsity(mass_rows,
                           i_nnzAf, i_nnzBf, i_nnzG_rhs, dMdx_cols) -> (i_nnzA, i_nnzB, i_nnzG)

Compute the sparsity patterns of the effective matrices
  A = M⁻¹(∂f_rhs/∂x − correction),  B = M⁻¹∂f_rhs/∂u,  G = M⁻¹G_rhs
without inverting M symbolically.

Block structure: M⁻¹ has the same block structure as M, so identity rows of
the effective matrices keep the f_rhs patterns exactly, while the mass-block
solve mixes all mass rows *within each column*. The exact column-level
statement (used here, rather than declaring the mass block fully dense):

  • A, mass block, column j is structurally nonzero  iff
        ∂f_rhs/∂x_j has a nonzero in a mass row,  or  ∂M/∂x_j ≢ 0.
  • B (resp. G), mass block, column j is nonzero    iff
        ∂f_rhs/∂u_j (resp. G_rhs[:,j]) has a nonzero in a mass row.

Columns that fail these tests stay zero through the solve, so excluding them
is exact, not merely a tighter superset. Within an active column, all mass
rows are declared nonzero (the solve mixes the whole block).

`dMdx_cols` is the plain list of x-indices `j` for which ∂M/∂x_j ≢ 0. It is
passed as a column list rather than as the ∂vech(M)/∂x pattern precisely
because that pattern's ROWS index vech(M), not rows of M — handing the raw
pattern here invites someone to read `ci[1]` as an M row. Only columns matter.
"""
function _mm_effective_sparsity(mass_rows,
    i_nnzAf, i_nnzBf, i_nnzG_rhs, dMdx_cols::AbstractVector{Int})
    mass_set = Set(mass_rows)
    # identity rows keep the source pattern; mass rows are dense over the active columns
    function effective(pattern, extra_cols=Int[])
        cols = sort!(unique(vcat(Int[ci[2] for ci in pattern if ci[1] ∈ mass_set], extra_cols)))
        id = [ci for ci in pattern if ci[1] ∉ mass_set]
        return sort!(unique(vcat(id, vec([CartesianIndex(i, j) for i in mass_rows, j in cols]))))
    end
    return effective(i_nnzAf, dMdx_cols), effective(i_nnzBf), effective(i_nnzG_rhs)
end

# Index maps between the nonzeros `i_src` of a right-hand side (∂f_rhs/∂x, ∂f_rhs/∂u
# or G_rhs) and the nonzeros `i_eff` of its effective matrix M⁻¹·(…):
#   scatter: (k, local mass row, col) of the source entries in mass rows (the solved block);
#   nz_id:   (pos, k) of effective identity-row entries, passthroughs of source entry k;
#   nz_mass: (pos, local mass row, col) of effective mass-row entries, read from the solved block.
function _mm_index_maps(i_src, i_eff, mass_row_to_local, id_rows_set)
    local_row(ci) = get(mass_row_to_local, ci[1], 0)
    src_k = Dict(ci => k for (k, ci) in enumerate(i_src))
    scatter = [(k, local_row(ci), ci[2]) for (k, ci) in enumerate(i_src) if local_row(ci) > 0]
    nz_id = [(pos, src_k[ci]) for (pos, ci) in enumerate(i_eff) if ci[1] ∈ id_rows_set && haskey(src_k, ci)]
    nz_mass = [(pos, local_row(ci), ci[2]) for (pos, ci) in enumerate(i_eff) if local_row(ci) > 0]
    return scatter, nz_id, nz_mass
end

# ─────────────────────────────────────────────────────────────────────────────
# Shared runtime kernels.
#
# Top-level functions (not closures) so they specialise on the concrete types
# of the index maps and on the factor/element types. Used by `MMResidual` — one
# implementation of each operation.
# Scratch matrices are allocated nm×ncols (tiny: nm ≤ DOF count); entries in
# structurally-inactive columns stay zero through the solve and are never
# read by the assembly maps, so no column remapping is needed.
# ─────────────────────────────────────────────────────────────────────────────

# xdot = M⁻¹ f_rhs exploiting the block structure: identity rows pass through,
# only the mass block is solved.
function _mm_solve_xdot(F, f_rhs, identity_rows, mass_rows, nx::Int, ::Type{TM}) where {TM}
    T = promote_type(TM, eltype(f_rhs))
    xdot = zeros(T, nx)
    @views xdot[identity_rows] .= f_rhs[identity_rows]
    xdot[mass_rows] = _mm_ldiv(F, @view f_rhs[mass_rows])
    return xdot
end

# out_nz = nzval of M⁻¹·R, where R has nonzeros `rhs_nz` scattered at
# (mass-local row, col) positions; identity-row entries of the output are
# passthroughs of the original nzval. Used for B and G (no correction term).
function _mm_minv_apply(F, rhs_nz, mass_scatter, nz_id, nz_mass,
    nm::Int, ncols::Int, n_out::Int, ::Type{TM}) where {TM}
    T = promote_type(TM, eltype(rhs_nz))
    R_mass = zeros(T, nm, ncols)
    for (k, lr, col) in mass_scatter
        R_mass[lr, col] = rhs_nz[k]
    end
    _mm_ldiv_inplace!(F, R_mass)
    # zeros, not undef: the declared pattern is a *superset*, so a declared entry
    # may legitimately have no counterpart in either loop below and must read 0.
    out = zeros(T, n_out)
    for (pos, k) in nz_id
        out[pos] = rhs_nz[k]
    end
    for (pos, lr, col) in nz_mass
        out[pos] = R_mass[lr, col]
    end
    return out
end

# A_nz = nzval of A = M⁻¹(∂f_rhs/∂x − Σⱼ (∂M/∂xⱼ) ẋ · eⱼᵀ), assembled from
# the compact mass-block computation plus identity-row passthroughs.
# The ∂M/∂x correction is accumulated from ∂vech(M)/∂x with symmetric
# mirroring (valid because M is verified symmetric at build time; the diagonal
# is counted once via the lr != lc guard).
function _mm_A_apply(F, Af_rhs_nz, dM_nz, xdot, mass_rows,
    Af_mass_scatter, dMdx_local, A_nz_id, A_nz_mass,
    nm::Int, nx::Int, nA::Int, ::Type{TM}) where {TM}
    T = promote_type(TM, eltype(Af_rhs_nz), eltype(xdot))
    Af_mass = zeros(T, nm, nx)
    for (k, lr, col) in Af_mass_scatter
        Af_mass[lr, col] = Af_rhs_nz[k]
    end
    for (k, lr, lc, x_j) in dMdx_local
        Af_mass[lr, x_j] -= dM_nz[k] * xdot[mass_rows[lc]]
        lr != lc && (Af_mass[lc, x_j] -= dM_nz[k] * xdot[mass_rows[lr]])
    end
    _mm_ldiv_inplace!(F, Af_mass)
    A_nz = zeros(T, nA)   # see _mm_minv_apply: declared pattern is a superset
    for (pos, af_k) in A_nz_id
        A_nz[pos] = Af_rhs_nz[af_k]
    end
    for (pos, lr, col) in A_nz_mass
        A_nz[pos] = Af_mass[lr, col]
    end
    return A_nz
end

"""
    MMResidual{F,A,B,G,C,H,L}(rhs, m)

A compiled map of mass-matrix dynamics returning the blocks flagged `true`, in
the order `[ẋ; A_nz; B_nz; G_nz; C_nz; H_nz; ℓ]` (`ẋ = M⁻¹f_rhs`, A with the ∂M/∂x
correction, `B = M⁻¹∂f_rhs/∂u`, `G = M⁻¹G_rhs`). `rhs` is ONE cse'd function
returning the needed inversion-free pieces (M_sub, f_rhs, ∂f_rhs/∂x, ∂vech(M)/∂x,
∂f_rhs/∂u, G_rhs, C, H, ℓ), `m` their ranges and the index maps; each call
factorises the mass sub-block once. Built by `_mm_build` both for the `:oracle`
residuals (one per problem kind) and for the standalone f_fun/A_fun/B_fun/G_fun.
"""
struct MMResidual{F,A,B,G,C,H,L,R,TM<:NamedTuple} <: Function
    rhs::R
    m::TM
end
MMResidual{F,A,B,G,C,H,L}(rhs, m) where {F,A,B,G,C,H,L} =
    MMResidual{F,A,B,G,C,H,L,typeof(rhs),typeof(m)}(rhs, m)

function (k::MMResidual{F,A,B,G,C,H,L})(x, u, t, xr, p) where {F,A,B,G,C,H,L}
    m = k.m
    v = k.rhs(x, u, t, xr, p)
    TM = eltype(v)
    Fm = _mm_factorize(reshape(v[m.rM], m.nm, m.nm))
    xdot = (F || A) ? _mm_solve_xdot(Fm, view(v, m.rf), m.identity_rows, m.mass_rows, m.nx, TM) : nothing
    A_nz = A ? _mm_A_apply(Fm, view(v, m.rAf), view(v, m.rdM), xdot, m.mass_rows,
        m.Af_mass_scatter, m.dMdx_local, m.A_nz_id, m.A_nz_mass, m.nm, m.nx, m.nA, TM) : nothing
    B_nz = B ? _mm_minv_apply(Fm, view(v, m.rB),
        m.Bf_mass_scatter, m.B_nz_id, m.B_nz_mass, m.nm, m.nu, m.nB, TM) : nothing
    G_nz = G ? _mm_minv_apply(Fm, view(v, m.rG),
        m.G_mass_scatter, m.G_nz_id, m.G_nz_mass, m.nm, m.nw, m.nG, TM) : nothing
    return vcat(_maybe(F ? xdot : nothing)..., _maybe(A_nz)..., _maybe(B_nz)..., _maybe(G_nz)...,
        _maybe(C ? v[m.rC] : nothing)..., _maybe(H ? v[m.rH] : nothing)..., _maybe(L ? v[m.rℓ] : nothing)...)
end

"""
    _mm_build(M_expr, f_rhs_expr, G_rhs_expr, C_nz, H_nz, ℓ_expr,
              x, u, t, xᵣ, par_array, nx, nu, nw; cse)
      -> (f_fun, A_fun, B_fun, G_fun, oracle_fun, i_nnzA, i_nnzB, i_nnzG)

Full mass-matrix preprocessing pipeline. Called from `build_funcs` when the
user returns a 3-tuple `(f_rhs, G_rhs, M)` from their dynamics function.

Returns the four `Funcs`-compatible maps, the `:oracle` residual maps
`oracle_fun = (; det, sooc, soffc)` (all `MMResidual`s; `soffc` is `nothing`
without outputs, `C_nz === nothing`), and the effective sparsity index sets.
`C_nz`, `H_nz` are the observation nonzeros and `ℓ_expr` the running cost.

**No `inv(M_expr)` is ever computed**, and **only the nm×nm mass sub-block is
ever compiled or factorised** — the full nx×nx M is never materialised at
runtime. All inversions are deferred to runtime Cholesky solves of the SPD
mass block.

Chain-rule formula for A (column by column, j = 1,…,nₓ):
  A[:,j] = M⁻¹ · (∂f_rhs/∂x_j − (∂M/∂x_j) ẋ)
where ẋ = M⁻¹f_rhs. The ∂M/∂x correction is accumulated as a sparse loop
over `i_nnz_dMdx` (from ∂vech(M)/∂x, half the entries of ∂vec(M)/∂x by symmetry).
"""
function _mm_build(M_expr, f_rhs_expr, G_rhs_expr, C_nz, H_nz, ℓ_expr,
    x, u, t, xᵣ, par_array, nx, nu, nw; cse::Bool=true)

    @info "Mass-matrix dynamics: computing inversion-free symbolic Jacobians..."

    # ── Structural validation ────────────────────────────────────────────────
    _mm_check_arguments(M_expr, x, par_array)
    _mm_check_symmetry(M_expr, nx)

    identity_rows, mass_rows = _mm_detect_structure(M_expr, nx)
    if isempty(mass_rows)
        error("Mass matrix M is symbolically the identity: the mass-matrix path " *
              "adds machinery for nothing. Return the standard 2-tuple (f, G) " *
              "from your dynamics function instead.")
    end
    @info "  $(length(mass_rows)) mass rows, $(length(identity_rows)) identity rows."

    # ── Symbolic Jacobians (no inv anywhere) ─────────────────────────────────
    Af_rhs_expr = 1.0 * Symbolics.sparsejacobian(f_rhs_expr, x)   # ∂f_rhs/∂x
    Bf_rhs_expr = 1.0 * Symbolics.sparsejacobian(f_rhs_expr, u)   # ∂f_rhs/∂u
    vech_M_expr = vech(M_expr)      # lower triangle, col-major
    dMdx_expr = 1.0 * Symbolics.sparsejacobian(vech_M_expr, x)  # ∂vech(M)/∂x
    G_rhs_sp = 1.0 * sparse(G_rhs_expr)

    i_nnzAf = nnz_indices(Af_rhs_expr)
    i_nnzBf = nnz_indices(Bf_rhs_expr)
    i_nnzG_rhs = nnz_indices(G_rhs_sp)
    i_nnz_dMdx = nnz_indices(dMdx_expr)
    # Lookup table: vech index → (row, col) of M, row ≥ col. Build-time only.
    vech_to_rc = [(i, j) for j in 1:nx for i in j:nx]

    # ── Effective sparsity of A, B, G (column-tightened, see docstring) ──────
    dMdx_cols = Int[ci[2] for ci in i_nnz_dMdx]   # x-indices j with ∂M/∂x_j ≢ 0
    i_nnzA, i_nnzB, i_nnzG = _mm_effective_sparsity(
        mass_rows, i_nnzAf, i_nnzBf, i_nnzG_rhs, dMdx_cols)

    # ── Index maps for mass-subblock operations ─────────────────────────────
    # We scatter directly into nm×n blocks, correct and solve there, then
    # assemble the output nzval from the nm×n block (mass entries) and the
    # original RGF nzval (identity-row entries: passthroughs with no solve).
    id_rows_set = Set(identity_rows)
    mass_row_to_local = Dict(r => i for (i, r) in enumerate(mass_rows))

    # dMdx correction in local mass-row coords: (k, lr, lc, x_j).
    # Both vech indices are guaranteed mass rows: an x-dependent M entry forces
    # its row out of the identity set, and symmetry (verified above) forces the
    # mirrored entry's row out as well — so these lookups cannot KeyError.
    dMdx_local = [(k, mass_row_to_local[vech_to_rc[ci[1]][1]],
        mass_row_to_local[vech_to_rc[ci[1]][2]], ci[2])
                  for (k, ci) in enumerate(i_nnz_dMdx)]
    Af_mass_scatter, A_nz_id, A_nz_mass = _mm_index_maps(i_nnzAf, i_nnzA, mass_row_to_local, id_rows_set)
    Bf_mass_scatter, B_nz_id, B_nz_mass = _mm_index_maps(i_nnzBf, i_nnzB, mass_row_to_local, id_rows_set)
    G_mass_scatter, G_nz_id, G_nz_mass = _mm_index_maps(i_nnzG_rhs, i_nnzG, mass_row_to_local, id_rows_set)

    nm = length(mass_rows)
    nA = length(i_nnzA)
    nB = length(i_nnzB)
    nG = length(i_nnzG)
    maps = (; identity_rows, mass_rows, Af_mass_scatter, dMdx_local, A_nz_id, A_nz_mass,
        Bf_mass_scatter, B_nz_id, B_nz_mass, G_mass_scatter, G_nz_id, G_nz_mass,
        nm, nx, nu, nw, nA, nB, nG)

    # One MMResidual per block selection: its inversion-free pieces are compiled
    # as ONE cse'd function of (x, u, t, xᵣ, p). Only the nm×nm mass sub-block is
    # compiled (M is never inverted symbolically nor materialised in full).
    M_sub_expr = vec(M_expr[mass_rows, mass_rows])
    function mm_map(; f=false, A=false, B=false, G=false, C=false, H=false, ℓ=false)
        pieces = Pair{Symbol,Any}[:rM => M_sub_expr]
        (f || A) && push!(pieces, :rf => f_rhs_expr)
        A && push!(pieces, :rAf => Af_rhs_expr.nzval, :rdM => dMdx_expr.nzval)
        B && push!(pieces, :rB => Bf_rhs_expr.nzval)
        G && push!(pieces, :rG => G_rhs_sp.nzval)
        C && push!(pieces, :rC => C_nz)
        H && push!(pieces, :rH => H_nz)
        ℓ && push!(pieces, :rℓ => [ℓ_expr])
        ends = cumsum([length(last(pc)) for pc in pieces])
        ranges = NamedTuple(first(pc) => (e - length(last(pc)) + 1):e for (pc, e) in zip(pieces, ends))
        rhs = _build_rgf(reduce(vcat, last.(pieces)), x, u, t, xᵣ, par_array; cse)
        return MMResidual{f,A,B,G,C,H,ℓ}(rhs, merge(maps, ranges))
    end

    @info "  Compiling mass-matrix maps..."
    # Residual maps of the :oracle path, per problem kind (rows as in _node_residuals).
    oracle_fun = (det=mm_map(f=true, ℓ=true),
        sooc=mm_map(f=true, A=true, G=true, ℓ=true),
        soffc=C_nz === nothing ? nothing : mm_map(f=true, A=true, B=true, G=true, C=true, H=true, ℓ=true))
    # Standalone maps (build_lqg, initial guess, simulate!)
    f_fun, A_fun, B_fun, G_fun = mm_map(f=true), mm_map(A=true), mm_map(B=true), mm_map(G=true)

    return f_fun, A_fun, B_fun, G_fun, oracle_fun, i_nnzA, i_nnzB, i_nnzG
end
