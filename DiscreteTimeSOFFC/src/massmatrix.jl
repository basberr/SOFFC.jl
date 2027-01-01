# ─────────────────────────────────────────────────────────────────────────────
# Mass-matrix support for discrete-time build_funcs.
#
# Handles the 3-output dynamics form  M(x)·(x_{k+1}−x_k) = f_rhs·dt + G_rhs·√dt·w
# returned as (f_rhs, G_rhs, M) from the user's dynamics function.
#
# ─────────────────────────────────────────────────────────────────────────────

# ── SCT-safe factorisation helpers (mirror ContinuousTimeSOFFC/src/massmatrix.jl) ──
# Tracers: return the matrix; solves go through the SCT-overloaded `\`.
# Numerics (Float64, ForwardDiff.Dual, …): cache a Cholesky of the SPD block.
_mm_factorize(A::AbstractMatrix{<:SCT.AbstractTracer}) = A
_mm_factorize(A::AbstractMatrix) = cholesky(Symmetric(A))

_mm_ldiv(F::Cholesky, b)       = F \ b
_mm_ldiv(A::AbstractMatrix, b) = A \ b

_mm_ldiv_inplace!(F::Cholesky, B::AbstractVecOrMat)       = ldiv!(F, B)
_mm_ldiv_inplace!(A::AbstractMatrix, B::AbstractVecOrMat) = (B .= A \ B)

# ── Structural validation ─────────────────────────────────────────────────────

"""
    _mm_check_symmetry(M_expr, nx)

Error unless `M_expr` is symbolically symmetric. Required by both the ∂M/∂x
mirror and the block-diagonal solver. Uses `Symbolics.simplify` on mirrored
differences; identically-written entries always pass.
"""
function _mm_check_symmetry(M_expr, nx)
    for i in 1:nx, j in i+1:nx
        iszero(Symbolics.simplify(M_expr[i, j] - M_expr[j, i])) && continue
        error("Mass-matrix dynamics require a symbolically symmetric M, but " *
              "M[$i,$j] ≠ M[$j,$i]. Build M with identical expressions in " *
              "mirrored entries (e.g. via Symmetric or by sharing the same Num).")
    end
    return nothing
end

"""
    _mm_check_arguments(M_expr, x, par_array)

Error unless `M_expr` depends on the state `x` and the parameters only. The
linearisation assumes it: A carries the ∂M/∂x correction, but B = M⁻¹∂f_rhs/∂u·dt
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

function _mm_detect_structure(M_expr, nx)
    identity_row = [
        all(iszero(M_expr[i, j]) for j in 1:nx if j != i) && iszero(M_expr[i, i] - 1)
        for i in 1:nx
    ]
    identity_rows = findall(identity_row)
    mass_rows     = findall(.!identity_row)
    return identity_rows, mass_rows
end

# Column-tightened effective sparsity: mass rows are dense over active columns
# only (columns through which f_rhs / ∂M/∂x act), not all nx/nu/nw. Excluding
# inactive columns is exact — they stay zero through the block solve.
# `dMdx_cols` is the plain list of x-indices j with ∂M/∂x_j ≢ 0 — a column list
# rather than the ∂vech(M)/∂x pattern, whose rows index vech(M) and not rows of M.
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
# Shared runtime kernels (top-level → specialise on index-map / element types).
# Used by `MMResidual`. Scratch matrices are nm×n.
# ─────────────────────────────────────────────────────────────────────────────

# y = M⁻¹ f_rhs over the block structure (identity rows pass through).
function _mm_solve_y(F, f_rhs, identity_rows, mass_rows, nx::Int, ::Type{TM}) where {TM}
    T = promote_type(TM, eltype(f_rhs))
    y = zeros(T, nx)
    @views y[identity_rows] .= f_rhs[identity_rows]
    y[mass_rows] = _mm_ldiv(F, @view f_rhs[mass_rows])
    return y
end

# out_nz = nzval of (M⁻¹·R)·scale, where R has nonzeros `rhs_nz` scattered at
# (mass-local row, col); identity-row outputs are scaled passthroughs.
# Used for B (scale = dt) and G (scale = √dt).
function _mm_minv_apply(F, rhs_nz, scale, mass_scatter, nz_id, nz_mass,
                        nm::Int, ncols::Int, n_out::Int, ::Type{TM}) where {TM}
    T      = promote_type(TM, eltype(rhs_nz), typeof(scale))
    R_mass = zeros(T, nm, ncols)
    for (k, lr, col) in mass_scatter
        R_mass[lr, col] = rhs_nz[k]
    end
    _mm_ldiv_inplace!(F, R_mass)
    # zeros, not undef: the declared pattern is a *superset*, so a declared entry
    # may legitimately have no counterpart in either loop below and must read 0.
    out = zeros(T, n_out)
    for (pos, k) in nz_id;         out[pos] = rhs_nz[k] * scale;       end
    for (pos, lr, col) in nz_mass; out[pos] = R_mass[lr, col] * scale; end
    return out
end

# A_nz = nzval of A = I + M⁻¹(∂f_rhs/∂x − corr)·dt.
# corr[i,j] = Σ_k (∂M[i,k]/∂x_j)·y[k], accumulated in mass-local coords from
# ∂vech(M)/∂x with symmetric mirroring (valid because M is verified symmetric;
# the diagonal is counted once via the lr != lc guard). The +I·dt term is added
# on the diagonal nz positions afterwards.
function _mm_A_apply_dt(F, Af_rhs_nz, dM_nz, y, dt, mass_rows,
                        Af_mass_scatter, dMdx_local, A_nz_id, A_nz_mass, diag_nz_positions,
                        nm::Int, nx::Int, nA::Int, ::Type{TM}) where {TM}
    T       = promote_type(TM, eltype(Af_rhs_nz), eltype(y), typeof(dt))
    Af_mass = zeros(T, nm, nx)
    for (k, lr, col) in Af_mass_scatter
        Af_mass[lr, col] = Af_rhs_nz[k]
    end
    for (k, lr, lc, x_j) in dMdx_local
        Af_mass[lr, x_j] -= dM_nz[k] * y[mass_rows[lc]]
        lr != lc && (Af_mass[lc, x_j] -= dM_nz[k] * y[mass_rows[lr]])
    end
    _mm_ldiv_inplace!(F, Af_mass)
    A_nz = zeros(T, nA)
    for (pos, af_k)    in A_nz_id;    A_nz[pos]  = Af_rhs_nz[af_k] * dt;  end
    for (pos, lr, col) in A_nz_mass;  A_nz[pos]  = Af_mass[lr, col] * dt; end
    for pos in diag_nz_positions;     A_nz[pos] += one(T);               end
    return A_nz
end

"""
    MMResidual{F,A,B,G,C,H,L}(rhs, m)

A compiled map of discrete mass-matrix dynamics, `(x, u, t, x̄, dt, p) ->` the
blocks flagged `true`, in the order `[x_next; A_nz; B_nz; G_nz; C_nz; H_nz; ℓ]`
(`x_next = x + M⁻¹f_rhs·dt`, `A = I + M⁻¹(∂f_rhs/∂x − corr)·dt`,
`B = M⁻¹∂f_rhs/∂u·dt`, `G = M⁻¹G_rhs·√dt`). `rhs` is ONE cse'd function returning
the needed inversion-free pieces (M_sub, f_rhs, ∂f_rhs/∂x, ∂vech(M)/∂x, ∂f_rhs/∂u,
G_rhs, C, H, ℓ), `m` their ranges and the index maps; each call factorises the
mass sub-block once. Built by `_mm_build_discrete` for the `:oracle` residuals
(one per problem kind) and for the standalone f_fun/A_fun/B_fun/G_fun.
"""
struct MMResidual{F,A,B,G,C,H,L,R,TM<:NamedTuple} <: Function
    rhs::R
    m::TM
end
MMResidual{F,A,B,G,C,H,L}(rhs, m) where {F,A,B,G,C,H,L} =
    MMResidual{F,A,B,G,C,H,L,typeof(rhs),typeof(m)}(rhs, m)

function (k::MMResidual{F,A,B,G,C,H,L})(x, u, t, x̄, dt, p) where {F,A,B,G,C,H,L}
    m = k.m
    v = k.rhs(x, u, t, x̄, dt, p)
    TM = eltype(v)
    Fm = _mm_factorize(reshape(v[m.rM], m.nm, m.nm))
    y = (F || A) ? _mm_solve_y(Fm, view(v, m.rf), m.identity_rows, m.mass_rows, m.nx, TM) : nothing
    x_next = F ? x .+ y .* dt : nothing
    A_nz = A ? _mm_A_apply_dt(Fm, view(v, m.rAf), view(v, m.rdM), y, dt, m.mass_rows,
        m.Af_mass_scatter, m.dMdx_local, m.A_nz_id, m.A_nz_mass, m.diag_nz_positions,
        m.nm, m.nx, m.nA, TM) : nothing
    B_nz = B ? _mm_minv_apply(Fm, view(v, m.rB), dt,
        m.Bf_mass_scatter, m.B_nz_id, m.B_nz_mass, m.nm, m.nu, m.nB, TM) : nothing
    G_nz = G ? _mm_minv_apply(Fm, view(v, m.rG), sqrt(dt),
        m.G_mass_scatter, m.G_nz_id, m.G_nz_mass, m.nm, m.nw, m.nG, TM) : nothing
    return vcat(_maybe(x_next)..., _maybe(A_nz)..., _maybe(B_nz)..., _maybe(G_nz)...,
        _maybe(C ? v[m.rC] : nothing)..., _maybe(H ? v[m.rH] : nothing)..., _maybe(L ? v[m.rℓ] : nothing)...)
end

# ── Discrete-time pipeline ────────────────────────────────────────────────────

"""
    _mm_build_discrete(M_expr, f_rhs_expr, G_rhs_expr, C_nz, H_nz, ℓ_expr,
                       x, u, t, x̄, dt, par_array, nx, nu, nw; cse)
      -> (f_fun, A_fun, B_fun, G_fun, oracle_fun, i_nnzA, i_nnzB, i_nnzG)

Discrete-time mass-matrix preprocessing. Called from `build_funcs` when the
user returns a 3-tuple `(f_rhs, G_rhs, M)` from their dynamics function.

The effective discrete-time step is:
  x_{k+1} = x_k + M(x_k)⁻¹ f_rhs(x_k, u_k, t) · dt
with noise term M(x_k)⁻¹ G_rhs(x_k, u_k, t) · √dt · wₖ.

Returns the four maps below and the `:oracle` residual maps
`oracle_fun = (; det, sooc, soffc)` (`soffc` is `nothing` without outputs), all
`MMResidual`s of `(x, u, t, x̄, dt, p)` (one factorisation per call):
  f_fun → x_{k+1}                                   (nx)
  A_fun → nzvals of I + M⁻¹(∂f_rhs/∂x − corr)·dt    (nnzA)
  B_fun → nzvals of M⁻¹(∂f_rhs/∂u)·dt               (nnzB)
  G_fun → nzvals of M⁻¹ G_rhs · √dt                 (nnzG)

N.B.: No `inv(M_expr)` is ever computed, and only the nm×nm mass sub-block is
compiled or factorised (the full nx×nx M is never materialised at runtime).

Chain-rule correction (column j = 1,…,nₓ):
  corr[:, j] = Σ_k (∂M/∂x_j)[:,k] · y[k],   y = M⁻¹ f_rhs
accumulated from ∂vech(M)/∂x with symmetric mirroring (half the entries of
∂vec(M)/∂x), avoiding the O(nx²·nx) full tensor.
"""
function _mm_build_discrete(M_expr, f_rhs_expr, G_rhs_expr, C_nz, H_nz, ℓ_expr,
                             x, u, t, x̄, dt, par_array, nx, nu, nw; cse::Bool=true)

    @info "Mass-matrix dynamics (discrete): computing inversion-free symbolic Jacobians..."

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
    Af_rhs_expr = 1.0 * Symbolics.sparsejacobian(f_rhs_expr, x)
    Bf_rhs_expr = 1.0 * Symbolics.sparsejacobian(f_rhs_expr, u)
    vech_M_expr = vech(M_expr)      # lower triangle, col-major
    dMdx_expr   = 1.0 * Symbolics.sparsejacobian(vech_M_expr, x)  # ∂vech(M)/∂x
    G_rhs_sp    = 1.0 * sparse(G_rhs_expr)

    i_nnzAf    = nnz_indices(Af_rhs_expr)
    i_nnzBf    = nnz_indices(Bf_rhs_expr)
    i_nnzG_rhs = nnz_indices(G_rhs_sp)
    i_nnz_dMdx = nnz_indices(dMdx_expr)
    # Lookup table: vech index → (row, col) of M, row ≥ col. Build-time only.
    vech_to_rc = [(i, j) for j in 1:nx for i in j:nx]

    # ── Effective sparsity of M⁻¹·(Af_rhs−corr), M⁻¹·Bf_rhs, M⁻¹·G_rhs ──────
    dMdx_cols = Int[ci[2] for ci in i_nnz_dMdx]   # x-indices j with ∂M/∂x_j ≢ 0
    i_nnzA0, i_nnzB, i_nnzG = _mm_effective_sparsity(
        mass_rows, i_nnzAf, i_nnzBf, i_nnzG_rhs, dMdx_cols)

    # Discrete A = I + M⁻¹(Af−corr)·dt: the identity diagonal is always present.
    diag_idx = [CartesianIndex(i, i) for i in 1:nx]
    i_nnzA   = sort!(unique(vcat(i_nnzA0, diag_idx)))

    nm = length(mass_rows)
    nA = length(i_nnzA); nB = length(i_nnzB); nG = length(i_nnzG)

    # ── Compact index maps (shared by standalone closures and oracle_fun) ────
    id_rows_set       = Set(identity_rows)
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
    # Diagonal positions in i_nnzA for the +I term
    diag_nz_positions = [pos for (pos, ci) in enumerate(i_nnzA) if ci[1] == ci[2]]

    maps = (; identity_rows, mass_rows, Af_mass_scatter, dMdx_local, A_nz_id, A_nz_mass,
        diag_nz_positions, Bf_mass_scatter, B_nz_id, B_nz_mass, G_mass_scatter, G_nz_id,
        G_nz_mass, nm, nx, nu, nw, nA, nB, nG)

    # One MMResidual per block selection: its inversion-free pieces are compiled
    # as ONE cse'd function of (x, u, t, x̄, dt, p). Only the nm×nm mass sub-block
    # is compiled (M is never inverted symbolically nor materialised in full).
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
        rhs = _build_rgf(reduce(vcat, last.(pieces)), x, u, t, x̄, dt, par_array; cse)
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
