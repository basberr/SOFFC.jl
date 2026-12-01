# ─────────────────────────────────────────────────────────────────────────────
# Fixed/free-time block-diagonal oracle for ContinuousTimeSOFFC.
#
# Node variable layout  [x(nx) | u(nu) | ẋ(nx) | [a(nnzA)] | [b(nnzB)] | [g(nnzG)] | [c(nnzC)] | [h(nnzH)] | ℓ(1)]
# Node residuals (all = 0), canonical order — see _node_residuals:
#   r_ẋ     :  ẋ_k  − f(x_k, u_k, t_k, xr_k, p)       (nx rows)
#   r_a *   :  a_k  − A_nz(x_k, u_k, t_k, xr_k, p)    (nnzA rows, optional)
#   r_b *   :  b_k  − B_nz(x_k, u_k, t_k, xr_k, p)    (nnzB rows, optional)
#   r_g *   :  g_k  − G_nz(x_k, u_k, t_k, xr_k, p)    (nnzG rows, optional)
#   r_c *   :  c_k  − C_fun(x_k, t_k, p)              (nnzC rows, optional)
#   r_h *   :  h_k  − H_fun(x_k, t_k, p)              (nnzH rows, optional)
#   r_ℓ     :  ℓ_k  − ℓ_fun(x_k, u_k, t_k, xr_k, p)   (1 row)
#
# All rows of a node come from ONE call of a compiled residual map (see
# _node_residuals); the Jacobian and the Hessian w.r.t. (x, u) are both sparse
# AD of that call.
#
# With `fun.xref_mean`, every residual is evaluated with xᵣ = x_k (the node's mean
# state): AD then returns the derivatives of the NLP constraints as they are
# (total, through xᵣ), while A_nz itself stays the partial ∂f/∂x at fixed xᵣ.
# ─────────────────────────────────────────────────────────────────────────────

# `grid_ref = (; τ, ref, T_nom, iT)` (see _model_setup!): node times T·τ_k and references
# ref(T·τ_k, T), with T the free variable `T_var`, else the parameter params[iT] (iT > 0)
# or the fixed T_nom.
function _build_oracle_constraints!(model, fun::Funcs, grid_ref, params, a, b, g, c, h, ℓ_cost;
    T_var=nothing, x_ref=nothing, u_ref=nothing)
    if isnothing(T_var)
        _build_fixedtime_oracle!(model, fun, grid_ref, params, a, b, g, c, h, ℓ_cost; x_ref, u_ref)
    else
        _build_freetime_oracle!(model, fun, grid_ref.τ, grid_ref.ref, params, a, b, g, c, h, ℓ_cost, T_var; x_ref, u_ref)
    end
end

# Horizon of a fixed-time model: the T parameter (current value), or the constant T_nom
_fixed_T(grid_ref, params_vals) = grid_ref.iT == 0 ? grid_ref.T_nom : params_vals[grid_ref.iT]

# DI backends for Jacobian and Hessian of the node block residuals w.r.t. [x; u] variables.
# The declared NLP sparsity below is built directly from these patterns 
# See _oracle_jac_structure / _oracle_hess_structure.

# CHUNK SIZE — load-bearing, do not remove.
const _ORACLE_AD_CHUNKSIZE = 2

function _oracle_ad_backend(chunksize::Int=_ORACLE_AD_CHUNKSIZE)
    _sct = SCT.TracerSparsityDetector()
    return ADTypes.AutoSparse(DI.AutoForwardDiff(; chunksize);
        sparsity_detector=_sct,
        coloring_algorithm=SparseMatrixColorings.GreedyColoringAlgorithm())
end

# Prepare a sparse AD operator with the chunk size above. DI rejects a chunk
# larger than the compressed input — e.g. a node Hessian that colours to a single
# colour (linear dynamics, separable quadratic costs) — so such a preparation is
# retried with chunk size 1. Returns (prep, backend): later calls must use both.
function _oracle_prepare(prepare, f, x, contexts...; kwargs...)
    backend = _oracle_ad_backend()
    try
        return prepare(f, backend, x, contexts...; kwargs...), backend
    catch e
        (e isa ArgumentError && occursin("Batch size", e.msg)) || rethrow()
        backend = _oracle_ad_backend(1)
        return prepare(f, backend, x, contexts...; kwargs...), backend
    end
end

# Concurrent tasks never share mutable state: each owns one replica, indexed by chunk id.
_per_thread(proto, nc::Int) = nc == 1 ? [proto] : [deepcopy(proto) for _ in 1:nc]
_chunk_ranges(N::Int, nchunks::Int) = Iterators.partition(1:N, cld(N, nchunks))

function _oracle_index_ranges(fun, nx, nu, a, b, g, c, h)
    nnzA = length(fun.i_nnzA)
    nnzB = length(fun.i_nnzB)
    nnzC = length(fun.i_nnzC)
    nnzG = length(fun.i_nnzG)
    nnzH = length(fun.i_nnzH)

    cur = 0
    next_range!(n) = (r = (cur+1):(cur+n); cur += n; r)

    ix = next_range!(nx)
    iu = next_range!(nu)
    iẋ = next_range!(nx)
    ia = isnothing(a) ? (1:0) : next_range!(nnzA)
    ib = isnothing(b) ? (1:0) : next_range!(nnzB)
    ig = isnothing(g) ? (1:0) : next_range!(nnzG)
    ic = isnothing(c) ? (1:0) : next_range!(nnzC)
    ih = isnothing(h) ? (1:0) : next_range!(nnzH)
    iℓ = next_range!(1)
    n_vars_node = cur

    n_cons_node = nx + (isnothing(a) ? 0 : nnzA) + (isnothing(b) ? 0 : nnzB) + (isnothing(g) ? 0 : nnzG) +
                  (isnothing(c) ? 0 : nnzC) + (isnothing(h) ? 0 : nnzH) + 1

    # Contiguous span of all helper variables [ẋ; a; b; g; c; h; ℓ] inside one node
    # block of Z, so eval_f reduces to one vectorised `z[i_helper] .- F`.
    i_helper = first(iẋ):last(iℓ)
    @assert length(i_helper) == n_cons_node "helper-variable span must match the residual count"

    idx = (; ix, iu, iẋ, ia, ib, ig, ic, ih, iℓ, i_helper)
    return idx, n_vars_node, n_cons_node
end

# Oracle variables, node by node in the layout of _oracle_index_ranges:
# [x; u; ẋ; a?; b?; g?; c?; h?; ℓ] (`nothing` blocks are absent)
_oracle_node_vars(x, u, y, a, b, g, c, h, ℓ) = reduce(vcat,
    [vcat(x[:, k], u[:, k], y[:, k], (M[:, k] for M in (a, b, g, c, h) if M !== nothing)..., ℓ[k])
     for k in axes(x, 2)])

# ─────────────────────────────────────────────────────────────────────────────
# NODE RESIDUALS — single source of truth
#
# Canonical block order of one node's residual rows:
#
#       f → [A] → [B] → [G] → [C] → [H] → ℓ
#
# The rows present depend only on the problem kind: [f; ℓ] for Det (a…h are
# `nothing`), [f; A; G; ℓ] for SOOC (a, g), [f; A; B; G; C; H; ℓ] for SOFFC.
# Each kind has its own compiled residual map in `fun.oracle_fun`, built by
# `build_funcs` (one cse'd function; for mass-matrix dynamics an `MMResidual`,
# massmatrix.jl). Every consumer derives from `_node_residuals`:
#   • the xu-Jacobian (AD target) and the node Lagrangian μ'F (Hessian AD target);
#   • res_T, the free-time ∂/∂T column;
#   • oracle_eval_f!, against z[i_helper].
# The helper-variable ranges must follow the same order (_oracle_index_ranges).
# ─────────────────────────────────────────────────────────────────────────────

# Residual map of the problem kind, from which helper blocks exist (resolved at
# compile time from the argument types).
_node_map(maps, a, b) = a === nothing ? maps.det : b === nothing ? maps.sooc : maps.soffc

function _node_residuals(fun::Funcs, a, b, x_, u_, t_k, xr_k, p)
    fun.xref_mean && (xr_k = x_)   # reference = the mean state itself
    return _node_map(fun.oracle_fun, a, b)(x_, u_, t_k, xr_k, p)
end

# AD targets over the stacked xu vector: the residuals F (Jacobian) and the
# Lagrangian μ'F (Hessian). The constraint is r = z_helper − F, linear in
# z_helper, so ∂r/∂xu = −∂F/∂xu and ∇²(μ'r) = −∇²(μ'F): negated at fill time.
function _make_node_ad_targets(fun::Funcs, a, b, params_vals, nx)
    residuals_xu_ad = (xu, t_k, xr_k) -> _node_residuals(fun, a, b,
        view(xu, 1:nx), view(xu, nx+1:length(xu)), t_k, xr_k, params_vals)
    lagrangian_xu = (xu, t_k, xr_k, mu_k) -> dot(mu_k, residuals_xu_ad(xu, t_k, xr_k))
    return residuals_xu_ad, lagrangian_xu
end

# ─────────────────────────────────────────────────────────────────────────────
# Jacobian structure of one node block — and, in the same order, the per-node
# flat-value layout:
#
#   [ AD-block | I-block ]
#
#   AD-block: (row, col) for each structural nonzero of J_ad_buf (the SCT-detected,
#             value-agnostic xu-pattern of all residual rows), in CSC nzval order;
#             eval is a straight negated nzval copy.
#   I-block : (r, i_helper[r]) for r = 1:n_cons_node — the +1 identity diagonal.
#
# Node-local xu columns coincide with J_ad_buf columns because ix = 1:nx and
# iu = nx+1:nx+nu by construction in _oracle_index_ranges.
# ─────────────────────────────────────────────────────────────────────────────
function _oracle_jac_structure(idx, J_ad_buf)
    rv = J_ad_buf.rowval
    jac_struct = Tuple{Int,Int}[(rv[ri], col) for col in axes(J_ad_buf, 2) for ri in nzrange(J_ad_buf, col)]
    append!(jac_struct, enumerate(idx.i_helper))
    return jac_struct
end

# ─────────────────────────────────────────────────────────────────────────────
# Pattern-based lower-triangular Hessian structure over the first `ncols`
# columns/rows of the SCT-detected Hessian buffer (ncols = nxu for both the
# fixed-time node block and the xu sub-block of the free-time (nxu+1)-dim
# Hessian). Returns the (i, j) entries (i ≥ j) and, in matching order, their
# positions in H_buf.nzval — valid across all iterations since in-place
# DI.hessian! only updates nzval, never the pattern.
# ─────────────────────────────────────────────────────────────────────────────
function _oracle_hess_structure(H_buf, ncols::Int)
    hess_struct = Tuple{Int,Int}[]
    hess_nzidx = Int[]
    rv = H_buf.rowval
    for j in 1:ncols
        for ri in nzrange(H_buf, j)
            i = rv[ri]
            if j <= i <= ncols
                push!(hess_struct, (i, j))
                push!(hess_nzidx, ri)
            end
        end
    end
    return hess_struct, hess_nzidx
end

# Free time only: pattern entries of the T cross-derivative row (row nxu+1,
# cols 1:nxu) and the nzval position of the (T,T) diagonal (0 if absent).
function _oracle_hess_Trow(H_xuT_buf, nxu::Int)
    Trow_cols = Int[]
    Trow_nzidx = Int[]
    rv = H_xuT_buf.rowval
    for j in 1:nxu
        for ri in nzrange(H_xuT_buf, j)
            if rv[ri] == nxu + 1
                push!(Trow_cols, j)
                push!(Trow_nzidx, ri)
            end
        end
    end
    T_diag_nzidx = 0
    for ri in nzrange(H_xuT_buf, nxu + 1)
        rv[ri] == nxu + 1 && (T_diag_nzidx = ri)
    end
    return Trow_cols, Trow_nzidx, T_diag_nzidx
end

# ─────────────────────────────────────────────────────────────────────────────
# FIXED TIME ENGINE (Block-diagonal sparse oracle)
#
# model[:ẋ] must already be declared before this function is called.
#
# Each node k contributes one square block to a block-diagonal Jacobian with
# rows [r_ẋ, r_a*, r_b*, r_g*, r_c*, r_h*, r_ℓ] (* = optional): −∂F/∂xu by AD
# (residuals_xu_ad) on the x/u columns, +1 on the helper columns. Only the
# SCT-detected pattern is declared (see _oracle_jac_structure / _oracle_hess_structure).
#
# Parameter values, and with them T, the node times T·τ_k and the references
# ref(T·τ_k, T): refreshed at the top of ALL THREE callbacks (_refresh!), so a change
# of T by set_par! needs no rebuild. The refresh is O(npar + N) and removes any
# dependence on solver callback ordering (eval_f is NOT contractually guaranteed to
# precede eval_jac/eval_hess through the MOI layer — derivative checkers and
# restoration phases can reorder calls).
#
# AD reference point: the DI prepare/buffer calls below *evaluate* the user
# closures, so the point must be physically valid — x = 0 can make M(x)
# singular for manipulator dynamics. Defaults to the reference trajectory at
# the first node with u = 0; pass x_ref/u_ref (e.g. ini.x[:,1], ini.u[:,1])
# for full robustness. The SCT sparsity patterns themselves are value-agnostic.
# ─────────────────────────────────────────────────────────────────────────────
function _build_fixedtime_oracle!(model, fun::Funcs, grid_ref, params, a, b, g, c, h, ℓ_cost;
    x_ref=nothing, u_ref=nothing)
    x = model[:x]
    u = model[:u]
    ẋ = model[:ẋ]
    nx, N = size(x)
    nu = size(u, 1)

    idx, n_vars_node, n_cons_node = _oracle_index_ranges(fun, nx, nu, a, b, g, c, h)
    (; ix, iu, i_helper) = idx

    params_vals = JuMP.parameter_value.(params)
    t_nodes = zeros(N)
    xr_nodes = zeros(nx, N)
    xr_cols = [@view(xr_nodes[:, k]) for k in 1:N]
    function _refresh!()
        map!(JuMP.parameter_value, params_vals, params)
        T = _fixed_T(grid_ref, params_vals)
        for k in 1:N
            t_nodes[k] = T * grid_ref.τ[k]
            xr_cols[k] .= grid_ref.ref(t_nodes[k], T)
        end
    end
    _refresh!()
    nxu = nx + nu

    residuals_xu_ad, lagrangian_xu = _make_node_ad_targets(fun, a, b, params_vals, nx)

    # ── AD preparation at a nondegenerate reference point ───────────────────
    x_ref = something(x_ref, Vector{Float64}(xr_cols[1]))
    u_ref = something(u_ref, zeros(nu))
    xu_ref = vcat(Float64.(x_ref), Float64.(u_ref))

    t_ref = t_nodes[1]
    xr_ref = xr_cols[1]
    mu_nom = zeros(n_cons_node)

    jac_prep, backend_jac = _oracle_prepare(DI.prepare_jacobian, residuals_xu_ad, copy(xu_ref),
        DI.Constant(t_ref), DI.Constant(xr_ref))
    hess_prep, backend_hess = _oracle_prepare(DI.prepare_hessian, lagrangian_xu, copy(xu_ref),
        DI.Constant(t_ref), DI.Constant(xr_ref), DI.Constant(mu_nom);
        strict=Val(false))

    J_ad_buf = DI.jacobian(residuals_xu_ad, jac_prep, backend_jac, copy(xu_ref),
        DI.Constant(t_ref), DI.Constant(xr_ref))
    H_sp_buf = DI.hessian(lagrangian_xu, hess_prep, backend_hess, copy(xu_ref),
        DI.Constant(t_ref), DI.Constant(xr_ref), DI.Constant(mu_nom))

    @assert size(J_ad_buf) == (n_cons_node, nxu) "node residual layout drifted: AD rows must cover all residuals"

    # ── Declared sparsity from the detected patterns ─────────────────────────
    jac_struct_node = _oracle_jac_structure(idx, J_ad_buf)
    nnz_ad = length(J_ad_buf.nzval)
    n_jac_node = length(jac_struct_node)   # = nnz_ad + n_cons_node

    hess_struct_node, hess_nzidx = _oracle_hess_structure(H_sp_buf, nxu)
    n_hess_node = length(hess_struct_node)

    n_vars_total = N * n_vars_node
    n_cons_total = N * n_cons_node

    jac_struct_big = Tuple{Int,Int}[
        (r + (k - 1) * n_cons_node, c_ + (k - 1) * n_vars_node)
        for k in 1:N for (r, c_) in jac_struct_node
    ]
    hess_struct_big = Tuple{Int,Int}[
        (i + (k - 1) * n_vars_node, j + (k - 1) * n_vars_node)
        for k in 1:N for (i, j) in hess_struct_node
    ]

    # Per-chunk scratch: nodes are independent so eval_f/jac/hess run in parallel.
    # Each spawned task owns one chunk (cid) and mutates only replica[cid], so no
    # two tasks ever touch the same DI prep / output buffer.
    nchunks = min(Threads.nthreads(), N)
    jac_preps = _per_thread(jac_prep, nchunks)
    hess_preps = _per_thread(hess_prep, nchunks)
    J_ad_bufs = _per_thread(J_ad_buf, nchunks)
    H_sp_bufs = _per_thread(H_sp_buf, nchunks)
    xu_bufs = [zeros(nxu) for _ in 1:nchunks]

    function oracle_eval_f!(ret, Z)
        _refresh!()
        @sync for krange in _chunk_ranges(N, nchunks)
            Threads.@spawn for k in krange
                z_k = @view Z[(k-1)*n_vars_node+1:k*n_vars_node]
                x_k = @view z_k[ix]
                u_k = @view z_k[iu]
                F = _node_residuals(fun, a, b, x_k, u_k, t_nodes[k], xr_cols[k], params_vals)
                ro = (k - 1) * n_cons_node
                @views ret[ro+1:ro+n_cons_node] .= z_k[i_helper] .- F
            end
        end
        return nothing
    end

    # Every declared entry is written on every call (the declared structure is
    # exactly the set of computed entries), so no fill!(J_flat, 0) is needed.
    function oracle_eval_jac!(J_flat, Z)
        _refresh!()
        @sync for (cid, krange) in enumerate(_chunk_ranges(N, nchunks))
            Threads.@spawn for k in krange
                jac_prep_t = jac_preps[cid]
                J_ad_buf_t = J_ad_bufs[cid]
                xu_buf_t = xu_bufs[cid]

                z_k = @view Z[(k-1)*n_vars_node+1:k*n_vars_node]
                @views xu_buf_t[1:nx] .= z_k[ix]
                @views xu_buf_t[nx+1:nxu] .= z_k[iu]
                off = (k - 1) * n_jac_node

                DI.jacobian!(residuals_xu_ad, J_ad_buf_t, jac_prep_t, backend_jac, xu_buf_t,
                    DI.Constant(t_nodes[k]), DI.Constant(xr_cols[k]))
                @views J_flat[off+1:off+nnz_ad] .= .-J_ad_buf_t.nzval
                @views J_flat[off+nnz_ad+1:off+n_jac_node] .= 1.0
            end
        end
        return nothing
    end

    function oracle_eval_hess!(H_flat, Z, mu)
        _refresh!()
        @sync for (cid, krange) in enumerate(_chunk_ranges(N, nchunks))
            Threads.@spawn for k in krange
                hess_prep_t = hess_preps[cid]
                H_sp_buf_t = H_sp_bufs[cid]
                xu_buf_t = xu_bufs[cid]

                z_k = @view Z[(k-1)*n_vars_node+1:k*n_vars_node]
                mu_k = @view mu[(k-1)*n_cons_node+1:k*n_cons_node]
                @views xu_buf_t[1:nx] .= z_k[ix]
                @views xu_buf_t[nx+1:nxu] .= z_k[iu]
                DI.hessian!(lagrangian_xu, H_sp_buf_t, hess_prep_t, backend_hess, xu_buf_t,
                    DI.Constant(t_nodes[k]), DI.Constant(xr_cols[k]), DI.Constant(mu_k))
                base = (k - 1) * n_hess_node
                nzv = H_sp_buf_t.nzval
                for cnt in 1:n_hess_node
                    H_flat[base+cnt] = -nzv[hess_nzidx[cnt]]
                end
            end
        end
        return nothing
    end

    oracle = MOI.VectorNonlinearOracle(;
        dimension=n_vars_total, l=zeros(n_cons_total), u=zeros(n_cons_total),
        eval_f=oracle_eval_f!, jacobian_structure=jac_struct_big, eval_jacobian=oracle_eval_jac!,
        hessian_lagrangian_structure=hess_struct_big, eval_hessian_lagrangian=oracle_eval_hess!
    )

    JuMP.@constraint(model, _oracle_node_vars(x, u, ẋ, a, b, g, c, h, ℓ_cost) in oracle)
    return nothing
end

# ─────────────────────────────────────────────────────────────────────────────
# FREE TIME ENGINE (Arrowhead sparse oracle)
#
# The time grid is given as a normalized vector tau_vec ∈ [0,1]^N; the actual
# time at node k is t_k = T * tau_vec[k] where T = T_var (the free variable).
#
# Jacobian: pattern-based node blocks (same layout as fixed time, see
# _oracle_jac_structure) plus a dense right column for the T derivative —
# T enters every residual through t = T·τ and ref(t, T), so the T column is
# kept dense (n_cons_node entries per node, negligible):
#
#   [ node-1 block │ -∂r_1/∂T ]
#   [ node-2 block │ -∂r_2/∂T ]
#   [     ⋮        │     ⋮    ]
#   [ node-N block │ -∂r_N/∂T ]
#
#   The T-column is computed per node via DI.derivative! (scalar AD over T).
#   res_T is created once per chunk; k_ref[] is updated per iteration to avoid
#   allocating a new closure environment on each of the N iterations.
#
# Hessian: pattern-based node xu-blocks plus the SCT-detected T cross-row
# (T × xu_k entries actually present in the pattern, not a dense row) and the
# global (T,T) scalar, accumulated across nodes:
#
#   [ node-1 xu-block │         ]
#   [ node-2 xu-block │         ]  ← lower-triangular pattern entries
#   [       ⋮         │         ]
#   [ T×xu_1 | T×xu_2 | … | T,T ]  ← pattern-based arrowhead bottom row
#
# Parameter refresh and reference-point conventions: see the fixed-time engine.
# ─────────────────────────────────────────────────────────────────────────────
function _build_freetime_oracle!(model, fun::Funcs, tau_vec, ref_fun, params, a, b, g, c, h, ℓ_cost, T_var;
    x_ref=nothing, u_ref=nothing)
    x = model[:x]
    u = model[:u]
    ẋ = model[:ẋ]
    nx, N = size(x)
    nu = size(u, 1)

    idx, n_vars_node, n_cons_node = _oracle_index_ranges(fun, nx, nu, a, b, g, c, h)
    (; ix, iu, i_helper) = idx

    n_vars_total = N * n_vars_node
    n_cons_total = N * n_cons_node
    n_vars_total_free = n_vars_total + 1  # T_var appended at the very end

    params_vals = JuMP.parameter_value.(params)
    nxu = nx + nu

    residuals_xu_ad, _ = _make_node_ad_targets(fun, a, b, params_vals, nx)

    lagrangian_xuT = (xuT, tau_k, mu_k) -> begin
        x_ = @view xuT[1:nx]
        u_ = @view xuT[nx+1:nxu]
        T_ = xuT[end]
        t_k = T_ * tau_k
        dot(mu_k, _node_residuals(fun, a, b, x_, u_, t_k, ref_fun(t_k, T_), params_vals))
    end

    # ── AD preparation at a nondegenerate reference point ───────────────────
    # Nominal T = 1 throughout, so that t_ref = tau_vec[1] is a representative
    # absolute time (T = 0 would collapse all t_k to 0 — a degenerate point at
    # which the user dynamics may not even be evaluable).
    mu_nom = zeros(n_cons_node)

    t_ref = tau_vec[1]
    xr_ref = ref_fun(t_ref, 1.0)
    x_ref = something(x_ref, Vector{Float64}(xr_ref))
    u_ref = something(u_ref, zeros(nu))
    xu_ref = vcat(Float64.(x_ref), Float64.(u_ref))
    xuT_ref = vcat(xu_ref, 1.0)

    jac_prep, backend_jac = _oracle_prepare(DI.prepare_jacobian, residuals_xu_ad, copy(xu_ref),
        DI.Constant(t_ref), DI.Constant(xr_ref))
    hess_prep, backend_hess = _oracle_prepare(DI.prepare_hessian, lagrangian_xuT, copy(xuT_ref),
        DI.Constant(tau_vec[1]), DI.Constant(mu_nom); strict=Val(false))

    J_ad_buf = DI.jacobian(residuals_xu_ad, jac_prep, backend_jac, copy(xu_ref),
        DI.Constant(t_ref), DI.Constant(xr_ref))
    H_xuT_buf = DI.hessian(lagrangian_xuT, hess_prep, backend_hess, copy(xuT_ref),
        DI.Constant(tau_vec[1]), DI.Constant(mu_nom))

    @assert size(J_ad_buf) == (n_cons_node, nxu) "node residual layout drifted: AD rows must cover all residuals"

    # ── Declared sparsity from the detected patterns ─────────────────────────
    jac_struct_node = _oracle_jac_structure(idx, J_ad_buf)
    nnz_ad = length(J_ad_buf.nzval)
    n_jac_node = length(jac_struct_node)
    n_jac_node_free = n_jac_node + n_cons_node   # node block + dense T-column

    hess_struct_node, hess_nzidx = _oracle_hess_structure(H_xuT_buf, nxu)
    Trow_cols, Trow_nzidx, T_diag_nzidx = _oracle_hess_Trow(H_xuT_buf, nxu)
    n_hess_node = length(hess_struct_node)
    n_Trow = length(Trow_cols)

    # Arrowhead Jacobian: pattern-based node blocks + dense right T-column
    jac_struct_big = Tuple{Int,Int}[]
    sizehint!(jac_struct_big, N * n_jac_node_free)
    for k in 1:N
        for (r, c_) in jac_struct_node
            push!(jac_struct_big, (r + (k - 1) * n_cons_node, c_ + (k - 1) * n_vars_node))
        end
        for r in 1:n_cons_node
            push!(jac_struct_big, (r + (k - 1) * n_cons_node, n_vars_total_free))
        end
    end

    # Arrowhead Hessian: pattern-based node blocks + pattern-based bottom T-row
    hess_struct_big = Tuple{Int,Int}[]
    sizehint!(hess_struct_big, N * (n_hess_node + n_Trow) + 1)
    for k in 1:N
        for (i, j) in hess_struct_node
            push!(hess_struct_big, (i + (k - 1) * n_vars_node, j + (k - 1) * n_vars_node))
        end
        for j in Trow_cols   # lower triangle: row = T_var ≥ col
            push!(hess_struct_big, (n_vars_total_free, j + (k - 1) * n_vars_node))
        end
    end
    push!(hess_struct_big, (n_vars_total_free, n_vars_total_free))  # global T,T scalar

    # Per-chunk state: DI prep, output buffers, scratch input vectors, xr buffers,
    # and per-chunk res_T closures (each captures its own xu_buf and k_ref). Each
    # spawned task owns one chunk id (cid) and touches only replica[cid].
    nchunks = min(Threads.nthreads(), N)
    jac_preps = _per_thread(jac_prep, nchunks)
    hess_preps = _per_thread(hess_prep, nchunks)
    J_ad_bufs = _per_thread(J_ad_buf, nchunks)
    H_xuT_bufs = _per_thread(H_xuT_buf, nchunks)
    xu_bufs = [zeros(nxu) for _ in 1:nchunks]
    xuT_bufs = [zeros(nxu + 1) for _ in 1:nchunks]
    J_T_bufs = [zeros(n_cons_node) for _ in 1:nchunks]
    xr_bufs = [similar(xr_ref) for _ in 1:nchunks]
    k_refs = [Ref(1) for _ in 1:nchunks]
    H_TT_locals = zeros(nchunks)

    function _make_res_T(xu_loc, k_loc)
        return function (T)
            t_d = T * tau_vec[k_loc[]]
            xr_d = ref_fun(t_d, T)
            xk = @view xu_loc[1:nx]
            uk = @view xu_loc[nx+1:nxu]
            _node_residuals(fun, a, b, xk, uk, t_d, xr_d, params_vals)
        end
    end
    res_T_funs = [_make_res_T(xu_bufs[cid], k_refs[cid]) for cid in 1:nchunks]

    function oracle_eval_f!(ret, Z)
        map!(JuMP.parameter_value, params_vals, params)
        T_val = Z[end]
        @sync for (cid, krange) in enumerate(_chunk_ranges(N, nchunks))
            Threads.@spawn for k in krange
                xr_buf_t = xr_bufs[cid]
                z_k = @view Z[(k-1)*n_vars_node+1:k*n_vars_node]
                x_k = @view z_k[ix]
                u_k = @view z_k[iu]
                tk = T_val * tau_vec[k]
                xr_buf_t .= ref_fun(tk, T_val)
                F = _node_residuals(fun, a, b, x_k, u_k, tk, xr_buf_t, params_vals)
                ro = (k - 1) * n_cons_node
                @views ret[ro+1:ro+n_cons_node] .= z_k[i_helper] .- F
            end
        end
        return nothing
    end

    # Every declared entry is written on every call — no fill!(J_flat, 0) needed.
    function oracle_eval_jac!(J_flat, Z)
        map!(JuMP.parameter_value, params_vals, params)
        T_val = Z[end]
        @sync for (cid, krange) in enumerate(_chunk_ranges(N, nchunks))
            Threads.@spawn for k in krange
                jac_prep_t = jac_preps[cid]
                J_ad_buf_t = J_ad_bufs[cid]
                xu_buf_t = xu_bufs[cid]
                xr_buf_t = xr_bufs[cid]
                J_T_buf_t = J_T_bufs[cid]
                k_ref_t = k_refs[cid]
                res_T_t = res_T_funs[cid]

                z_k = @view Z[(k-1)*n_vars_node+1:k*n_vars_node]
                @views xu_buf_t[1:nx] .= z_k[ix]
                @views xu_buf_t[nx+1:nxu] .= z_k[iu]
                tk = T_val * tau_vec[k]
                xr_buf_t .= ref_fun(tk, T_val)
                off = (k - 1) * n_jac_node_free   # node block, then T-column appended per node

                DI.jacobian!(residuals_xu_ad, J_ad_buf_t, jac_prep_t, backend_jac, xu_buf_t,
                    DI.Constant(tk), DI.Constant(xr_buf_t))
                @views J_flat[off+1:off+nnz_ad] .= .-J_ad_buf_t.nzval
                off += nnz_ad
                @views J_flat[off+1:off+n_cons_node] .= 1.0
                off += n_cons_node

                k_ref_t[] = k
                DI.derivative!(res_T_t, J_T_buf_t, DI.AutoForwardDiff(), T_val)
                for r in 1:n_cons_node
                    J_flat[off+r] = -J_T_buf_t[r]
                end
            end
        end
        return nothing
    end

    function oracle_eval_hess!(H_flat, Z, mu)
        map!(JuMP.parameter_value, params_vals, params)
        T_val = Z[end]
        fill!(H_TT_locals, 0.0)
        @sync for (cid, krange) in enumerate(_chunk_ranges(N, nchunks))
            Threads.@spawn for k in krange
                hess_prep_t = hess_preps[cid]
                H_xuT_buf_t = H_xuT_bufs[cid]
                xuT_buf_t = xuT_bufs[cid]

                z_k = @view Z[(k-1)*n_vars_node+1:k*n_vars_node]
                mu_k = @view mu[(k-1)*n_cons_node+1:k*n_cons_node]
                @views xuT_buf_t[1:nx] .= z_k[ix]
                @views xuT_buf_t[nx+1:nxu] .= z_k[iu]
                xuT_buf_t[nxu+1] = T_val
                DI.hessian!(lagrangian_xuT, H_xuT_buf_t, hess_prep_t, backend_hess, xuT_buf_t,
                    DI.Constant(tau_vec[k]), DI.Constant(mu_k))

                node_offset = (k - 1) * (n_hess_node + n_Trow)
                nzv = H_xuT_buf_t.nzval
                for cnt in 1:n_hess_node
                    H_flat[node_offset+cnt] = -nzv[hess_nzidx[cnt]]
                end
                for cnt in 1:n_Trow
                    H_flat[node_offset+n_hess_node+cnt] = -nzv[Trow_nzidx[cnt]]
                end
                # ∂²L/∂T² = Σ_k ∂²L_k/∂T² — accumulate per-chunk, reduce after.
                H_TT_locals[cid] += T_diag_nzidx == 0 ? 0.0 : -nzv[T_diag_nzidx]
            end
        end
        H_flat[end] = sum(H_TT_locals)
        return nothing
    end

    oracle = MOI.VectorNonlinearOracle(;
        dimension=n_vars_total_free, l=zeros(n_cons_total), u=zeros(n_cons_total),
        eval_f=oracle_eval_f!, jacobian_structure=jac_struct_big, eval_jacobian=oracle_eval_jac!,
        hessian_lagrangian_structure=hess_struct_big, eval_hessian_lagrangian=oracle_eval_hess!
    )

    JuMP.@constraint(model, vcat(_oracle_node_vars(x, u, ẋ, a, b, g, c, h, ℓ_cost), T_var) in oracle)
    return nothing
end

# ─────────────────────────────────────────────────────────────────────────────
# TERMINAL COST PHI ORACLE
# Uses dense AutoForwardDiff (no AutoSparse): phi is a single constraint with
# a 1-row Jacobian.
# hess_struct covers the full lower triangle — required here because, without
# an SCT global detector, a point-evaluated pattern could miss entries that are
# zero only at the reference point (unlike the node oracles above, whose
# declared patterns come from value-agnostic tracing).
#
# Parameter values are refreshed in all three callbacks (no reliance on solver
# callback ordering); the AD reference point defaults to the terminal reference
# state rather than zero (pass x_ref, e.g. ini.x[:,end], to override).
# ─────────────────────────────────────────────────────────────────────────────
function _build_phi_oracle_constraint!(model, fun::Funcs, grid_ref, params, ϕ_cost;
    T_var=nothing, x_ref=nothing)
    x = model[:x]
    nx = size(x, 1)
    params_vals = JuMP.parameter_value.(params)
    # xref_mean: the terminal reference is the terminal mean state itself
    xrϕ(x_, xr) = fun.xref_mean ? x_ : xr

    local oracle, Z_vars

    if isnothing(T_var)
        # ── Fixed Time formulation ──
        # terminal time and reference at the current T: refreshed in every callback
        t_N_buf, xr_N = [0.0], zeros(nx)
        function _refresh_ϕ!()
            map!(JuMP.parameter_value, params_vals, params)
            T = _fixed_T(grid_ref, params_vals)
            t_N_buf[1] = T * grid_ref.τ[end]
            xr_N .= grid_ref.ref(t_N_buf[1], T)
        end
        _refresh_ϕ!()
        iϕ = nx + 1

        residuals_xϕ_fixed(xϕ, t_k, xr_k) = [fun.ϕ_fun(@view(xϕ[1:nx]), t_k, xrϕ(@view(xϕ[1:nx]), xr_k), params_vals)]
        lagrangian_xϕ_fixed(xϕ, t_k, xr_k, mu_k) = dot(mu_k, residuals_xϕ_fixed(xϕ, t_k, xr_k))

        backend = DI.AutoForwardDiff()
        x_refϕ = something(x_ref, Vector{Float64}(xr_N))
        xϕ_ref = vcat(Float64.(x_refϕ), 0.0)
        jac_prep = DI.prepare_jacobian(residuals_xϕ_fixed, backend, copy(xϕ_ref),
            DI.Constant(t_N_buf[1]), DI.Constant(xr_N))
        hess_prep = DI.prepare_hessian(lagrangian_xϕ_fixed, backend, copy(xϕ_ref),
            DI.Constant(t_N_buf[1]), DI.Constant(xr_N), DI.Constant([1.0]);
            strict=Val(false))

        jac_struct = Tuple{Int,Int}[(1, col) for col in 1:nx]
        push!(jac_struct, (1, iϕ))
        hess_struct = Tuple{Int,Int}[(i, j) for j in 1:nx for i in j:nx]
        hess_i_vec = [i for (i, _) in hess_struct]
        hess_j_vec = [j for (_, j) in hess_struct]

        xϕ_buf = zeros(nx + 1)
        J_ad_buf = DI.jacobian(residuals_xϕ_fixed, jac_prep, backend, copy(xϕ_ref),
            DI.Constant(t_N_buf[1]), DI.Constant(xr_N))
        H_buf = DI.hessian(lagrangian_xϕ_fixed, hess_prep, backend, copy(xϕ_ref),
            DI.Constant(t_N_buf[1]), DI.Constant(xr_N), DI.Constant([1.0]))

        function eval_f_fixed!(ret, Z)
            _refresh_ϕ!()
            ret[1] = Z[iϕ] - fun.ϕ_fun(@view(Z[1:nx]), t_N_buf[1], xrϕ(@view(Z[1:nx]), xr_N), params_vals)
        end

        function eval_jac_fixed!(J_flat, Z)
            _refresh_ϕ!()
            xϕ_buf .= Z
            DI.jacobian!(residuals_xϕ_fixed, J_ad_buf, jac_prep, backend, xϕ_buf,
                DI.Constant(t_N_buf[1]), DI.Constant(xr_N))
            for cnt in 1:nx
                J_flat[cnt] = -J_ad_buf[1, cnt]
            end
            J_flat[nx+1] = 1.0
        end

        function eval_hess_fixed!(H_flat, Z, mu_k)
            _refresh_ϕ!()
            xϕ_buf .= Z
            DI.hessian!(lagrangian_xϕ_fixed, H_buf, hess_prep, backend, xϕ_buf,
                DI.Constant(t_N_buf[1]), DI.Constant(xr_N), DI.Constant(mu_k))
            for cnt in eachindex(hess_i_vec)
                H_flat[cnt] = -H_buf[hess_i_vec[cnt], hess_j_vec[cnt]]
            end
        end

        Z_vars = vcat(x[:, end], ϕ_cost)

        oracle = MOI.VectorNonlinearOracle(;
            dimension=length(Z_vars), l=[0.0], u=[0.0], eval_f=eval_f_fixed!,
            jacobian_structure=jac_struct, eval_jacobian=eval_jac_fixed!,
            hessian_lagrangian_structure=hess_struct, eval_hessian_lagrangian=eval_hess_fixed!
        )

    else
        # ── Free Time formulation ──
        tau_N = grid_ref.τ[end]
        iT = nx + 1
        iϕ = nx + 2

        residuals_xT_free(xT, tau) = begin
            T_val = xT[nx+1]
            [fun.ϕ_fun(@view(xT[1:nx]), T_val * tau, xrϕ(@view(xT[1:nx]), grid_ref.ref(T_val * tau, T_val)), params_vals)]
        end
        lagrangian_xT_free(xT, tau, mu_k) = dot(mu_k, residuals_xT_free(xT, tau))

        backend = DI.AutoForwardDiff()
        # Nominal T = 1 (T = 0 collapses t_N to 0 — degenerate, possibly not
        # even evaluable); x part at the terminal reference state.
        x_refϕ = something(x_ref, Vector{Float64}(grid_ref.ref(tau_N, 1.0)))
        xT_ref = vcat(Float64.(x_refϕ), 1.0)
        jac_prep = DI.prepare_jacobian(residuals_xT_free, backend, copy(xT_ref), DI.Constant(tau_N))
        hess_prep = DI.prepare_hessian(lagrangian_xT_free, backend, copy(xT_ref),
            DI.Constant(tau_N), DI.Constant([1.0]); strict=Val(false))

        jac_struct = Tuple{Int,Int}[(1, col) for col in 1:(nx+1)]
        push!(jac_struct, (1, iϕ))
        hess_struct = Tuple{Int,Int}[(i, j) for j in 1:(nx+1) for i in j:(nx+1)]
        hess_i_vec = [i for (i, _) in hess_struct]
        hess_j_vec = [j for (_, j) in hess_struct]

        xT_buf = zeros(nx + 1)
        J_ad_buf = DI.jacobian(residuals_xT_free, jac_prep, backend, copy(xT_ref), DI.Constant(tau_N))
        H_buf = DI.hessian(lagrangian_xT_free, hess_prep, backend, copy(xT_ref),
            DI.Constant(tau_N), DI.Constant([1.0]))

        function eval_f_free!(ret, Z)
            map!(JuMP.parameter_value, params_vals, params)
            T_val = Z[iT]
            ret[1] = Z[iϕ] - fun.ϕ_fun(@view(Z[1:nx]), T_val * tau_N, xrϕ(@view(Z[1:nx]), grid_ref.ref(T_val * tau_N, T_val)), params_vals)
        end

        function eval_jac_free!(J_flat, Z)
            map!(JuMP.parameter_value, params_vals, params)
            @views xT_buf .= Z[1:nx+1]
            DI.jacobian!(residuals_xT_free, J_ad_buf, jac_prep, backend, xT_buf, DI.Constant(tau_N))
            for cnt in 1:(nx+1)
                J_flat[cnt] = -J_ad_buf[1, cnt]
            end
            J_flat[nx+2] = 1.0
        end

        function eval_hess_free!(H_flat, Z, mu_k)
            map!(JuMP.parameter_value, params_vals, params)
            @views xT_buf .= Z[1:nx+1]
            DI.hessian!(lagrangian_xT_free, H_buf, hess_prep, backend, xT_buf,
                DI.Constant(tau_N), DI.Constant(mu_k))
            for cnt in eachindex(hess_i_vec)
                H_flat[cnt] = -H_buf[hess_i_vec[cnt], hess_j_vec[cnt]]
            end
        end

        Z_vars = vcat(x[:, end], T_var, ϕ_cost)

        oracle = MOI.VectorNonlinearOracle(;
            dimension=length(Z_vars), l=[0.0], u=[0.0], eval_f=eval_f_free!,
            jacobian_structure=jac_struct, eval_jacobian=eval_jac_free!,
            hessian_lagrangian_structure=hess_struct, eval_hessian_lagrangian=eval_hess_free!
        )
    end

    JuMP.@constraint(model, Z_vars in oracle)
    return nothing
end