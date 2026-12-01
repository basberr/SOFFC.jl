# ─────────────────────────────────────────────────────────────────────────────
# Fixed-time block-diagonal oracle for DiscreteTimeSOFFC.
#
# Node variable layout  [x(nx) | u(nu) | xnext(nx) | [a(nnzA)] | [b(nnzB)] | [g(nnzG)] | [c(nnzC)] | [h(nnzH)] | ℓ(1)]
# Node residuals (all = 0), canonical order — see _node_residuals:
#   r_xnext :  xnext_j − f(x_j, u_j, t_j, xr_j, dt, p)       (nx rows)
#   r_a *   :  a_j   − A_nz(x_j, u_j, t_j, xr_j, dt, p)      (nnzA rows, optional)
#   r_b *   :  b_j   − B_nz(x_j, u_j, t_j, xr_j, dt, p)      (nnzB rows, optional)
#   r_g *   :  g_j   − G_nz(x_j, u_j, t_j, xr_j, dt, p)      (nnzG rows, optional)
#   r_c *   :  c_j   − C_fun(x_j, t_j, dt, p)                (nnzC rows, optional)
#   r_h *   :  h_j   − H_fun(x_j, t_j, dt, p)                (nnzH rows, optional)
#   r_ℓ     :  ℓ_j   − ℓ_fun(x_j, u_j, t_j, xr_j, dt, p)     (1 row)
#
# All rows of a node come from ONE call of a compiled residual map (see
# _node_residuals); the Jacobian and the Hessian w.r.t. (x, u) are both sparse
# AD of that call.
#
# With `fun.xref_mean`, every residual is evaluated with xᵣ = x_j (the node's mean
# state): AD then returns the derivatives of the NLP constraints as they are
# (total, through xᵣ), while A_nz itself stays the partial ∂f/∂x at fixed xᵣ.
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# Shared AD backends (same as CT oracle).
# ─────────────────────────────────────────────────────────────────────────────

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

# ─────────────────────────────────────────────────────────────────────────────
# Chunk-based parallelism helpers
# ─────────────────────────────────────────────────────────────────────────────
_per_thread(proto, nc::Int) = nc == 1 ? [proto] : [deepcopy(proto) for _ in 1:nc]

# Partition 1:N into at most `nchunks` contiguous ranges. `enumerate` over the
# result yields chunk ids in 1:nchunks, used to index the pre-allocated replicas.
_chunk_ranges(N::Int, nchunks::Int) = Iterators.partition(1:N, cld(N, nchunks))

# ─────────────────────────────────────────────────────────────────────────────
# Index ranges within a single node's flattened z vector.
# ─────────────────────────────────────────────────────────────────────────────
function _oracle_index_ranges(fun, nx, nu, a, b, g, c, h)
    nnzA = length(fun.i_nnzA)
    nnzB = length(fun.i_nnzB)
    nnzC = length(fun.i_nnzC)
    nnzG = length(fun.i_nnzG)
    nnzH = length(fun.i_nnzH)

    cur = 0
    next_range!(n) = (r = (cur+1):(cur+n); cur += n; r)

    ix  = next_range!(nx)
    iu  = next_range!(nu)
    ixnext = next_range!(nx)   # xnext: predicted next state
    ia  = isnothing(a) ? (1:0) : next_range!(nnzA)
    ib  = isnothing(b) ? (1:0) : next_range!(nnzB)
    ig  = isnothing(g) ? (1:0) : next_range!(nnzG)
    ic  = isnothing(c) ? (1:0) : next_range!(nnzC)
    ih  = isnothing(h) ? (1:0) : next_range!(nnzH)
    iℓ  = next_range!(1)
    n_vars_node = cur

    n_cons_node = nx + (isnothing(a) ? 0 : nnzA) + (isnothing(b) ? 0 : nnzB) + (isnothing(g) ? 0 : nnzG) +
                  (isnothing(c) ? 0 : nnzC) + (isnothing(h) ? 0 : nnzH) + 1

    # Contiguous span of all helper variables [xnext; a; b; g; c; h; ℓ] inside one
    # node block of Z. Its order matches the canonical residual row order of
    # _node_residuals, so eval_f reduces to one vectorised `z[i_helper] .- F`.
    i_helper = first(ixnext):last(iℓ)
    @assert length(i_helper) == n_cons_node "helper-variable span must match the residual count"

    idx = (; ix, iu, iẋ=ixnext, ia, ib, ig, ic, ih, iℓ, i_helper)
    return idx, n_vars_node, n_cons_node
end

# Oracle variables, node by node in the layout of _oracle_index_ranges:
# [x; u; xnext; a?; b?; g?; c?; h?; ℓ] (`nothing` blocks are absent)
_oracle_node_vars(x, u, y, a, b, g, c, h, ℓ) = reduce(vcat,
    [vcat(x[:, k], u[:, k], y[:, k], (M[:, k] for M in (a, b, g, c, h) if M !== nothing)..., ℓ[k])
     for k in axes(x, 2)])

# ─────────────────────────────────────────────────────────────────────────────
# NODE RESIDUALS — single source of truth (DT variant: dt argument)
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
#   • oracle_eval_f!, against z[i_helper].
# The helper-variable ranges must follow the same order (_oracle_index_ranges).
# ─────────────────────────────────────────────────────────────────────────────

# Residual map of the problem kind, from which helper blocks exist (resolved at
# compile time from the argument types).
_node_map(maps, a, b) = a === nothing ? maps.det : b === nothing ? maps.sooc : maps.soffc

function _node_residuals(fun::Funcs, a, b, x_, u_, t_k, xr_k, dt, p)
    fun.xref_mean && (xr_k = x_)   # reference = the mean state itself
    return _node_map(fun.oracle_fun, a, b)(x_, u_, t_k, xr_k, dt, p)
end

# AD targets over the stacked xu vector: the residuals F (Jacobian) and the
# Lagrangian μ'F (Hessian). dt is read from dt_buf[1], so the value used always
# reflects the latest _refresh_concrete!(). The constraint is r = z_helper − F,
# linear in z_helper, so ∂r/∂xu = −∂F/∂xu and ∇²(μ'r) = −∇²(μ'F): negated at fill time.
function _make_node_ad_targets(fun::Funcs, a, b, params_vals, nx, dt_buf)
    residuals_xu_ad = (xu, t_k, xr_k) -> _node_residuals(fun, a, b,
        view(xu, 1:nx), view(xu, nx+1:length(xu)), t_k, xr_k, dt_buf[1], params_vals)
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
# Pattern-based lower-triangular Hessian structure over the SCT-detected
# Hessian buffer. Returns the (i, j) entries (i ≥ j) and, in matching order,
# their positions in H_buf.nzval — valid across all iterations since in-place
# DI.hessian! only updates nzval, never the pattern.
# ─────────────────────────────────────────────────────────────────────────────
function _oracle_hess_structure(H_buf, ncols::Int)
    hess_struct = Tuple{Int,Int}[]
    hess_nzidx  = Int[]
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

# ─────────────────────────────────────────────────────────────────────────────
# FIXED-TIME ENGINE
#
# model[:xnext] must be declared before this is called.
# model[:x] and model[:u] must also exist.
#
# Oracle residuals per node k (block-diagonal across N nodes): the Jacobian rows
# are −∂F/∂xu by AD (residuals_xu_ad) plus +1 on the helper columns. Only the
# SCT-detected pattern is declared (see _oracle_jac_structure /
# _oracle_hess_structure).
#
# Runtime state: _refresh_concrete!() updates params_vals, dt_buf, the time
# grid t_concrete, and the reference matrix xr_concrete (T may be a JuMP
# parameter). It is called at the top of ALL THREE callbacks — the refresh is
# O(npar + N·nx), trivial compared to one derivative sweep, and removes any
# dependence on solver callback ordering.
#
# ─────────────────────────────────────────────────────────────────────────────
function _build_oracle_constraints!(model, fun::Funcs, dt_concrete::Float64,
                                    t_concrete, xr_concrete, params, par_idx, ref,
                                    xnext, a, b, g, c, h, ℓ_cost;
                                    x_ref=nothing, u_ref=nothing)
    x = model[:x]; u = model[:u]
    nx, N = size(x); nu = size(u, 1)

    idx, n_vars_node, n_cons_node = _oracle_index_ranges(fun, nx, nu, a, b, g, c, h)
    (; ix, iu, i_helper) = idx

    xr_cols     = [@view(xr_concrete[:, k]) for k in 1:N]
    params_vals = JuMP.parameter_value.(params)
    dt_buf      = [dt_concrete]
    has_T       = haskey(par_idx, :T)
    T_fixed     = dt_concrete * (N - 1)

    function _refresh_concrete!()
        map!(JuMP.parameter_value, params_vals, params)
        T_val     = has_T ? params_vals[par_idx[:T]] : T_fixed
        dt_buf[1] = T_val / (N - 1)
        for j in 1:N
            t_concrete[j]      = (j-1) * dt_buf[1]
            xr_concrete[:, j] .= ref(t_concrete[j], T_val)
        end
    end

    nxu = nx + nu

    residuals_xu_ad, lagrangian_xu = _make_node_ad_targets(fun, a, b, params_vals, nx, dt_buf)

    # ── AD preparation at a nondegenerate reference point ───────────────────
    x_ref  = something(x_ref, Vector{Float64}(xr_cols[1]))
    u_ref  = something(u_ref, zeros(nu))
    xu_ref = vcat(Float64.(x_ref), Float64.(u_ref))

    t_ref = t_concrete[1]; xr_ref = xr_cols[1]; mu_nom = zeros(n_cons_node)

    jac_prep, backend_jac   = _oracle_prepare(DI.prepare_jacobian, residuals_xu_ad, copy(xu_ref),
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
    nnz_ad     = length(J_ad_buf.nzval)
    n_jac_node = length(jac_struct_node)   # = nnz_ad + n_cons_node

    hess_struct_node, hess_nzidx = _oracle_hess_structure(H_sp_buf, nxu)
    n_hess_node = length(hess_struct_node)

    n_vars_total = N * n_vars_node
    n_cons_total = N * n_cons_node

    jac_struct_big  = Tuple{Int,Int}[
        (r + (k-1)*n_cons_node, c_ + (k-1)*n_vars_node)
        for k in 1:N for (r, c_) in jac_struct_node
    ]
    hess_struct_big = Tuple{Int,Int}[
        (i + (k-1)*n_vars_node, j + (k-1)*n_vars_node)
        for k in 1:N for (i, j) in hess_struct_node
    ]

    # Per-chunk scratch: nodes are independent so eval_f/jac/hess run in parallel.
    # Each spawned task owns one chunk (cid) and mutates only replica[cid], so no
    # two tasks ever touch the same DI prep / output buffer. params_vals / dt_buf /
    # t_concrete / xr_cols are refreshed single-threaded before each parallel region.
    nchunks    = min(Threads.nthreads(), N)
    jac_preps  = _per_thread(jac_prep,  nchunks)
    hess_preps = _per_thread(hess_prep, nchunks)
    J_ad_bufs  = _per_thread(J_ad_buf,  nchunks)
    H_sp_bufs  = _per_thread(H_sp_buf,  nchunks)
    xu_bufs    = [zeros(nxu) for _ in 1:nchunks]

    function oracle_eval_f!(ret, Z)
        _refresh_concrete!()
        dt = dt_buf[1]
        @sync for krange in _chunk_ranges(N, nchunks)
            Threads.@spawn for k in krange
                z_k = @view Z[(k-1)*n_vars_node+1 : k*n_vars_node]
                x_k = @view z_k[ix]; u_k = @view z_k[iu]
                F = _node_residuals(fun, a, b, x_k, u_k, t_concrete[k], xr_cols[k], dt, params_vals)
                ro = (k-1)*n_cons_node
                @views ret[ro+1 : ro+n_cons_node] .= z_k[i_helper] .- F
            end
        end
        return nothing
    end

    # Every declared entry is written on every call (the declared structure is
    # exactly the set of computed entries), so no fill!(J_flat, 0) is needed.
    function oracle_eval_jac!(J_flat, Z)
        _refresh_concrete!()   # residuals_xu_ad reads dt_buf[1] internally
        @sync for (cid, krange) in enumerate(_chunk_ranges(N, nchunks))
            Threads.@spawn for k in krange
                jac_prep_t = jac_preps[cid]; J_ad_buf_t = J_ad_bufs[cid]; xu_buf_t = xu_bufs[cid]

                z_k = @view Z[(k-1)*n_vars_node+1 : k*n_vars_node]
                @views xu_buf_t[1:nx] .= z_k[ix]
                @views xu_buf_t[nx+1:nxu] .= z_k[iu]
                off = (k-1) * n_jac_node

                DI.jacobian!(residuals_xu_ad, J_ad_buf_t, jac_prep_t, backend_jac, xu_buf_t,
                             DI.Constant(t_concrete[k]), DI.Constant(xr_cols[k]))
                @views J_flat[off+1 : off+nnz_ad] .= .-J_ad_buf_t.nzval
                @views J_flat[off+nnz_ad+1 : off+n_jac_node] .= 1.0
            end
        end
        return nothing
    end

    function oracle_eval_hess!(H_flat, Z, mu)
        _refresh_concrete!()   # lagrangian_xu reads dt_buf[1] internally
        @sync for (cid, krange) in enumerate(_chunk_ranges(N, nchunks))
            Threads.@spawn for k in krange
                hess_prep_t = hess_preps[cid]; H_sp_buf_t = H_sp_bufs[cid]; xu_buf_t = xu_bufs[cid]

                z_k  = @view Z[(k-1)*n_vars_node+1 : k*n_vars_node]
                mu_k = @view mu[(k-1)*n_cons_node+1 : k*n_cons_node]
                @views xu_buf_t[1:nx] .= z_k[ix]
                @views xu_buf_t[nx+1:nxu] .= z_k[iu]
                DI.hessian!(lagrangian_xu, H_sp_buf_t, hess_prep_t, backend_hess, xu_buf_t,
                            DI.Constant(t_concrete[k]), DI.Constant(xr_cols[k]), DI.Constant(mu_k))
                base = (k-1) * n_hess_node
                nzv  = H_sp_buf_t.nzval
                for cnt in 1:n_hess_node
                    H_flat[base + cnt] = -nzv[hess_nzidx[cnt]]
                end
            end
        end
        return nothing
    end

    oracle = MOI.VectorNonlinearOracle(;
        dimension = n_vars_total, l = zeros(n_cons_total), u = zeros(n_cons_total),
        eval_f = oracle_eval_f!, jacobian_structure = jac_struct_big, eval_jacobian = oracle_eval_jac!,
        hessian_lagrangian_structure = hess_struct_big, eval_hessian_lagrangian = oracle_eval_hess!
    )

    # NOTE: the oracle runs for all N nodes including k=N (the terminal step).
    # xnext[:,N] and ℓ_cost[N] are constrained but never used (no x[:,N+1]
    # exists and the objective sums ℓ_cost[1:N-1] only). This is harmless
    # but adds nx+1 unnecessary variables and equality constraints.
    JuMP.@constraint(model, _oracle_node_vars(x, u, xnext, a, b, g, c, h, ℓ_cost) in oracle)
    return nothing
end

# ─────────────────────────────────────────────────────────────────────────────
# TERMINAL COST PHI ORACLE (fixed-time only)
# Uses dense AutoForwardDiff (no AutoSparse): phi is a single constraint with
# a 1-row Jacobian, so column compression provides no benefit. hess_struct
# covers the full lower triangle — required here because, without an SCT
# global detector, a point-evaluated pattern could miss entries that are zero
# only at the reference point (unlike the node oracle above, whose declared
# pattern comes from value-agnostic tracing).
#
# _refresh_phi!() (params, terminal time, terminal reference — T may be a JuMP
# parameter) is called in all three callbacks; the AD reference point defaults
# to the terminal reference state rather than zero (pass x_ref to override).
# ─────────────────────────────────────────────────────────────────────────────
function _build_phi_oracle_constraint!(model, fun::Funcs, t_N, xr_N, params, par_idx, ref, ϕ_cost;
                                       x_ref=nothing)
    x = model[:x]; nx = size(x, 1)
    iϕ = nx + 1

    params_vals = JuMP.parameter_value.(params)
    t_N_buf     = [t_N]
    xr_N_buf    = copy(xr_N)
    has_T       = haskey(par_idx, :T)
    T_fixed     = t_N

    function _refresh_phi!()
        map!(JuMP.parameter_value, params_vals, params)
        T_val      = has_T ? params_vals[par_idx[:T]] : T_fixed
        t_N_buf[1] = T_val
        xr_N_buf  .= ref(T_val, T_val)
    end

    # xref_mean: the terminal reference is the terminal mean state itself
    xrϕ(x_, xr) = fun.xref_mean ? x_ : xr
    residuals_xϕ(xϕ, t_k, xr_k) = [fun.ϕ_fun(@view(xϕ[1:nx]), t_k, xrϕ(@view(xϕ[1:nx]), xr_k), params_vals)]
    lagrangian_xϕ(xϕ, t_k, xr_k, mu_k) = dot(mu_k, residuals_xϕ(xϕ, t_k, xr_k))

    backend = DI.AutoForwardDiff()
    x_refϕ  = something(x_ref, Vector{Float64}(xr_N))
    xϕ_ref  = vcat(Float64.(x_refϕ), 0.0)
    jac_prep  = DI.prepare_jacobian(residuals_xϕ, backend, copy(xϕ_ref),
                                     DI.Constant(t_N), DI.Constant(xr_N))
    hess_prep = DI.prepare_hessian(lagrangian_xϕ, backend, copy(xϕ_ref),
                                    DI.Constant(t_N), DI.Constant(xr_N), DI.Constant([1.0]);
                                    strict=Val(false))

    jac_struct  = Tuple{Int,Int}[(1, col) for col in 1:nx]; push!(jac_struct, (1, iϕ))
    hess_struct = Tuple{Int,Int}[(i, j) for j in 1:nx for i in j:nx]
    hess_i_vec  = [i for (i, _) in hess_struct]
    hess_j_vec  = [j for (_, j) in hess_struct]

    xϕ_buf   = zeros(nx + 1)
    J_ad_buf = DI.jacobian(residuals_xϕ, jac_prep, backend, copy(xϕ_ref),
                            DI.Constant(t_N), DI.Constant(xr_N))
    H_buf    = DI.hessian(lagrangian_xϕ, hess_prep, backend, copy(xϕ_ref),
                           DI.Constant(t_N), DI.Constant(xr_N), DI.Constant([1.0]))

    eval_f!(ret, Z) = begin
        _refresh_phi!()
        ret[1] = Z[iϕ] - fun.ϕ_fun(@view(Z[1:nx]), t_N_buf[1], xrϕ(@view(Z[1:nx]), xr_N_buf), params_vals)
    end

    eval_jac!(J_flat, Z) = begin
        _refresh_phi!()
        xϕ_buf .= Z
        DI.jacobian!(residuals_xϕ, J_ad_buf, jac_prep, backend, xϕ_buf,
                     DI.Constant(t_N_buf[1]), DI.Constant(xr_N_buf))
        for cnt in 1:nx; J_flat[cnt] = -J_ad_buf[1, cnt]; end
        J_flat[nx+1] = 1.0
    end

    eval_hess!(H_flat, Z, mu_k) = begin
        _refresh_phi!()
        xϕ_buf .= Z
        DI.hessian!(lagrangian_xϕ, H_buf, hess_prep, backend, xϕ_buf,
                    DI.Constant(t_N_buf[1]), DI.Constant(xr_N_buf), DI.Constant(mu_k))
        for cnt in eachindex(hess_i_vec); H_flat[cnt] = -H_buf[hess_i_vec[cnt], hess_j_vec[cnt]]; end
    end

    Z_vars = vcat(x[:, end], ϕ_cost)
    oracle = MOI.VectorNonlinearOracle(;
        dimension = length(Z_vars), l = [0.0], u = [0.0], eval_f = eval_f!,
        jacobian_structure = jac_struct, eval_jacobian = eval_jac!,
        hessian_lagrangian_structure = hess_struct, eval_hessian_lagrangian = eval_hess!
    )
    JuMP.@constraint(model, Z_vars in oracle)
    return nothing
end