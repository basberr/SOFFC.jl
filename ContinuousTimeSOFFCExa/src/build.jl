# =============================================================================
# build.jl --- the symbolic trace: lifting, the node-local flow, and the tail
# =============================================================================

"""
Error unless the mass matrix is symbolically symmetric (it is symmetric positive
definite by definition).  Structural test first; `simplify` only for a pair
written two different ways.
"""
function _check_symmetric(M, nx::Int)
    M === nothing && return nothing
    for i in 1:nx, j in i+1:nx
        d = M[i, j] - M[j, i]
        _symzero(d) || _symzero(Symbolics.simplify(d)) || error(
            "the mass matrix must be symmetric positive definite, but M[$i,$j] = " *
            "$(M[i, j]) and M[$j,$i] = $(M[j, i]) differ.")
    end
    nothing
end

"""
    _prescale_free_rows!(Msym, fr, G_rhs, xv, uv, nx) -> Int

Divide through the rows of `M xdot = f_rhs` (and of `G_rhs`) whose only entry is
a diagonal that does not depend on the state, so they become identity rows and
are never lifted.  Exact, and it keeps `M` symmetric.  Returns how many.
"""
function _prescale_free_rows!(Msym, fr, G_rhs, xv, uv, nx::Int)
    Msym === nothing && return 0
    vars = Set(Symbolics.value.(vcat(xv, uv)))
    n = 0
    for i in 1:nx
        d = Msym[i, i]
        _symzero(d) && continue                     # singular row
        _symzero(d - 1) && continue                 # already e_i'
        all(_symzero(Msym[i, j]) for j in 1:nx if j != i) || continue
        _depends_on([d], vars) && continue          # state-dependent: lifted
        Msym[i, :] = Msym[i, :] ./ d
        fr[i] = fr[i] / d
        size(G_rhs, 2) > 0 && (G_rhs[i, :] = G_rhs[i, :] ./ d)
        n += 1
    end
    n
end

"Rows of `M` that still need a solve after prescaling: the only ones lifted."
function _lift_rows(Msym, nx::Int)
    Msym === nothing && return Int[]
    [i for i in 1:nx if any(!_symzero(Msym[i, j] - (i == j ? 1 : 0)) for j in 1:nx)]
end

"""
    _inverse_rows(Z, X) -> Vector{Num}

Defining rows of a lifted symmetric inverse `X = Z^-1`, with `X` carried as its
vech: `vech(Z X + X Z - 2I) = 0`, n(n+1)/2 rows for n(n+1)/2 unknowns.  For a
symmetric positive definite `Z` this Lyapunov equation has the unique solution
`Z^-1` (no two eigenvalues of `Z` sum to zero), so it is exact.  `Z X = I` would
be n^2 rows for the same unknowns: consistent but redundant.
"""
function _inverse_rows(Z, X)
    n = size(Z, 1)
    Num.(pack_vech(Z * X + X * Z - 2 * Matrix{Num}(I, n, n)))
end

"""
    _sandwich(M, X) -> Matrix{Num}

`M X M'` for a symbolic `M` (n x k) with structurally zero rows, which are skipped:
the noise Jacobians of `noise_order = 1` are mostly zero (a control-dependent noise
typically reads u in one entry per column of G).
"""
function _sandwich(M, X)
    n = size(M, 1)
    out = zeros(Num, n, n)
    rows = [i for i in 1:n if any(!_symzero(M[i, j]) for j in 1:size(M, 2))]
    isempty(rows) && return out
    Mr = M[rows, :]
    Z = Mr * X * transpose(Mr)
    for (a, i) in enumerate(rows), (b, j) in enumerate(rows)
        out[i, j] = Z[a, b]
    end
    out
end

"""
    _noise_jacobians(Gm, xv, uv) -> (Jx, Ju)

Per column k of a noise map, `d G[:, k] / dx` and (when `uv` is not empty)
`d G[:, k] / du`, for the first-order moments of `noise_order = 1`.
"""
_noise_jacobians(Gm, xv, uv) =
    ([Symbolics.jacobian(Gm[:, k], xv) for k in 1:size(Gm, 2)],
     [isempty(uv) ? zeros(Num, size(Gm, 1), 0) : Symbolics.jacobian(Gm[:, k], uv) for k in 1:size(Gm, 2)])

function _select(I, J, V, pred)
    k = [i for i in eachindex(V) if pred(i)]
    (Int32.(I[k]), Int32.(J[k]), V[k])
end

# Lower-triangular structural nonzeros of a sparse symbolic Hessian.
function _lower_nz(H)
    hI, hJ, hV = findnz(H)
    _select(hI, hJ, hV, i -> hI[i] >= hJ[i] && !_symzero(hV[i]))
end

"""
    _rowwise_hessian(rows, w, lam) -> (I, J, V)

`_lower_nz(Symbolics.sparsehessian(dot(lam, rows), w))`, one row at a time.
Symbolics differentiates the whole sum `lam' * rows` once per unknown, which costs
(unknowns) x (size of the sum).  A row involves only a few dozen unknowns, so the
sum of `lam[r]` times each row's own small Hessian costs, over the rows, (unknowns
of the row) x (size of the row).  Same entries, same column-major order, identical to
rounding, and much faster for large nx.
"""
function _rowwise_hessian(rows, w, lam)
    col = Dict(Symbolics.value(v) => k for (k, v) in enumerate(w))
    acc = Dict{Tuple{Int,Int},Num}()
    for (r, f) in enumerate(rows)
        vs = Int[col[v] for v in Symbolics.get_variables(f) if haskey(col, v)]
        isempty(vs) && continue
        sort!(unique!(vs))
        hI, hJ, hV = findnz(Symbolics.sparsehessian(f, w[vs]))
        for k in eachindex(hV)
            (hI[k] >= hJ[k] && !_symzero(hV[k])) || continue
            key = (vs[hI[k]], vs[hJ[k]])
            acc[key] = get(acc, key, zero(Num)) + lam[r] * hV[k]
        end
    end
    ks = [k for k in sort!(collect(keys(acc)); by=k -> (k[2], k[1])) if !_symzero(acc[k])]
    (Int32[k[1] for k in ks], Int32[k[2] for k in ks], Num[acc[k] for k in ks])
end

_vars(name, n) = n == 0 ? Num[] : Symbolics.variables(name, 1:n)

"""
    build_node_code(prob; verbose=false, codegen=:rgf, use_cache=true, cache_dir) -> NodeCode

Trace the node-local flow constraints and the objective, and emit their kernels.

The descriptor equations are linear in the lifted variables at fixed state,
control, time and parameters. Lifting avoids a symbolic solve with the mass
matrix.
"""
function build_node_code(prob::AbstractOptimalControlProblem;
    verbose::Bool=false, codegen::Symbol=:rgf,
    eltype::Type{<:AbstractFloat}=Float64,
    use_cache::Bool=true, cache_dir::String=DEFAULT_CACHE_DIR)

    # Every NodeCode carries its provenance, including code traced without a cache.
    trace_key = compute_trace_key(prob)
    key = use_cache ? compute_cache_key(prob, trace_key) : nothing
    if use_cache
        hit = get(_SESSION_CODE, (key, codegen, eltype), nothing)
        if hit !== nothing
            verbose && (println("  [session hit] reusing compiled node code for ",
                prob.data.problem_name, " :", kind_of(prob),
                " (codegen = :", codegen, ", eltype = ", eltype, ")");
                flush(stdout))
            return hit
        end
        cached_ast = load_cached_node_ast(prob; cache_dir=cache_dir, verbose=verbose, key=key)
        cached_ast !== nothing &&
            return _SESSION_CODE[(key, codegen, eltype)] = materialize_node_code(
                cached_ast, key.trace; codegen=codegen, eltype=eltype)
    end

    d = prob.data
    nx, nu, ny = d.nx, d.nu, d.ny
    np = _np(nx)
    hasP, hasW = _hasP(prob), _hasW(prob)
    say(s) = verbose && (println(s); flush(stdout))

    xv = Symbolics.variables(:x, 1:nx)
    uv = Symbolics.variables(:u, 1:nu)
    Pv = Symbolics.variables(:P, 1:np)
    Sv = Symbolics.variables(:S, 1:np)
    dtau_sym = Symbolics.variable(:dtau)
    # Time is normalised, t = tf*tau: with a fixed horizon `tf` is folded into the
    # step the kernel is handed, with a free one it is a node variable.
    freeT = _free_time(d)
    tfv = freeT ? Symbolics.variables(:tf, 1:1) : Num[]
    ntf = freeT ? 1 : 0
    dt = freeT ? dtau_sym * tfv[1] : dtau_sym
    # Kernel parameter vector: [ dtau | tau | p... | sP... | sS... ].  `tau` is
    # the node's own time, filled per lane by `_at`.  The scales go last so user
    # parameters keep their slots.
    npar = _npar(d)
    pv = npar == 0 ? Num[] : Symbolics.variables(:par, 1:npar)
    tau_sym = Symbolics.variable(:tnode)
    tphys = freeT ? tau_sym * tfv[1] : tau_sym
    psym = _with_tf(d, npar == 0 ? nothing : NamedTuple{keys(d.params)}(Tuple(pv)),
        freeT ? tfv[1] : nothing)
    # Scaling: the NLP carries P~ = P ./ sP and S~ = S ./ sS.  Everything below is
    # written in the physical Pp/Sp; the P, S and tail rows are divided by the
    # scale so they are in scaled units too.
    spv = hasP ? Symbolics.variables(:scP, 1:np) : Num[]
    ssv = hasW ? Symbolics.variables(:scS, 1:np) : Num[]
    allpar = vcat([dtau_sym, tau_sym], pv, spv, ssv)
    Pp = hasP ? spv .* Pv : Pv
    Sp = hasW ? ssv .* Sv : Sv

    t0 = time()
    fr = collect(_u2(prob, prob.f_rhs, xv, uv, tphys, psym))
    length(fr) == nx || error("f_rhs returned $(length(fr)) rows, expected nx = $nx")
    Msym = prob.mass_matrix === nothing ? nothing : collect(_u1(prob, prob.mass_matrix, xv, tphys, psym))
    _check_symmetric(Msym, nx)
    # `Num` even when the user returns plain numbers: prescaling may write
    # symbolic entries into it.
    G_rhs = hasP ? Num.(collect(_u2(prob, prob.G_rhs, xv, uv, tphys, psym))) :
            Matrix{Num}(undef, nx, 0)
    _prescale_free_rows!(Msym, fr, G_rhs, xv, uv, nx)
    lift = _lift_rows(Msym, nx)
    nlift = length(lift)
    # The descriptor drift needs xdot even without moment equations.
    nxd = nlift == 0 ? 0 : nx
    xdv = _vars(:xdot, nxd)

    # Only the moment rows consume the linearisation. In a deterministic
    # model, forming these rows would also differentiate f_x twice in the Hessian.
    if hasP
        massrows = Set(lift)

        Jr = Symbolics.sparsejacobian(fr, xv)
        Ju = Symbolics.sparsejacobian(fr, uv)

        # Symmetry decouples the mass rows from identity rows. Lift only columns
        # whose defining right-hand side can be nonzero on the mass rows.
        dMcols = Msym === nothing ? Int[] :
                 _pat_cols_sp(Symbolics.sparsejacobian(vec(Msym), xv), Set(1:nx*nx))
        colsA = nlift == 0 ? Int[] : sort!(union(_pat_cols_sp(Jr, massrows), dMcols))
        colsB = nlift == 0 ? Int[] : _pat_cols_sp(Ju, massrows)
        colsG = nlift == 0 ? Int[] : _pat_cols_dn(G_rhs, massrows)

        na, nb, ng = nlift * length(colsA), nlift * length(colsB), nlift * length(colsG)
        av, bv, gv = _vars(:a, na), _vars(:b, nb), _vars(:gl, ng)

        # Lifted rows get variables on their active columns; identity rows keep the
        # explicit derivative.
        pos = Dict(r => k for (k, r) in enumerate(lift))
        function _fill(Full, src, cols, vars)
            for i in 1:nx
                if haskey(pos, i)
                    k = pos[i]
                    Full[i, :] .= Num(0)
                    for (m, j) in enumerate(cols)
                        Full[i, j] = vars[(k-1)*length(cols)+m]
                    end
                else
                    Full[i, :] = Num.(src[i, :])
                end
            end
            Full
        end
        Afull = _fill(Matrix{Num}(undef, nx, nx), Jr, colsA, av)
        Bfull = _fill(Matrix{Num}(undef, nx, nu), Ju, colsB, bv)
        Gfull = _fill(Matrix{Num}(undef, nx, d.nw), G_rhs, colsG, gv)
    else
        colsA, colsB, colsG = Int[], Int[], Int[]
        na = nb = ng = 0
        av, bv, gv = Num[], Num[], Num[]
    end

    nc, nwv2, nr2 = 0, 0, 0
    icC = Tuple{Int,Int}[]
    cvv, wvv, rvv = Num[], Num[], Num[]
    flow = Vector{Num}()       # defining rows of the lifted variables
    # Collocation rows, traced on their own node; the neighbour enters through a
    # constant -1 added by the oracle.
    flowPS = Vector{Num}()
    append!(flowPS, Num.(xv .- dt .* (nxd > 0 ? xdv : fr)))
    if nlift > 0
        append!(flow, Num.(Msym * xdv .- fr))
    end
    if hasP && nlift > 0
        # T[:, j] = (dM/dx_j) xdot, i.e. the Jacobian of M xdot in x (xdot independent).
        T = Matrix(Symbolics.sparsejacobian(Msym * xdv, xv))
        RA = (Msym * Afull .- (Matrix(Jr) .- T))[lift, colsA]
        RB = (Msym * Bfull .- Matrix(Ju))[lift, colsB]
        append!(flow, Num.(vec(permutedims(RA))))
        append!(flow, Num.(vec(permutedims(RB))))
        ng > 0 && append!(flow, Num.(vec(permutedims((Msym * Gfull .- G_rhs)[lift, colsG]))))
    end
    # noise_order = 1 with a mass matrix: the noise Jacobians of G = M^-1 G_rhs, lifted
    # like A and B on the mass rows, M dG_k/dx_j = dG_rhs_k/dx_j - (dM/dx_j) G_k and
    # M dG_k/du_j = dG_rhs_k/du_j; the identity rows keep the explicit derivative.
    jgcols = Tuple{Int,Int}[]
    jgv = Num[]
    JGx = JGu = nothing
    if _noise1(prob) && hasP && nlift > 0
        dM = [Num.(Symbolics.derivative.(Msym, xv[j])) for j in 1:nx]
        JGx = [Matrix{Num}(undef, nx, nx) for _ in 1:d.nw]
        JGu = [Matrix{Num}(undef, nx, nu) for _ in 1:d.nw]
        jrows = Num[]
        for k in 1:d.nw
            Dx = Num.(Symbolics.jacobian(G_rhs[:, k], xv))
            Du = Num.(Symbolics.jacobian(G_rhs[:, k], uv))
            Gk = Gfull[:, k]
            Tk = [dM[j] * Gk for j in 1:nx]
            for (J, Dr, nv, isx) in ((JGx[k], Dx, nx, true), (JGu[k], Du, nu, false))
                for j in 1:nv
                    rhs = isx ? Dr[:, j] .- Tk[j] : Dr[:, j]
                    J[:, j] = rhs                    # identity rows: explicit
                    any(!_symzero(rhs[i]) for i in lift) || (J[lift, j] .= Num(0); continue)
                    vs = Symbolics.variables(Symbol(:jg, length(jgcols) + 1), 1:nlift)
                    push!(jgcols, (k, isx ? j : nx + j)); append!(jgv, vs)
                    J[lift, j] = vs
                    append!(jrows, Num.((Msym * J[:, j] .- rhs)[lift]))
                end
            end
        end
        append!(flow, jrows)
    end
    njg = length(jgv)
    t_def = time() - t0
    say("  defining constraints    $(round(t_def, digits=2)) s   (lifted rows: $nlift)")

    t0 = time()
    # The terminal weight: a constant, or `nothing` when S_N must be a variable.
    qc = hasW ? _qf_const(prob) : nothing
    covariance = _covariance(prob)
    noise1 = _noise1(prob)
    gain = covariance ? _vars(:gain, nu * nx) : Num[]
    tail = hasW && !covariance && qc === nothing
    tr_expr = nothing
    trQP_expr = nothing
    trQfP_expr = nothing
    QRsym = hasP ? _auto_QR(prob, xv, uv, tphys, psym) : (nothing, nothing)
    # The cross weight N = 1/2 d2l/dxdu: only feedback sees it (the error e and the
    # estimate's deviation are uncorrelated, so E[e'N du] = 0), hence only SOFFC.
    Nsym = _cross_terms(prob) ? _auto_N(prob, xv, uv, tphys, psym) : nothing
    cross = Nsym !== nothing && _has_cross(Nsym)
    if hasP
        GGt = Gfull * transpose(Gfull)
        Pm = unpack_P(Pp, nx)
        # Expected cost to second order: tr(Q P) and tr(Qpsi P_N), with the same
        # Q and Qpsi the Riccati uses.
        trQP_expr = _tr_weighted(QRsym[1], Pp, nx)
        trQfP_expr = _tr_weighted(_qf_sym(prob, xv, tphys, psym), Pp, nx)
        if hasW
            Cm = Matrix(Symbolics.sparsejacobian(collect(_u1(prob, prob.g, xv, tphys, psym)), xv))
            Hm = prob.H === nothing ? Matrix{Num}(I, ny, ny) :
                 collect(_u1(prob, prob.H, xv, tphys, psym))
            if covariance
                Σ = unpack_P(Sp, nx)
                L = reshape(gain, nu, nx) ./ _gain_column_scales(ssv, nx)
            end
            # The sensor noise covariance: H H' along the mean, or with noise_order = 1
            # E[H H'] = H H' + sum_k dH_k/dx (P + Σ) dH_k/dx' (H_k the k-th column; the
            # state deviation from the mean has covariance P + Σ).  The filter gain stays
            # K = P C' W with W = E[H H']^-1, which keeps the error orthogonal to the
            # estimate, so the state covariance is still P + Σ.
            HHt = Hm * transpose(Hm)
            if noise1
                JHx, _ = _noise_jacobians(Hm, xv, Num[])
                for Jk in JHx
                    HHt = HHt + _sandwich(Jk, Pm + Σ)
                end
            end
            # State-dependent observation terms get defining rows. The
            # state-independent inverse is computed during tracing.
            xset = Set(Symbolics.value.(xv))
            if _depends_on(Cm, xset)
                icC = [(i, j) for i in 1:ny, j in 1:nx if !_symzero(Cm[i, j])]
                nc = length(icC)
                cvv = _vars(:cl, nc)
                Cuse = zeros(Num, ny, nx)
                for (k, (i, j)) in enumerate(icC)
                    Cuse[i, j] = cvv[k]
                end
                append!(flow, Num.([cvv[k] - Cm[icC[k][1], icC[k][2]] for k in 1:nc]))
            else
                Cuse = Cm
            end
            if _depends_on(Hm, xset)
                nwv2 = _np(ny)
                wvv = Symbolics.variables(:wl, 1:nwv2)
                Wuse = unpack_P(wvv, ny)
                append!(flow, _inverse_rows(HHt, Wuse))
            else
                _check_posdef_or_warn(HHt, "H*H'")
                Wuse = _inv_const(HHt)
            end
            CWC = transpose(Cuse) * Wuse * Cuse

            if covariance
                F = Afull + Bfull * L
                flowΣ = F * Σ + Σ * transpose(F) + Pm * CWC * Pm
                # the deviation's cost: dx'Q dx + 2 dx'N du + du'R du with du = L dx^
                QL = QRsym[1] + transpose(L) * QRsym[2] * L
                cross && (QL = QL + Nsym * L + transpose(Nsym * L))
                tr_expr = _tr_weighted(QL, Sp, nx)
                trQfP_expr += _tr_weighted(_qf_sym(prob, xv, tphys, psym), Sp, nx)
            else
                # The discrete adjoint pairs P at the right endpoint with S at the left.
                Y = Cuse * Pm * unpack_P(Sp, nx) * Pm * transpose(Cuse)
                tr_expr = sum(Wuse[i, j] * Y[j, i] for i in 1:ny, j in 1:ny)
            end
            if noise1
                # E[G G'] to first order: G_k(x, u) ~ G_k + dG_k/dx δx + dG_k/du L δx^, with
                # δx = e + δx^ (e the filter error, covariance P; δx^ the estimate's
                # deviation, covariance Σ; uncorrelated): sum_k Gx_k P Gx_k' +
                # (Gx_k + Gu_k L) Σ (Gx_k + Gu_k L)'.  Only the error's rows (P) see it: the
                # estimate is driven by the innovations, not by the process noise.
                JGx === nothing && ((JGx, JGu) = _noise_jacobians(Gfull, xv, uv))
                for k in eachindex(JGx)
                    GGt = GGt + _sandwich(JGx[k], Pm) + _sandwich(JGx[k] + JGu[k] * L, Σ)
                end
            end
            flowP = Afull * Pm + Pm * transpose(Afull) - Pm * CWC * Pm + GGt
        else
            flowP = Afull * Pm + Pm * transpose(Afull) + GGt
        end
        append!(flowPS, Num.(pack_vech(Pm .- dt .* flowP) ./ spv))
    end
    if covariance
        append!(flowPS, Num.(pack_vech(Σ .- dt .* flowΣ) ./ ssv))
    elseif hasW
        Qm, Rm = QRsym
        # Lift R^-1 only when R depends on (x, u); a constant R is inverted here.
        if _depends_on(Rm, Set(Symbolics.value.(vcat(xv, uv))))
            nr2 = _np(nu)
            rvv = Symbolics.variables(:rl, 1:nr2)
            Ruse = unpack_P(rvv, nu)
            append!(flow, _inverse_rows(Rm, Ruse))
        else
            _check_posdef_or_warn(Rm, "R")
            Ruse = _inv_const(Rm)
        end
        # Backward Riccati, S stored positive: -Sdot = A'S + S A - (S B + N) R^-1 (B'S + N') + Q,
        # the gain L = -R^-1 (B'S + N').  (Without N, the expressions keep their original creation order:
        # the generated code's CSE order, hence its rounding, follows it.)
        if cross
            Sm = unpack_P(Sp, nx)
            SBN = Sm * Bfull + Nsym
            flowS = -(transpose(Afull) * Sm + Sm * Afull - SBN * Ruse * transpose(SBN) + Qm)
        else
            BRB = Bfull * Ruse * transpose(Bfull)
            Sm = unpack_P(Sp, nx)
            flowS = -(transpose(Afull) * Sm + Sm * Afull - Sm * BRB * Sm + Qm)
        end
        append!(flowPS, Num.(pack_vech(Sm .+ dt .* flowS) ./ ssv))
    end
    # The horizon, carried per node and tied by tf_t - tf_{t-1} = 0.
    ntf > 0 && append!(flowPS, [tfv[1]])
    t_mom = time() - t0
    say("  second-moment flows     $(round(t_mom, digits=2)) s")

    ox = 0
    oP = nx
    oS = nx + (hasP ? np : 0)
    ou = oS + (hasW ? np : 0)
    oxd = ou + nu + length(gain)
    oa = oxd + nxd
    ob = oa + na
    og = ob + nb
    ojg = og + ng
    oc = ojg + njg
    ow = oc + nc
    oR = ow + nwv2
    otf = oR + nr2
    nnode = otf + ntf

    w = vcat(xv, hasP ? Pv : Num[], hasW ? Sv : Num[], uv, gain, xdv, av, bv, gv, jgv, cvv, wvv, rvv, tfv)
    @assert length(w) == nnode

    # The tail: s_N = vech(Qf(x_N)) ./ sS, traced over [node block | s_N].
    t0 = time()
    tail_ast = nothing
    SNv = tail ? Symbolics.variables(:SN, 1:np) : Num[]
    wt = vcat(w, SNv)
    if tail
        tailrows = Num.(SNv .- pack_vech(_qf_sym(prob, xv, tphys, psym)) ./ ssv)
        lamt = Symbolics.variables(:lamt, 1:np)
        tI, tJ, tV = findnz(Symbolics.sparsejacobian(tailrows, wt))
        tjr, tjc, tjexpr = _select(tI, tJ, tV, i -> !_symzero(tV[i]))
        thr, thc, thexpr = _lower_nz(Symbolics.sparsehessian(dot(lamt, tailrows), wt))
        tail_ast = TailAST(np, np, nnode,
            _emit_expr(:iip, tailrows, wt, allpar), _emit_expr(:iip, tjexpr, wt, allpar),
            _emit_expr(:iip, thexpr, wt, lamt, allpar), tjr, tjc, thr, thc)
        say("  tail (S_N variable)     $(round(time() - t0, digits=2)) s   " *
            "nnzJ = $(length(tjr))  nnzH = $(length(thr))")
    end

    flow = vcat(flowPS, flow)   # collocation rows first, then the definitions
    nPS = length(flowPS)
    nflow = length(flow)
    lam = Symbolics.variables(:lam, 1:nflow)

    t0 = time()
    jI, jJ, jV = findnz(Symbolics.sparsejacobian(flow, w))
    jrow, jcol, jexpr = _select(jI, jJ, jV, i -> !_symzero(jV[i]))
    t_jac = time() - t0
    say("  sparsejacobian          $(round(t_jac, digits=2)) s   nnz = $(length(jrow))")

    t0 = time()
    hrow, hcol, hexpr = _rowwise_hessian(flow, w, lam)
    t_hess = time() - t0
    say("  sparsehessian           $(round(t_hess, digits=2)) s   nnz = $(length(hrow)) (lower)")

    t0 = time()
    res_expr = _emit_expr(:iip, flow, w, allpar)
    jac_expr = _emit_expr(:iip, jexpr, w, allpar)
    hes_expr = _emit_expr(:iip, hexpr, w, lam, allpar)

    # The objective, over ONE block.  Stage b carries dt * (l + tr(Q P) +
    # tr(K C P S)) at node b+1; stage M adds phi + tr(Qpsi P_N).  `l_mean` and
    # `phi_mean` enter the cost along the mean only: here, and not in Q, R, Qpsi.
    l_user = _u2(prob, prob.l, xv, uv, tphys, psym)
    prob.l_mean === nothing || (l_user += _u2(prob, prob.l_mean, xv, uv, tphys, psym))
    l_node = dt * (l_user + (hasP ? trQP_expr : 0) + (hasW ? tr_expr : 0))
    t1 = time()
    l_hrow, l_hcol, l_hexpr = _lower_nz(Symbolics.sparsehessian(l_node, w))
    t_objh = time() - t1
    l_val_expr = _emit_expr(:scalar, l_node, w, allpar)
    l_grad_expr = _emit_expr(:iip, Symbolics.gradient(l_node, w), w, allpar)
    l_hexpr = _emit_expr(:iip, l_hexpr, w, allpar)

    phi_user = _u1(prob, prob.phi, xv, tphys, psym)
    prob.phi_mean === nothing || (phi_user += _u1(prob, prob.phi_mean, xv, tphys, psym))
    cost_M = l_node + (phi_user + (hasP ? trQfP_expr : 0))
    t1 = time()
    phi_hrow, phi_hcol, mh_expr = _lower_nz(Symbolics.sparsehessian(cost_M, w))
    t_objh += time() - t1
    phi_val_expr = _emit_expr(:scalar, cost_M, w, allpar)
    phi_grad_expr = _emit_expr(:iip, Symbolics.gradient(cost_M, w), w, allpar)
    phi_hexpr = _emit_expr(:iip, mh_expr, w, allpar)

    obj_ast = ObjectiveAST(l_val_expr, l_grad_expr, l_hexpr, l_hrow, l_hcol,
                           phi_val_expr, phi_grad_expr, phi_hexpr, phi_hrow, phi_hcol)
    t_gen = time() - t0
    say("  build_function          $(round(t_gen, digits=2)) s   " *
        "(objective Hessians $(round(t_objh, digits=2)) s)   " *
        "obj nnzH(stage)=$(length(l_hrow)) nnzH(term)=$(length(phi_hrow))")

    layout = NodeLayout(; kind=kind_of(prob), nx, nu, npx=np, nxd, na, nb, ng, nc,
        nw2=nwv2, nr2, ntf, npar, cross, liftrows=lift, colsA, colsB, colsG, icC, njg, jgcols, nnode, nflow,
        nPS, ox, oP, oS, ou, oxd, oa, ob, og, ojg, oc, ow, oR, otf, jrow, jcol, hrow, hcol)
    times = (defining=t_def, moments=t_mom, jacobian=t_jac, hessian=t_hess, codegen=t_gen)
    ast = NodeAST(layout, res_expr, jac_expr, hes_expr, tail_ast, obj_ast, times)

    cd = materialize_node_code(ast, trace_key; codegen=codegen, eltype=eltype)
    use_cache || return cd
    save_cached_node_ast(prob, ast; cache_dir=cache_dir, verbose=verbose, key=key)
    _SESSION_CODE[(key, codegen, eltype)] = cd
end
