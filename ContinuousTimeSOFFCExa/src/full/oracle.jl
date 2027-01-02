# =============================================================================
# oracle.jl --- residual, Jacobian and Hessian: kernels, drivers, structures
# =============================================================================
#
# The per-node functions below are the whole constraint oracle.  They take only
# isbits scalars and arrays, so the same source runs on a CPU thread (Polyester)
# and a GPU lane (KernelAbstractions).

@inline function _node_res!(rr, v, f!, x0, p0, sT, otail, oclk, otf, par, t, M, nx, np,
    nnode, nrow, ox, oP, oS, hasP, hasW, covariance)
    o = (t - 1) * nnode
    r0 = (t - 1) * nrow
    op = (t - 2) * nnode
    on = t * nnode
    @inbounds begin
        f!(view(rr, r0+1:r0+nrow), view(v, o+1:o+nnode), _at(par, t))
        for i in 1:nx
            rr[r0+i] -= t == 1 ? x0[i] : v[op+ox+i]
        end
        if hasP
            for m in 1:np
                rr[r0+nx+m] -= t == 1 ? p0[m] : v[op+oP+m]
            end
        end
        if hasW
            # the last stage's neighbour is S_N = Qpsi: the constant, or the tail
            b = r0 + nx + (hasP ? np : 0)
            for m in 1:np
                if covariance
                    t > 1 && (rr[b+m] -= v[op+oS+m])
                else
                    rr[b+m] -= t == M ? (otail == 0 ? sT[m] : v[otail+m]) : v[on+oS+m]
                end
            end
        end
        if oclk != 0
            # tf_t - tf_{t-1}, with the clock tf_0 for t = 1
            b = r0 + nx + (hasP ? np : 0) + (hasW ? np : 0)
            rr[b+1] -= t == 1 ? v[oclk+1] : v[op+otf+1]
        end
    end
    nothing
end

# The tail reads [node_M ; s_N], which are contiguous: one view, no gather.
@inline function _tail_res!(rr, v, ft!, par, M, nnode, nv, rtail, nr)
    o = (M - 1) * nnode
    @inbounds ft!(view(rr, rtail+1:rtail+nr), view(v, o+1:o+nnode+nv), _at(par, M))
    nothing
end

@inline function _tail_jac!(vals, v, jt!, par, M, nnode, nv, b, ntj)
    o = (M - 1) * nnode
    @inbounds jt!(view(vals, b+1:b+ntj), view(v, o+1:o+nnode+nv), _at(par, M))
    nothing
end

@inline function _tail_hess!(vals, v, y, ht!, par, M, nnode, nv, b, nth, rtail, nr)
    o = (M - 1) * nnode
    @inbounds ht!(view(vals, b+1:b+nth), view(v, o+1:o+nnode+nv),
        view(y, rtail+1:rtail+nr), _at(par, M))
    nothing
end

@inline function _node_jac!(vals, v, j!, par, t, nsj, njf, nnode)
    o = (t - 1) * nnode
    b = nsj + (t - 1) * njf
    @inbounds j!(view(vals, b+1:b+njf), view(v, o+1:o+nnode), _at(par, t))
    nothing
end

@inline function _node_hess!(vals, v, y, hf, par, t, nhf, nnode, nrow)
    o = (t - 1) * nnode
    r0 = (t - 1) * nrow
    b = (t - 1) * nhf
    @inbounds hf(view(vals, b+1:b+nhf), view(v, o+1:o+nnode),
        view(y, r0+1:r0+nrow), _at(par, t))
    nothing
end

# KernelAbstractions wrappers: one lane per stage, one flat launch.  The tail
# launches with ndrange = 1 so its arithmetic stays in one place for both backends.
@kernel function _res_kernel!(rr, @Const(v), f!, @Const(x0), @Const(p0), @Const(sT),
    otail, oclk, otf, par, M, nx, np, nnode, nrow, ox, oP, oS, hasP, hasW, covariance)
    t = @index(Global)
    _node_res!(rr, v, f!, x0, p0, sT, otail, oclk, otf, par, t, M, nx, np, nnode, nrow,
        ox, oP, oS, hasP, hasW, covariance)
end

@kernel function _tail_res_kernel!(rr, @Const(v), ft!, par, M, nnode, nv, rtail, nr)
    _tail_res!(rr, v, ft!, par, M, nnode, nv, rtail, nr)
end

@kernel function _tail_jac_kernel!(vals, @Const(v), jt!, par, M, nnode, nv, b, ntj)
    _tail_jac!(vals, v, jt!, par, M, nnode, nv, b, ntj)
end

@kernel function _tail_hess_kernel!(vals, @Const(v), @Const(y), ht!, par, M, nnode,
    nv, b, nth, rtail, nr)
    _tail_hess!(vals, v, y, ht!, par, M, nnode, nv, b, nth, rtail, nr)
end

@kernel function _jac_kernel!(vals, @Const(v), j!, par, nsj, njf, nnode)
    t = @index(Global)
    _node_jac!(vals, v, j!, par, t, nsj, njf, nnode)
end

@kernel function _hess_kernel!(vals, @Const(v), @Const(y), hf, par, nhf, nnode, nrow)
    t = @index(Global)
    _node_hess!(vals, v, y, hf, par, t, nhf, nnode, nrow)
end

# -----------------------------------------------------------------------------
# Drivers: Polyester over stages when `backend === nothing`, one KA launch otherwise.
# -----------------------------------------------------------------------------

# Evaluate a host vector through the serial oracle when the kernels require device arrays.
function _host_residual(w::AbstractVector, e::Engine{T}) where {T}
    if e.backend === nothing && eltype(w) === T
        r = Vector{T}(undef, e.ncon)
        residual!(r, w, e)
        return r
    end
    residual_oop(w, e)
end

"""
    residual!(rr, v, e) -> rr

Write the `e.ncon` constraint residuals at `v` into `rr`, including the
neighbouring-node contributions and any terminal rows.
"""
function residual!(rr, v, e::Engine)
    c = e.code
    M, nx, np, nnode, nrow = e.M, e.nx, e.npx, e.nnode, e.nrow
    hasP, hasW = e.hasP, e.hasW
    covariance = _covariance(e.prob)
    ox, oP, oS = c.ox, c.oP, c.oS
    x0, p0, sT, par, f!, ot = _initial_mean(e, v, e.x0), e.p0, e.sT, e.par[], c.res!, e.otail
    ok, otf = e.oclk, c.otf
    if e.backend === nothing
        @batch for t in 1:M
            _node_res!(rr, v, f!, x0, p0, sT, ot, ok, otf, par, t, M, nx, np, nnode, nrow,
                ox, oP, oS, hasP, hasW, covariance)
        end
        ot == 0 || _tail_res!(rr, v, c.tail.res!, par, M, nnode, c.tail.nv,
            e.rtail, c.tail.nr)
    else
        _res_kernel!(e.backend)(rr, v, f!, x0, p0, sT, ot, ok, otf, par, M, nx, np,
            nnode, nrow, ox, oP, oS, hasP, hasW, covariance; ndrange=M)
        ot == 0 || _tail_res_kernel!(e.backend)(rr, v, c.tail.res!, par, M, nnode,
            c.tail.nv, e.rtail, c.tail.nr; ndrange=1)
        KA.synchronize(e.backend)
    end
    rr
end

"""
    jacobian!(vals, v, e) -> vals

The Jacobian values in `jac_structure!`'s order: the neighbour block (all `-1`),
then one traced block per node, then the tail.
"""
function jacobian!(vals, v, e::Engine)
    c = e.code
    M, nnode = e.M, e.nnode
    nsj, njf = e.nnzj_sch, e.nnzj_flow
    j!, par = c.jac!, e.par[]
    nsj > 0 && fill!(view(vals, 1:nsj), -one(eltype(vals)))
    bt = nsj + M * njf
    if e.backend === nothing
        @batch for t in 1:M
            _node_jac!(vals, v, j!, par, t, nsj, njf, nnode)
        end
        e.otail == 0 || _tail_jac!(vals, v, c.tail.jac!, par, M, nnode, c.tail.nv,
            bt, length(c.tail.jrow))
    else
        _jac_kernel!(e.backend)(vals, v, j!, par, nsj, njf, nnode; ndrange=M)
        e.otail == 0 || _tail_jac_kernel!(e.backend)(vals, v, c.tail.jac!, par, M,
            nnode, c.tail.nv, bt, length(c.tail.jrow); ndrange=1)
        KA.synchronize(e.backend)
    end
    vals
end

"""
    hessian!(vals, v, y, e) -> vals

The constraints' Lagrangian Hessian values for multipliers `y`, in
`hess_structure!`'s order.  The neighbour terms are constant, so it is
block-diagonal by node: no reduction, no atomics.  The tail's entries may repeat
node M's coordinates; duplicates are summed downstream.
"""
function hessian!(vals, v, y, e::Engine)
    c = e.code
    M, nnode, nrow = e.M, e.nnode, e.nrow
    nhf = length(c.hrow)
    hf, par = c.hess!, e.par[]
    bt = M * nhf
    if e.backend === nothing
        @batch for t in 1:M
            _node_hess!(vals, v, y, hf, par, t, nhf, nnode, nrow)
        end
        e.otail == 0 || _tail_hess!(vals, v, y, c.tail.hess!, par, M, nnode,
            c.tail.nv, bt, length(c.tail.hrow), e.rtail, c.tail.nr)
    else
        _hess_kernel!(e.backend)(vals, v, y, hf, par, nhf, nnode, nrow; ndrange=M)
        e.otail == 0 || _tail_hess_kernel!(e.backend)(vals, v, y, c.tail.hess!, par,
            M, nnode, c.tail.nv, bt, length(c.tail.hrow), e.rtail, c.tail.nr;
            ndrange=1)
        KA.synchronize(e.backend)
    end
    vals
end

"""
    jac_structure!(I, J, e) -> (I, J)

PUSH the Jacobian's coordinate pattern onto `I` and `J`, in `jacobian!`'s order.
"""
function jac_structure!(I, J, e::Engine)
    c = e.code
    M, nx, np, nnode = e.M, e.nx, e.npx, e.nnode
    hasP, hasW = e.hasP, e.hasW
    covariance = _covariance(e.prob)
    ox, oP, oS = c.ox, c.oP, c.oS
    if _free_initial(e.prob.data)
        append!(I, 1:nx)
        append!(J, _initial_columns(e))
    end
    for t in 1:M                              # neighbour -1 entries
        r0 = (t - 1) * e.nrow
        op, on = (t - 2) * nnode, t * nnode
        if t > 1
            for i in 1:nx
                push!(I, r0 + i); push!(J, op + ox + i)
            end
            hasP && for m in 1:np
                push!(I, r0 + nx + m); push!(J, op + oP + m)
            end
        end
        if hasW && (covariance ? t > 1 : (t < M || e.otail != 0))
            b = r0 + nx + (hasP ? np : 0)
            cb = covariance ? op + oS : t < M ? on + oS : e.otail
            for m in 1:np
                push!(I, b + m); push!(J, cb + m)
            end
        end
        if e.oclk != 0
            b = r0 + nx + (hasP ? np : 0) + (hasW ? np : 0)
            push!(I, b + 1)
            push!(J, t == 1 ? e.oclk + 1 : op + c.otf + 1)
        end
    end
    for t in 1:M                              # the traced blocks
        o, r0 = (t - 1) * nnode, (t - 1) * e.nrow
        for k in eachindex(c.jrow)
            push!(I, r0 + Int(c.jrow[k]))
            push!(J, o + Int(c.jcol[k]))
        end
    end
    if e.otail != 0                           # the tail, over [node_M ; s_N]
        tl = c.tail
        base = (M - 1) * nnode
        for k in eachindex(tl.jrow)
            push!(I, e.rtail + Int(tl.jrow[k]))
            push!(J, base + Int(tl.jcol[k]))
        end
    end
    I, J
end

"""
    hess_structure!(I, J, e) -> (I, J)

PUSH the constraints' lower-triangular Hessian pattern onto `I` and `J`, in
`hessian!`'s order.  Entries may repeat (the tail shares node M's coordinates).
"""
function hess_structure!(I, J, e::Engine)
    c = e.code
    for t in 1:e.M
        o = (t - 1) * e.nnode
        for k in eachindex(c.hrow)
            push!(I, o + Int(c.hrow[k]))
            push!(J, o + Int(c.hcol[k]))
        end
    end
    if e.otail != 0
        tl = c.tail
        base = (e.M - 1) * e.nnode
        for k in eachindex(tl.hrow)
            push!(I, base + Int(tl.hrow[k]))
            push!(J, base + Int(tl.hcol[k]))
        end
    end
    I, J
end

"""
    residual_oop(v, e) -> r

Single-threaded, out-of-place residual for a `v` of any element type (e.g.
ForwardDiff duals).  It calls the same `_node_res!` the solver evaluates, which is
what makes `check_derivatives` an independent check of the generated derivatives.
"""
function residual_oop(v::AbstractVector{T}, e::Engine) where {T}
    c = e.code
    rr = Vector{T}(undef, e.ncon)
    par = e.par[]
    for t in 1:e.M
        _node_res!(rr, v, c.res!, _initial_mean(e, v), e.p0c, e.sTc, e.otail, e.oclk, c.otf,
            par, t, e.M, e.nx, e.npx, e.nnode, e.nrow, c.ox, c.oP, c.oS,
            e.hasP, e.hasW, _covariance(e.prob))
    end
    e.otail == 0 || _tail_res!(rr, v, c.tail.res!, par, e.M, e.nnode, c.tail.nv,
        e.rtail, c.tail.nr)
    rr
end

# =============================================================================
# Objective oracle: one lane per stage, on the same backend as the constraints.
# Stage t < M carries the stage cost, stage M the stage plus terminal cost; each
# reads and writes only its own block, so no lane touches another's entries.
# =============================================================================

@inline obj_nnzh(e::Engine) = (e.M - 1) * length(e.code.obj.l_hrow) + length(e.code.obj.phi_hrow)

@inline function _obj_stage_val(v, lv, pv, par, t, M, nnode)
    w = view(v, (t-1)*nnode+1:t*nnode)
    t < M ? lv(w, _at(par, t)) : pv(w, _at(par, t))
end

@inline function _obj_stage_grad!(g, v, lg, pg, par, t, M, nnode)
    r = (t-1)*nnode+1:t*nnode
    if t < M
        lg(view(g, r), view(v, r), _at(par, t))
    else
        pg(view(g, r), view(v, r), _at(par, t))
    end
    nothing
end

@inline function _obj_stage_hess!(vals, v, lh, ph, par, t, M, nnode, nlh, nph, w)
    r = (t-1)*nnode+1:t*nnode
    b = (t-1)*nlh
    n = t < M ? nlh : nph
    h = view(vals, b+1:b+n)
    if t < M
        lh(h, view(v, r), _at(par, t))
    else
        ph(h, view(v, r), _at(par, t))
    end
    if w != one(w)
        @inbounds for k in 1:n
            h[k] *= w
        end
    end
    nothing
end

# Hv[block t] += H_t u[block t], H_t symmetric and stored lower: block-local.
@inline function _obj_stage_hprod!(Hv, h, u, lr, lc, pr, pc, t, M, nnode, nlh)
    base = (t-1)*nnode
    b = (t-1)*nlh
    rows, cols = t < M ? (lr, lc) : (pr, pc)
    @inbounds for k in eachindex(rows)
        i, j = base + rows[k], base + cols[k]
        Hv[i] += h[b+k] * u[j]
        i != j && (Hv[j] += h[b+k] * u[i])
    end
    nothing
end

@kernel function _obj_val_kernel!(buf, @Const(v), lv, pv, par, M, nnode)
    t = @index(Global)
    @inbounds buf[t] = _obj_stage_val(v, lv, pv, par, t, M, nnode)
end

@kernel function _obj_grad_kernel!(g, @Const(v), lg, pg, par, M, nnode)
    t = @index(Global)
    _obj_stage_grad!(g, v, lg, pg, par, t, M, nnode)
end

@kernel function _obj_hess_kernel!(vals, @Const(v), lh, ph, par, M, nnode, nlh, nph, w)
    t = @index(Global)
    _obj_stage_hess!(vals, v, lh, ph, par, t, M, nnode, nlh, nph, w)
end

@kernel function _obj_hprod_kernel!(Hv, @Const(h), @Const(u), @Const(lr), @Const(lc),
    @Const(pr), @Const(pc), M, nnode, nlh)
    t = @index(Global)
    _obj_stage_hprod!(Hv, h, u, lr, lc, pr, pc, t, M, nnode, nlh)
end

"The objective at `v`: one stage cost per lane into `e.objbuf`, then one sum."
function obj_val(v::AbstractVector, e::Engine)
    o, par, M, nnode, buf = e.code.obj, e.par[], e.M, e.nnode, e.objbuf
    lv, pv = o.l_val, o.phi_val
    if e.backend === nothing
        @batch for t in 1:M
            @inbounds buf[t] = _obj_stage_val(v, lv, pv, par, t, M, nnode)
        end
    else
        _obj_val_kernel!(e.backend)(buf, v, lv, pv, par, M, nnode; ndrange=M)
        KA.synchronize(e.backend)
    end
    sum(buf)
end

"""
    obj_val_oop(v, e) -> value

Single-threaded objective for a `v` of any element type (ForwardDiff duals), the
objective's counterpart of `residual_oop`.
"""
function obj_val_oop(v::AbstractVector{T}, e::Engine) where {T}
    o, par = e.code.obj, e.par[]
    val = zero(T)
    for t in 1:e.M
        val += _obj_stage_val(v, o.l_val, o.phi_val, par, t, e.M, e.nnode)
    end
    val
end

"The gradient: each stage writes its own block; the tail and the clock stay zero."
function obj_grad!(g::AbstractVector, v::AbstractVector, e::Engine)
    o, par, M, nnode = e.code.obj, e.par[], e.M, e.nnode
    lg, pg = o.l_grad!, o.phi_grad!
    fill!(g, zero(eltype(g)))
    if e.backend === nothing
        @batch for t in 1:M
            _obj_stage_grad!(g, v, lg, pg, par, t, M, nnode)
        end
    else
        _obj_grad_kernel!(e.backend)(g, v, lg, pg, par, M, nnode; ndrange=M)
        KA.synchronize(e.backend)
    end
    g
end

"The objective Hessian values times `obj_weight`, in `obj_hess_structure!`'s order."
function obj_hess!(vals::AbstractVector, v::AbstractVector, e::Engine, obj_weight=1.0)
    o, par, M, nnode = e.code.obj, e.par[], e.M, e.nnode
    lh, ph = o.l_hess!, o.phi_hess!
    nlh, nph = length(o.l_hrow), length(o.phi_hrow)
    w = convert(eltype(vals), obj_weight)
    if e.backend === nothing
        @batch for t in 1:M
            _obj_stage_hess!(vals, v, lh, ph, par, t, M, nnode, nlh, nph, w)
        end
    else
        _obj_hess_kernel!(e.backend)(vals, v, lh, ph, par, M, nnode, nlh, nph, w;
            ndrange=M)
        KA.synchronize(e.backend)
    end
    vals
end

"""
    obj_hprod!(Hv, v, u, e, obj_weight=1.0) -> Hv

Add `obj_weight * ∇²f(v) u` to `Hv`, one lane per block (block-diagonal, so the
lanes write disjoint entries).
"""
function obj_hprod!(Hv::AbstractVector, v::AbstractVector, u::AbstractVector, e::Engine,
    obj_weight=1.0)
    h = obj_hess!(e.ohbuf, v, e, obj_weight)
    M, nnode, nlh = e.M, e.nnode, length(e.code.obj.l_hrow)
    lr, lc, pr, pc = e.olr, e.olc, e.opr, e.opc
    if e.backend === nothing
        @batch for t in 1:M
            _obj_stage_hprod!(Hv, h, u, lr, lc, pr, pc, t, M, nnode, nlh)
        end
    else
        _obj_hprod_kernel!(e.backend)(Hv, h, u, lr, lc, pr, pc, M, nnode, nlh;
            ndrange=M)
        KA.synchronize(e.backend)
    end
    Hv
end

"The objective's lower-triangular Hessian pattern: each stencil shifted to its block."
function obj_hess_structure!(I::Vector{Int}, J::Vector{Int}, e::Engine)
    o = e.code.obj
    for t in 1:e.M
        rows, cols = t < e.M ? (o.l_hrow, o.l_hcol) : (o.phi_hrow, o.phi_hcol)
        base = (t - 1) * e.nnode
        append!(I, base .+ rows)
        append!(J, base .+ cols)
    end
    I, J
end
