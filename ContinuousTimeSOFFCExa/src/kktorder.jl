# =============================================================================
# kktorder.jl --- a structural pivot order for the full KKT
# =============================================================================
#
# MA97 orders the full KKT [v (nvar); c (ncon)] with its internal METIS.  On these
# matrices that analysis costs far more than a factorisation, and the :sweeps fallback
# (and MadNLP's restoration through it) pays it on first use.
#
# The structure gives the order directly:
#
#   * each constraint row is paired with its own variable: x/P/S/tf rows with
#     x/P/S/tf, each defining row with its lifted variable, the tail rows with the
#     tail.  Only the controls and the clock stay unpaired, so the compressed graph
#     has one node per variable, and each pair is eliminated together (MA97 takes
#     it as a 2x2 pivot where it must: the delays drop from ~10^5 to ~10^3);
#   * one interior stage's compressed graph is ordered by METIS and replicated;
#   * the stages are ordered by nested dissection in time, each cut stage's
#     interface (its x/P/S/tf nodes, which couple it to its neighbours) last.
#
# The analysis then takes a fraction of a second.

"""
    KKTPairing

The structural pairing of a toolbox KKT: `partner[i]` is the KKT index paired with
KKT index `i` (0 for a control or the clock), `iface[l]` whether local variable `l`
of a stage couples it to its neighbours (x, P, S, tf).
"""
struct KKTPairing
    partner::Vector{Int}
    iface::BitVector
    nnode::Int
    M::Int
    nvar::Int
    ncon::Int
end

function _kkt_pairing(e::Engine, L::SweepLayout)
    c = e.code
    nx, np, nnode, nrow, nvar, M = e.nx, e.npx, e.nnode, e.nrow, e.nvar, e.M
    loc = zeros(Int, nrow)
    r = 0
    for i in 1:nx
        r += 1; loc[r] = c.ox + i
    end
    if e.hasP
        for m in 1:np
            r += 1; loc[r] = c.oP + m
        end
    end
    if e.hasW
        for m in 1:np
            r += 1; loc[r] = c.oS + m
        end
    end
    c.ntf > 0 && (r += 1; loc[r] = c.otf + 1)
    r == c.nPS || error("KKT pairing: $r flow rows, the layout says $(c.nPS)")
    ndef = nrow - c.nPS
    ndef == nnode - c.oxd - c.ntf || error("KKT pairing: $ndef defining rows for $(nnode - c.oxd - c.ntf) lifted variables")
    for j in 1:ndef
        loc[c.nPS+j] = c.oxd + j
    end
    allunique(loc) || error("KKT pairing: a variable is paired twice")
    iface = falses(nnode)
    iface[c.ox+1:c.ox+nx] .= true
    e.hasP && (iface[c.oP+1:c.oP+np] .= true)
    e.hasW && (iface[c.oS+1:c.oS+np] .= true)
    c.ntf > 0 && (iface[c.otf+1] = true)
    partner = zeros(Int, nvar + e.ncon)
    for b in 1:M
        ov, oc = (b - 1) * nnode, nvar + (b - 1) * nrow
        for j in 1:nrow
            partner[oc+j] = ov + loc[j]
            partner[ov+loc[j]] = oc + j
        end
    end
    length(L.vT) == length(L.rT) || error("KKT pairing: the tail has $(length(L.vT)) variables, $(length(L.rT)) rows")
    for (v, rr) in zip(L.vT, L.rT)
        partner[v] = rr; partner[rr] = v
    end
    all(>(0), view(partner, nvar+1:nvar+e.ncon)) || error("KKT pairing: an unpaired row")
    KKTPairing(partner, iface, nnode, M, nvar, e.ncon)
end

# Stage b's compressed graph: its nnode variables, each with its paired row; the
# lower triangle with the diagonal, pattern only.
function _stage_graph(K::SparseMatrixCSC, pr::KKTPairing, b::Int)
    nnode = pr.nnode
    ov = (b - 1) * nnode
    node = Dict{Int,Int}()
    for j in 1:nnode
        node[ov+j] = j
        p = pr.partner[ov+j]
        p > 0 && (node[p] = j)
    end
    I, J = Int32[], Int32[]
    for (col, nc) in node
        for q in K.colptr[col]:K.colptr[col+1]-1
            nr = get(node, Int(K.rowval[q]), 0)
            (nr == 0 || nr == nc) && continue
            push!(I, max(nr, nc)); push!(J, min(nr, nc))
        end
    end
    append!(I, 1:nnode); append!(J, 1:nnode)
    sparse(I, J, ones(length(I)), nnode, nnode, (a, _) -> a)
end

"""
    _structural_order(K, pairing, stage_order) -> Vector{Int32}

`order[i]` = position of KKT index `i` (MA97's user-order convention).
`stage_order(G)` orders one stage's compressed graph `G` (a permutation of its
nodes).
"""
function _structural_order(K::SparseMatrixCSC, pr::KKTPairing, stage_order)
    nnode, M = pr.nnode, pr.M
    lp = stage_order(_stage_graph(K, pr, max(1, M ÷ 2)))
    sort(lp) == 1:nnode || error("structural order: the stage order is not a permutation")
    inner = [l for l in lp if !pr.iface[l]]
    outer = [l for l in lp if pr.iface[l]]
    seq = Int[]
    sizehint!(seq, pr.nvar)
    function nd!(lo, hi)
        lo > hi && return
        if lo == hi
            append!(seq, (lo - 1) * nnode .+ lp)
            return
        end
        mid = (lo + hi) ÷ 2
        nd!(lo, mid - 1)
        nd!(mid + 1, hi)
        append!(seq, (mid - 1) * nnode .+ inner)
        append!(seq, (mid - 1) * nnode .+ outer)
    end
    nd!(1, M)
    append!(seq, M*nnode+1:pr.nvar)            # the tail and the clock, last
    n = pr.nvar + pr.ncon
    order = zeros(Int32, n)
    pos = 0
    for v in seq
        pos += 1; order[v] = pos
        p = pr.partner[v]
        p > 0 && (pos += 1; order[p] = pos)
    end
    pos == n || error("structural order covers $pos of $n KKT indices")
    order
end

"""
    _direct_solver(T, csc, opt, logger, pairing) -> solver

A direct solver of type `T` on the full KKT.  With a `pairing` and a solver that
takes a user order (MA97, ext/MadNLPHSLExt.jl), the structural order; otherwise
the solver's own.
"""
_direct_solver(T, csc, opt, logger, pairing) = T(csc; opt=opt, logger=logger)

"""
    StructuralMa97

`linear_solver = :ma97` on a toolbox KKT (`build_solver`, `structural_order = true`):
a factory MadNLP calls like a solver type, which returns MadNLPHSL's own
`Ma97Solver`, analysed with the structural order above instead of MA97's METIS
(whose analysis is slow on these KKTs, and paid at every `solve`).
Its options are MA97's plus `ma97_pairing`, which `build_solver` sets; methods in
ext/MadNLPHSLExt.jl.  Never instantiated.
"""
abstract type StructuralMa97 <: MadNLP.AbstractLinearSolver{Float64} end

# Whether StructuralMa97 is usable: true once ext/MadNLPHSLExt.jl adds its method.
_ext_structural_ma97(::Val) = false
_structural_ma97_available() = _ext_structural_ma97(Val(:madnlphsl))
