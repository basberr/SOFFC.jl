# Describe the node layout, stored symbolic expressions and compiled kernels
# and test their structural sparsity.

"""
    NodeLayout

Everything the trace decides about ONE node block, independent of how its kernels
are compiled: dimensions, which rows are lifted, the offsets of each sub-block and
the sparsity of the node Jacobian and Hessian.  Shared by `NodeAST` (on disk) and
`NodeCode` (compiled), so the two cannot disagree.

The node block `w` is laid out as

    [ x | P | S | u | xdot | a | b | g | jg | c | w | R | tf ]

with `P`/`S` present when the problem carries a covariance / a cost-to-go, `xdot`,
`a`, `b`, `g` the lifted `xdot`, `A`, `B`, `G` (only on the `liftrows`), `jg` the
lifted first-order noise Jacobians d(M^-1 G_rhs)/d(x, u) on the `liftrows` (noise_order
= 1 with a mass matrix; columns `jgcols`), and `tf` the per-node copy of a free
horizon. The blocks `c`, `w`, `R` lift variable `C`, the effective sensor
covariance inverse and `R^-1`, respectively. Each lifted inverse stores its
diagonal if structurally diagonal and its lower triangle otherwise.
The covariance formulation stores Σ in the second
matrix slot and the gain immediately after u.
"""
Base.@kwdef struct NodeLayout
    kind::Symbol
    nx::Int
    nu::Int
    npx::Int
    nxd::Int
    na::Int
    nb::Int
    ng::Int
    nc::Int
    nw2::Int          # lifted sensor inverse entries (diagonal or vech)
    nr2::Int          # lifted control inverse entries (diagonal or vech)
    ntf::Int          # 1 when the horizon is free
    npar::Int         # declared scalar parameters
    cross::Bool = false   # SOFFC with an x-u cross weight N = 1/2 d2l/dxdu in `l`
    fixed_Qf::Union{Nothing,Matrix{Float64}} = nothing  # constant Riccati boundary in physical units
    liftrows::Vector{Int}
    colsA::Vector{Int}
    colsB::Vector{Int}
    colsG::Vector{Int}
    icC::Vector{Tuple{Int,Int}}
    njg::Int = 0
    jgcols::Vector{Tuple{Int,Int}} = Tuple{Int,Int}[]   # (noise column k, j): j <= nx x_j, else u_(j-nx)
    nnode::Int
    nflow::Int
    nPS::Int          # collocation rows, i.e. rows with a -1 on the neighbour
    ox::Int
    oP::Int
    oS::Int
    ou::Int
    oxd::Int
    oa::Int
    ob::Int
    og::Int
    ojg::Int = og + ng
    oc::Int
    ow::Int
    oR::Int
    otf::Int
    jrow::Vector{Int32}
    jcol::Vector{Int32}
    hrow::Vector{Int32}
    hcol::Vector{Int32}
end

struct TailAST
    nv::Int
    nr::Int
    nin::Int
    res_expr::Any
    jac_expr::Any
    hes_expr::Any
    jrow::Vector{Int32}
    jcol::Vector{Int32}
    hrow::Vector{Int32}
    hcol::Vector{Int32}
end

struct ObjectiveAST
    l_val_expr::Any
    l_grad_expr::Any
    l_hexpr::Any
    l_hrow::Vector{Int32}
    l_hcol::Vector{Int32}
    phi_val_expr::Any
    phi_grad_expr::Any
    phi_hexpr::Any
    phi_hrow::Vector{Int32}
    phi_hcol::Vector{Int32}
end

"What `build_node_code` produces before compilation, and what is stored on disk."
struct NodeAST
    layout::NodeLayout
    res_expr::Any
    jac_expr::Any
    hes_expr::Any
    tail_ast::Union{Nothing,TailAST}
    obj_ast::ObjectiveAST
    times::NamedTuple
end

"""
    TailCode

Kernels for the TAIL, the block that exists when `S_N` is a variable:

    r = s_N - vech(Qf(x_N)) ./ sS,     np rows

`s_N` sits right after node block M, so the tail reads one contiguous window
`wt = [node_M ; s_N]`; `jrow`/`jcol`/`hrow`/`hcol` index into it.
"""
struct TailCode{FR,FJ,FH}
    nv::Int          # tail variables (= np)
    nr::Int          # tail rows      (= np)
    nin::Int         # node variables the tail reads (= nnode)
    res!::FR
    jac!::FJ
    hess!::FH
    jrow::Vector{Int32}
    jcol::Vector{Int32}
    hrow::Vector{Int32}
    hcol::Vector{Int32}
end

Base.show(io::IO, t::TailCode) = print(io,
    "TailCode(nv=", t.nv, " rows=", t.nr,
    " nnzJ=", length(t.jrow), " nnzH=", length(t.hrow), ")")

"""
    ObjectiveCode

Kernels for the objective, each over ONE node block: the stage term (blocks
`1..M-1`) and the terminal term (block `M`), with their Hessian stencils.
"""
struct ObjectiveCode{FL,GL,HL,FP,GP,HP}
    l_val::FL
    l_grad!::GL
    l_hess!::HL
    l_hrow::Vector{Int32}
    l_hcol::Vector{Int32}
    phi_val::FP
    phi_grad!::GP
    phi_hess!::HP
    phi_hrow::Vector{Int32}
    phi_hcol::Vector{Int32}
end

"""
    NodeCode

The compiled kernels of the node-local flow constraints, over ONE node's variables
(the scheme that couples nodes is linear and never traced):

    res!(r, w, par)            r :: nflow,  w :: nnode
    jac!(J, w, par)            J :: length(jrow)
    hess!(H, w, lam, par)      H :: length(hrow),  lam :: nflow

Every `NodeLayout` field is readable directly, e.g. `code.oS`.
"""
struct NodeCode{FR,FJ,FH,FTL,OBJ}
    layout::NodeLayout
    res!::FR
    jac!::FJ
    hess!::FH
    tail::FTL
    obj::OBJ
    times::NamedTuple
    trace_key::Union{Nothing,NamedTuple}
end

NodeCode(layout, res!, jac!, hess!, tail, obj, times) =
    NodeCode(layout, res!, jac!, hess!, tail, obj, times, nothing)

@inline Base.getproperty(c::NodeCode, s::Symbol) =
    hasfield(NodeLayout, s) ? getfield(getfield(c, :layout), s) : getfield(c, s)
Base.propertynames(::NodeCode) = (fieldnames(NodeCode)..., fieldnames(NodeLayout)...)

Base.show(io::IO, c::NodeCode) = print(io,
    "NodeCode(:", c.kind, " nx=", c.nx, " lifted rows=", length(c.liftrows),
    " node=", c.nnode, " flow=", c.nflow,
    " nnzJ=", length(c.jrow), " nnzH=", length(c.hrow),
    c.tail === nothing ? "" : " +tail", c.ntf == 0 ? "" : " +tf", ")")

_symzero(v) = isequal(Symbolics.value(v), 0)

"Columns carrying a structural nonzero on any row of `rows` (sparse operand)."
function _pat_cols_sp(A, rows::Set{Int})
    I, J, V = findnz(A)
    sort!(unique(Int[J[k] for k in eachindex(V) if I[k] in rows && !_symzero(V[k])]))
end

"Same, for a dense symbolic operand."
function _pat_cols_dn(A, rows::Set{Int})
    sort!(unique(Int[j for i in rows for j in 1:size(A, 2) if !_symzero(A[i, j])]))
end

"Does any entry of `A` depend on one of the variables in `vars`?"
function _depends_on(A, vars::Set)
    any(!isempty(intersect(Symbolics.get_variables(A[i]), vars)) for i in eachindex(A))
end
