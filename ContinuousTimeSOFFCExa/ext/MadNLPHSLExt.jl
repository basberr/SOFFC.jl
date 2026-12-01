# =============================================================================
# HSL linear solvers, wired in only when the caller has loaded MadNLPHSL (HSL
# needs a licence, so it cannot be a hard dependency).  Gives `linear_solver =
# :ma27/:ma57/:ma86/:ma97`.  The registry's HSL_jll is a stub that can return
# wrong answers -- check `hsl_functional()`.
# =============================================================================
module MadNLPHSLExt

using MadNLPHSL
import ContinuousTimeSOFFCExa as C

C._ext_ls(::Val{:ma27}) = MadNLPHSL.Ma27Solver
C._ext_ls(::Val{:ma57}) = MadNLPHSL.Ma57Solver
C._ext_ls(::Val{:ma86}) = MadNLPHSL.Ma86Solver
C._ext_ls(::Val{:ma97}) = MadNLPHSL.Ma97Solver

# MA97's threads (OpenMP, independent of Julia's): as many as Julia was started with.
const MA97_NUM_THREADS = Ref{Int}(Threads.nthreads())

# MA97: MadNLPHSL's METIS ordering, Ipopt's pivot tolerances (ma97_u = 1e-8,
# ma97_umax = 1e-4) and MC64 scaling (the first scaling of Ipopt's default, dynamic one).
C._ext_defaults(::Val{:ma97}) = Dict{Symbol,Any}(
    :ma97_order => MadNLPHSL.METIS,
    :ma97_scaling => MadNLPHSL.MC64,
    :ma97_u => 1e-8,
    :ma97_umax => 1e-4,
    :ma97_num_threads => MA97_NUM_THREADS[],
)

C._ext_hsl_functional(::Val{:madnlphsl}) = MadNLPHSL.HSL.LIBHSL_isfunctional()

# ---- MA97 with the structural order (kktorder.jl) ----------------------------

const HSL = MadNLPHSL.HSL
using SparseArrays: SparseMatrixCSC

# A small pattern's METIS order through HSL itself: MA97's analyse returns the
# order it used (no Metis.jl needed).  A permutation of the nodes.
function _hsl_metis(G::SparseMatrixCSC)
    n = Int32(size(G, 1))
    Gi = SparseMatrixCSC{Float64,Int32}(G)
    control = HSL.Ma97Control{Float64,Int32}()
    HSL.ma97_default_control(Float64, Int32, control)
    control.print_level = -1
    control.f_arrays = 1
    control.ordering = 3
    info = HSL.Ma97Info{Float64,Int32}()
    akeep, fkeep = [C_NULL], [C_NULL]
    order = zeros(Int32, n)
    HSL.ma97_analyse(Float64, Int32, Int32(1), n, Gi.colptr, Gi.rowval, C_NULL, akeep,
        control, info, order)
    HSL.ma97_finalise(Float64, Int32, akeep, fkeep)
    info.flag < 0 && error("MA97 analyse of a stage graph: flag $(info.flag)")
    sortperm(order)
end

# MadNLPHSL's Ma97Solver, analysed with the structural order instead of MA97's own
# METIS (control.ordering = 0); MA97's own order if anything fails.
function C._direct_solver(::Type{<:MadNLPHSL.Ma97Solver}, csc::SparseMatrixCSC{T,INT},
    opt, logger, pr::C.KKTPairing) where {T,INT}
    order = try
        INT.(C._structural_order(csc, pr, _hsl_metis))
    catch err
        err isa InterruptException && rethrow()
        MadNLPHSL.@debug(logger, "structural order failed ($(sprint(showerror, err))): MA97's own")
        return MadNLPHSL.Ma97Solver(csc; opt=opt, logger=logger)
    end
    MadNLPHSL.ma97_set_num_threads(opt.ma97_num_threads)
    n = INT(csc.n)
    info = HSL.Ma97Info{T,INT}()
    control = HSL.Ma97Control{T,INT}()
    HSL.ma97_default_control(T, INT, control)
    control.print_level = opt.ma97_print_level
    control.f_arrays = 1
    control.nemin = opt.ma97_nemin
    control.ordering = INT(0)
    control.small = opt.ma97_small
    control.u = opt.ma97_u
    control.scaling = INT(opt.ma97_scaling)
    akeep, fkeep = [C_NULL], [C_NULL]
    HSL.ma97_analyse(T, INT, INT(1), n, csc.colptr, csc.rowval, C_NULL, akeep, control, info, order)
    if info.flag < 0
        HSL.ma97_finalise(T, INT, akeep, fkeep)
        MadNLPHSL.@debug(logger, "MA97 analyse with the structural order: flag $(info.flag); MA97's own")
        return MadNLPHSL.Ma97Solver(csc; opt=opt, logger=logger)
    end
    M = MadNLPHSL.Ma97Solver{T,INT}(n, csc, control, info, akeep, fkeep, opt, logger)
    finalizer(MadNLPHSL.finalize, M)
    M
end

# ---- linear_solver = :ma97 with the structural order (C.StructuralMa97) ---------
# MadNLP builds its linear solver as `T(csc; opt = default_options(T))`, having set
# the options it recognises by field name.  The options are MA97's own fields
# (generated, so they follow MadNLPHSL) plus the pairing; the "constructor" returns
# a plain Ma97Solver, so everything after it dispatches on MadNLPHSL's methods.
import MadNLP
const _MA97_FIELDS = fieldnames(MadNLPHSL.Ma97Options)
let d = MadNLPHSL.Ma97Options()
    @eval Base.@kwdef mutable struct StructuralMa97Options <: MadNLP.AbstractOptions
        $([:($f::$(fieldtype(MadNLPHSL.Ma97Options, f)) = $(getfield(d, f))) for f in _MA97_FIELDS]...)
        ma97_pairing::Any = nothing
    end
end
_ma97_options(o::StructuralMa97Options) =
    MadNLPHSL.Ma97Options(; (f => getfield(o, f) for f in _MA97_FIELDS)...)

C._ext_structural_ma97(::Val{:madnlphsl}) = true
MadNLP.default_options(::Type{C.StructuralMa97}) = StructuralMa97Options()
MadNLP.input_type(::Type{C.StructuralMa97}) = :csc
MadNLP.is_supported(::Type{C.StructuralMa97}, ::Type{T}) where {T<:AbstractFloat} =
    MadNLP.is_supported(MadNLPHSL.Ma97Solver, T)

function (::Type{C.StructuralMa97})(csc::SparseMatrixCSC; opt::StructuralMa97Options=StructuralMa97Options(),
    logger=MadNLP.MadNLPLogger(), kw...)
    o, pr = _ma97_options(opt), opt.ma97_pairing
    # the pairing indexes [variables; rows]; any other KKT (a condensed one, slacks)
    # gets MA97's own order
    (pr isa C.KKTPairing && size(csc, 1) == pr.nvar + pr.ncon) ||
        return MadNLPHSL.Ma97Solver(csc; opt=o, logger=logger)
    C._direct_solver(MadNLPHSL.Ma97Solver, csc, o, logger, pr)
end

end # module
