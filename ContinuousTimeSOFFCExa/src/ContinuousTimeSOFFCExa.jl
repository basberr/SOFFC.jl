# Expose the continuous-time optimal control API and load the full and reduced KKT
# implementations.

module ContinuousTimeSOFFCExa

using LinearAlgebra, SparseArrays
using KernelAbstractions
const KA = KernelAbstractions
using Symbolics
using StaticArrays
using ExaModels, MadNLP
using Polyester: @batch
import ForwardDiff
import Random
import Serialization

export saturation, solve_chance, InRegion, Interval, Disk, Rectangle
export ProblemData, DetProblem, SOOCProblem, SOFFCProblem,
    NodeCode, Engine, build_node_code, build_model, build_solver, solve,
    check_derivatives, kind_of, pack_vech, unpack_P, residual!, residual_oop,
    jacobian!, hessian!, jac_structure!, hess_structure!,
    Solution, states, controls, psdstates_cov, psdstates_cost, psd_report, weights_report,
    feedback_gain_cov, complete_guess, lqg_guess, gn_weight, final_time, times, nominal_grid, resolve!,
    params, update_params!, update_boundary!,
    scales_P, scales_S, set_scales!, autoscale!,
    gpu_readiness, clear_cache!, DEFAULT_CACHE_DIR, sweep_stats, restoration_stats, solve_continuation,
    WarmState, warm_state

include("utils.jl")
include("problems.jl")

# Shared symbolic traces and pointwise evaluation.
include("symbolic/nodecode.jl")
include("symbolic/coefficients.jl")
include("symbolic/weights.jl")
include("symbolic/caching.jl")
include("symbolic/build.jl")
include("symbolic/pointwise.jl")

# The reduced mean model also uses Engine and its initial values.
include("full/engine.jl")
include("full/parameters.jl")
include("full/resolve.jl")
include("full/scaling.jl")
include("full/oracle.jl")
include("full/device_domain.jl")
include("full/domain.jl")
include("initialization/values.jl")
include("full/model.jl")
include("full/solver.jl")

# KKT layout, shared numerical kernels and direct solvers.
include("linalg/layout.jl")
include("linalg/threading.jl")
include("linalg/lyapunov.jl")
include("linalg/stageblocks.jl")
include("linalg/blocktridiag_def.jl")
include("linalg/blocktridiag.jl")
include("linalg/blocktridiag_factor.jl")
include("linalg/blocktridiag_solve.jl")
include("linalg/kktorder.jl")

# Structured full KKT solver.
include("sweeps/solver.jl")
include("sweeps/setup.jl")
include("sweeps/factor.jl")
include("sweeps/solve.jl")
include("sweeps/pcg.jl")
include("sweeps/madnlp.jl")
include("sweeps/coupled.jl")

include("diagnostics.jl")
include("solution.jl")
include("initialization/riccati.jl")
include("initialization/warmstart.jl")
include("initialization/momentblocks.jl")
include("initialization/momentnewton.jl")
include("initialization/gainstart.jl")
include("initialization/restoration.jl")
include("initialization/restart.jl")

include("api.jl")
include("continuation.jl")
include("reduced/midpoint.jl")
include("reduced/interface.jl")
include("chance/full.jl")
include("chance/regions.jl")
include("chance/chance.jl")

function __init__()
    _ka_extension_loaded[] =
        Base.get_extension(ExaModels, :ExaModelsKernelAbstractions) !== nothing
end

end # module ContinuousTimeSOFFCExa
