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

# Qualified to avoid name conflicts when both continuous-time packages are loaded.
public build_iniguess, is_solved, solver_stats, feedback_gains, kalman_gains, can_resolve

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

# Symbolic traces, derivatives and code generation.
include("symbolic/nodecode.jl")
include("symbolic/codegen.jl")
include("symbolic/coefficients.jl")
include("symbolic/weights.jl")
include("symbolic/trace_key.jl")
include("symbolic/moments.jl")
include("symbolic/build.jl")
include("symbolic/pointwise.jl")

# Shared engine state, numerical evaluation and solver configuration.
include("caching.jl")
include("evaluation.jl")
include("engine.jl")
include("parameters.jl")
include("callbacks.jl")
include("solver.jl")
include("initialization/values.jl")

# Full KKT model and solver.
include("full/scaling.jl")
include("full/oracle.jl")
include("full/device_domain.jl")
include("full/domain.jl")
include("full/model.jl")
include("full/solver.jl")

# KKT layout, shared numerical kernels and direct solvers.
include("linalg/schur.jl")
include("linalg/layout.jl")
include("linalg/threading.jl")
include("linalg/lyapunov.jl")
include("linalg/stageblocks.jl")
include("linalg/blocktridiag_def.jl")
include("linalg/blocktridiag.jl")
include("linalg/blocktridiag_factor.jl")
include("linalg/blocktridiag_solve.jl")
include("linalg/chain.jl")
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
include("initialization/iniguess.jl")
include("initialization/momentblocks.jl")
include("initialization/momentnewton.jl")
include("initialization/gainstart.jl")
include("initialization/restoration.jl")
include("initialization/restart.jl")

include("api.jl")
include("resolve.jl")
include("reduced/midpoint.jl")
include("reduced/interface.jl")
include("reduced/solution.jl")
include("chance/regions.jl")
include("chance/native_region.jl")
include("constraints.jl")
include("chance/full.jl")
include("chance/chance.jl")

function __init__()
    _ka_extension_loaded[] =
        Base.get_extension(ExaModels, :ExaModelsKernelAbstractions) !== nothing
end

end # module ContinuousTimeSOFFCExa
