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

# Order matters only where a struct is named in a later signature.
include("utils.jl")                        # code generation and the vech packing
include("problems.jl")                     # ProblemData and the three problem kinds
include("symbolic/nodecode.jl")            # NodeLayout, NodeCode, TailCode, symbolic predicates
include("symbolic/coefficients.jl")        # physical stage derivatives shared by all formulations
include("symbolic/weights.jl")             # Q, R and Qpsi, derived from the cost
include("symbolic/caching.jl")             # disk and session caches of the trace
include("symbolic/build.jl")               # the symbolic trace
include("symbolic/pointwise.jl")           # physical coefficients for starts, projections and reports
include("full/engine.jl")                  # the NLP layout and the boundary data
include("full/scaling.jl")                 # optional O(1) scaling of P and S
include("full/oracle.jl")                  # residual, Jacobian, Hessian and objective oracles
include("full/device_domain.jl")
include("full/model.jl")                   # start values and the ExaModel
include("full/solver.jl")                  # MadNLP options and build_solver
include("sweeps/solver.jl")                # linear_solver = :sweeps: layout, options, the solver's types
include("sweeps/factor.jl")                # ... its factorisation
include("linalg/lyapunov.jl")              # ... one Lyapunov block on its Schur form
include("sweeps/solve.jl")                 # ... the sweeps, M^-1 and the solve
include("linalg/blocktridiag_def.jl")      # ... block-triangular defining-row elimination for Level 1
include("linalg/blocktridiag.jl")          # ... pure-Julia 2-level block-tridiagonal LBL' solver for K_yy
include("sweeps/pcg.jl")                   # ... projected PCG
include("sweeps/madnlp.jl")                # ... MadNLP's K x (threaded) and delta_w (reduced space)
include("linalg/stageblocks.jl")           # ... the stage-block algebra of noise_order = 1 (Lyapunov + Woodbury)
include("sweeps/coupled.jl")               # ... with the P <- Σ coupling of noise_order = 1 (Woodbury)
include("linalg/kktorder.jl")              # the structural pivot order of the full KKT (fallback, MA97)
include("diagnostics.jl")                  # gpu_readiness, check_derivatives, oracle_report
include("solution.jl")                     # Solution and its accessors
include("initialization/warmstart.jl")     # complete_guess
include("initialization/restoration.jl")   # structural restoration: the flows re-solved at restoration
include("initialization/momentblocks.jl")  # noise_order = 1: the moment Newton's stage blocks, Lyapunov + Woodbury
include("initialization/momentnewton.jl")  # the moment rows re-solved along given (x, u, L); the gain update
include("initialization/gainstart.jl")     # :covariance: the start's gains from their own recursion
include("api.jl")                          # solve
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
