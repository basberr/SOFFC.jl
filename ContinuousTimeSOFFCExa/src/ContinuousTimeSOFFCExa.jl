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
include("utils.jl")          # code generation and the vech packing
include("problems.jl")       # ProblemData and the three problem kinds
include("nodecode.jl")       # NodeLayout, NodeCode, TailCode, symbolic predicates
include("coefficients.jl")   # physical stage derivatives shared by all formulations
include("weights.jl")        # Q, R and Qpsi, derived from the cost
include("caching.jl")        # disk and session caches of the trace
include("build.jl")          # the symbolic trace
include("pointwise.jl")       # physical coefficients for starts, projections and reports
include("engine.jl")         # the NLP layout and the boundary data
include("scaling.jl")        # optional O(1) scaling of P and S
include("oracle.jl")         # residual, Jacobian, Hessian and objective oracles
include("device_domain.jl")
include("model.jl")          # start values and the ExaModel
include("solver.jl")         # MadNLP options and build_solver
include("sweeps.jl")         # linear_solver = :sweeps: layout, options, the solver's types
include("sweeps_factor.jl")  # ... its factorisation
include("sweeps_lyap.jl")    # ... one Lyapunov block on its Schur form
include("sweeps_solve.jl")   # ... the sweeps, M^-1 and the solve
include("sweeps_inner_def.jl") # ... block-triangular defining-row elimination for Level 1
include("sweeps_inner.jl")   # ... pure-Julia 2-level block-tridiagonal LBL' solver for K_yy
include("sweeps_pcg.jl")     # ... projected PCG
include("sweeps_madnlp.jl")  # ... MadNLP's K x (threaded) and delta_w (reduced space)
include("stageblocks.jl")    # ... the stage-block algebra of noise_order = 1 (Lyapunov + Woodbury)
include("sweeps_coupled.jl") # ... with the P <- Σ coupling of noise_order = 1 (Woodbury)
include("kktorder.jl")       # the structural pivot order of the full KKT (fallback, MA97)
include("diagnostics.jl")    # gpu_readiness, check_derivatives, oracle_report
include("solution.jl")       # Solution and its accessors
include("warmstart.jl")      # complete_guess
include("restoration.jl")    # structural restoration: the flows re-solved at restoration
include("momentblocks.jl")   # noise_order = 1: the moment Newton's stage blocks, Lyapunov + Woodbury
include("momentnewton.jl")   # the moment rows re-solved along given (x, u, L); the gain update
include("gainstart.jl")      # :covariance: the start's gains from their own recursion
include("api.jl")            # solve
include("reduced/midpoint.jl")
include("reduced/interface.jl")
include("full_chance.jl")
include("regions.jl")
include("chance.jl")

function __init__()
    _ka_extension_loaded[] =
        Base.get_extension(ExaModels, :ExaModelsKernelAbstractions) !== nothing
end

end # module ContinuousTimeSOFFCExa
