module ContinuousTimeSOFFCExaExt

# Map the JuMP-facing problem to Exa, then recover the node samples used by
# simulation and plotting. Reduced solutions also retain their native grid.

import ContinuousTimeSOFFC
import ContinuousTimeSOFFCExa as CTE
using ContinuousTimeSOFFC: Det, Sooc, Soffc, Ocp, Funcs, ExaBackend,
    DetSolution, SoocSolution,
    _resolve, free_time, get_par_array, update_par, compute_cost!, saveload,
    get_filename, build_iniguess, check_psd, fix_psd_cols,
    _exa_chance, _store_soffc_solution!, SolveOptions, _midpoint_gains
import Serialization

const MadNLP = ContinuousTimeSOFFC.MadNLP

ContinuousTimeSOFFC.is_solved(sol::CTE.Solution) = CTE.is_solved(sol)
CTE.solver_stats(cfg::Union{Det,Sooc,Soffc}) = cfg.exa_stats

include("problems.jl")
include("initialization.jl")
include("restart.jl")
include("solver.jl")
include("solution.jl")

end # module ContinuousTimeSOFFCExaExt
