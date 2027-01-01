module DiscreteTimeSOFFC

using RuntimeGeneratedFunctions
RuntimeGeneratedFunctions.init(@__MODULE__)
using LinearAlgebra
import Random
using DataInterpolations, Distributions
using Statistics: mean, std
import JuMP, Symbolics
import Ipopt, NLopt
import MadNLP
import UnoSolver
using JLD2, StringDistances
using SparseArrays
import MathOptInterface as MOI
import ADTypes
import DifferentiationInterface as DI
import ForwardDiff   # loads DI's ForwardDiff extension (DI.AutoForwardDiff)
import SparseMatrixColorings
import SparseConnectivityTracer as SCT

#--- Modelling backend, linear-solver hooks
include("backends.jl")
export AbstractBackend, JuMPBackend

#--- main codes
include("targets.jl")
export saturation, InRegion, Interval, Disk, Rectangle
include("structs.jl")
include("problem.jl")
include("utils.jl")
include("massmatrix.jl")
include("oracle.jl")
include("constraints.jl")
include("cost_to_go.jl")
include("covariance.jl")
include("noise.jl")
include("builders.jl")
include("iniguess.jl")
include("solvers.jl")
include("saveload.jl")
include("simulate.jl")

#--- Save directory ---#
const DIR_REF = Ref{String}("")

function __init__()
    DIR_REF[] = pwd()
end

"""
    set_directories(path=pwd())

Set the root directory used for warm-start files (`iniguess/`).
The `iniguess/` sub-directory is created if it does not exist.
Call this at the start of a script to control where files are read and written.
"""
function set_directories(path::String=pwd())
    DIR_REF[] = path
    mkpath(joinpath(path, "iniguess"))
    return nothing
end
export set_directories

#--- Exports ---#
export Problem, build_problem
export Iniguess, Funcs, Det, Sooc, Lqg, Soffc, Traj
export AbstractSolution, DetSolution, SoocSolution, SoffcSolution
export build_det, build_sooc, build_lqg, build_iniguess, build_soffc
export solve!, is_solved, reset_model!, simulate!, compute_cost!
export eye, blkdiag, shorten, idiag, vech, unvech, saveload, get_filename, set_par!, diagm

end # module DiscreteTimeSOFFC
