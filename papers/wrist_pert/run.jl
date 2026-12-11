
#using AppleAccelerate
using LinearAlgebra
using Dates, Distributions, Random

#--- Load plotting tools ---#
using CairoMakie
CairoMakie.activate!(inline=true)

#--- Load module ---#
import MadNLPHSL   # HSL solvers for MadNLP: MA97 when a licensed HSL is installed (see the README), MUMPS otherwise
const LINEAR_SOLVER = MadNLPHSL.HSL.LIBHSL_isfunctional() ? :ma97 : :mumps
using DiscreteTimeSOFFC
set_directories(@__DIR__) # save inifiles in this directory
mkpath(joinpath(@__DIR__, "figures"))   # the figures are saved there

#--------------------------
# User-defined parameters
#--------------------------

# Build compiled user-defined functions
backend = JuMPBackend(optim=:madnlp, linear_solver=LINEAR_SOLVER, helper_path=:tracing)

const problem_name = "wrist_pert_disc"

include("dynamics.jl") # Define the dynamics, f and G 
include("outputs.jl") # Define the outputs, g and H 
include("costs.jl") # Define the costs, integral and terminal
include("params.jl") # Define the tunable (scalar) parameters
include("settings.jl") # Define the overall settings
include("figures.jl")  # Define the specific result figures for this problem
isfile(joinpath(@__DIR__, "export_data.jl")) && include("export_data.jl") # CSV export of the figure data (needs CSV and DataFrames), optional

#----- Define main structures -----#

# Define the dimensions of the optimal control problem SOFFC
# s = [θ, θ̇, a₁, a₂, e₁, e₂, θ_prop, θ_vis, θ̇_prop] (position sensed by proprioception and vision, velocity by proprioception only, same delays)
# nξ = 1: ξ = 1 pushed, ξ = 0 unpushed
dim = Dimensions(N=501, ns=9, nξ=1, nu=2, ny=3, nw=7);

# Parameters (disturbance of the simulated condition)
par = create_params()

# Define the settings
set = build_settings(dim, par);

# push onsets (s) from t=0
# Start-target exit of the reference and BL mean (137 ms) + the measured onset times 144/276/452 ms
# from the start-target exit (see paper's Table)
tpert = Dict(0.0 => 0.0, 0.3 => 0.28, 0.6 => 0.41, 0.9 => 0.59)

# General struct for optimal control problem
ocp = Ocp(dim, par, set);

# Build compiled user-defined functions
fun = build_funcs(dynamics, costs, outputs, ocp; filter_exact=false, semi_implicit=false);

#---- Solve ----#
options = (;
    save_inifile=true,
    iterative=false,
    nlp_scaling=true,
    autoscale=true,
    warm_start=true,
    tol=1e-8,
    max_iter=300,
    print_iter=true)

# Deterministic solve
det = build_det(ocp, fun, backend; problem_name)
solve!(det; init=0.0)
is_solved(det) || error("Wrist perturbation: the deterministic solve did not converge.")

# Sooc solve
sooc = build_sooc(ocp, fun, backend; problem_name=problem_name)
solve!(sooc; init=det.sol, options...)
is_solved(sooc) || error("Wrist perturbation: the SOOC solve did not converge.")

# Build initial instance of Soffc struct
soffc = build_soffc(ocp, fun, backend; problem_name=problem_name);

#------ Effect of timing (compare with exp data) ------#
listdpert = [0.0, 0.3, 0.6, 0.9]
# co-contraction is averaged over the whole trial, from 0 to T, as in run_continuous.jl
const CC_WINDOW = (0.0, par.T)
listCoCont, listCoContMax = Float64[], Float64[] # planned mean trajectory: mean and max co-contraction a₁ + a₂ in CC_WINDOW
listCoContSim, listCoContMaxSim = Float64[], Float64[] # simulated trials: mean over CC_WINDOW and trials, mean of the per-trial max
condres = [] # per condition (BL, Early, Mid, Late), each with its own plan: simulated trials (half unpushed, half pushed) and parameters
cfres = Dict{Float64,Any}() # the BL plan hit by the push of each condition (same push, no anticipation): (traj, par)
const COUNTERFACTUAL = false # true: also simulate the BL plan hit by each push (cfres; not plotted)
const NTRIALS = 5000 # simulated trials per condition: half unpushed, half pushed (Δ = mean pushed − mean unpushed)

for (k, dpert) in enumerate(listdpert)
    @show dpert
    if dpert == 0.0
        set_par!(soffc; Apert=0.0, tpert=tpert[dpert])
    else
        set_par!(soffc; Apert=0.4, tpert=tpert[dpert])
    end
    # initial guess: the saved solution (:file), then the previous condition's solution, then det.sol, then the open-loop (SOOC) solution
    inis = k == 1 ? (:file, det.sol, sooc.sol) : (:file, prevsol, det.sol, sooc.sol)
    for ini in inis
        solve!(soffc; init=ini, options...)
        is_solved(soffc) && break
        @warn "dpert = $dpert: no convergence from $(ini isa Symbol ? ini : ini === sooc.sol ? "sooc.sol" : ini === det.sol ? "det.sol" : "the previous condition")"
    end
    is_solved(soffc) || error("Wrist perturbation: SOFFC did not converge for dpert = $dpert after all initial guesses.")
    global prevsol = deepcopy(soffc.sol)
    # Co-contraction of the planned mean trajectory: mean and max in the movement window
    a₁, a₂ = soffc.sol.x[3, :], soffc.sol.x[4, :]
    iplan = CC_WINDOW[1] .<= soffc.sol.t .<= CC_WINDOW[2]
    push!(listCoCont, mean((a₁.+a₂)[iplan]))
    push!(listCoContMax, maximum((a₁.+a₂)[iplan]))

    # Traj struct to hold n simulated trajectories
    traj = Traj(soffc; n=NTRIALS)
    # Plot trajectories: half unperturbed (ξ = 0), half perturbed (ξ = 1)
    ξ0 = zeros(dim.nξ, traj.n)
    ξ0[:, (traj.n÷2+1):end] .= 1.0
    simulate!(traj, soffc; ff_control=false, ξ0=ξ0, fix_bounds=true) # on the solver grid (dt = T/(N-1))
    # noise-free twins (one unpushed, one pushed): the response to the push without Monte-Carlo noise
    trnf = Traj(soffc; n=2)
    simulate!(trnf, soffc; ff_control=false, ξ0=[0.0 1.0], fix_bounds=true, sim_par=(σₐ=0.0, σₘ=0.0, ω=0.0, η1=0.0, η2=0.0, η3=0.0))
    push!(condres, (traj=traj, par=soffc.ocp.par, L=deepcopy(soffc.lqg.L), ubar=copy(soffc.sol.u), xbar=copy(soffc.sol.x), tsol=copy(soffc.sol.t), trnf=trnf))
    # counterfactual: the BL plan (no anticipatory co-contraction) hit by the push of each condition at the same onset
    # (plant only, through sim_par; the controller keeps the BL plan): same push, less co-contraction
    if COUNTERFACTUAL && dpert == 0.0
        for d in (0.3, 0.6, 0.9)
            trcf = Traj(soffc; n=traj.n)
            simulate!(trcf, soffc; ff_control=false, ξ0=ξ0, fix_bounds=true, sim_par=(Apert=0.4, tpert=tpert[d]))
            cfres[d] = (traj=trcf, par=DiscreteTimeSOFFC.update_par(soffc.ocp.par; Apert=0.4, tpert=tpert[d]))
        end
    end
    # Co-contraction of the simulated trials (with feedback corrections): mean over the movement window and trials, and
    # mean of the per-trial max
    iw = CC_WINDOW[1] .<= traj.t .<= CC_WINDOW[2]
    acc = traj.xs[3, iw, :] .+ traj.xs[4, iw, :] # time × trials
    push!(listCoContSim, mean(acc))
    push!(listCoContMaxSim, mean(maximum(acc; dims=1)))
    @show listCoCont[end], listCoContSim[end], listCoContMax[end], listCoContMaxSim[end]

    println("-------------")
end

# Conditions side by side (columns BL, Early, Mid, Late): position, velocity, a₁ (flexor), a₂ (extensor), mean ± SD
plot_conditions(condres, soffc; muscles=:combined) # alternative: a₁ − a₂ and a₁ + a₂ (conditions_cc)
# Effect of the push (mean pushed − mean unpushed ± SE), conditions overlaid: position, velocity, Δe₁, Δe₂ (EMG = e)
plot_deviation_act(condres, soffc; act=:e, spread=:se)

# Mean co-contraction in the movement window against the paper (Table 2, CI in % max, all trials): data in black, model
# in red (with feedback and planned) on a right axis scaled by CI = c·(a₁ + a₂) (raw proportions), and the model–data
# correlations
exp_data_mean, exp_data_mean_sd = [5.5, 8.1, 9.0, 10.9], [2.9, 4.1, 3.5, 3.5]
exp_data_max, exp_data_max_sd = [17.9, 25.8, 29.7, 35.1], [5.9, 8.4, 7.7, 8.5]
length(listdpert) == 4 && plot_cocont_fit(listCoCont, listCoContMax, listCoContSim, listCoContMaxSim, soffc; stats=(:mean,), # mean only: A across conditions, B model vs data
    data_mean=exp_data_mean, data_mean_sd=exp_data_mean_sd, data_max=exp_data_max, data_max_sd=exp_data_max_sd)

# Export the data of the figures (CSV, long format) to figure_data/, described in figure_data/README.md
@isdefined(export_figure_data) && length(listdpert) == 4 && export_figure_data(condres, cfres, soffc; cc_window=CC_WINDOW, planned_mean=listCoCont,
        planned_max=listCoContMax, data_mean=exp_data_mean, data_mean_sd=exp_data_mean_sd, data_max=exp_data_max, data_max_sd=exp_data_max_sd)

nothing
