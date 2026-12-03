#---------------------------------------------------------------
# Code for the simulations of the SOFFC paper (Planar Arm)
#---------------------------------------------------------------

#using AppleAccelerate
using LinearAlgebra, Distributions, Random
import JuMP, Ipopt
using JLD2, LaTeXStrings

#--- Load plotting tools ---#
using CairoMakie
CairoMakie.activate!(inline=true)

#--- Load module ---#
using ContinuousTimeSOFFC
#using ContinuousTimeSOFFCExa   # loads the ExaBackend extension
import MadNLPHSL   # HSL solvers for MadNLP: MA97 when a licensed HSL is installed (see the README), MUMPS otherwise
const LINEAR_SOLVER = MadNLPHSL.HSL.LIBHSL_isfunctional() ? :ma97 : :mumps

# Set path to store the results (iniguess & figures)
set_directories(@__DIR__)
mkpath(joinpath(@__DIR__, "figures"))   # the figures are saved there

# Build compiled user-defined functions
backend = JuMPBackend(optim=:madnlp, linear_solver=LINEAR_SOLVER, helper_path=:tracing)
#backend = ExaBackend(linear_solver=:sweeps) # or LINEAR_SOLVER; :sweeps itself uses HSL for its inner solves when licensed

#--------------------------
# User-defined parameters 
#--------------------------

problem_name = "planar_arm"

include("dynamics.jl") # Define the dynamics, f and G
include("outputs.jl") # Define the outputs, g and H
include("costs.jl") # Define the costs, integral and terminal
include("params.jl") # Define the tunable (scalar) parameters
include("settings.jl") # Define the overall settings
include("figures.jl") # Define functions to plot the results

# Define the dimensions of the optimal control problem SOFFC
dim = Dimensions(N=376, ns=18, nu=6, ny=2, nw=8)

# Create the parameters
par = build_params()

# Define the settings 
set = build_settings(dim, par)

# general struct for optimal control problem
ocp = Ocp(dim, par, set)

fun = build_funcs(dynamics, costs, outputs, ocp)

# Deterministic solution + LQG completion as initial guess
#det = build_det(ocp, fun, backend; problem_name) # build deterministic problem
#@time solve!(det; init=0.0) # solve deterministic problem with u=0.0 as initial guess

soffc = build_soffc(ocp, fun, backend; problem_name)

soffc_opts = (;   # solve! options (see solve!)
    save_inifile=false,
    nlp_scaling=false,
    autoscale=true,
    warm_start=false,
    tol=1e-8,
    iterative=false)

# Compute solutions for different parameters
results = []
list_Apert = [0.0, 300.0] # NF or DF magnitude
list_eta = [deg2rad(0.05), deg2rad(5.0)] # Observation noise magnitude

init = :file # det.sol

for eta in list_eta

    list_cocont = []
    list_coact = []
    list_stiffness = []
    list_stiffness_x = []
    list_stiffness_y = []
    list_fbgain = []
    list_fbgain_pos = []
    list_fbgain_vel = []

    set_par!(soffc; η=eta)
    path = @__DIR__
    η = shorten(soffc.ocp.par.η)

    for Apert in list_Apert

        set_par!(soffc; Apert=Apert)

        println("Iteration: Apert = $(Apert), η = $(η)")

        Ap = shorten(Apert)
        filename = path * "/results_continuous_eta=$(η)_Apert=$(Ap).jld2"

        @time solve!(soffc; soffc_opts..., init=init)
        is_solved(soffc) || error("Planar arm: SOFFC did not converge for Apert = $Apert, η = $eta.")

        (; ns, nx, nc, nu, nw, nξ, N) = soffc.ocp.dim

        (; k0, k, b0, b, r1, r2, r3, r4, r5, r6, a1, a2, a3, a4, a5, a6, a7, a8,
            lml01, lml02, lml03, lml04, lml05, lml06) = soffc.ocp.par

        # s = q₁, q₂, q̇₁, q̇₂, a₁, a₂, a₃, a₄, a₅, a₆, e₁, e₂, e₃, e₄, e₅, e₆, zq₁, zq₂
        aopt = soffc.sol.x[5:10, :]

        # Moment arm matrix
        A = [a1 a2 0 0 a5 a6; 0 0 a3 a4 a7 a8]'

        # Compute joint stiffness and damping
        Ku = [k0 * ones(nu) + diagm(k * ones(nu)) * aopt[:, j] for j = 1:(N-1)]
        Bu = [b0 * ones(nu) + diagm(b * ones(nu)) * aopt[:, j] for j = 1:(N-1)]
        jointstiffness = [A' * diagm(Ku[j]) * A for j = 1:(N-1)]

        (; l₁, l₂) = soffc.ocp.par
        J(q₁, q₂) = [-l₂*sin(q₁ + q₂)-l₁*sin(q₁) -l₂*sin(q₁ + q₂); l₂*cos(q₁ + q₂)+l₁*cos(q₁) l₂*cos(q₁ + q₂)]

        q₁opt, q₂opt = soffc.sol.x[1, :], soffc.sol.x[2, :]
        cartesianstiffness = [inv(J(q₁opt[i], q₂opt[i]))' * jointstiffness[i] * inv(J(q₁opt[i], q₂opt[i])) for i = 1:(N-1)]

        # Compute cocontraction
        coact1 = min.(aopt[1, :], aopt[2, :])
        coact2 = min.(aopt[3, :], aopt[4, :])
        coact3 = min.(aopt[5, :], aopt[6, :])

        cocont1 = mean(aopt[1, :] + aopt[2, :])
        cocont2 = mean(aopt[3, :] + aopt[4, :])
        cocont3 = mean(aopt[5, :] + aopt[6, :])

        mean_cocont = (1 / 3) * mean(cocont1 + cocont2 + cocont3)
        mean_coact = (1 / 3) * mean(coact1 + coact2 + coact3)

        mean_stiffness = mean([tr(cartesianstiffness[j]) for j = 1:(N-1)])
        mean_stiffness_x = mean([cartesianstiffness[j][1, 1] for j = 1:(N-1)])
        mean_stiffness_y = mean([cartesianstiffness[j][2, 2] for j = 1:(N-1)])

        cocont = mean_cocont
        coact = mean_coact
        stiffness = mean_stiffness
        stiffness_x = mean_stiffness_x
        stiffness_y = mean_stiffness_y

        meanabs_L = mean(map(x -> abs.(x), soffc.lqg.L))
        fbgain = mean(meanabs_L) # mean total absolute feedback gain

        fbgain_pos = mean(meanabs_L[:, 1:2]) # mean positional feedback gain
        fbgain_vel = mean(meanabs_L[:, 3:4]) # mean velocity feedback gain

        @save filename cocont coact stiffness stiffness_x stiffness_y fbgain fbgain_pos fbgain_vel

        push!(list_cocont, cocont)
        push!(list_coact, coact)
        push!(list_stiffness, stiffness)
        push!(list_stiffness_x, stiffness_x)
        push!(list_stiffness_y, stiffness_y)
        push!(list_fbgain, fbgain)
        push!(list_fbgain_pos, fbgain_pos)
        push!(list_fbgain_vel, fbgain_vel)

        traj = Traj(soffc; n=100)
        simulate!(traj, soffc; ff_control=false, force_discretization=true, adaptive=true, fix_bounds=true)

        # Replay the NF policy in the DF while its own gains and plant model are active.
        nf_in_df = if iszero(Apert)
            counterfactual = Traj(soffc; n=5)
            simulate!(counterfactual, soffc; force_discretization=true, adaptive=true, fix_bounds=true,
                sim_par=(Apert=last(list_Apert),))
            counterfactual
        end
        push!(results, (; eta, Apert, sol=soffc.sol, traj, nf_in_df))

        filename_traj = path * "/results_continuous_traj_paper.jld2"
        list_traj = [result.traj for result in results]
        @save filename_traj list_traj results

    end

end

plot_evolution()
plot_trajectories(par, dim, results)
