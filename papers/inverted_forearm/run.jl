#---------------------------------------------------------------
# Code for the simulations of the SOFFC paper (Inverted Forearm)
# Effect of the sensory precision coefficient (δ in the paper)
# Arxiv V2
#---------------------------------------------------------------

#using AppleAccelerate
using LinearAlgebra, Distributions, Random
using JLD2, LaTeXStrings

#--- Load plotting tools ---#
using CairoMakie
CairoMakie.activate!(inline=true)

#--- Load module ---#
using ContinuousTimeSOFFC

#--------------------------
# Path and backend
#--------------------------
path = @__DIR__
set_directories(@__DIR__)
mkpath(joinpath(@__DIR__, "figures"))   # the figures are saved there
import MadNLPHSL   # HSL solvers for MadNLP: MA97 when a licensed HSL is installed (see the README), MUMPS otherwise
const LINEAR_SOLVER = MadNLPHSL.HSL.LIBHSL_isfunctional() ? :ma97 : :mumps
backend = JuMPBackend(optim=:madnlp, linear_solver=LINEAR_SOLVER, helper_path=:tracing)

#using ContinuousTimeSOFFCExa
#backend = ExaBackend(linear_solver=:sweeps)

#--------------------------
# Simulation parameters
#--------------------------
Nruns = 100
δmin, δmax, nδ = 0.05^4, 200.0^4, 100
COEFFS_DELTA = let (la, lb) = log10.((δmin, δmax))
    lδ = collect(range(la, lb, length=nδ))
    exp10.(lδ) # δ values of the sweep (evolution figure)
end
DELTA_TRAJ = [2.0^4, 1.0, 0.5^4] # Three δ levels shown in the trajectory figure
Ndisc = length(COEFFS_DELTA)

#--------------------------
# User-defined parameters
#--------------------------

problem_name = "inverted_forearm_delta"

include("dynamics.jl")
include("outputs.jl")
include("costs.jl")
include("params.jl")
include("settings.jl")
include("metrics.jl")
include("figures.jl")

#----- Define main structures -----#

dim = Dimensions(N=2501, ns=4, nu=2, ny=2, nw=3)
par = build_params()
set = build_settings(dim, par)
ocp = Ocp(dim, par, set)
fun = build_funcs(dynamics, costs, outputs, ocp)

# SOOC solution as initial guess
sooc = build_sooc(ocp, fun, backend; problem_name) # build sooc problem
@time solve!(sooc; init=0.25) # solve sooc problem
is_solved(sooc) || error("Inverted forearm: the SOOC solve did not converge.")

soffc = build_soffc(ocp, fun, backend;
    problem_name=problem_name)

options = (;
    save_inifile=false,
    nlp_scaling=true,
    autoscale=false,
    tol=1e-10)

traj = Traj(soffc; n=Nruns)

#---------------------------------#
#--------- FOR TRAJECTORIES ------#
#---------------------------------#

list_soffc = []
list_traj = []

for δ in DELTA_TRAJ
    @show δ

    set_par!(soffc, δ=δ)

    reset_model!(soffc)
    @time solve!(soffc; options..., init=sooc.sol)
    is_solved(soffc) || error("Inverted forearm: SOFFC did not converge for the trajectory example at δ = $δ.")
    push!(list_soffc, deepcopy(soffc))

    @time cost, cost_std = simulate!(traj, soffc; fix_bounds=true)
    push!(list_traj, deepcopy(traj))
end

plot_trajectories(reverse(list_traj), reverse(list_soffc))

#----------------------------------------#
#--------- FOR EVOLUTION OF PARAMS ------#
#----------------------------------------#

#----- Varying δ -----#

filename_δ = path * "/results_δ.jld2"

list_δ = COEFFS_DELTA
list_unorm_ol = fill(NaN, Ndisc)
list_unorm_cl = fill(NaN, Ndisc)
list_Lnorm = fill(NaN, Ndisc)
list_Lpos = fill(NaN, Ndisc)
list_costs = fill(NaN, Ndisc)
list_solved = falses(Ndisc)

for (i, δ) in enumerate(list_δ)
    @show i δ

    set_par!(soffc, δ=δ)

    use_previous = is_solved(soffc)
    @time solve!(soffc; options..., iterative=use_previous, warm_start=use_previous, init=sooc.sol)

    list_solved[i] = is_solved(soffc)
    if list_solved[i]
        m = compute_metrics(soffc)
        list_unorm_ol[i] = m.unorm_ol
        list_unorm_cl[i] = m.unorm_cl
        list_Lnorm[i] = m.Lnorm
        list_Lpos[i] = m.Lpos
        list_costs[i] = m.cost
    else
        @warn "Inverted forearm: SOFFC did not converge at δ = $δ. The next point starts from the SOOC solution."
    end

    @save filename_δ list_δ list_unorm_ol list_unorm_cl list_Lnorm list_Lpos list_costs list_solved
end
any(list_solved) || error("Inverted forearm: no delayed-sensing sweep points converged.")

set_par!(soffc, δ=1.0)
reset_model!(soffc)

#----- Limits of the sweep (dashed lines): SOOC (δ → 0) and full information (δ → ∞) -----#

lim, soffc_full = compute_limits(ocp, sooc, backend, options; ηf=1e-6,   # ηf: P ≈ 0.2% of Σ (1e-3 is not converged)
    filename=path * "/results_limits.jld2")
@show lim

#----- Same δ sweep with full observation (light grey curves): the delayed channels plus undelayed θ, θ̇ (noise ηp/√δ, ηv/√δ) -----#

res_fullobs = sweep_fullobs(ocp, sooc, backend, options, list_δ;
    filename=path * "/results_δ_fullobs.jld2")

plot_evolution(; gain=:full, show_limits=lim !== nothing, show_fullobs=any(res_fullobs.list_solved))
