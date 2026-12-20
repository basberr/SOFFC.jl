# From the repository root
# julia -t2 --project=ContinuousTimeSOFFCExa/test ContinuousTimeSOFFCExa/test/experiments/planar_arm_chance.jl
# Optional arguments are noise_order and sensory noise in degrees, e.g. 1 0.05.
module PlanarArmChance

using ContinuousTimeSOFFCExa, LinearAlgebra, MadNLP, Test
include("../problems/planar_arm.jl")
const Arm = PlanarArmProblem

const probability = 0.95                 # per side, per state, per node
const κ = 1.6448536269514722             # standard normal 95th percentile
const variance_floor = 1e-12
const chance_tol = 1e-6
const opts = (; method=:reduced_kkt, gain_policy=:eliminated, tol=1e-8, max_iter=250)

function problem(x0, noise_order; η_deg=5.0)
    d = Arm.data(deg2rad(η_deg), 0.0; x0)
    SOFFCProblem(d, Arm.f_explicit, Arm.G_rhs, Arm.g_obs, Arm.H_obs, Arm.ell, Arm.phi;
                 formulation=:covariance, noise_order)
end

# Split 10% failure probability equally between the two tails.
box_events() = (;chance_bounds=2probability-1, variance_floor)

# Recompute the signed margins independently from the returned trajectory.
# Columns of the result index the 18 lower and then the 18 upper bounds.
function margins(d, s)
    ids = findall(!iszero, pack_vech(Matrix(1.0I, d.nx, d.nx)))
    σ = sqrt.(s.P[ids,:] + s.Σ[ids,:] .+ variance_floor)
    permutedims([d.x_lb .- s.x .+ κ .* σ; s.x .- d.x_ub .+ κ .* σ])
end

function report(d, s, status, objective, history, wall)
    iterations = sum(h.iter for h in history)
    seconds = sum(h.time for h in history)
    println((; status, objective, solves=length(history), iterations, seconds,
             sec_per_iter=seconds/max(1,iterations), wall))
    flush(stdout)
    @assert status === :SOLVE_SUCCEEDED
    @assert psd_report(s).ok
    @assert norm(s.x[1:4,end] - Arm.XF[1:4], Inf) < 1e-6
    c = margins(d, s)
    worst, index = findmax(c)
    println((; worst, index, violations=count(>(chance_tol), c),
             lower_states=findall(>(chance_tol), vec(maximum(c[:,1:d.nx]; dims=1))),
             upper_violations=count(>(chance_tol), c[:,d.nx+1:end])))
    flush(stdout)
    c
end

function compare(p0, p; update=:auto, penalty=10.0, max_outer=150)
    d = p.data
    # Include every seed solve in the full workflow, even on a warmed run.
    seed_wall = @elapsed begin
        det = solve(DetProblem(p0.data, Arm.f_explicit, Arm.ell, Arm.phi);
                    linear_solver=:blocktridiag, u_guess=zeros(Arm.NU, Arm.N-1), tol=1e-8, max_iter=300)
        @assert det.status === :SOLVE_SUCCEEDED
        guess = (; det.x, det.u)
        seconds, iterations = det.time, det.iter
        if p.noise_order == 1
            guess = solve(p0; opts..., guess, substeps=fill(2,d.N-1))
            @assert guess.status === :SOLVE_SUCCEEDED
            seconds += guess.time
            iterations += guess.iter
        end
    end
    wall = @elapsed base = solve(p; opts..., guess, substeps=fill(2,d.N-1))
    initial = report(d, base, base.status, base.objective, (base,), wall)
    baseline_wall = seed_wall + wall

    # Start near the converged nominal trajectory and its active bounds.
    warm = ContinuousTimeSOFFCExa._warm_opts(true, nothing, opts.tol)
    wall = @elapsed r = solve_chance(p; opts..., box_events()..., guess=base,
        substeps=2, chance_update=update, chance_tol, penalty, max_outer, warm...)
    println((; r.violation, r.residual, r.price_residual,
             mixed=count(h -> h.update === :anderson, r.history),
             final_tol=last(r.history).inner_tol))
    @assert last(r.history).inner_tol == opts.tol
    s = r.solution
    final = report(d, s, r.status, r.objective, r.history, wall)
    @assert isapprox(vec(final), r.margins; atol=1e-10, rtol=0)
    @assert maximum(initial) > chance_tol && maximum(final) <= chance_tol
    seconds += base.time + sum(h.time for h in r.history)
    iterations += base.iter + sum(h.iter for h in r.history)
    println((; workflow_wall=baseline_wall+wall, seconds, iterations,
             sec_per_iter=seconds/max(1,iterations)))
    println((; cost_increase_pct=100*(r.objective/base.objective-1),
             max_angle_change=maximum(abs, s.x[1:2,:]-base.x[1:2,:]),
             max_excitation_change=maximum(abs, s.x[11:16,:]-base.x[11:16,:]),
             max_gain_change=maximum(abs, s.L-base.L),
             rms_command_change=norm(s.u-base.u)/sqrt(length(s.u))))
    flush(stdout)
    r
end

function main(noise_order=0; η_deg=5.0, update=:auto, kwargs...)
    noise_order in (0,1) || throw(ArgumentError("choose noise order 0 or 1"))
    BLAS.set_num_threads(1)
    println((; julia=VERSION, madnlp=pkgversion(MadNLP), threads=Threads.nthreads(), noise_order, η_deg, update))
    # Three activations and their excitations have zero mean but nonzero variance.
    paper = problem(Arm.X0, 0; η_deg)
    @test_throws "path chance constraint violated at the fixed initial state" solve_chance(
        paper; opts..., box_events()..., chance_update=update)

    # Rebalance all six muscles. Use exactly the same start in both solves.
    a = Arm.rest_activation(Arm.Q0; lower=0.01)
    x0 = [Arm.Q0; zeros(2); a; a; Arm.Q0]
    @assert norm(Arm.muscletorque(x0)) < 1e-6
    p0 = problem(x0, 0; η_deg)
    p = noise_order == 0 ? p0 : problem(x0, 1; η_deg)
    compare(p0, p; update, kwargs...)   # compile before measuring
    compare(p0, p; update, kwargs...)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(parse(Int,get(ARGS,1,"0")); η_deg=parse(Float64,get(ARGS,2,"5.0")))
end
end
