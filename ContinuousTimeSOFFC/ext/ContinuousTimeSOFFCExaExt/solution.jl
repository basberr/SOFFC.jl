# Store Exa results on the toolbox grid and recover gains for simulation.

# The wrapper already stores the node table. Mirror nominal_grid(::CTE.Solution).
function CTE.nominal_grid(sol::Union{DetSolution,SoocSolution,ContinuousTimeSOFFC.SoffcSolution})
    nlp = sol.nlp
    isnothing(nlp) && throw(ArgumentError("nominal_grid requires method=:reduced_kkt"))
    P = isnothing(nlp.P) ? nothing : sol.p
    S = isnothing(nlp.S) ? nothing : sol.s
    Σ = isnothing(nlp.Σ) ? nothing : sol.σ
    L = isnothing(nlp.L) ? nothing : stack(nlp.L,sol.t)
    (;sol.t,sol.x,sol.u,P,S,Σ,L)
end

# Failed free-time iterates may have no finite horizon for a time grid.
function _exa_times(sol)
    isfinite(sol.tf) && return collect(CTE.times(sol))
    t = fill(NaN, size(sol.x, 2))
    t[1] = 0.0
    return t
end

function _chance_solution(result)
    CTE.is_solved(result) || @warn "ExaBackend: chance solve returned $(result.status), violation $(result.violation)"
    return result.solution
end

function _solve_openloop!(cfg,b,opts;chol=false,autoscale=false)
    _check_common(cfg,opts;chol)
    kind = cfg isa Det ? :det : :sooc
    result = _exa_run!(cfg,kind,b,opts;autoscale)
    chance = kind === :sooc && _exa_chance(b, cfg.data)
    return _store_exa_openloop!(cfg, result; chance, opts.save_inifile)
end

function _store_exa_openloop!(cfg, result; chance, save_inifile)
    sol = chance ? _chance_solution(result) : result
    xopt,tsopt = sol.x,_exa_times(sol)
    uopt = isnothing(sol.nlp) ? _from_exa_u(sol.u) : CTE.nominal_grid(sol).u
    cfg.solved = CTE.is_solved(result)
    save = cfg.solved && save_inifile
    if cfg isa Det
        cfg.sol = DetSolution(xopt,uopt,tsopt,sol.tf,sol.nlp)
        save && saveload(get_filename(cfg);xopt,uopt,tsopt)
    else
        popt = sol.P
        if save
            check_psd(popt) || (popt = fix_psd_cols(popt))
            saveload(get_filename(cfg);xopt,uopt,popt,tsopt)
        end
        cfg.sol = SoocSolution(xopt,uopt,popt,tsopt,sol.tf,sol.nlp)
    end
    save && !chance && _save_warm(cfg,sol)
    # Invalid free-time iterates may have no native midpoint trajectory.
    if cfg.discretization === :implicit_midpoint
        cfg.cost = result.objective
    else
        compute_cost!(cfg)
    end
    nothing
end

ContinuousTimeSOFFC._solve_det!(det::Det,b::ExaBackend,opts::SolveOptions) =
    _solve_openloop!(det,b,opts)
ContinuousTimeSOFFC._solve_sooc!(sooc::Sooc,b::ExaBackend,opts::SolveOptions;
    chol::Bool=false,autoscale=:auto) = _solve_openloop!(sooc,b,opts;chol,autoscale)

# Implicit Euler applies stage k at node k+1, duplicating stage 1 at node 1.
# Reduced feedback uses the sampled policy, including one-sided limits at jumps.
function _exa_gains(sol, grid)
    L = if isnothing(grid)
        stages = CTE.feedback_gains(sol)
        [stages[:, :, max(j-1, 1)] for j in axes(sol.x, 2)]
    else
        [grid.L[:, :, j] for j in axes(grid.L, 3)]
    end
    K = CTE.kalman_gains(sol)
    return L, [K[:, :, j] for j in axes(K, 3)]
end

function ContinuousTimeSOFFC._solve_soffc!(soffc, b::ExaBackend, opts::SolveOptions; chol, autoscale)

    _check_common(soffc, opts; chol)
    result = _exa_run!(soffc, :soffc, b, opts; autoscale)
    if _exa_chance(b,soffc.data)
        soffc.chance = Base.structdiff(result, (; solution=nothing))
        sol = _chance_solution(result)
    else
        sol = result
    end
    _store_exa_soffc!(soffc, sol, CTE.is_solved(result) && opts.save_inifile; result)
    return nothing
end

function _store_exa_soffc!(soffc, sol, save; result=sol)
    grid = isnothing(sol.nlp) ? nothing : CTE.nominal_grid(sol)
    xopt = sol.x
    uopt = isnothing(grid) ? _from_exa_u(sol.u) : grid.u
    tsopt = _exa_times(sol)
    T_val = CTE.final_time(sol)
    popt = sol.P
    # Only Riccati formulations supply S.
    S = isnothing(grid) ? sol.S : grid.S
    sopt = isnothing(S) || isempty(S) ? nothing : S
    σopt = isnothing(grid) ? (_covariance(sol.engine.prob) ? sol.Σ : nothing) : grid.Σ
    if isempty(popt)
        # A failed reduced rollout has no moments from which to recover gains.
        soffc.sol = ContinuousTimeSOFFC.SoffcSolution(xopt, uopt, popt, sopt,
            nothing, tsopt, T_val, sol.nlp)
        soffc.lqg = nothing
    else
        gains = _exa_gains(sol, grid)
        _store_soffc_solution!(soffc, xopt, uopt, tsopt, T_val, sopt, popt, σopt;
            save, gains, nlp=sol.nlp)
        save && isnothing(soffc.chance) && _save_warm(soffc, sol)
    end
    soffc.cost = result.objective
    soffc.solved = CTE.is_solved(result)
    @info "Total cost $(soffc.cost) with direct SOFFC solving (ExaBackend)"
    return nothing
end
