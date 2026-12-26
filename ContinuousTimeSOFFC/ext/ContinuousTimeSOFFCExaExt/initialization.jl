# Transfer controls, gains and moment guesses between the two grid conventions.

# Main-toolbox controls are node-indexed (nu×N) with u[:,1] == u[:,2] under
# :euler_implicit; Exa's are stage-indexed (nu×(N-1)), column t acting at node t+1.
_to_exa_u(u) = u[:, 2:end]
_from_exa_u(U) = hcat(U[:, 1], U)
_midpoint_controls(u::AbstractMatrix) = @views (u[:,1:end-1] .+ u[:,2:end]) ./ 2
_midpoint_controls(ini::ContinuousTimeSOFFC.Iniguess) =
    isnothing(ini.u_mid) ? _midpoint_controls(ini.u) : ini.u_mid
_midpoint_controls(sol::ContinuousTimeSOFFC.AbstractSolution) =
    isnothing(sol.nlp) ? _midpoint_controls(sol.u) : sol.nlp.u.values

# A direct Exa solve can start from a toolbox solution, including a JuMP
# trajectory on a different grid. Only transfer held gains on their own grid.
function CTE.build_iniguess(prob::CTE.AbstractOptimalControlProblem, sol::ContinuousTimeSOFFC.AbstractSolution;
    method=:full_kkt, tf_guess=nothing)
    method in (:full_kkt, :reduced_kkt) || throw(ArgumentError("unknown KKT method $method"))
    d = prob.data
    size(sol.x,1) >= d.nx && size(sol.u,1) == d.nu ||
        throw(DimensionMismatch("solution dimensions do not match the target problem"))
    tf = d.Tmin < d.Tmax ? clamp(something(tf_guess, sol.T), d.Tmin, d.Tmax) : d.T
    t = collect(range(0., tf; length=d.N))
    same = length(sol.t) == d.N && sol.t ≈ t
    sample(A) = same ? A : ContinuousTimeSOFFC.interp(sol.t, A, t)
    x = clamp.(sample(sol.x[1:d.nx,:]), d.x_lb, d.x_ub)
    nodes = clamp.(sample(sol.u), d.u_lb, d.u_ub)
    if method === :reduced_kkt
        native = same && !isnothing(sol.nlp)
        u = native ? clamp.(sol.nlp.u.values, d.u_lb, d.u_ub) : _midpoint_controls(nodes)
        L = native && _covariance(prob) && size(sol.x,1) == d.nx ? _midpoint_gains(sol) : nothing
        return isnothing(L) ? (; x, u, tf) : (; x, u, tf, L)
    end
    u = _to_exa_u(nodes)
    prob isa CTE.DetProblem && return (; x, u, tf)
    if size(sol.x,1) == d.nx
        if prob isa CTE.SOOCProblem && sol isa SoocSolution && !isempty(sol.p)
            return (; x, u, tf, P=sample(sol.p))
        elseif prob isa CTE.SOFFCProblem && sol isa ContinuousTimeSOFFC.SoffcSolution && !isempty(sol.p)
            if _covariance(prob) && same && !isnothing(sol.L) && !isnothing(sol.σ)
                return (; x, u, tf, P=sol.p, Σ=sol.σ, L=sol.L[:,:,2:end])
            elseif !iszero(sol.s)
                return (; x, u, tf, P=sample(sol.p), S=sample(sol.s))
            end
        end
    end
    CTE.complete_guess(prob, x, u; tf)
end

# Retain the native midpoint samples and the physical horizon on transfer.
# Only full KKT needs initial values for the moment variables.
function _exa_guess(prob, ini, u, reduced; gain_policy=:explicit)
    x, tf = ini.x, ini.t[end]
    if reduced
        L = _covariance(prob) && gain_policy === :explicit ? _midpoint_gains(ini) : nothing
        return (; init=isnothing(L) ? (; x, u, tf) : (; x, u, tf, L))
    end
    init = (; x, u, tf)
    prob isa CTE.DetProblem && return (; init)
    if _covariance(prob)
        P,S = ini.p,ini.s
        if !isnothing(P) && !isnothing(ini.σ) && !isnothing(ini.L) && (isnothing(S) || all(iszero,S))
            # The first gain duplicates the first interval's right-endpoint gain.
            return (;init=(;x,u,tf,P,Σ=ini.σ), L_guess=ini.L[:,:,2:end])
        end
        g = isnothing(P) || isnothing(S) || all(iszero,S) ?
            CTE.complete_guess(prob,x,u; tf) : (;x,u,P,S)
        return (; init=merge(g, (; tf)))
    end
    isnothing(ini.p) || (init = merge(init, (; P=ini.p)))
    if prob isa CTE.SOFFCProblem && !isnothing(ini.s)
        init = merge(init, (; S=ini.s))
    end
    (; init)
end

# Full KKT can complete a nominal guess with Exa's own flow equations.
# Reduced KKT propagates the moments inside its objective.
function ContinuousTimeSOFFC.build_iniguess(soffc::Soffc, sol::Union{DetSolution,SoocSolution};
    chance_bounds::Union{Bool,Symbol}=true, method::Symbol=:ode_exact)
    b = soffc.backend
    if !(b isa ExaBackend) || soffc.discretization === :implicit_midpoint ||
            get(b.kwargs, :fast_completion, true) === false
        return invoke(build_iniguess, Tuple{Soffc,ContinuousTimeSOFFC.AbstractSolution}, soffc, sol;
            chance_bounds, method)
    end
    ini = ContinuousTimeSOFFC._openloop_iniguess(soffc.ocp, soffc.fun, soffc.discretization,
        soffc.colloc, sol.x, sol.u, sol.t; method, with_P=false)
    prob = _exa_problem(:soffc, soffc.ocp, soffc.fun, soffc.problem_name;
        x0_fill=ini.x[:, 1], b.cross_terms)
    g = CTE.complete_guess(prob, ini.x, _to_exa_u(ini.u); tf=ini.t[end])
    cov_min, cov_max = ContinuousTimeSOFFC._cov_bounds(soffc.ocp)
    pg = clamp.(Matrix{Float64}(g.P), cov_min, cov_max)
    sg = clamp.(Matrix{Float64}(g.S), cov_min, cov_max)
    @info "Completing initial guess with Exa's Riccati recursions (complete_guess)."
    soffc.ini = ContinuousTimeSOFFC.Iniguess(ini.x, ini.u, ini.t, ini.a, ini.b, ini.c, ini.g, ini.h;
        s=sg, p=pg, ẋ=ini.ẋ)
    return nothing
end
