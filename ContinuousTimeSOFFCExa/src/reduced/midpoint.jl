# Assemble the reduced midpoint problem, select the gain policy and choose
# the integration grid for the moment equations.

module Midpoint

using LinearAlgebra, SparseArrays
import ..ContinuousTimeSOFFCExa as CT
import MadNLP as MN
const Sy = CT.Symbolics
const Exa = CT.ExaModels

include("coefficients.jl")
include("mean.jl")
include("model.jl")
include("oracle.jl")
include("moments.jl")
include("adjoints.jl")
include("openloop.jl")
include("covariance.jl")
include("policy.jl")
include("chain.jl")
include("newton.jl")
include("secant.jl")
include("linear_controls.jl")
include("replay.jl")
include("chance.jl")

# The terminal weight can depend on both x(T) and the last clock copy.
function terminal_pullback!(out,e,r,ΓQf)
    ix = first(ranges(e,e.M))
    weight,nz = r.weight,r.terminal_nz
    weight.jac!(nz,r.terminal)
    for i in eachindex(nz)
        j = weight.cols[i]
        out[j <= e.nx ? ix[j] : clock(e,e.M)] += nz[i]*ΓQf[weight.rows[i]]
    end
end

function default_gain_policy(p, engine)
    engine isa CT.ReducedEngine && return engine.gain_policy
    CT._covariance(p) ? :eliminated : :explicit
end

function check_gain_policy(p, policy)
    policy === :riccati && (policy = :eliminated) # earlier research scripts
    policy in (:explicit, :eliminated) ||
        throw(ArgumentError("gain_policy must be :explicit or :eliminated"))
    policy === :eliminated && !CT._covariance(p) && throw(ArgumentError(
        "gain_policy=:eliminated requires formulation=:covariance"))
    policy
end

"""Build a CPU problem with one control per interval.
Automatic moment subdivision uses the initial guess and stays fixed during
optimization. The returned callbacks share scratch space within this model."""
function problem(p::CT.AbstractOptimalControlProblem; substeps=:auto, use_cache=true,
        cache_dir=CT.DEFAULT_CACHE_DIR, reduced_engine=nothing, P0=Matrix(p.data.P0), L_guess=nothing,
        L_lb=nothing,L_ub=nothing,tf_guess=nothing,
        gain_policy=default_gain_policy(p,reduced_engine),
        exact=!CT._covariance(p),guess...)
    gain_policy = check_gain_policy(p, gain_policy)
    if gain_policy === :eliminated
        any(!isnothing,(L_guess,L_lb,L_ub)) && throw(ArgumentError(
            "gain guesses and bounds require gain_policy=:explicit"))
    end
    !CT._covariance(p) && any(!isnothing,(L_guess,L_lb,L_ub)) &&
        throw(ArgumentError("gain inputs require formulation=:covariance"))
    engine = isnothing(reduced_engine) ? CT._reduced_engine(p;gain_policy,use_cache,cache_dir) :
             CT._check_reduced_engine(p,reduced_engine,gain_policy)
    e = engine.nominal
    if CT._covariance(p)
        isnothing(L_guess) || size(L_guess)==(e.nu,e.nx,e.M) ||
            throw(DimensionMismatch("L_guess must be nu × nx × (N-1)"))
        for b in (L_lb,L_ub)
            isnothing(b) || size(b)==(e.nu,e.nx) || throw(DimensionMismatch("gain bounds must be nu × nx"))
        end
    end
    tf = e.oclk == 0 || isnothing(tf_guess) ? p.data.T : clamp(tf_guess,p.data.Tmin,p.data.Tmax)
    T = CT._eltype(e)
    meta = map(v -> convert(Vector{T},v), CT._initial_values(e, tf; guess...))
    nominal = Midpoint.oracle(e)
    v = meta.x0
    if p isa CT.DetProblem
        return (;e,cb=nominal,nominal,meta,counts=ones(Int,e.M),w=nothing)
    end
    k,Qf = coefficients(p,e.code.nxd > 0,use_cache,cache_dir,exact,engine.trace_key,T)
    counts = substeps === :auto ? ones(Int,e.M) : collect(substeps)
    w = workspace(e,k,P0,Qf,counts)
    initial = initial_cost!(w,e,k,v)
    if substeps === :auto
        counts = automatic_counts(w,e,k,initial,L_guess,L_lb,L_ub)
        if any(>(1),counts)
            w = workspace(e,k,P0,Qf,counts)
            initial = initial_cost!(w,e,k,v)
        end
    end
    if k.covariance && gain_policy === :explicit
        return covariance_oracle(e,k,nominal,meta,counts,w,L_guess,L_lb,L_ub)
    end
    policy = gain_policy === :eliminated ? policy_storage(w,e,k) : nothing
    build_oracle(e,k,nominal,meta,counts,w,initial,policy)
end

function automatic_counts(w,e,k,cost,L,L_lb=nothing,L_ub=nothing)
    counts = select_grid(w.r,e,cost)
    k.covariance && refine_covariance_grid!(counts,w,k,e.dtau,L,L_lb,L_ub)
    counts
end

# Probe one step per interval, just as on a fresh solve. A previously
# refined tape has different node indices and cannot serve as this probe.
function reselect_grid(a,v)
    (;e,k,meta,nominal) = a
    r = a.w.r
    w = all(isone,a.counts) ? a.w : workspace(e,k,r.P[1],r.weight,ones(Int,e.M))
    initial = initial_cost!(w,e,k,v)
    explicit = k.covariance && !hasproperty(a,:policy)
    L = if explicit
        ids = e.nvar+1:length(v)
        reshape(clamp.(view(v,ids),view(meta.lvar,ids),view(meta.uvar,ids)),e.nu,e.nx,e.M)
    end
    counts = automatic_counts(w,e,k,initial,L)
    counts == a.counts && return nothing
    if any(>(1),counts)
        w = workspace(e,k,r.P[1],r.weight,counts)
        initial_cost!(w,e,k,v)
    end
    explicit && return covariance_oracle(e,k,nominal,meta,counts,w)
    policy = k.covariance ? policy_storage(w,e,k) : nothing
    build_oracle(e,k,nominal,meta,counts,w,nothing,policy)
end

# Only line-search trials can backtrack. Grid selection needs valid moments.
function initial_cost!(w,e,k,v)
    cost = refresh!(w,e,k,v)
    isfinite(cost) || throw(ArgumentError("cannot propagate moments at the initial guess"))
    cost
end

"""Extract physical trajectories and a bounded continuous control interpolant."""
function trajectory(a,s)
    s.status == MN.SOLVE_SUCCEEDED || error("midpoint solve stopped with $(s.status)")
    X,U = CT._unflatten(a.e,s.solution)
    d = a.e.prob.data
    r = isnothing(a.w) ? (;) : a.evaluate(s.solution)
    isnothing(r) && error("invalid moment rollout at solution")
    tf = a.e.oclk == 0 ? d.T : s.solution[a.e.oclk+1]
    control = LinearControls.reconstruct(U,tf;lower=d.u_lb,upper=d.u_ub)
    (;X,U,P=get(r,:P,nothing),S=get(r,:S,nothing),control,tf)
end

end
