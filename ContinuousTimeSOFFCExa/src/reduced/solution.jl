# Reconstruct physical trajectories, covariance and feedback signals from a
# reduced solve and expose them through the shared Solution API.

_coefficient_key(e::ReducedEngine) = e.trace_key
_weight_node(::ReducedEngine,X,t,h) = ((X[:,t-1]+X[:,t])/2,(t-1.5)*h)

# Match the full solver’s Float64 trajectory and warm-start format.
_pack_nodes(X) = convert(Matrix{Float64},reduce(hcat,pack_vech.(X)))

# The regulator weights may change at a substep boundary. Keep both
# one-sided limits. LinearControls selects the right limit at a shared knot.
function _gain_signal(a,r,tx,tu,tm)
    if !hasproperty(r,:allS)
        # Explicit feedback is held over each nominal interval.
        t = repeat(tx;inner=2)[2:end-1]
        return TrajectorySignal(t,repeat(convert(Array{Float64,3},r.L);inner=(1,1,2)))
    end
    # Retain exact midpoint samples already computed for the legacy L field
    # if they fall inside a substep. Endpoint gains need only a small solve.
    edge = a.w.r.grid.edge
    nk = 2length(a.w.r.dt) + (hasproperty(r,:L) ? count(isodd,a.counts) : 0)
    t = Vector{Float64}(undef,nk)
    L = Array{Float64}(undef,a.e.nu,a.e.nx,nk)
    b = 0
    for i in eachindex(tu)
        lo,hi = edge[i],edge[i+1]
        for j in lo:hi-1
            c = a.w.r.nodes[j].c
            F = cholesky(Symmetric(c.R))
            for k in j:j+1
                b += 1
                t[b] = tm[k]
                S = k == j+1 && hasproperty(r,:ends) ? r.ends[j] : r.allS[k]
                L[:,:,b] = F \ (c.B'*S+c.N')
                if k == j && hasproperty(r,:L) && 2j+1 == lo+hi
                    b += 1
                    t[b] = tu[i]
                    @views L[:,:,b] .= r.L[:,:,i]
                end
            end
        end
    end
    TrajectorySignal(t,L)
end

# At a chance node the regulator jumps. Interpolate each interval to
# its own left limit, retaining the right limit at interior node times.
function _regulator_signal(r,tm,n)
    hasproperty(r,:allS) || return nothing
    S = _pack_nodes(r.allS)
    hasproperty(r,:ends) || return TrajectorySignal(tm,S;nx=n)
    t = repeat(tm;inner=2)[2:end-1]
    U = similar(S,size(S,1),length(t))
    U[:,1:2:end] .= @view S[:,1:end-1]
    U[:,2:2:end] .= _pack_nodes(r.ends)
    S[:,end] .= @view U[:,end]
    TrajectorySignal(tm,S;knots=(;t,U),nx=n)
end

function _reduced_trajectory(a,r,X,U,tf)
    e = a.e
    d = e.prob.data
    nodes = isnothing(a.w) ? collect(1:e.M+1) : copy(a.w.r.grid.edge)
    tx = collect(range(0.,tf;length=e.M+1))
    u = Midpoint.LinearControls.reconstruct(U,tf;lower=d.u_lb,upper=d.u_ub)
    tu = u.t[2:end-1]
    xsignal = TrajectorySignal(tx,X)
    usignal = TrajectorySignal(tu,U;knots=u)
    isnothing(r) && return ReducedTrajectory(xsignal,usignal,nothing,nothing,nothing,nothing,nodes)
    # The free-time oracle integrates on [0,1]. Return physical time for
    # every signal and use identical knot values at coincident samples.
    tm = Vector{Float64}(undef,last(nodes))
    for i in eachindex(tu)
        lo,hi = nodes[i],nodes[i+1]
        tm[lo:hi] .= range(tx[i],tx[i+1];length=hi-lo+1)
        iseven(hi-lo) && (tm[(lo+hi)÷2] = tu[i])
    end
    moment(A) = TrajectorySignal(tm,_pack_nodes(A);nx=e.nx)
    a.k.openloop && return ReducedTrajectory(xsignal,usignal,moment(r.allP),nothing,nothing,nothing,nodes)
    Σ = hasproperty(r,:allΣ) ? r.allΣ : Midpoint.estimate_snapshot(a.w)
    ReducedTrajectory(xsignal,usignal,
        moment(r.allP),_regulator_signal(r,tm,e.nx),
        moment(Σ),_gain_signal(a,r,tx,tu,tm),nodes)
end

function _finish(e::ReducedEngine,st,t,check_psd,check_weights)
    a = e.cache[].a
    X,U = _unflatten(e.nominal,view(st.solution,1:e.nominal.nvar))
    tf = e.nominal.oclk == 0 ? e.prob.data.T : Float64(st.solution[e.nominal.oclk+1])
    valid_time = isfinite(tf) && tf > 0
    finite = valid_time && all(isfinite,st.solution)
    r = finite && !isnothing(a.w) ? a.evaluate(st.solution) : nothing
    valid = finite && (isnothing(a.w) || !isnothing(r))
    if !valid && st.status in (MadNLP.SOLVE_SUCCEEDED,MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL)
        e.cache[] = merge(e.cache[],(;last=nothing))
        error("invalid final reduced trajectory despite solver status $(st.status)")
    end
    # Keep a failed iterate inspectable even when its moment rollout stopped early.
    tr = valid_time ? _reduced_trajectory(a,r,X,U,tf) : nothing
    if !valid
        return Solution{typeof(e)}(e,X,U,zeros(0,0),zeros(0,0),tf,st.objective,
            Symbol(st.status),st.iter,t,st,params(e),zeros(0,0),zeros(0,0,0),tr)
    end
    P = isnothing(tr.P) ? zeros(0,0) : tr.P.values[:,tr.nodes]
    if _covariance(e.prob)
        S,Σ,L = zeros(0,0),tr.Σ.values[:,tr.nodes],r.L
    else
        S = isnothing(tr.S) ? zeros(0,0) : tr.S.values[:,tr.nodes]
        Σ,L = zeros(0,0),zeros(0,0,0)
    end
    sol = Solution{typeof(e)}(e,X,U,P,S,tf,st.objective,Symbol(st.status),
                             st.iter,t,st,params(e),Σ,L,tr)
    _check_solution(sol,check_psd,check_weights)
end

function _solution_feedback(s::Solution{<:ReducedEngine};propagate_covariance::Bool)
    _hasW(s.engine.prob) || throw(ArgumentError("feedback_gain_cov requires a SOFFC solution"))
    isempty(s.P) && throw(ArgumentError("feedback unavailable after a failed moment rollout"))
    _covariance(s.engine.prob) && return (;s.L,s.Σ)
    tr = s.nlp
    L = stack(tr.L,tr.u.t)
    Σ = propagate_covariance ? tr.Σ.values[:,tr.nodes] : zeros(0,0)
    (;L,Σ)
end
