# The nominal engine owns the deterministic trace. Keep the original stochastic
# problem on the outer engine so accessors and continuation see the right model.
struct ReducedEngine{P,E,B}
    prob::P
    nominal::E
    model_backend::B
    trace_key::NamedTuple  # the stochastic maps are absent from nominal.code
    gain_policy::Symbol
    P0::Matrix{Float64}
    nx::Int
    nu::Int
    M::Int
    nvar::Int
    ncon::Int
    cache::Base.RefValue{Any}
end
params(e::ReducedEngine) = params(e.nominal)
_coefficient_key(e::ReducedEngine) = e.trace_key
_engine_fits(p,e::ReducedEngine) = _same_problem(p,e.prob)
_weight_node(::ReducedEngine,X,t,h) = ((X[:,t-1]+X[:,t])/2,(t-1.5)*h)
scales_P(::ReducedEngine) = Float64[]
scales_S(::ReducedEngine) = Float64[]

# The nominal dynamics alone cannot validate a stochastic coefficient cache hit.
function _check_reduced_engine(p, engine, policy)
    engine isa ReducedEngine && engine.gain_policy === policy && _engine_fits(p,engine) ||
        throw(ArgumentError("provide a matching reduced engine or omit engine"))
    engine
end

function _reduced_engine(p; gain_policy=nothing, code=nothing, backend=nothing, eval_on=:auto,
        codegen=:auto, eltype=nothing, engine=nothing, verbose=false,
        use_cache=true,cache_dir=DEFAULT_CACHE_DIR)
    policy = Midpoint.check_gain_policy(p,
        something(gain_policy, Midpoint.default_gain_policy(p,engine)))
    eval_on in (:auto,:host,:device) || throw(ArgumentError("eval_on must be :auto, :host or :device"))
    device = eval_on === :device
    if !isnothing(engine)
        _check_reduced_engine(p,engine,policy)
        isnothing(eltype) || eltype === _eltype(engine) || throw(ArgumentError("engine precision mismatch"))
        isnothing(backend) || backend === engine.model_backend || throw(ArgumentError("engine backend mismatch"))
        backend = engine.model_backend
        device = !isnothing(engine.nominal.backend)
        eval_on === :auto || (eval_on === :device) == device ||
            throw(ArgumentError("engine evaluation mode mismatch"))
    end
    if device
        p isa DetProblem || throw(ArgumentError(
            "stochastic reduced KKT supports eval_on=:host or :auto. Only the sparse linear system runs on a GPU."))
        isnothing(backend) && throw(ArgumentError("eval_on=:device requires a backend"))
    end
    cg = device ? :eval : :rgf
    codegen in (:auto,cg) && isnothing(code) || throw(ArgumentError(
        "reduced KKT requires codegen=:auto or :$cg and generates its own node code"))
    isnothing(engine) || return _sync_engine!(engine,p)
    isnothing(backend) || backend === KA.CPU() || _is_metal(backend) || nameof(typeof(backend)) === :CUDABackend ||
        throw(ArgumentError("unsupported reduced KKT backend"))
    T = _solver_type(eltype,backend)
    d = p.data
    _check_observation(p,d.x0,0.,_pnum(d))
    det = p isa DetProblem ? p : DetProblem(d,p.f_rhs,p.l,p.phi;mass_matrix=p.mass_matrix,
                     l_mean=p.l_mean,phi_mean=p.phi_mean)
    b = Engine(det;eltype=T,backend=device ? backend : nothing,verbose,use_cache,cache_dir)
    n = b.nvar + (_covariance(p) && policy === :explicit ? b.nx*b.nu*b.M : 0)
    trace = p isa DetProblem ? b.code.trace_key : compute_trace_key(p)
    ReducedEngine(p,b,backend,trace,policy,Matrix(d.P0),b.nx,b.nu,b.M,n,b.ncon,Ref{Any}(nothing))
end

function update_boundary!(e::ReducedEngine; x0=nothing,P0=nothing)
    isnothing(P0) || size(P0)==size(e.P0) || throw(DimensionMismatch("invalid P0"))
    _update_boundary!(e.nominal,e.prob,x0,nothing)
    isnothing(P0) || copyto!(e.P0,P0)
    e
end
function update_params!(e::ReducedEngine;kw...)
    _update_params!(e.nominal,e.nominal.x0c,kw,e.prob)
    e
end
function _sync_engine!(e::ReducedEngine,p)
    d = p.data
    # Validate the new state and parameters together before changing either.
    _check_observation(p,d.x0,0.,_pnum(d))
    _sync_engine!(e.nominal,p)
    copyto!(e.P0,d.P0)
    e
end

function _reduced_model(e; guess=nothing,x_guess=nothing,u_guess=nothing,tf_guess=nothing,
        L_guess=nothing,L_lb=nothing,L_ub=nothing,substeps=:auto,
        cache_dir=DEFAULT_CACHE_DIR,use_cache=true,exact=false)
    g = isnothing(guess) ? (;) : _guess_from(e.nominal,guess)
    x_guess === nothing && (x_guess = get(g,:x_guess,nothing))
    u_guess === nothing && (u_guess = get(g,:u_guess,nothing))
    if _covariance(e.prob) && e.gain_policy === :explicit && isnothing(L_guess) && hasproperty(guess,:L) && !isempty(guess.L)
        L_guess = guess.L
    end
    isnothing(tf_guess) && hasproperty(guess,:tf) && (tf_guess = guess.tf)
    Midpoint.problem(e.prob; reduced_engine=e, gain_policy=e.gain_policy, x_guess,u_guess,L_guess,tf_guess,
        L_lb,L_ub,substeps,use_cache,cache_dir,exact,P0=e.P0)
end

# Only build_solver installs the cross-interval products or SR1 updates.
# The raw model exposes the sparse local Hessian.
function build_model(e::ReducedEngine;kwargs...)
    a = _reduced_model(e;kwargs...)
    Midpoint.model(a.e,a.cb,a.meta)
end

function _solve_reduced(p; gain_policy=nothing,engine=nothing,code=nothing,backend=nothing,eval_on=:auto,
        codegen=:auto,eltype=nothing,verbose=false,use_cache=true,cache_dir=DEFAULT_CACHE_DIR,
        check_psd=true,check_weights=true,warm=nothing,kwargs...)
    e = _reduced_engine(p;gain_policy,engine,code,backend,eval_on,codegen,eltype,verbose,use_cache,cache_dir)
    ips = _build_reduced_solver(e;use_cache,cache_dir,warm,kwargs...)
    if !isnothing(warm)
        return _restart_with_duals!(e,ips,warm.x,warm.y,warm.zl,warm.zu,warm.mu;
                                    check_psd,check_weights)
    end
    t = @elapsed st = Base.invokelatest(MadNLP.solve!,ips)
    _remember!(e,st)
    _finish(e,st,t,check_psd,check_weights)
end

function _build_reduced_solver(e; guess=nothing, x_guess=nothing,u_guess=nothing,tf_guess=nothing,
        P_guess=nothing,S_guess=nothing,Σ_guess=nothing,
        L_guess=nothing,L_lb=nothing,L_ub=nothing,substeps=:auto,
        use_cache=true,cache_dir=DEFAULT_CACHE_DIR,warm=nothing,warm_start=nothing,
        mu_init=nothing,tol=nothing,autoscale=false,nlp_scaling=false,
        discretization=:implicit_midpoint,hessian=nothing,kwargs...)
    discretization === :implicit_midpoint || throw(ArgumentError("reduced KKT requires :implicit_midpoint"))
    nlp_scaling && throw(ArgumentError("reduced KKT requires nlp_scaling=false"))
    for (name,g) in (("P_guess",P_guess),("S_guess",S_guess),("Σ_guess",Σ_guess))
        isnothing(g) || _spread(g,_np(e.nx),e.M+1,name)
    end
    !isnothing(Σ_guess) && !_covariance(e.prob) && throw(ArgumentError("Σ_guess requires :covariance"))
    if !isnothing(warm)
        isnothing(guess) || throw(ArgumentError("supply either warm or guess"))
        length(warm.x)==length(warm.zl)==length(warm.zu)==e.nvar && length(warm.y)==e.ncon &&
            isempty(warm.sP) && isempty(warm.sS) || throw(DimensionMismatch("incompatible warm state"))
        # Select automatic subdivisions on the restart trajectory too.
        n = e.nominal.nvar
        x_guess,u_guess = _unflatten(e.nominal,view(warm.x,1:n))
        _covariance(e.prob) && e.gain_policy === :explicit && (L_guess = reshape(view(warm.x,n+1:e.nvar),e.nu,e.nx,e.M))
    end
    # autoscale applies to explicit moments only. Accept it for shared option sets.
    !isnothing(warm) && e.nominal.oclk != 0 && (tf_guess = warm.x[e.nominal.oclk+1])
    # Only the Newton solver needs the full contracted coefficient Hessian.
    hessian = something(hessian, e.prob isa SOFFCProblem ? :approx : :exact)
    exact = hessian === :exact && !_covariance(e.prob)
    a = _reduced_model(e;guess,x_guess,u_guess,tf_guess,L_guess,L_lb,L_ub,substeps,use_cache,cache_dir,exact)
    isnothing(warm) || copyto!(a.meta.x0,warm.x)
    tol = something(tol,_eltype(e) === Float32 ? 1e-4 : 1e-8)
    # Preserve a feasible midpoint trajectory on transfer. For a nearly
    # feasible start, MadNLP's second-order correction can accept enormous
    # increases in covariance cost for tiny decreases in the mean defect.
    transfer = _covariance(e.prob) && guess isa Solution && guess.engine isa ReducedEngine &&
        guess.status in (:SOLVE_SUCCEEDED,:SOLVED_TO_ACCEPTABLE_LEVEL) &&
        norm(a.cb.res!(zeros(e.ncon),a.meta.x0),Inf) <= sqrt(tol)
    transfer && isnothing(warm_start) && (warm_start = true)
    opts = _warm_opts(warm_start,mu_init,tol)
    if transfer && warm_start && e.gain_policy === :explicit
        merge!(opts,Dict{Symbol,Any}(:max_soc=>0,:obj_max_inc=>-1.,:delta=>1e-4))
    end
    merge!(opts,Dict{Symbol,Any}(kwargs))
    isnothing(warm) || (opts[:dual_initialized]=true)
    ca = Midpoint.solver_model(a;backend=e.model_backend,tol,hessian,opts...)
    grid_data = substeps === :auto && !isnothing(a.w) ? _grid_data(e) : nothing
    e.cache[] = merge(ca,(;grid_data))
    ca.solver
end

function _remember!(e::ReducedEngine,st)
    e.cache[] = merge(e.cache[],(;last=copy(st.solution)))
end
function _check_observation_trajectory(e::ReducedEngine,v)
    _check_observation(e.prob,e.nominal.x0c,0.,_pnum(e.prob.data,params(e)))
end
function resolve!(e::ReducedEngine;warm=true,warm_barrier=true,x0=nothing,
                  check_psd=true,check_weights=true)
    _resolve!(e;warm,warm_barrier,x0,check_psd,check_weights)
end

_grid_data(e) = (;params=params(e),x0=copy(e.nominal.x0c),P0=copy(e.P0))

function _prepare_restart!(e::ReducedEngine,v)
    ca = e.cache[]
    a = ca.a
    a.nominal.sync!()
    if !isnothing(a.w)
        copyto!(a.w.r.P[1],e.P0)
        for (i,p) in enumerate(values(params(e)))
            for z in a.w.r.z
                z[a.k.nv+1+i] = p
            end
            a.w.r.terminal[e.nx+1+i] = p
        end
        a.invalidate!()
    end
    if !isnothing(ca.grid_data)
        data = _grid_data(e)
        if data != ca.grid_data
            next = Midpoint.reselect_grid(a,v)
            if !isnothing(next)
                reset! = ca.regrid!(next)
                ca = merge(ca,(;a=next,reset!))
            end
            e.cache[] = merge(ca,(;grid_data=data))
        end
    end
    ca.reset!()
end

function warm_state(e::ReducedEngine)
    ca = e.cache[]
    (isnothing(ca) || isnothing(ca.last)) && error("nothing has been solved on this engine yet")
    ca.solver.status in (MadNLP.SOLVE_SUCCEEDED,MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL) ||
        error("no converged reduced solve")
    s = ca.solver
    WarmState(Array(ca.last),Array(s.y),Array(MadNLP.full(s.zl)),Array(MadNLP.full(s.zu)),
              s.mu,Float64[],Float64[])
end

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
    v = st.solution isa Vector ? st.solution : Array(st.solution)
    X,U = _unflatten(e.nominal,view(v,1:e.nominal.nvar))
    tf = e.nominal.oclk == 0 ? e.prob.data.T : Float64(v[e.nominal.oclk+1])
    valid_time = isfinite(tf) && tf > 0
    finite = valid_time && all(isfinite,v)
    r = finite && !isnothing(a.w) ? a.evaluate(v) : nothing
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

_eltype(e::ReducedEngine) = _eltype(e.nominal)

function _solution_feedback(s::Solution{<:ReducedEngine};propagate_covariance::Bool)
    _hasW(s.engine.prob) || throw(ArgumentError("feedback_gain_cov requires a SOFFC solution"))
    isempty(s.P) && throw(ArgumentError("feedback unavailable after a failed moment rollout"))
    _covariance(s.engine.prob) && return (;s.L,s.Σ)
    tr = s.nlp
    L = stack(tr.L,tr.u.t)
    Σ = propagate_covariance ? tr.Σ.values[:,tr.nodes] : zeros(0,0)
    (;L,Σ)
end
