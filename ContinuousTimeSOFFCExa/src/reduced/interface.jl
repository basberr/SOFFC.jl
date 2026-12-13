# The nominal engine owns the deterministic trace. Keep the original stochastic
# problem on the outer engine so accessors and continuation see the right model.
struct ReducedEngine{P,E}
    prob::P
    nominal::E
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
_engine_fits(p,e::ReducedEngine) = _same_problem(p,e.prob)
_weight_node(::ReducedEngine,X,t,h) = ((X[:,t-1]+X[:,t])/2,(t-1.5)*h)
scales_P(::ReducedEngine) = Float64[]
scales_S(::ReducedEngine) = Float64[]

function _reduced_engine(p; gain_policy=nothing, code=nothing, backend=nothing, eval_on=:auto,
        codegen=:auto, eltype=nothing, engine=nothing, verbose=false,
        use_cache=true,cache_dir=DEFAULT_CACHE_DIR)
    p isa SOFFCProblem || throw(ArgumentError("method=:reduced_kkt requires SOFFCProblem"))
    _free_time(p) && _covariance(p) && throw(ArgumentError("reduced covariance requires fixed time"))
    policy = something(gain_policy,engine isa ReducedEngine ? engine.gain_policy : :explicit)
    policy in (:explicit,:riccati) || throw(ArgumentError("gain_policy must be :explicit or :riccati"))
    policy === :riccati && !_covariance(p) && throw(ArgumentError(
        "gain_policy=:riccati requires formulation=:covariance"))
    isnothing(backend) && eval_on in (:auto,:host) && eltype in (nothing,Float64) &&
        codegen in (:auto,:rgf) && isnothing(code) || throw(ArgumentError(
        "reduced KKT uses the Float64 CPU oracle with automatic code generation"))
    if !isnothing(engine)
        engine isa ReducedEngine && engine.gain_policy === policy && _engine_fits(p,engine) ||
            throw(ArgumentError("provide a matching reduced engine or omit engine"))
        return _sync_engine!(engine,p)
    end
    d = p.data
    _check_observation(p,d.x0,0.,_pnum(d))
    det = DetProblem(d,p.f_rhs,p.l,p.phi;mass_matrix=p.mass_matrix,
                     l_mean=p.l_mean,phi_mean=p.phi_mean)
    b = Engine(det;verbose,use_cache,cache_dir)
    n = b.nvar + (_covariance(p) && policy === :explicit ? b.nx*b.nu*b.M : 0)
    ReducedEngine(p,b,policy,Matrix(d.P0),b.nx,b.nu,b.M,n,b.ncon,Ref{Any}(nothing))
end

function update_boundary!(e::ReducedEngine; x0=nothing,P0=nothing)
    isnothing(P0) || size(P0)==size(e.P0) || throw(DimensionMismatch("invalid P0"))
    update_boundary!(e.nominal;x0)
    isnothing(P0) || copyto!(e.P0,P0)
    e
end
function update_params!(e::ReducedEngine;kw...)
    update_params!(e.nominal;kw...)
    e
end
function _sync_engine!(e::ReducedEngine,p)
    d = p.data
    d.params === nothing || update_params!(e;d.params...)
    update_boundary!(e;x0=d.x0,P0=d.P0)
end

function _reduced_model(e; guess=nothing,x_guess=nothing,u_guess=nothing,tf_guess=nothing,
        L_guess=nothing,L_lb=nothing,L_ub=nothing,substeps=:auto,
        cache_dir=DEFAULT_CACHE_DIR,use_cache=true)
    g = isnothing(guess) ? (;) : _guess_from(e.nominal,guess)
    x_guess === nothing && (x_guess = get(g,:x_guess,nothing))
    u_guess === nothing && (u_guess = get(g,:u_guess,nothing))
    if _covariance(e.prob) && e.gain_policy === :explicit && isnothing(L_guess) && hasproperty(guess,:L) && !isempty(guess.L)
        L_guess = guess.L
    end
    isnothing(tf_guess) && hasproperty(guess,:tf) && (tf_guess = guess.tf)
    Midpoint.problem(e.prob; nominal_engine=e.nominal, gain_policy=e.gain_policy, x_guess,u_guess,L_guess,tf_guess,
        L_lb,L_ub,substeps,use_cache,cache_dir,P0=e.P0)
end

# The raw model exposes the local Hessian. SR1 needs the custom linear solver
# installed by build_solver, since it is applied outside the sparse pattern.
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
    t = @elapsed st = MadNLP.solve!(ips)
    _remember!(e,st)
    _finish(e,st,t,check_psd,check_weights)
end

function _build_reduced_solver(e; guess=nothing, x_guess=nothing,u_guess=nothing,
        P_guess=nothing,S_guess=nothing,Σ_guess=nothing,
        L_guess=nothing,L_lb=nothing,L_ub=nothing,substeps=:auto,
        use_cache=true,cache_dir=DEFAULT_CACHE_DIR,warm=nothing,warm_start=nothing,
        mu_init=nothing,tol=1e-8,autoscale=false,nlp_scaling=false,
        discretization=:implicit_midpoint,hessian=:sr1,kwargs...)
    discretization === :implicit_midpoint && hessian === :sr1 || throw(ArgumentError(
        "reduced KKT currently supports discretization=:implicit_midpoint and hessian=:sr1"))
    nlp_scaling && throw(ArgumentError("reduced SR1 requires nlp_scaling=false"))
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
    tf_guess = isnothing(warm) || e.nominal.oclk == 0 ? nothing : warm.x[e.nominal.oclk+1]
    a = _reduced_model(e;guess,x_guess,u_guess,tf_guess,L_guess,L_lb,L_ub,substeps,use_cache,cache_dir)
    isnothing(warm) || copyto!(a.meta.x0,warm.x)
    tol = something(tol,1e-8)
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
    ca = Midpoint.solver_model(a;tol,opts...)
    e.cache[] = ca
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
    ca = e.cache[]
    isnothing(ca) && error("call solve before resolve!")
    a = ca.a
    a.nominal.sync!()
    copyto!(a.w.r.P[1],e.P0)
    for (i,p) in enumerate(values(params(e)))
        for z in a.w.r.z
            z[a.k.nv+1+i] = p
        end
        a.w.r.terminal[e.nx+1+i] = p
    end
    a.invalidate!()
    ca.reset!()
    _resolve!(e;warm,warm_barrier,x0,check_psd,check_weights)
end

function warm_state(e::ReducedEngine)
    ca = e.cache[]
    !isnothing(ca) && ca.solver.status in (MadNLP.SOLVE_SUCCEEDED,MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL) ||
        error("no converged reduced solve")
    s = ca.solver
    WarmState(copy(ca.last),copy(s.y),copy(MadNLP.full(s.zl)),copy(MadNLP.full(s.zu)),
              s.mu,Float64[],Float64[])
end

_pack_nodes(X) = reduce(hcat,pack_vech.(X))
function _finish(e::ReducedEngine,st,t,check_psd,check_weights)
    a = e.cache[].a
    X,U = _unflatten(e.nominal,view(st.solution,1:e.nominal.nvar))
    r = a.evaluate(st.solution)
    P = _pack_nodes(r.P)
    if _covariance(e.prob)
        S,Σ,L = zeros(0,0),_pack_nodes(r.Σ),r.L
        e.gain_policy === :riccati && (e.cache[] = merge(e.cache[],(;policy_result=L)))
    else
        S,Σ,L = _pack_nodes(r.S),zeros(0,0),zeros(0,0,0)
    end
    tf = e.nominal.oclk == 0 ? e.prob.data.T : st.solution[e.nominal.oclk+1]
    sol = Solution{typeof(e)}(e,X,U,P,S,tf,st.objective,Symbol(st.status),
                             st.iter,t,st,params(e),Σ,L)
    _check_solution(sol,check_psd,check_weights)
end

_eltype(::ReducedEngine) = Float64

# Only use the solution snapshot here. A later resolve! can already have
# changed both the live parameters and the oracle's internal substep grid.
function _solution_feedback(s::Solution{<:ReducedEngine};propagate_covariance::Bool)
    p = s.engine.prob
    _covariance(p) && return (;s.L,s.Σ)
    n,m,M = s.engine.nx,s.engine.nu,s.engine.M
    L = zeros(m,n,M)
    Σ = propagate_covariance ? zeros(_np(n),M+1) : zeros(0,0)
    Y = zeros(n,n)
    h = s.tf/M
    par = _stage_params(p.data,s.params,h)
    for i in 1:M
        x,u,t = (s.x[:,i]+s.x[:,i+1])/2,s.u[:,i],(i-0.5)*h
        _,A,B,_,C,W,Ri = _init_node(p,x,u,t,par)
        Si = unpack_P((s.S[:,i]+s.S[:,i+1])/2,n)
        K = Ri*B'*Si
        _cross_terms(p) && (K .+= Ri*_weight_N(p,x,u,t,par)')
        L[:,:,i] = K
        if propagate_covariance
            PC = unpack_P((s.P[:,i]+s.P[:,i+1])/2,n)*C'
            Y = Midpoint.estimate_step(A-B*K,Y,PC*W*PC',h).Ynext
            Σ[:,i+1] = pack_vech(Y)
        end
    end
    (;L,Σ)
end
