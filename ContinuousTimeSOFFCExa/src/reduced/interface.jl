# Construct the reduced engine and model, configure MadNLP and refresh the
# moment workspace when a restart changes the problem data.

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
    eval_on in (:auto,:host) || throw(ArgumentError(
        "reduced KKT supports eval_on=:host or :auto. A GPU backend only solves the sparse linear system."))
    codegen in (:auto,:rgf) && isnothing(code) || throw(ArgumentError(
        "reduced KKT requires codegen=:auto or :rgf and generates its own node code"))
    backend === KA.CPU() && (backend = nothing)
    if !isnothing(engine)
        _check_reduced_engine(p,engine,policy)
        isnothing(eltype) || eltype === _eltype(engine) || throw(ArgumentError("engine precision mismatch"))
        isnothing(backend) || backend === engine.model_backend || throw(ArgumentError("engine backend mismatch"))
        return _sync_engine!(engine,p)
    end
    isnothing(backend) || _is_metal(backend) || nameof(typeof(backend)) === :CUDABackend ||
        throw(ArgumentError("unsupported reduced KKT backend"))
    T = _solver_type(eltype,backend)
    d = p.data
    _check_observation(p,d.x0,0.,_pnum(d))
    det = p isa DetProblem ? p : DetProblem(d,p.f_rhs,p.l,p.phi;mass_matrix=p.mass_matrix,
                     l_mean=p.l_mean,phi_mean=p.phi_mean)
    b = Engine(det;eltype=T,verbose,use_cache,cache_dir)
    n = b.nvar + (_covariance(p) && policy === :explicit ? b.nx*b.nu*b.M : 0)
    trace = p isa DetProblem ? b.code.trace_key : compute_trace_key(p)
    ReducedEngine(p,b,backend,trace,policy,Matrix(d.P0),b.nx,b.nu,b.M,n,b.ncon,Ref{Any}(nothing))
end

function _reduced_model(e; guess=nothing,x_guess=nothing,u_guess=nothing,tf_guess=nothing,
        L_guess=nothing,substeps=:auto,
        cache_dir=DEFAULT_CACHE_DIR,use_cache=true,exact=false)
    g = isnothing(guess) ? (;) : _guess_from(e.nominal,guess)
    x_guess === nothing && (x_guess = get(g,:x_guess,nothing))
    u_guess === nothing && (u_guess = get(g,:u_guess,nothing))
    if _covariance(e.prob) && e.gain_policy === :explicit && isnothing(L_guess) && hasproperty(guess,:L) && !isempty(guess.L)
        L_guess = guess.L
    end
    isnothing(tf_guess) && hasproperty(guess,:tf) && (tf_guess = guess.tf)
    Midpoint.problem(e.prob; reduced_engine=e, gain_policy=e.gain_policy, x_guess,u_guess,L_guess,tf_guess,
        substeps,use_cache,cache_dir,exact,P0=e.P0)
end

# Only build_solver installs the cross-interval products or SR1 updates.
# The raw model exposes the sparse local Hessian.
function build_model(e::ReducedEngine;kwargs...)
    a = _reduced_model(e;kwargs...)
    Midpoint.model(a.e,a.cb,a.meta)
end

function _build_reduced_solver(e; _state_constraints, guess, x_guess, u_guess, tf_guess,
        P_guess, S_guess, Σ_guess, L_guess, use_cache, cache_dir,
        warm, warm_start, mu_init, tol, autoscale, nlp_scaling, substeps=:auto,
        discretization=:implicit_midpoint, hessian=nothing, kwargs...)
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
    a = _reduced_model(e;guess,x_guess,u_guess,tf_guess,L_guess,substeps,use_cache,cache_dir,exact)
    isnothing(warm) || copyto!(a.meta.x0,warm.x)
    tol = something(tol, Midpoint.default_tol(_eltype(e)))
    # Preserve a feasible midpoint trajectory on transfer. For a nearly
    # feasible start, MadNLP's second-order correction can accept enormous
    # increases in covariance cost for tiny decreases in the mean defect.
    transfer = _covariance(e.prob) && guess isa Solution && guess.engine isa ReducedEngine &&
        guess.status in (:SOLVE_SUCCEEDED,:SOLVED_TO_ACCEPTABLE_LEVEL) &&
        norm(a.cb.res!(zeros(_eltype(e),e.ncon),a.meta.x0),Inf) <= sqrt(tol)
    transfer && isnothing(warm_start) && (warm_start = true)
    opts = _warm_opts(warm_start,mu_init,tol)
    if transfer && warm_start && e.gain_policy === :explicit
        merge!(opts,Dict{Symbol,Any}(:max_soc=>0,:obj_max_inc=>-1.,:delta=>1e-4))
    end
    merge!(opts,Dict{Symbol,Any}(kwargs))
    isnothing(warm) || (opts[:dual_initialized]=true)
    ca = Midpoint.solver_model(a;_state_constraints,backend=e.model_backend,tol,hessian,opts...)
    grid_data = substeps === :auto && !isnothing(a.w) ? _grid_data(e) : nothing
    e.cache[] = merge(ca, (; grid_data, structure=_structure_snapshot(e.prob.data)))
    isnothing(_state_constraints) || (e.cache[] = merge(e.cache[], (;state_constraints=true)))
    ca.solver
end

function _check_observation_trajectory(e::ReducedEngine,v)
    _hasW(e.prob) && e.prob.H !== nothing || return
    b, d = e.nominal, e.prob.data
    x0 = Array(_initial_mean(b, v))
    tf = _free_time(d) ? only(Array(view(v, b.oclk+1:b.oclk+1))) : d.T
    _check_observation(e.prob, x0, 0., _with_tf(d, params(e), tf))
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
    WarmState(copy(ca.last),copy(s.y),copy(MadNLP.full(s.zl)),copy(MadNLP.full(s.zu)),
              s.mu,Float64[],Float64[])
end
