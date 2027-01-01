# Build state chance events and coordinate the inner solves and penalty updates
# for solve_chance.

using SpecialFunctions: erfcinv

"""
    saturation(u, lower=0.0, upper=1.0; ϵ=0.01)

Smooth actuator saturation with absolute edge width `ϵ` in command units.
Apply explicitly in the drift and, when appropriate, diffusion. The optimizer
still sees the commanded input, so it can penalize its full quadratic effort.
"""
@inline function saturation(u, lower=0., upper=1.; ϵ=.01)
    if !(lower isa Symbolics.Num || upper isa Symbolics.Num || ϵ isa Symbolics.Num)
        lower < upper && ϵ > 0 || throw(ArgumentError("require lower < upper and ϵ > 0"))
    end
    # Rationalize the difference of the two smoothed absolute values.
    a,b = u-lower,u-upper
    return (lower+upper)/2 + (upper-lower)/2*((a+b)/(sqrt(a*a+ϵ^2)+sqrt(b*b+ϵ^2)))
end

# The bridge can supply a one-sided standard-deviation multiplier directly,
# avoiding a round trip through a Gaussian CDF in the tails.
struct _SigmaMargin
    κ::Float64
end
_scalar_level(x) = x isa Union{Real,_SigmaMargin}
function _sigma_multiplier(q)
    q isa _SigmaMargin && return q.κ
    0.5 < q < 1 || throw(ArgumentError("chance probabilities must lie in (0.5, 1)"))
    sqrt(2.)*erfcinv(2*(1-Float64(q)))
end

# Events may ignore the plant parameters, including the free-time clock.
_event_value(f, x, t, par) = !isnothing(par) && applicable(f, x, t, par) ? f(x,t,par) : f(x,t)

function _with_bounds(p,bounds,path,probability)
    isnothing(bounds) && return path,probability
    bounds isa _SigmaMargin || bounds isa Real && .5 < bounds < 1 ||
        throw(ArgumentError("chance_bounds must be a probability in (0.5, 1)"))
    d = p.data
    lo,hi = findall(isfinite,d.x_lb),findall(isfinite,d.x_ub)
    isempty(lo) && isempty(hi) && return path,probability
    tail(i) = !(bounds isa _SigmaMargin) && isfinite(d.x_lb[i]) && isfinite(d.x_ub[i]) ? (1+bounds)/2 : bounds
    probs = tail.([lo;hi])
    if !isnothing(path)
        m = length(_event_value(path,d.x0,0.,_pnum(d)))
        qs = _scalar_level(probability) ? fill(probability,m) : collect(probability)
        length(qs)==m || throw(DimensionMismatch("one probability per path constraint"))
        probs = vcat(probs,qs)
    end
    function events(x,t,par=nothing)
        box = [d.x_lb[lo] .- x[lo]; x[hi] .- d.x_ub[hi]]
        isnothing(path) && return box
        y = _event_value(path,x,t,par)
        [box; y isa Number ? y : collect(y)]
    end
    events,probs
end

# Trace each component once for all its nodes.
function _foreach_chance_event(visit,p,x,t,par,path,terminal,path_probability,terminal_probability)
    d = p.data
    for (f,prob,nodes) in ((path,path_probability,1:d.N),(terminal,terminal_probability,d.N:d.N))
        isnothing(f) && continue
        y = _event_value(f,x,t,par)
        g = y isa Number ? [y] : collect(y)
        isempty(g) && throw(ArgumentError("empty chance event"))
        probs = _scalar_level(prob) ? fill(prob,length(g)) : collect(prob)
        length(probs)==length(g) || throw(DimensionMismatch("one probability per constraint"))
        for (c,q) in zip(g,probs)
            κ = _sigma_multiplier(q)
            a = Symbolics.gradient(Symbolics.Num(c),x)
            visit(Symbolics.Num(c),a,κ,nodes)
        end
    end
end

# A free component can change the event or the normal used to project P0.
function _initial_event(d,g,a,x,τ,tf)
    _initial_clock(g,a,τ,tf) && return true
    _free_initial(d) || return false
    free = x[d.x0_lb .< d.x0_ub]
    atzero = Dict(τ=>0.)
    any(y -> !isdisjoint(Symbolics.get_variables(Symbolics.substitute(y,atzero)),free), [g;a])
end

# A fixed initial distribution need not give a fixed event. At t=0 an
# explicit p.tf can still move a boundary or change its normal.
function _initial_clock(g,a,τ,tf)
    isnothing(tf) && return false
    atzero = Dict(τ=>0.)
    clock = Symbolics.value(tf)
    function depends(y)
        isequal(y,clock) && return true
        Symbolics.iscall(y) || return false
        args = Symbolics.arguments(y)
        # At time zero a node selector such as t ≥ tf - Δt/2 compares
        # two multiples of the same positive duration. Only one arm can run.
        if Symbolics.operation(y) === ifelse && Symbolics.iscall(first(args))
            cond,yes,no = args
            op = Symbolics.operation(cond)
            if op in (<, <=, >, >=)
                left,right = Symbolics.arguments(cond)
                ratio = Symbolics.simplify((Symbolics.Num(left)-Symbolics.Num(right))/tf)
                k = Symbolics.value(ratio)
                k isa Real && isfinite(k) && return depends(op(k,0) ? yes : no)
            end
        end
        any(depends,args)
    end
    any(y -> depends(Symbolics.value(Symbolics.substitute(y,atzero))), [g;a])
end

function _chance_state(m,variance_floor,penalty,lagged=false,region=nothing)
    m > 0 || !isnothing(region) || throw(ArgumentError("no finite bounds or events supplied"))
    isfinite(variance_floor) && variance_floor>0 || throw(ArgumentError("positive variance floor required"))
    isfinite(penalty) && penalty>0 || throw(ArgumentError("positive penalty required"))
    (;λ=zeros(m),μ=zeros(m),c=zeros(m),spread=fill(NaN,m),anchor=fill(NaN,m),lagged,ρ=Ref(Float64(penalty)),variance_floor,
      region,outer_cost=Ref(0.),sweeps=Ref(0))
end

_event_level(probability,index) = _scalar_level(probability) ? probability : probability[index]

# Fixed initial margins need no derivative regularization. Match JuMP for
# κ-based bounds, preserving the requested floor for probability-based events.
_initial_floor(probability,index,floor) = _event_level(probability,index) isa _SigmaMargin ? 0.0 : floor

function _check_initial_margin(margin,tol,index,probability)
    margin <= tol && return
    q = _event_level(probability,index)
    level = q isa _SigmaMargin ? "κ=$(q.κ)" : "probability $q"
    throw(ArgumentError("path chance constraint violated at the fixed initial state " *
        "(component $index, $level, margin $margin, tolerance $tol)"))
end

# The derivative of the augmented term is the projected multiplier.
# Use the expanded active branch to avoid subtracting two large squares.
@inline function _chance_penalty(λ,ρ,c)
    μ = max(zero(λ),λ+ρ*c)
    cost = μ == 0 ? -λ^2/(2ρ) : c*(λ+ρ*c/2)
    μ,cost
end

function _chance_step!(s,i,c)
    s.c[i] = c
    μ,cost = _chance_penalty(s.λ[i],s.ρ[],c)
    s.μ[i] = μ
    μ,cost
end

# Freeze d₀ in the mean penalty and price d² at λ/(2d₀).
# At d=d₀ the variance term has derivative λ with respect to d.
function _lagged_step!(s,i,g,d)
    isnan(s.anchor[i]) && (s.anchor[i] = d)
    d₀ = s.anchor[i]
    _,cost = _chance_step!(s,i,g+d₀)
    s.spread[i] = d
    s.c[i] = g+d
    w = s.λ[i]/(2d₀)
    cost+w*(d-d₀)*(d+d₀)
end

function _chance_residual(s)
    r = norm(s.μ-s.λ,Inf)/s.ρ[]
    s.lagged || return r,0.
    # A small mean residual can hide a change in the covariance price.
    price = 0.
    for i in s.ids
        r = max(r,abs(max(s.c[i],-s.λ[i]/s.ρ[])))
        old = s.λ[i]/(2s.anchor[i])
        new = s.μ[i]/(2s.spread[i])
        price = max(price,abs(new-old)/(1+new))
    end
    r,price
end

"""
    solve_chance(p; method=:reduced_kkt, chance_bounds=nothing,
                 chance_path=nothing, path_probability=.99,
                 chance_terminal=nothing, terminal_probability=.99,
                 chance_update=:auto, ...)

Experimental solve for a fixed- or free-time `SOFFCProblem` with `formulation=:covariance`.
A `SOOCProblem` uses its open-loop covariance for all state events.
The default method is `:reduced_kkt`. Each inner solve defaults to `max_iter=500`.
`init` accepts the same inputs as [`solve`](@ref).
Precision and GPU options follow [`solve`](@ref). For `eltype=Float32`,
`tol` and `chance_tol` both default to `1e-4`. Bounded target probabilities are evaluated on the host in Float64.
Set `Tmin < Tmax` to optimize duration. Maps receive physical time and can
use `params.tf` for the trial duration.
Combine any of the following options. Probabilities must lie in (0.5, 1).

- `chance_bounds` sets the probability per state and node for finite state
  bounds. Two finite limits share the failure probability equally.
- `chance_path(x,t[,params]) ≤ 0` applies at every node including both endpoints.
  Supply a single `path_probability` or one per component.
- `chance_terminal=InRegion(map, region)` uses one `terminal_probability` for
  the entire interval, disk or rectangle.

Reduced KKT defaults to `gain_policy=:eliminated` and `substeps=:auto`.
Use `gain_policy=:explicit` for held gains or a gain guess.

Full KKT with `:mumps` (CPU default), `:ma97`, `:sds` (Metal) or `:cudss` (NVIDIA default)
uses native inequalities, including one joint probability row per bounded target.
With `linear_solver=:sweeps`, set `chance_update=:native` to impose the same
inequalities in a single NLP on CPU. This is automatic for SOOC. SOFFC sweeps
default to outer iterations. Reduced KKT always uses outer iterations.

For scalar margins in an outer iteration, `chance_update=:auto` starts with
lagged spread updates and can switch to Anderson mixing. Use `:lagged` or
`:anderson` to force either strategy, or `:coupled` to evaluate the full
margin inside each penalty. In the outer iteration, bounded targets update their mean and covariance
weights separately using the Gaussian probability of reaching the target.

Check the returned `status` for convergence of the chance constraints.
`objective` excludes augmented penalties. The inner solution and its solver
statistics describe the final subproblem. To restart, call `solve_chance`
again with the events and `guess=result.solution`.
"""
function solve_chance(p::Union{SOFFCProblem,SOOCProblem}; method=:reduced_kkt,linear_solver=:auto,
        _terminal_sides=nothing,
        chance_bounds=nothing,chance_path=nothing,chance_terminal=nothing,path_probability=.99,
        terminal_probability=.99,variance_floor=1e-12,gain_policy=nothing,
        init=nothing,guess=nothing,L_guess=nothing,substeps=nothing,
        chance_update=:auto,penalty=10.,chance_tol=nothing,tol=nothing,eltype=nothing,
        max_outer=chance_update === :coupled ? 25 : chance_update === :lagged ? 50 : 150,
        backend=nothing,eval_on=:auto,codegen=:auto,verbose=false,
        use_cache=true,cache_dir=DEFAULT_CACHE_DIR,autoscale=:auto,
        x_guess=nothing,u_guess=nothing,tf_guess=nothing,
        print_iter::Bool=false,print_level=print_iter ? MadNLP.INFO : MadNLP.ERROR,
        warm_start=nothing,mu_init=nothing,kwargs...)
    _check_removed_keywords(kwargs)
    guess = _initial_guess(p, init, guess, method, tf_guess)
    p isa SOOCProblem || _covariance(p) ||
        throw(ArgumentError("chance constraints require formulation=:covariance"))
    T = _solver_type(eltype,backend)
    tol = something(tol,T === Float32 ? 1e-4 : 1e-8)
    chance_tol = something(chance_tol,T === Float32 ? 1e-4 : 1e-6)
    max_outer isa Integer && max_outer>0 && isfinite(chance_tol) && chance_tol>0 ||
        throw(ArgumentError("max_outer and chance_tol must be positive"))
    chance_path,path_probability = _with_bounds(p,chance_bounds,chance_path,path_probability)
    isnothing(chance_path) && isnothing(chance_terminal) && isnothing(_terminal_sides) &&
        throw(ArgumentError("supply finite bounds, a path or a terminal target"))
    chance_update in (:auto,:native,:coupled,:lagged,:anderson) ||
        throw(ArgumentError("chance_update must be :auto, :native, :coupled, :lagged or :anderson"))
    chance_update === :native && method !== :full_kkt &&
        throw(ArgumentError("chance_update=:native requires full KKT"))
    # Preserve the SOFFC sweep default. Open-loop sweeps only support
    # native inequalities, since the outer feedback update requires Σ.
    native = method === :full_kkt &&
        (linear_solver !== :sweeps || chance_update === :native || p isa SOOCProblem)
    if native && (chance_update in (:lagged,:anderson) ||
                  (linear_solver === :sweeps && chance_update === :coupled))
        throw(ArgumentError("native inequalities have no outer chance update"))
    end
    side,region = _terminal_event(p,chance_terminal,terminal_probability,variance_floor;native)
    if !isnothing(_terminal_sides)
        # Keep a joint region event separate from the per-side scalar margins.
        if isnothing(side)
            side = _terminal_sides.f
            region === nothing && (terminal_probability = _terminal_sides.margin)
        else
            # A one-sided interval has already become a scalar event.
            first_side = side
            side = (x,t,p) -> [first_side(x,t,p); _terminal_sides.f(x,t,p)]
            count = length(_terminal_sides.f(p.data.x0,0.,_pnum(p.data)))
            terminal_probability = [terminal_probability; fill(_terminal_sides.margin,count)]
        end
    end
    side_probability = !isnothing(_terminal_sides) && !isnothing(region) ? _terminal_sides.margin : terminal_probability
    events = (;chance_path,chance_terminal=side,path_probability,terminal_probability=side_probability,variance_floor,penalty,region)
    guesses = (;guess,x_guess,u_guess,tf_guess,L_guess)
    engine_opts = (;backend,eltype=T,codegen,verbose,use_cache,cache_dir)
    if method === :full_kkt
        gain_policy in (nothing,:explicit) || throw(ArgumentError("full KKT uses explicit gains"))
        isnothing(substeps) || throw(ArgumentError("substeps requires reduced KKT"))
        cpu = isnothing(backend) || backend === KA.CPU()
        # Preserve the established automatic mode for integrated targets.
        !isnothing(region) && !cpu && eval_on === :auto && (eval_on = :host)
        _free_initial(p.data) && !isnothing(chance_path) && eval_on === :auto && (eval_on = :host)
        e = Engine(p;engine_opts...,eval_on)
        _free_initial(p.data) && !isnothing(chance_path) && !isnothing(e.backend) &&
            throw(ArgumentError("Free initial chance rows require eval_on=:host"))
        ls = linear_solver === :auto ? (cpu ? :mumps : _is_metal(backend) ? :sds : :cudss) : linear_solver
        ls in (:sweeps,:mumps,:ma97,:cudss,:sds) || throw(ArgumentError("unsupported full KKT chance solver"))
        lagged = !native && chance_update !== :coupled
        s = _full_chance(e,native,chance_tol;lagged,region_probability=terminal_probability,events...)
        # A small initial barrier keeps the start close to active bounds.
        μ0 = isnothing(mu_init) && isnothing(warm_start) && (native || lagged) ? 1e-3 : mu_init
        # A large push away from zero can swamp the initial estimate variance
        # while the solver adjusts an infeasible duration.
        start = _free_time(p) ? (;bound_push=1e-8) : (;)
        ips = build_solver(p;engine=e,linear_solver=ls,tol,_chance=s,mu_init=μ0,
                           structural_order=!native,autoscale,warm_start,print_level,guesses...,start...,kwargs...)
        native && return _solve_native(e,ips,s,chance_tol)
    elseif method === :reduced_kkt
        e = _reduced_engine(p;gain_policy,eval_on,engine_opts...)
        steps = something(substeps,:auto)
        grid = steps isa Integer ? fill(steps,e.M) : steps
        base = _reduced_model(e;guesses...,substeps=grid,use_cache,cache_dir)
        a = Midpoint.chance_oracle(base,p;lagged=chance_update !== :coupled,events...)
        Midpoint.check_initial_chance(a,chance_tol,path_probability)
        s = a.w.chance
        opts = _warm_opts(warm_start,mu_init,tol)
        ca = Midpoint.solver_model(a;backend=e.model_backend,hessian=:approx,linear_solver,tol,print_level,opts...,kwargs...)
        e.cache[] = merge(ca,(;grid_data=nothing,chance=s))
    else
        throw(ArgumentError("method must be :full_kkt or :reduced_kkt"))
    end
    _solve_augmented(e,s,max_outer,chance_tol,chance_update)
end

function _solve_native(e,ips,s,tol)
    t = @elapsed st = Base.invokelatest(MadNLP.solve!,ips)
    _remember!(e,st)
    sol = _finish(e,st,t,true,true)
    # Fixed initial events have no NLP rows. Their multipliers stay zero.
    # Nominal state rows, when present, follow the chance rows.
    rows = e.ncon+1:e.ncon+length(s.ids)
    s.c[s.ids] .= Array(st.constraints)[rows]
    s.μ[s.ids] .= Array(st.multipliers)[rows]
    hit = if !isnothing(s.region)
        # Report the physical probability even at an infeasible final iterate.
        probability = only(_native_region_eval!(zeros(1),Array(st.solution),s.endpoint,
                                                Float64.(s.par[]),:hit))
        s.c[end] = s.endpoint.q - probability
        probability
    end
    violation = max(0.,maximum(s.c))
    residual = norm(max.(s.c,-s.μ),Inf)
    status = sol.status != :SOLVE_SUCCEEDED ? :INNER_FAILED :
             violation <= tol ? :SOLVE_SUCCEEDED : :CHANCE_VIOLATION
    history = [(;outer=1,update=:native,inner_tol=ips.opt.tol,linear_stats=sweep_stats(e),sol.status,sol.iter,sol.time,sec_per_iter=t/max(1,sol.iter),
                sol.objective,violation,residual,price_residual=0.,hit,penalty=0.,sweeps=0)]
    (;status,solution=sol,sol.objective,history,violation,residual,price_residual=0.,
      margins=copy(s.c),multipliers=copy(s.μ))
end

# A cold barrier restart can perturb small covariances near active bounds.
function _chance_inner(e,outer,lagged,inner_tol)
    opt = e.cache[].solver.opt
    tol,b = opt.tol,opt.barrier
    restart = outer > 1 && (e isa Engine || lagged) && b isa MadNLP.MonotoneUpdate
    keep = restart ? b.mu_init : nothing
    try
        opt.tol = inner_tol
        restart && (b.mu_init = b.mu_min)
        _resolve_stats!(e;warm=outer>1,warm_barrier=false,x0=nothing)
    finally
        opt.tol = tol
        restart && (b.mu_init = keep)
    end
end

# Anderson acceleration on the lagged fixed point. Scaling λ by ρ puts
# both halves in margin units. Keep ρ fixed so past residuals are comparable.
function _mix_chance!(past,s)
    ids = s.ids
    ρ = s.ρ[]
    x = [s.λ[ids]/ρ; s.anchor[ids]]
    f = [s.μ[ids]/ρ; s.spread[ids]] - x
    # A terminal target can still be moving after the path has settled.
    iszero(f) && return
    # Fit the combination with smallest residual, then take a half step.
    # A small ridge stabilizes nearly dependent residual differences.
    if isempty(past)
        next = x + 0.5 * f
    else
        D = stack(r.f - f for r in past)
        B = stack(r.x - x for r in past)
        G = D'D
        ridge = max(1e-12*dot(f,f), eps()*tr(G))
        γ = (G + ridge*I) \ (D'f)
        next = x - B*γ + 0.5*(f - D*γ)
    end
    push!(past,(;x,f))
    length(past) > 20 && popfirst!(past)
    for (j,i) in enumerate(ids)
        s.λ[i] = ρ * max(0.,next[j])
        # Prevent extrapolation through zero in the variance price λ/(2d₀).
        s.anchor[i] = max(next[length(ids)+j],0.2 * s.spread[i])
    end
end

function _solve_augmented(e,s,max_outer,chance_tol,update)
    history = NamedTuple[]
    past = NamedTuple[]
    tol = e.cache[].solver.opt.tol
    mode = update === :auto ? :lagged : update
    r = s.region
    # Limit growth relative to the initial penalty, preserving problem units.
    max_penalty = s.ρ[] / sqrt(eps(Float64))
    step = 2s.ρ[]
    scale = 1.
    for outer in 1:max_outer
        s.sweeps[] = 0
        e isa Engine && s.sync_device[]()
        # During automatic mixing, tighten the inner tolerance as the
        # scalar margins settle. Confirm convergence at the requested tol.
        previous = isempty(history) ? Inf : last(history).path_residual
        relax = update === :auto && mode === :anderson && previous > chance_tol && outer < max_outer
        inner_tol = relax ? max(tol,min(1e-4,previous/100)) : tol
        st,time = _chance_inner(e,outer,s.lagged,inner_tol)
        ok = st.status == MadNLP.SOLVE_SUCCEEDED
        # The last trial may have been rejected. Check the accepted point.
        # Outside ExaModels, host evaluation needs its own device transfer.
        z = st.solution isa Vector ? st.solution : Array(st.solution)
        valid = all(isfinite,z) && isfinite(e isa Engine ?
            _full_penalty!(s,z) : e.cache[].a.cb.obj(z))
        path_residual,price_residual = valid ? _chance_residual(s) : (Inf,Inf)
        residual = path_residual
        violation = valid ? maximum(s.c;init=0.) : Inf
        hit = nothing
        if valid && !isnothing(r)
            prior = isempty(history) ? 0. : r.q-last(history).hit
            if outer == 1
                scale = _region_scale(e,z)
                step *= scale
            end
            a = _region_update(r,step,scale,prior,chance_tol,2max_penalty*scale;
                               openloop=e.prob isa SOOCProblem)
            if isnothing(a)
                valid = false
                residual = violation = Inf
            else
                hit,step = a.hit,a.step
                violation = max(violation,a.c)
                residual = max(residual,a.residual)
                price_residual = max(price_residual,a.price)
            end
        end
        settled = max(residual,price_residual) <= chance_tol
        converged = inner_tol == tol && settled
        objective = valid ? st.objective-s.outer_cost[] : NaN
        push!(history,(;outer,update=mode,inner_tol,linear_stats=sweep_stats(e),status=Symbol(st.status),st.iter,time,sec_per_iter=time/max(1,st.iter),
             objective,violation,residual,path_residual,price_residual,hit,penalty=s.ρ[],sweeps=s.sweeps[]))
        if !ok || !valid || converged || outer==max_outer
            sol = _finish(e,st,time,true,true)
            status = !ok || !valid ? :INNER_FAILED : converged ? :SOLVE_SUCCEEDED : :OUTER_LIMIT
            margins = valid ? copy(s.c) : Float64[]
            multipliers = valid ? copy(s.μ) : Float64[]
            if valid && !isnothing(r)
                push!(margins,a.c)
                push!(multipliers,a.λ)
            end
            return (;status,solution=sol,objective,history,violation,residual,price_residual,
                    margins,multipliers)
        end
        # Confirm a relaxed solution at full accuracy with unchanged weights.
        settled && continue
        if !isnothing(r)
            r.λ = a.λ
            copyto!(r.anchor,r.x)
            copyto!(r.g,a.g)
            copyto!(r.W,a.W)
        end
        isempty(s.c) && continue
        # Ignore a rebound that still improves on two solves ago.
        older = outer > 2 ? history[end-2].path_residual : 0.
        if update === :auto && path_residual > max(previous,older,chance_tol)
            mode = :anderson
        end
        if mode === :anderson
            _mix_chance!(past,s)
        else
            copyto!(s.λ,s.μ)
            if s.lagged
                copyto!(s.anchor,s.spread)
            elseif e isa ReducedEngine && hasproperty(e.cache[].a.w,:start_prices)
                foreach(copyto!,e.cache[].a.w.start_prices,s.prices)
            end
            path_residual > max(chance_tol,0.65previous) && (s.ρ[] = min(4s.ρ[],max_penalty))
        end
    end
end
