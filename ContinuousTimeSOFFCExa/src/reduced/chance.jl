# Evaluate reduced chance margins and propagate their penalties through the mean
# and covariance derivatives.

# Rows for the same event share the compiled value, gradient and Hessian.
struct ChanceRow{T}
    node::Int
    step::Int
    moving_initial::Bool
    κ::Float64
    evaluate!::CoefficientKernel
    hrow::Vector{Int}
    hcol::Vector{Int}
    data::Vector{T}
end

function chance_rows(p,grid,path,terminal,path_probability,terminal_probability,T=Float64)
    d = p.data
    n = d.nx
    rows = ChanceRow{T}[]
    free = CT._free_time(d)
    z = Sy.variables(:z,1:n+1+CT._npar(d)+free)
    x,τ = z[1:n],z[n+1]
    tf = free ? z[end] : nothing
    t = free ? τ*tf : τ
    vars = free ? [x;tf] : x
    par = isnothing(d.params) ? nothing : NamedTuple{keys(d.params)}(Tuple(z[n+2:end-free]))
    par = CT._with_tf(d,par,tf)
    CT._foreach_chance_event(p,x,t,par,path,terminal,path_probability,terminal_probability) do c,a,κ,nodes
        # Share the sparsity pattern across nodes. Affine bounds have no
        # Hessian entries, even for a large state vector.
        dc = free ? [a;Sy.derivative(c,tf)] : a
        I,J,H = findnz(Sy.sparsejacobian(a,vars))
        moving = first(nodes)==1 && CT._initial_event(d,c,a,x,τ,tf)
        f! = kernel(CT._emit_expr(:iip,[c;dc;H],z),T)
        for i in nodes
            push!(rows,ChanceRow(i,grid.edge[i],i==1 && moving,κ,f!,I,J,zeros(T,1+length(dc)+length(H))))
        end
    end
    rows
end

function chance_workspace(a,p;chance_path=nothing,chance_terminal=nothing,
                          path_probability=.99,terminal_probability=.99,
                          variance_floor=1e-12,penalty=10.,lagged=false,region=nothing)
    r = a.w.r
    T = CT._eltype(a.e)
    rows = chance_rows(p,r.grid,chance_path,chance_terminal,path_probability,terminal_probability,T)
    m,n = length(rows),a.e.nx
    state = CT._chance_state(m,variance_floor,penalty,lagged,region)
    # Each free-time event uses its own stage clock, including the final map.
    free = a.e.oclk != 0
    z = copy(r.terminal)
    free && push!(z,p.data.T)
    indices = [free ? [first(ranges(a.e,i));clock(a.e,i)] : first(ranges(a.e,i)) for i in 1:a.e.M]
    if CT._free_initial(p.data)
        first_node = CT._initial_columns(a.e)
        pushfirst!(indices,free ? [first_node;clock(a.e,1)] : first_node)
    end
    last = length(indices)
    stages = lagged && !isnothing(chance_path) ? (1:last) :
             lagged || !isnothing(region) ? (last:last) : (1:0)
    ids = findall(row -> row.node != 1 || row.moving_initial, rows)
    (;state...,rows,ids,stages,indices,z,Va=zeros(T,n),
      curvature=[zeros(T,n+free,n+free) for _ in stages],
      prices=zero.(r.allP),target=zero.(r.allP))
end

function chance_geometry!(w,e,v)
    s = w.chance
    n = e.nx
    copyto!(s.z,1,w.r.terminal,1,length(w.r.terminal))  # includes the current problem parameters
    if !isnothing(s.region)
        copyto!(s.region.x,view(v,s.indices[end]))
    end
    for id in s.ids
        row = s.rows[id]
        i = row.node-1
        x = i==0 ? CT._initial_mean(e,v) : view(v,first(ranges(e,i)))
        copyto!(s.z,1,x,1,n)
        s.z[n+1] = i*e.dtau
        e.oclk == 0 || (s.z[end] = v[clock(e,max(1,i))])
        row.evaluate!(row.data,s.z)
    end
    if s.lagged
        # The price is fixed, but a nonlinear event's normal depends on x.
        foreach(W->fill!(W,0.),s.prices)
        isnothing(s.region) || copyto!(s.prices[end],CT._region_weight(s.region))
        for i in s.ids
            row = s.rows[i]
            s.λ[i] == 0 && continue
            a = view(row.data,2:n+1)
            mul!(s.prices[row.step],a,a',eltype(a)(s.λ[i]*row.κ^2/(2s.anchor[i])),1)
        end
    end
end

# A projection along a null direction can round just below zero. Only
# absorb cancellation at the scale of this quadratic form. A larger
# negative value invalidates the trial, regardless of the user's floor.
function projected_variance(a, Va, P, Σ=nothing)
    v = dot(a,Va)
    if v < 0
        scale = maximum(abs,P) + (isnothing(Σ) ? zero(v) : maximum(abs,Σ))
        bound = 8length(a)*eps(eltype(a))*scale*sum(abs,a)^2
        return -v <= bound ? zero(v) : oftype(v,NaN)
    end
    v
end

# With V=P+Σ, a=∇g and σ²=a'Va+ε the local derivatives are
# ∂c/∂V = κ aa'/(2σ),   ∂c/∂x = a + κ (∇²g)Va/σ.
function chance_terms!(s,P,Σ)
    n = length(s.Va)
    s.lagged || foreach(W->fill!(W,0.),s.target)
    penalty = 0.
    for i in s.ids
        row = s.rows[i]
        j = row.step
        a = view(row.data,2:n+1)
        mul!(s.Va,P[j],a)
        mul!(s.Va,Σ[j],a,1,1)
        variance = projected_variance(a,s.Va,P[j],Σ[j])+s.variance_floor
        isfinite(variance) && variance > 0 || return Inf
        σ = sqrt(variance)
        c = row.data[1]+row.κ*σ
        isfinite(c) || return Inf
        if s.lagged
            cost = CT._lagged_step!(s,i,row.data[1],row.κ*σ)
        else
            μ,cost = CT._chance_step!(s,i,c)
            μ == 0 || mul!(s.target[j],a,a',eltype(a)(μ*row.κ/(2σ)),1)
        end
        penalty += cost
    end
    if !isnothing(s.region)
        penalty += CT._region_cost!(s.region,s.region.x,P[end]+Σ[end])
        s.lagged || (s.target[end] .+= CT._region_weight(s.region))
    end
    s.outer_cost[] = penalty
end

# With lagged spread, the active penalty contributes ρ aaᵀ to the mean
# Hessian. Keep that block separate from the secant approximation.
function add_mean_gradient!(out,e,s,P,Σ)
    n = e.nx
    foreach(H->fill!(H,0.),s.curvature)
    for i in s.ids
        row = s.rows[i]
        μ = s.μ[i]
        μ == 0 && (!s.lagged || s.λ[i] == 0) && continue
        fixed_start = !CT._free_initial(e.prob.data)
        b = max(1,row.node-fixed_start)
        g = view(out,s.indices[b])
        k = length(g)
        dc = view(row.data,2:k+1)
        a = view(dc,1:n)
        if row.moving_initial && fixed_start
            # x₀ is fixed. Only the duration can change this event.
            g[end] += μ*dc[end]
            s.lagged && μ > 0 && (s.curvature[1][end,end] += s.ρ[]*dc[end]^2)
        else
            g .+= μ .* dc
            if s.lagged && μ > 0
                mul!(s.curvature[b-first(s.stages)+1],dc,dc',eltype(a)(s.ρ[]),1)
            end
        end
        # Only a changing normal contributes the (∇²g)Va term.
        isempty(row.hrow) && continue
        mul!(s.Va,P[row.step],a)
        mul!(s.Va,Σ[row.step],a,1,1)
        σ = sqrt(projected_variance(a,s.Va,P[row.step],Σ[row.step])+s.variance_floor)
        weight = s.lagged ? s.λ[i]*row.κ^2/s.anchor[i] : μ*row.κ/σ
        for j in eachindex(row.hrow)
            col = row.hcol[j]
            row.moving_initial && fixed_start && col <= n && continue
            g[col] += weight*row.data[k+1+j]*s.Va[row.hrow[j]]
        end
    end
    if !isnothing(s.region)
        view(out,s.indices[end]) .+= CT._region_gradient(s.region)
        s.curvature[end] .+= 2 .* s.region.W
    end
    out
end

function chance_curvature(cb,e,s)
    isempty(s.stages) && return cb
    O = (;I=copy(cb.O.I),J=copy(cb.O.J))
    for b in s.stages
        append_triangle!(O,s.indices[b])
    end
    function objh!(out,v)
        n = length(cb.O.I)
        cb.objh!(view(out,1:n),v)
        pack_curvature!(out,n,s.curvature)
        out
    end
    merge(cb,(;O,objh! = Callback(CT._eltype(e),objh!)))
end

function explicit_penalty!(w,e,v,Σ,cost)
    s = w.chance
    chance_geometry!(w,e,v)
    penalty = chance_terms!(s,w.r.allP,Σ)
    s.lagged || foreach(copyto!,s.prices,s.target)
    cost+penalty
end

# Treat each node price as a quadratic cost impulse. At consistency the
# impulse equals the derivative of the augmented penalty w.r.t. V. Subtract
# its linear cost once so the derivative through the prices cancels.
function priced_forward!(a,w,v,Hu)
    (;e,k,policy) = a
    s,r = w.chance,w.r
    chance_geometry!(w,e,v)
    # Rejected line-search trials must leave the starting weights unchanged.
    s.lagged || foreach(copyto!,s.prices,w.start_prices)
    α = 1.
    Σ = w.estimate
    for iter in 1:256
        s.sweeps[] += 1
        if isnothing(policy)
            # Changing a quadratic state cost leaves the Kalman filter unchanged.
            if iter == 1
                cost = refresh!(w,e,k,v)
            else
                regulator_steps!(w)
                cost = feedback_cost(w)
            end
            isfinite(cost) || return Inf
            regulator_adjoint!(w)
        else
            cost = policy_solve!(policy,w,e,k,v,Hu)
            isfinite(cost) || return Inf
        end
        penalty = chance_terms!(s,r.allP,Σ)
        isfinite(penalty) || return Inf
        err = s.lagged ? 0. : maximum(eachindex(s.prices)) do j
            W,T = s.prices[j],s.target[j]
            maximum(abs(W[i]-T[i]) for i in eachindex(W))/(1+maximum(abs,T))
        end
        if err < max(1e-10,32eps(CT._eltype(e)))
            correction = sum(dot(W,P)+dot(W,Z) for (W,P,Z) in zip(s.prices,r.allP,Σ))
            return cost-correction+penalty
        end
        # Aitken relaxation along the previous change in the price residual.
        # Convex mixing preserves positive semidefinite node prices.
        num = den = 0.
        for (W,T,D) in zip(s.prices,s.target,w.defect), i in eachindex(W)
            d = T[i]-W[i]
            δ = d-D[i]
            num += δ*D[i]
            den += δ^2
            D[i] = d
        end
        if iter > 1 && den > 0
            α = clamp(-α*num/den,0.001,1.)
        end
        for (W,D) in zip(s.prices,w.defect)
            W .+= α .* D
        end
    end
    Inf
end

# Check events that cannot change with the initial mean or the duration.
function check_initial_chance(a,tol,probability)
    r,s = a.w.r,a.w.chance
    n = a.e.nx
    copyto!(s.z,1,a.e.x0c,1,n)
    s.z[n+1] = 0.
    index = 0
    for (i,row) in enumerate(s.rows)
        row.node == 1 || continue
        index += 1
        row.moving_initial && continue
        row.evaluate!(row.data,s.z)
        normal = view(row.data,2:n+1)
        mul!(s.Va,r.P[1],normal)
        floor = CT._initial_floor(probability,index,s.variance_floor)
        σ = sqrt(projected_variance(normal,s.Va,r.P[1]) + floor)
        s.c[i] = row.data[1] + row.κ*σ
        CT._check_initial_margin(s.c[i],tol,index,probability)
    end
end

function chance_oracle(a,p;kwargs...)
    s = chance_workspace(a,p;kwargs...)
    (;e,k,nominal,meta,counts) = a
    if k.openloop
        # The state covariance is P alone. Propagate its node prices
        # through the ordinary open-loop adjoint without a regulator.
        w = merge(a.w,(;chance=s))
        zero_estimate = zero.(w.r.allP)
        function open_forward!(v,Hu)
            cost = refresh!(w,e,k,v)
            isfinite(cost) || return cost
            explicit_penalty!(w,e,v,zero_estimate,cost)
        end
        function open_pullback!(out,Hu)
            workspace_gradient!(out,e,k,w,Hu)
            add_mean_gradient!(out,e,s,w.r.allP,zero_estimate)
        end
        callbacks = moment_callbacks(e,nominal,meta.x0,open_forward!,open_pullback!)
        return merge(a,(;cb=chance_curvature(callbacks.cb,e,s), w,
            callbacks.invalidate!,callbacks.ensure_gradient!))
    end
    if !hasproperty(a,:policy)
        w = merge(a.w,(;chance=s))
        b = covariance_oracle(e,k,nominal,meta,counts,w)
        return merge(b,(;cb=chance_curvature(b.cb,e,s)))
    end
    r = merge(a.w.r,(;s.prices,ends=zero.(a.w.r.allS[2:end])))
    w = merge(a.w,(;chance=s,r,estimate=zero.(r.allP),defect=zero.(r.allP),
                   start_prices=zero.(r.allP)))
    function forward!(v,Hu)
        try
            priced_forward!(a,w,v,Hu)
        catch err
            err isa Union{SingularException,PosDefException} || rethrow()
            Inf
        end
    end
    function pullback!(out,Hu)
        isnothing(a.policy) ? workspace_gradient!(out,e,k,w,Hu) : policy_gradient!(out,e,w,a.policy)
        add_mean_gradient!(out,e,s,r.allP,w.estimate)
    end
    (;cb,update!,invalidate!,ensure_gradient!) =
        moment_callbacks(e,nominal,meta.x0,forward!,pullback!)
    function evaluate(v)
        cost = update!(v)
        isfinite(cost) || return nothing
        allP = copy.(r.allP)
        (;cost,P=allP[r.grid.edge],allP,allS=copy.(r.allS),ends=copy.(r.ends),policy_snapshot(w,k)...)
    end
    merge(a,(;cb=chance_curvature(cb,e,s),w,evaluate,invalidate!,ensure_gradient!))
end
