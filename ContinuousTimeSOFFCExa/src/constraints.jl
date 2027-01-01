# Sparse state rows shared by the two KKT methods and full-KKT chance events.

# One scalar event, evaluated at successive state nodes or only at T.
# Coupled endpoint rows gather their two nodes once per evaluation.
struct _EventBlock
    stages::UnitRange{Int}
    value!::Function
    jac!::Function
    hess!::Function
    cols::Vector{Int}
    hrow::Vector{Int}
    hcol::Vector{Int}
    inputs::Union{Nothing,Vector{Int}}
end

# Keep fixed coordinates constant even in a partially free initial block.
function _initial_symbols(e)
    d = e.prob.data
    _free_initial(d) || return e.x0c
    z = _vars(:x0,e.nx)
    [d.x0_lb[i] == d.x0_ub[i] ? e.x0c[i] : z[i] for i in 1:e.nx]
end

function _event_block(e,stages,c,w,par,native,split; initial=false)
    inputs = nothing
    if initial && _free_initial(e.prob.data)
        stage = only(stages)
        # One stage (including its clock) followed by the initial mean.
        offset = (stage-1)*e.nnode
        inputs = [offset+1:offset+e.nnode; _initial_columns(e)]
        w = [w; _vars(:x0,e.nx)]
    end
    # Restrict the Hessian to variables used by the event.
    used = Set(Symbolics.get_variables(c))
    cols = findall(z -> Symbolics.value(z) in used,w)
    vars = w[cols]
    y = _vars(:weight,3)
    # Native rows use c. Coupled penalties differentiate A(c). Lagged
    # penalties differentiate A(g+d₀)+wᵥ d² with d₀ and wᵥ held constant.
    values = isnothing(split) ? [c] : split
    f = first(values)
    df = Symbolics.gradient(f,vars)
    H = y[1] .* Symbolics.sparsehessian(f,vars)
    if !native
        H = H + y[2] .* (df * transpose(df))
        df = y[1] .* df
    end
    if !isnothing(split)
        H = H + y[3] .* Symbolics.sparsehessian(last(values),vars)
        df = df + y[3] .* Symbolics.gradient(last(values),vars)
    end
    I,J,V = _lower_nz(sparse(H))
    cg = isnothing(e.backend) ? :rgf : :eval
    emit(args...) = _compile_expr(_emit_expr(:iip,args...),cg,_eltype(e))
    jac! = native ? emit(df,w,par) : emit(df,w,y,par)
    # Patterns are stage-relative, even when some columns are nonlocal.
    if !isnothing(inputs)
        cols = inputs[cols] .- (only(stages)-1)*e.nnode
    end
    _EventBlock(stages,emit(values,w,par),jac!,emit(V,w,y,par),cols,cols[I],cols[J],inputs)
end

@inline function _event_lane!(out,x,y,f,par,width,first_stage,nz,i)
    t = first_stage+i-1
    @inbounds begin
        v = view(x,(t-1)*width+1:t*width)
        r = view(out,(i-1)*nz+1:i*nz)
        if isnothing(y)
            f(r,v,_at(par,t))
        else
            f(r,v,view(y,i:i),_at(par,t))
        end
    end
    nothing
end

@kernel function _event_kernel!(out,@Const(x),y,f,par,width,start,nz)
    i = @index(Global)
    _event_lane!(out,x,y,f,par,width,start,nz,i)
end

function _event_eval!(out,x,s,which,y=nothing)
    start = row = 0
    for b in s.blocks
        m = length(b.stages)
        f = getfield(b,which)
        nz = which === :value! ? (s.lagged ? 2 : 1) : which === :jac! ? length(b.cols) : length(b.hrow)
        vals = view(out,start+1:start+m*nz)
        weights = isnothing(y) ? nothing : view(y,row+1:row+m)
        if !isnothing(b.inputs)
            v = view(x,b.inputs)
            p = _at(s.par[],only(b.stages))
            isnothing(weights) ? f(vals,v,p) : f(vals,v,weights,p)
        elseif isnothing(s.backend)
            for i in 1:m
                _event_lane!(vals,x,weights,f,s.par[],s.width,first(b.stages),nz,i)
            end
        elseif nz > 0
            _event_kernel!(s.backend)(vals,x,weights,f,s.par[],s.width,first(b.stages),nz;ndrange=m)
        end
        start += m*nz
        row += m
    end
    isnothing(s.backend) || KA.synchronize(s.backend)
    out
end

function _add_event_rows(core,v,s,n,lo,hi,host_eval)
    core, rows = ExaModels.add_con(core,n;lcon=lo,ucon=hi)
    core, _ = ExaModels.add_eval(core,(rows,),(v,),
        (out,x) -> _event_eval!(out,x,s,:value!);
        jac! = (out,x) -> _event_eval!(out,x,s,:jac!),
        hess! = (out,x,y) -> _event_eval!(out,x,s,:hess!,y),
        jac_structure! = (I,J) -> (append!(I,s.jrow),append!(J,s.jcol)),
        hess_structure! = (I,J) -> (append!(I,s.hrow),append!(J,s.hcol)),
        nnzj=length(s.jrow),nnzh=length(s.hrow),adapt=Val(host_eval))
    core
end

# Both methods store x at the right endpoint of each interval. Reduced
# midpoint sampling is only used for the dynamics and moment integrals.
function _add_state_constraints(core, v, e, rows, events)
    d = e.prob.data
    T = _eltype(e)
    w, par = _vars(:w,e.nnode), _vars(:par,length(e.par[]))
    x = w[e.code.ox .+ (1:e.nx)]
    p = par[3:2+_npar(d)]
    t = par[2]
    if e.oclk != 0
        tf = w[e.code.otf+1]
        t *= tf
        p[findfirst(==(:T),keys(d.params))] = tf
    end
    x0 = _initial_symbols(e)
    blocks = _EventBlock[]
    jrow,jcol,hrow,hcol = Int[],Int[],Int[],Int[]
    lower,upper = T[],T[]

    function add!(expr, stages, row; initial=false)
        isempty(stages) && return
        variables = Symbolics.get_variables(expr)
        coupled = initial || row.name === :boundary
        if isdisjoint(variables,w) && !(coupled && !isdisjoint(variables,x0))
            # Fixed rows do not belong in the KKT system. A new solve
            # rechecks them with the current parameters and boundary data.
            value = _compile_expr(_emit_expr(:scalar,expr,par),:rgf,T)
            for i in stages
                h = value(_at(e.par[],i))
                tol = 32eps(T)*max(one(T),abs(h))
                isfinite(h) && row.lo-tol <= h <= row.hi+tol || throw(ArgumentError(
                    "Fixed $(row.name)[$(row.i)] at node $(initial ? 1 : i+1) is $h, outside [$(row.lo), $(row.hi)]"))
            end
            return
        end
        b = _event_block(e,stages,expr,w,par,true,nothing; initial=coupled)
        push!(blocks,b)
        for i in stages
            # Register only rows that actually reach the NLP, in the same
            # order as the Jacobian. Fixed rows above have no multiplier.
            stage = row.name === :boundary ? 0 : i
            push!(events.rows,stage)
            row.lo == row.hi || push!(events.slacks,stage)
            push!(lower,row.lo)
            push!(upper,row.hi)
            offset = (i-1)*e.nnode
            append!(jrow,fill(length(lower),length(b.cols)))
            append!(jcol,offset .+ b.cols)
            append!(hrow,offset .+ b.hrow)
            append!(hcol,offset .+ b.hcol)
        end
    end
    terminal = findall(d.xf_lb .== d.xf_ub)
    fixed = findall(d.x_lb .== d.x_ub)
    for row in rows
        state = row.name === :boundary ? [x0; x] : x
        expr = Symbolics.Num(row.value(state,t,p))
        if row.name === :path
            initial = Symbolics.substitute(expr,Dict([x;par[2]] .=> [x0;0.]))
            # The first stage carries the first copy of a free horizon.
            add!(initial,1:1,row; initial=true)
        end
        if !isempty(fixed)
            expr = Symbolics.substitute(expr,Dict(x[fixed] .=> d.x_lb[fixed]))
        end
        if row.name === :path
            if isempty(terminal)
                add!(expr,1:e.M,row)
                continue
            end
            add!(expr,1:e.M-1,row)
        end
        isempty(terminal) || (expr = Symbolics.substitute(expr,Dict(x[terminal] .=> d.xf_lb[terminal])))
        add!(expr,e.M:e.M,row)
    end
    isempty(lower) && return core
    s = (;blocks,jrow,jcol,hrow,hcol,par=e.par,width=e.nnode,backend=nothing,lagged=false)
    _add_event_rows(core,v,s,length(lower),lower,upper,false)
end
