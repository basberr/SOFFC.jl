module Midpoint

using LinearAlgebra, SparseArrays
import ..ContinuousTimeSOFFCExa as CT
import MadNLP as MN
const Sy = CT.Symbolics
const Exa = CT.ExaModels

using KernelAbstractions
include("mean.jl")
include("device_mean.jl")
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

# Hold Γ fixed. The variation of Γ belongs to the tangent and adjoint
# sweeps. Accumulate ∇²(Γᵀc) row by row to avoid tracing a large sum.
function contracted_hessian(c, vars, z)
    Γ = Sy.variables(:Γ, 1:length(c))
    rows, cols, values = CT._rowwise_hessian(c, vars, Γ)
    expr = isempty(values) ? nothing : CT._emit_expr(:iip, values, z, Γ)
    (;rows, cols, expr)
end

# Generate only the nonzeros of the raw descriptor coefficients and their
# Jacobian. Differentiate the small matrix solves separately, in reverse.
function coefficient_expr(p, lifted, exact=false)
    d = p.data
    n, m = d.nx, d.nu
    free = CT._free_time(d)
    nv = n+m+lifted*n+free
    z = Sy.variables(:z,1:nv+1+CT._npar(d))
    x,u,t = z[1:n],z[n+1:n+m],z[nv+1]
    par = d.params === nothing ? nothing : NamedTuple{keys(d.params)}(Tuple(z[nv+2:end]))
    if free
        tf = z[nv]
        t *= tf
        par = CT._with_tf(d,par,tf)
    end
    f, mass = CT._drift_maps(p,x,u,t,par)
    M = isnothing(mass) ? Matrix{Float64}(I,n,n) : mass
    # M can be constant even if prescaling removed all the lifted rows.
    # Keep both ends of each coupling so M is identity outside this block.
    mass_rows = isnothing(mass) ? Int[] : sort!(union(CT._lift_rows(M,n), CT._lift_rows(M',n)))
    Jx, Ju = CT._drift_jacobians(f,mass,x,u,lifted ? z[n+m+1:n+m+n] : nothing)
    J = Matrix(Jx)
    G = Matrix(CT._u2(p,p.G_rhs,x,u,t,par))
    openloop = p isa CT.SOOCProblem
    l = CT._u2(p,p.l,x,u,t,par)
    Q,R,N = CT._cost_weights(l,x,u;control=!openloop,cross=CT._cross_terms(p))
    if openloop
        # Keep the block offsets without tracing controller or sensor coefficients.
        B = C = H = R = zeros(0,0)
    else
        B = Matrix(Ju)
        C = CT._observation_jacobian(p,x,t,par)
        H = CT._observation_noise(p,x,t,par)
    end
    # In normalized time, drift and running weights scale by tf and
    # noise amplitudes by sqrt(tf). The clock column is differentiated too.
    if free
        J,G,Q = tf.*J,sqrt(tf).*G,tf.*Q
        if !openloop
            B,C,H,R = tf.*B,tf.*C,sqrt(tf).*H,tf.*R
        end
    end
    blocks = (M,J,B,G,C,H,Q,R)
    isnothing(N) || (blocks = (blocks...,free ? tf.*N : N))
    if CT._noise1(p)
        # Differentiate M G = G_rhs locally, with the solved G as an independent input.
        # The reverse pass sends the resulting G weight through the same mass solve.
        gs = Sy.variables(:gs,1:length(G))
        gx,gu = CT._noise_jacobians(G,x,u,mass,reshape(gs,size(G)))
        hx,_ = CT._noise_jacobians(H,x,Sy.Num[])
        blocks = (blocks...,gx...,gu...,hx...)
        z = vcat(z,gs)
    end
    sizes = collect(map(size,blocks))
    edges = cumsum([0;collect(map(length,blocks))])
    raw = Sy.Num.(vcat(vec.(blocks)...))
    idx = findall(!iszero,raw)
    vals = raw[idx]
    vars = CT._noise1(p) ? vcat(z[1:nv],gs) : z[1:nv]
    rows,cols,j = findnz(Sy.sparsejacobian(vals,vars))
    # Differentiate only the control columns of the raw Jacobian. Keep
    # one triangle of each coefficient's local Hessian. For order-one
    # noise gs is independent here: its coefficient -M_x is control-free.
    uj = findall(c -> n < c <= n+m, cols)
    hi,hj,h = isempty(uj) ? (Int[],Int[],Sy.Num[]) : findnz(Sy.sparsejacobian(j[uj],u))
    entries = [(idx[rows[uj[i]]],cols[uj[i]]-n,c) for (i,c) in zip(hi,hj)]
    keep = findall(t -> t[2] >= t[3],entries)
    curvature = entries[keep]
    hess = isempty(keep) ? nothing : CT._emit_expr(:iip,h[keep],z)
    # Use the same compressed coordinate order as NewtonKrylov.
    contract = exact ? contracted_hessian(raw, vars[sort!(unique(cols))], z) : nothing
    (; sizes,edges,idx,rows,cols,nv,mass_rows,curvature,hess,contract,cross=CT._cross_terms(p),noise=CT._noise1(p),
       val=CT._emit_expr(:iip,vals,z),jac=CT._emit_expr(:iip,j,z))
end

# Use exactly the same midpoint map for the mean dynamics and the moments.
function ranges(e,i)
    c,n,m,o = e.code,e.nx,e.nu,(i-1)*e.nnode
    o+1:o+n,o+c.ou+1:o+c.ou+m,o+c.oxd+1:o+c.oxd+c.nxd
end
# The terminal weight affects both the terminal trace and the entire
# backward Riccati sweep. Use the actual endpoint, never the midpoint.
function terminal_expr(p, exact=false)
    fixed = CT._qf_const(p)
    fixed === nothing || return fixed
    d = p.data
    z = Sy.variables(:xend,1:d.nx+1+CT._npar(d))
    x = z[1:d.nx]
    par = d.params === nothing ? nothing : NamedTuple{keys(d.params)}(Tuple(z[d.nx+2:end]))
    tf = z[d.nx+1]
    Q = CT._qf_sym(p,x,tf,CT._with_tf(d,par,tf))
    vars = CT._free_time(d) ? z[1:d.nx+1] : x
    rows,cols,j = findnz(Sy.sparsejacobian(vec(Q),vars))
    contract = exact ? contracted_hessian(vec(Q), vars, z) : nothing
    (;rows,cols,contract,val=CT._emit_expr(:iip,vec(Q),z),jac=CT._emit_expr(:iip,j,z))
end

# Keep each generated function's identity out of the Riccati workspace
# and threaded sweeps, so different plants share the compiled methods.
struct CoefficientKernel
    f::Function
end
(k::CoefficientKernel)(out,z) = (k.f(out,z); nothing)
(k::CoefficientKernel)(out,z,Γ) = (k.f(out,z,Γ); nothing)
kernel(expr,T=Float64) = isnothing(expr) ? nothing : CoefficientKernel(CT._compile_expr(expr,:rgf,T))
include("chance.jl")

materialize(a::AbstractMatrix,T=Float64) = convert(Matrix{T},a)
function materialize(a,T=Float64)
    data = Base.structdiff(a,(;val=nothing,jac=nothing,hess=nothing,contract=nothing))
    c = a.contract
    contract = isnothing(c) ? nothing : (;c.rows, c.cols, eval! = kernel(c.expr,T))
    merge(data,(;contract, values! = kernel(a.val,T), jac! = kernel(a.jac,T),
                 hess! = kernel(get(a,:hess,nothing),T)))
end
# Formulation flags belong to the live problem, including on cache hits.
kernel_for(p,k) = merge(k,(;openloop=p isa CT.SOOCProblem,covariance=CT._covariance(p)))
trace_coefficients(p, lifted, exact=false) = kernel_for(p,materialize(coefficient_expr(p,lifted,exact)))
terminal_weight(p, exact=false) = materialize(terminal_expr(p,exact))
const traces = Dict{Any,Any}()
const trace_version = CT._code_fingerprint(@__FILE__)
function coefficients(p,lifted,use_cache,cache_dir,exact,trace,T=Float64)
    compile(ast) = map(a -> materialize(a,T),ast)
    if !use_cache
        k,Qf = compile((coefficient_expr(p,lifted,exact),terminal_expr(p,exact)))
        return kernel_for(p,k),Qf
    end
    key = merge(CT.compute_cache_key(p,trace),(;midpoint=trace_version,lifted,exact))
    k,Qf = lock(CT._CODE_LOCK) do
        get!(traces,(key,T)) do
            ast = CT.load_cached_node_ast(p;key,cache_dir,ast_type=Tuple)
            if isnothing(ast)
                ast = (coefficient_expr(p,lifted,exact),terminal_expr(p,exact))
                CT.save_cached_node_ast(p,ast;key,cache_dir)
            end
            compile(ast)
        end
    end
    kernel_for(p,k),Qf
end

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

# Sparse Hessian coordinates follow the same column order as pack_curvature!.
function append_triangle!(O,ids)
    for j in eachindex(ids), i in j:lastindex(ids)
        push!(O.I,ids[i])
        push!(O.J,ids[j])
    end
    O
end

function control_pattern(nominal,e,HL)
    O = (;I=copy(nominal.I),J=copy(nominal.J))
    for i in 1:e.M
        append_triangle!(O,ranges(e,i)[2])
    end
    offset = e.nvar
    for H in HL
        append_triangle!(O,offset+1:offset+size(H,1))
        offset += size(H,1)
    end
    O
end

function pack_curvature!(out,j,blocks)
    for H in blocks, col in axes(H,2), row in col:size(H,1)
        j += 1
        out[j] = H[row,col]
    end
    j
end

# All stochastic models cache a rollout at one point. The reverse pass
# also fills the local curvature blocks, so a Hessian request may need it
# even when MadNLP has only asked for the objective at this point.
function moment_callbacks(e,nominal,x0,forward!,pullback!; initial=nothing,HL=())
    T = CT._eltype(e)
    Hu = [zeros(T,e.nu,e.nu) for _ in 1:e.M]
    O = control_pattern(nominal.O,e,HL)
    last = copy(x0)
    cost = Ref(something(initial,Inf))
    gradbuf = similar(x0)
    gradient_ready = Ref(false)
    function invalidate!()
        last[1] = NaN
        gradient_ready[] = false
    end
    isnothing(initial) && invalidate!()
    function update!(v)
        if last != v
            invalidate!()
            cost[] = forward!(v,Hu)
            copyto!(last,v)
        end
        cost[]
    end
    obj(v) = nominal.obj(v)+update!(v)
    function grad!(out,v)
        isfinite(update!(v)) || return fill!(out,NaN)
        nominal.grad!(out,v)
        gradient_ready[] = false
        pullback!(out,Hu)
        gradient_ready[] = true
        out
    end
    function ensure_gradient!(v)
        isfinite(update!(v)) || return false
        gradient_ready[] || grad!(gradbuf,v)
        true
    end
    function objh!(out,v)
        ensure_gradient!(v) || return fill!(out,NaN)
        j = length(nominal.O.I)
        nominal.objh!(view(out,1:j),v)
        j = pack_curvature!(out,j,Hu)
        pack_curvature!(out,j,HL)
        out
    end
    cb = merge(nominal,(;obj=Callback(T,obj),grad! = Callback(T,grad!),objh! = Callback(T,objh!),O))
    (;cb,update!,invalidate!,ensure_gradient!)
end

function build_oracle(e,k,nominal,meta,counts,w,initial,policy=nothing)
    forward!(v,Hu) = isnothing(policy) ? refresh!(w,e,k,v) : policy_solve!(policy,w,e,k,v,Hu)
    pullback!(out,Hu) = isnothing(policy) ? workspace_gradient!(out,e,k,w,Hu) : policy_gradient!(out,e,w,policy)
    # With multiplicative noise the initial Riccati pass still needs policy iteration.
    cached = isnothing(policy) ? initial : nothing
    (;cb,update!,invalidate!,ensure_gradient!) =
        moment_callbacks(e,nominal,meta.x0,forward!,pullback!;initial=cached)

    # Return independent snapshots so later solver calls cannot mutate them.
    function evaluate(v)
        cost = update!(v)
        isfinite(cost) || return nothing  # the workspace can contain an incomplete rollout
        r = w.r
        allP = copy.(r.allP)
        P = allP[r.grid.edge]
        k.openloop && return (;cost,P,allP)
        allS = copy.(r.allS)
        k.covariance && return (;cost,P,allP,allS,policy_snapshot(w,k)...)
        (;cost,P,S=allS[r.grid.edge],allP,allS)
    end
    (;e,cb,meta,evaluate,nominal,counts,w,k,invalidate!,policy,ensure_gradient!)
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
