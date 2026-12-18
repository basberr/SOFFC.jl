module Midpoint

using LinearAlgebra, SparseArrays
import ..ContinuousTimeSOFFCExa as CT
import MadNLP as MN
const Sy = CT.Symbolics
const Exa = CT.ExaModels

include("mean.jl")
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
    f = collect(CT._u2(p,p.f_rhs,x,u,t,par))
    M = isnothing(p.mass_matrix) ? Matrix{Float64}(I,n,n) :
        Matrix(CT._u1(p,p.mass_matrix,x,t,par))
    # M can be constant even if prescaling removed all the lifted rows.
    r = lifted ? f - M*z[n+m+1:n+m+n] : f
    J = Matrix(Sy.sparsejacobian(r,x))
    G = Matrix(CT._u2(p,p.G_rhs,x,u,t,par))
    openloop = p isa CT.SOOCProblem
    if openloop
        # Keep the descriptor block offsets shared without tracing any
        # controller or observation coefficients.
        B = C = H = R = zeros(0,0)
        Q = Sy.hessian(CT._u2(p,p.l,x,u,t,par),x) ./ 2
    else
        B = Matrix(Sy.sparsejacobian(f,u))
        C = Matrix(Sy.sparsejacobian(collect(CT._u1(p,p.g,x,t,par)),x))
        H = isnothing(p.H) ? Matrix{Float64}(I,d.ny,d.ny) : Matrix(CT._u1(p,p.H,x,t,par))
        Q,R = CT._auto_QR(p,x,u,t,par)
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
    if CT._cross_terms(p)
        Nc = CT._auto_N(p,x,u,t,par)
        blocks = (blocks...,free ? tf.*Nc : Nc)
    end
    if CT._noise1(p)
        # Differentiate M G = G_rhs locally, with the solved G as an independent input.
        # The reverse pass sends the resulting G weight through the same mass solve.
        gs = Sy.variables(:gs,1:length(G))
        gr = G-M*reshape(gs,size(G))
        gx,gu = CT._noise_jacobians(gr,x,u)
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
    (; sizes,edges,idx,rows,cols,nv,curvature,hess,contract,cross=CT._cross_terms(p),noise=CT._noise1(p),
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
kernel(expr) = isnothing(expr) ? nothing : CoefficientKernel(CT._compile_expr(expr,:rgf))

materialize(a::AbstractMatrix) = a
function materialize(a)
    data = Base.structdiff(a,(;val=nothing,jac=nothing,hess=nothing,contract=nothing))
    c = a.contract
    contract = isnothing(c) ? nothing : (;c.rows, c.cols, eval! = kernel(c.expr))
    merge(data,(;contract, values! = kernel(a.val), jac! = kernel(a.jac),
                 hess! = kernel(get(a,:hess,nothing))))
end
# Formulation flags belong to the live problem, including on cache hits.
kernel_for(p,k) = merge(k,(;openloop=p isa CT.SOOCProblem,covariance=CT._covariance(p)))
trace_coefficients(p, lifted, exact=false) = kernel_for(p,materialize(coefficient_expr(p,lifted,exact)))
terminal_weight(p, exact=false) = materialize(terminal_expr(p,exact))
const traces = Dict{Any,Any}()
const trace_version = CT._code_fingerprint(@__FILE__)
function coefficients(p,lifted,use_cache,cache_dir,exact)
    use_cache || return (trace_coefficients(p,lifted,exact),terminal_weight(p,exact))
    key = merge(CT.compute_cache_key(p),(;midpoint=trace_version,lifted,exact))
    k,Qf = get!(traces,key) do
        ast = CT.load_cached_node_ast(p;key,cache_dir,ast_type=Tuple)
        if isnothing(ast)
            ast = (coefficient_expr(p,lifted,exact),terminal_expr(p,exact))
            CT.save_cached_node_ast(p,ast;key,cache_dir)
        end
        map(materialize,ast)
    end
    kernel_for(p,k),Qf
end

function terminal_pullback!(out,r,ΓQf)
    weight,nz = r.weight,r.terminal_nz
    weight.jac!(nz,r.terminal)
    for i in eachindex(nz)
        out[weight.cols[i]] += nz[i]*ΓQf[weight.rows[i]]
    end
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
        cache_dir=CT.DEFAULT_CACHE_DIR, nominal_engine=nothing, P0=Matrix(p.data.P0), L_guess=nothing,
        L_lb=nothing,L_ub=nothing,tf_guess=nothing,gain_policy=:explicit,exact=!CT._covariance(p),guess...)
    CT._free_time(p) && CT._covariance(p) && throw(ArgumentError("reduced covariance requires fixed time"))
    gain_policy = check_gain_policy(p, gain_policy)
    if gain_policy === :eliminated
        any(!isnothing,(L_guess,L_lb,L_ub)) && throw(ArgumentError(
            "gain guesses and bounds require gain_policy=:explicit"))
    end
    !CT._covariance(p) && any(!isnothing,(L_guess,L_lb,L_ub)) &&
        throw(ArgumentError("gain inputs require formulation=:covariance"))
    e = isnothing(nominal_engine) ? CT._reduced_engine(p;use_cache,cache_dir).nominal : nominal_engine
    if CT._covariance(p)
        isnothing(L_guess) || size(L_guess)==(e.nu,e.nx,e.M) ||
            throw(DimensionMismatch("L_guess must be nu × nx × (N-1)"))
        for b in (L_lb,L_ub)
            isnothing(b) || size(b)==(e.nu,e.nx) || throw(DimensionMismatch("gain bounds must be nu × nx"))
        end
    end
    base = CT.build_model(e;guess...)
    nominal = Midpoint.oracle(e)
    v = base.meta.x0
    if e.oclk != 0 && !isnothing(tf_guess)
        tf = clamp(tf_guess,p.data.Tmin,p.data.Tmax)
        for i in 0:e.M
            v[clock(e,i)] = tf
        end
    end
    # build_model initializes the descriptor lift at the Euler endpoint.
    # A converged midpoint trajectory must remain feasible on transfer.
    if e.code.nxd > 0
        tf = e.oclk == 0 ? p.data.T : v[clock(e,0)]
        par = CT._with_tf(p.data,CT.params(e),tf)
        left = e.x0c
        for i in 1:e.M
            ix,iu,id = ranges(e,i)
            right = v[ix]
            _,xd = CT._mass_drift(p,(left+right)/2,v[iu],(i-0.5)*tf/e.M,par)
            v[id] .= xd
            left = right
        end
    end
    if p isa CT.DetProblem
        return (;e,cb=nominal,nominal,meta=base.meta,counts=ones(Int,e.M),w=nothing)
    end
    k,Qf = coefficients(p,e.code.nxd > 0,use_cache,cache_dir,exact)
    counts = substeps === :auto ? ones(Int,e.M) : collect(substeps)
    w = workspace(e,k,P0,Qf,counts)
    initial = initial_cost!(w,e,k,v)
    if substeps === :auto
        counts = select_grid(w.r,e,initial)
        CT._covariance(p) && refine_covariance_grid!(counts,w,k,e.dtau,L_guess,L_lb,L_ub)
        if any(>(1),counts)
            w = workspace(e,k,P0,Qf,counts)
            initial = initial_cost!(w,e,k,v)
        end
    end
    if k.covariance && gain_policy === :explicit
        return covariance_oracle(e,k,nominal,base.meta,counts,w,L_guess,L_lb,L_ub)
    end
    policy = gain_policy === :eliminated ? policy_storage(w,e,k) : nothing
    build_oracle(e,k,nominal,base.meta,counts,w,initial,policy)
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
    Hu = [zeros(e.nu,e.nu) for _ in 1:e.M]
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
    cb = merge(nominal,(;obj=Callback(obj),grad! = Callback(grad!),objh! = Callback(objh!),O))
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
        k.covariance && !isfinite(cost) && error("Riccati policy iteration failed at the final point")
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
    tf = a.e.oclk == 0 ? d.T : s.solution[a.e.oclk+1]
    control = LinearControls.reconstruct(U,tf;lower=d.u_lb,upper=d.u_ub)
    (;X,U,P=get(r,:P,nothing),S=get(r,:S,nothing),control,tf)
end

end
