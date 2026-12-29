# Trace and compile midpoint dynamics and terminal weights, including their
# sparse derivatives. Cache the expressions by problem, lifting and curvature.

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
# Include the midpoint generator in the cache key alongside the shared trace code.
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
