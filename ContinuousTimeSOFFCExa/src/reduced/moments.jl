# Build the moment workspace, propagate the filter and regulator equations and
# evaluate their contribution to the cost.

# One pivoted LU per Hamiltonian and one per graph step. Allocate the
# factors and pivot buffers once. Each numeric pass overwrites both.
lu_storage(n,T=Float64) = lu!(Matrix{T}(I,n,n))
flow_storage(n,T=Float64) = (;T=zeros(T,2n,2n),E=zeros(T,2n,2n),den=lu_storage(2n,T))

function workspace(e,k,P0,weight,counts)
    length(counts) == e.M && all(m->m isa Integer && m > 0, counts) ||
        throw(ArgumentError("provide a positive substep count per interval"))
    T = CT._eltype(e)
    n,m = e.nx,e.nu
    ny,nw = k.sizes[5][1],k.sizes[4][2]
    parent = [i for i in 1:e.M for _ in 1:counts[i]]
    grid = (;edge=cumsum([1;counts]),dt=T(e.dtau) ./ counts,parent)
    N = length(parent)
    function node()
        common = (;fac=lu_storage(length(k.mass_rows),T),A=zeros(T,n,n),G=zeros(T,n,nw),
                  Q=zeros(T,n,n),D=zeros(T,n,n),V=zeros(T,n,n))
        k.openloop && return (;c=common,fp=flow_storage(n,T))
        c = (;common...,B=zeros(T,n,m),
            WC=zeros(T,ny,n),BR=zeros(T,n,m),H=zeros(T,k.sizes[6]),
            L=zeros(T,n,n),C=zeros(T,ny,n),R=zeros(T,m,m),
            N=zeros(T,n,m),Ac=zeros(T,n,n),Qc=zeros(T,n,n))
        (;c,fp=flow_storage(n,T),fs=flow_storage(n,T))
    end
    # All subdivisions of one interval share the frozen coefficients.
    nodes = [node() for _ in 1:e.M][parent]
    mats(count) = [zeros(T,n,n) for _ in 1:count]
    ns = k.openloop ? 0 : N
    allP,allS = mats(N+1),mats(ns+1) # SOOC needs only the terminal weight
    copyto!(allP[1],P0)
    weight isa AbstractMatrix && copyto!(allS[end],weight)
    par = collect(T, values(CT.params(e)))
    z = [[zeros(T,k.nv);T(e.dtau*(i-0.5));par;zeros(T,k.noise ? n*nw : 0)] for i in 1:e.M]
    r = (;allP,allS,P=allP[grid.edge],S=k.openloop ? nothing : allS[grid.edge],
        U=[lu_storage(n,T) for _ in 1:(k.openloop ? e.M : N)],V=[lu_storage(n,T) for _ in 1:ns],
        nodes,z,dt=grid.dt[parent],grid,
        terminal_hess=zeros(T,weight isa AbstractMatrix || isnothing(weight.contract) ? 0 : length(weight.contract.rows)),
        terminal_nz=zeros(T,weight isa AbstractMatrix ? 0 : length(weight.rows)),
        terminal=[zeros(T,n);T(e.prob.data.T);par],weight)
    # Parallel chunks own disjoint scratch, even when tasks migrate.
    function localwork()
        raw = zeros(T,k.edges[end])
        blocks = [reshape(view(raw,k.edges[i]+1:k.edges[i+1]),k.sizes[i]) for i in eachindex(k.sizes)]
        mass = mass_work(k.mass_rows,n,max(n+nw,m),T)
        (;raw,blocks,mass,crossA=zeros(T,n,n),crossQ=zeros(T,n,n),sensor=zeros(T,ny,ny),BT=zeros(T,m,n),tmpG=zeros(T,n,m),
          noise=zeros(T,n,m,nw),nz=zeros(T,length(k.rows)),hu=zeros(T,length(k.curvature)),
          delta=zeros(T,2n,n),Z=zeros(T,2n,n),tmp=zeros(T,n,n),
          weights=ntuple(_->zeros(T,n,n),6),adj=ntuple(_->zeros(T,n,n),5),x=zeros(T,n,n),y=zeros(T,n,n))
    end
    nch = min(e.M,Threads.nthreads())
    (;r,seq=mats(k.openloop ? 1 : 6),lp=mats(N),ls=mats(ns),
      failed=zeros(Bool,nch),chunk=[localwork() for _ in 1:nch],grads=[zeros(T,k.nv) for z in r.z])
end

function sym!(A)
    @inbounds for j in axes(A,2), i in 1:j-1
        A[i,j] = A[j,i] = (A[i,j]+A[j,i])/2
    end
    A
end

struct NonfiniteFactor <: Exception end
const MomentFailure = Union{SingularException,PosDefException,NonfiniteFactor}

function factor!(fac)
    # Reject an overflowing trial inside the worker. LAPACK's default
    # finite check throws ArgumentError, which also signals programming errors.
    all(isfinite,fac.factors) || throw(NonfiniteFactor())
    _,_,info = LinearAlgebra.LAPACK.getrf!(fac.factors,fac.ipiv;check=false)
    iszero(info) || throw(SingularException(info))
    fac
end

# After permutation M = diag(M[rows,rows], I). Only a proper subblock
# needs packing. Each worker reuses its scratch across intervals.
function mass_work(rows,n,width,T=Float64)
    b = length(rows) == n ? 0 : length(rows)
    (;rows,left=zeros(T,b,width),right=zeros(T,b,width),product=zeros(T,b,b))
end

function factor_mass!(fac,M,rows)
    isempty(rows) && return
    if length(rows) == size(M,1)
        copyto!(fac.factors,M)
    else
        copyto!(fac.factors,view(M,rows,rows))
    end
    factor!(fac)
end

function mass_solve!(fac,B,work)
    (;rows,left) = work.mass
    isempty(rows) && return B
    if length(rows) == size(B,1)
        # A transposed right-hand side represents the right solve in
        # the control curvature M⁻ᵀ ΓW M⁻¹.
        B isa Adjoint ? rdiv!(parent(B),fac') : ldiv!(fac,B)
    else
        X = view(left,:,axes(B,2))
        block = view(B,rows,:)
        ldiv!(fac,copyto!(X,block))
        copyto!(block,X)
    end
    B
end

# For M Y = B, replace the incoming weight by M⁻ᵀ ΓY and accumulate
# −ΓB Yᵀ only where entries of M can vary.
function mass_pullback!(work,fac,bar,Y)
    (;rows,left,right,product) = work.mass
    isempty(rows) && return
    jm = work.blocks[1]
    if length(rows) == size(Y,1)
        ldiv!(fac',bar)
        mul!(jm,bar,Y',-1,1)
    else
        X = view(left,:,axes(Y,2))
        Z = view(right,:,axes(Y,2))
        block = view(bar,rows,:)
        ldiv!(fac',copyto!(X,block))
        copyto!(block,X)
        copyto!(Z,view(Y,rows,:))
        mul!(product,X,Z')
        @views jm[rows,rows] .-= product
    end
    nothing
end

# X′ = A X + X A′ + W − X D X. Both sweeps use this same step.
function refresh_flow!(f, h, A, D, W)
    Θ, pade = f.T, f.E
    n = size(A, 1)
    @views begin
        Θ[1:n, 1:n] .= (-h) .* A'
        Θ[1:n, n+1:end] .= h .* D
        Θ[n+1:end, 1:n] .= h .* W
        Θ[n+1:end, n+1:end] .= h .* A
    end
    # B = I − Θ/2 + Θ²/12.
    B = f.den.factors
    B .= Θ ./ -2
    for i in axes(B, 1)
        B[i, i] += 1
    end
    # The [2/2] Padé numerator is B + Θ, so r(Θ) = I + B \ Θ.
    mul!(B, Θ, Θ, inv(eltype(B)(12)), one(eltype(B)))
    ldiv!(factor!(f.den), copyto!(pade, Θ))
    for i in axes(pade, 1)
        pade[i, i] += 1
    end
    nothing
end

# [U; V] = r(Θ) [I; Xin]. Factor U once and keep it for the adjoint.
function step!(Xout, fac, f, Xin)
    n = size(Xin, 1)
    U, pade = fac.factors, f.E
    @views begin
        copyto!(U, pade[1:n, 1:n])
        mul!(U, pade[1:n, n+1:end], Xin, 1, 1)
    end
    graph_step!(Xout, factor!(fac), pade, Xin)
end

# SOOC reuses the factored denominator for every substep of an interval.
function graph_step!(Xout, fac, pade, Xin)
    n = size(Xin, 1)
    @views begin
        copyto!(Xout, pade[n+1:end, 1:n])
        mul!(Xout, pade[n+1:end, n+1:end], Xin, 1, 1)
    end
    # Xout holds V until the right solve Xout * U = V.
    sym!(rdiv!(Xout, fac))
end

# The two chains have no cross-dependence until the running cost or
# adjoint sources are evaluated. Avoid spawning for short, small systems.
function riccati_pair!(first!,second!,w)
    if Threads.nthreads() == 1 || length(w.r.nodes)*size(w.r.allP[1],1)^3 < 32768
        first!(w)
        second!(w)
        return
    end
    task = Threads.@spawn try
        second!(w)
        nothing
    catch err
        err isa MomentFailure || rethrow()
        err
    end
    try
        first!(w)
    finally
        # Always join before reusing the workspace. A singular graph must
        # reach the policy retry as a SingularException.
        err = fetch(task)
        isnothing(err) || throw(err)
    end
    nothing
end

function filter_steps!(w)
    r = w.r
    for i in eachindex(r.nodes)
        step!(r.allP[i+1],r.U[i],r.nodes[i].fp,r.allP[i])
    end
end

# The right endpoint of an interval sees the cost at that node before
# the regulator propagates backwards. S itself stores the post-jump value.
step_weight(r,j) = hasproperty(r,:ends) ? r.ends[j] : r.allS[j+1]

function regulator_steps!(w)
    r = w.r
    for j in reverse(eachindex(r.nodes))
        if hasproperty(r,:ends)
            r.ends[j] .= r.allS[j+1] .+ r.prices[j+1]
        end
        step!(r.allS[j],r.V[j],r.nodes[j].fs,step_weight(r,j))
    end
end

function propagate!(w)
    riccati_pair!(filter_steps!, regulator_steps!, w)
    feedback_cost(w)
end

# D = Cᵀ WC. For few observations, form the two short products in
# disjoint rows of the existing scratch matrix.
function innovation!(out,c,P,tmp)
    y = size(c.C,1)
    if 2y <= size(P,1)
        X,Y = view(tmp,1:y,:),view(tmp,y+1:2y,:)
        mul!(X,c.C,P)
        mul!(Y,c.WC,P)
        mul!(out,X',Y)
    else
        mul!(tmp,P,c.D)
        mul!(out,tmp,P)
    end
end

function feedback_cost(w)
    r = w.r
    P, S = r.allP, r.allS
    N = length(r.nodes)
    P̄, S̄, tmp, innovation = w.seq
    # S_N = Qf. Each running correction uses the two endpoint averages.
    cost = dot(S[end], P[end])
    if hasproperty(r,:prices)
        cost += sum(dot(r.prices[j],P[j]) for j in eachindex(P))
    end
    for i in 1:N
        c = r.nodes[i].c
        P̄ .= (P[i] .+ P[i+1]) ./ 2
        S̄ .= (S[i] .+ step_weight(r,i)) ./ 2
        innovation!(innovation,c,P̄,tmp)
        cost += r.dt[i]*(dot(c.Q, P̄)+dot(S̄, innovation))
    end
    cost
end

# Refresh numeric coefficients without rebuilding the symbolic trace. The
# flat workspace holds raw inputs in this pass and their adjoints later.
function refresh_node!(node, work, k, z, h;regulator=true)
    c = node.c
    M, J, B_rhs, G_rhs, C, H, Q, R = work.blocks
    W = c.V
    fill!(work.raw, 0.)
    k.values!(view(work.raw, k.idx), z)
    factor_mass!(c.fac,M,k.mass_rows)
    mass_solve!(c.fac,copyto!(c.A,J),work)
    mass_solve!(c.fac,copyto!(c.G,G_rhs),work)
    copyto!(c.Q, Q)
    mul!(W, c.G, c.G')
    k.openloop && return refresh_flow!(node.fp, h, c.A, c.D, W)
    Y, ZC, ZB, Du, Nc = work.sensor, c.WC, c.BR, c.L, c.N
    mass_solve!(c.fac,copyto!(c.B,B_rhs),work)
    copyto!(c.C, C)
    copyto!(c.R, R)
    k.cross && copyto!(Nc, work.blocks[9])
    copyto!(c.H, H)
    # Solve Y ZC = C and ZB R = B before forming D = Cᵀ ZC and Du = ZB Bᵀ.
    mul!(Y, H, H')
    ldiv!(cholesky!(Symmetric(Y)), copyto!(ZC, C))
    regulator || return
    transpose!(work.BT, c.B)
    ldiv!(cholesky!(Symmetric(R)), work.BT)
    transpose!(ZB, work.BT)
    mul!(c.D, C', ZC)
    mul!(Du, ZB, c.B')
    if k.cross
        Z = c.R \ Nc'
        c.Ac .= c.A - c.B*Z
        c.Qc .= c.Q - Nc*Z
    else
        copyto!(c.Ac, c.A)
        copyto!(c.Qc, c.Q)
    end
    refresh_flow!(node.fp, h, c.A, c.D, W)
    refresh_flow!(node.fs, h, c.Ac', Du, c.Qc)
    nothing
end

function refresh_stage!(z,e,v,i)
    ix,iu,id = ranges(e,i)
    n,m = e.nx,e.nu
    if !local_midpoint(e)
        for j in 1:n
            col = left_column(e,i,j)
            left = col == 0 ? e.x0c[j] : v[col]
            z[j] = (left+v[ix[j]])/2
        end
    else
        for j in 1:n
            z[j] = v[ix[j]] - (e.dtau/2)*v[id[j]]
        end
    end
    isempty(id) || copyto!(z,n+m+1,v,first(id),n)
    e.oclk == 0 || (z[n+m+length(id)+1] = v[clock(e,i)])
    copyto!(z,n+1,v,first(iu),m)
    nothing
end

# Catch numerical failures inside the worker before threading wraps them
# in a TaskFailedException. Each chunk has its own scratch and failure flag.
function moment_chunks!(f,w)
    Threads.@threads for t in eachindex(w.chunk)
        w.failed[t] = false
        try
            f(t,w.chunk[t])
        catch err
            err isa MomentFailure || rethrow()
            w.failed[t] = true
        end
    end
    !any(w.failed)
end

# Moment substeps share a nominal interval and its frozen coefficients.
interval_steps(r,i) = r.grid.edge[i]:r.grid.edge[i+1]-1

function refresh_terminal!(r,e,v)
    e.oclk == 0 || (r.terminal[e.nx+1] = v[clock(e,e.M)])
    copyto!(r.terminal,1,v,first(first(ranges(e,e.M))),e.nx)
    r.weight isa AbstractMatrix || r.weight.values!(vec(r.allS[end]),r.terminal)
end

function refresh_interval!(r,e,k,v,i,work; regulator=true)
    node = r.nodes[r.grid.edge[i]]
    refresh_stage!(r.z[i],e,v,i)
    refresh_node!(node,work,k,r.z[i],r.grid.dt[i];regulator)
    node.c
end

function refresh!(w,e,k,v)
    r = w.r
    refresh_terminal!(r,e,v)
    ok = moment_chunks!(w) do t,work
        for i in t:length(w.chunk):e.M
            refresh_interval!(r,e,k,v,i,work)
        end
    end
    ok || return Inf
    try
        k.openloop ? openloop_cost!(w) : propagate!(w)
    catch err
        err isa MomentFailure || rethrow()
        Inf
    end
end

# Estimate the local integrated cost with the same incoming moments.
# This setup calculation does not change the nominal collocation mesh.
function local_integral(c,P0,S0,h,m)
    T = eltype(P0)
    n = size(P0,1)
    dt = h/m
    fp,fs = flow_storage(n,T),flow_storage(n,T)
    refresh_flow!(fp,dt,c.A,c.D,c.V)
    refresh_flow!(fs,dt,c.Ac',c.L,c.Qc)
    fac = lu_storage(n,T)
    P = [zeros(T,n,n) for _ in 1:m+1]
    P[1] = P0
    for j in 1:m
        step!(P[j+1],fac,fp,P[j])
    end
    total,S,left = 0.0,copy(S0),similar(S0)
    for j in m:-1:1
        step!(left,fac,fs,S)
        total += dt*running(c,P[j],P[j+1],left,S)
        S,left = left,S
    end
    total
end

function running(c,P0,P1,S0,S1)
    P̄,S̄ = (P0+P1)/2,(S0+S1)/2
    dot(c.Q,P̄)+dot(S̄,P̄*c.D*P̄)
end

function select_grid(r,e,cost)
    h = e.dtau
    floor = abs(cost)/e.M
    sub = ones(Int,e.M)
    openloop = isnothing(r.S)
    Threads.@threads for i in 1:e.M
        c = r.nodes[i].c
        old = openloop ? h*openloop_running(c,r.P[i],r.P[i+1]) :
              h*running(c,r.P[i],r.P[i+1],r.S[i],r.S[i+1])
        m = 1
        # The filter starts at P₀ and the regulator runs backward from Qf.
        # Either boundary can produce a fast Riccati transient.
        boundary = i == 1 || i == e.M
        limit = boundary && !openloop ? 16_384 : 32
        while m < limit
            new = openloop ? openloop_integral(c,r.P[i],h,2m) :
                  local_integral(c,r.P[i],r.S[i+1],h,2m)
            # An unresolved transient can inflate the coarse cost. Bound
            # its contribution using the cost-to-go at the interval start.
            scale = m < 32 ? floor : min(floor,abs(dot(r.S[i],r.P[i])))
            abs(new-old) <= 0.005*(abs(new)+scale) && break
            old = new
            m *= 2
        end
        sub[i] = m
    end
    sub
end
