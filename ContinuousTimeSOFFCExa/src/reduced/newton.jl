# Apply the exact reduced Hessian using local curvature blocks and cross-interval
# products in a Newton–Krylov solve.

# One local Hessian per control interval, one tangent map per integration step.
# dz = T * dx[ids] collects only the variables used by the moment equations.
struct MomentBlock{R}
    ids::Vector{Int}
    T::Matrix{R}
    D::Matrix{R}
    dz::Vector{R}
    dg::Vector{R}
end
function MomentBlock(ids,T)
    R = eltype(T)
    p = size(T,1)
    MomentBlock(ids,T,zeros(R,p,p),zeros(R,p),zeros(R,p))
end

function stage_block(e,i,cols)
    R = CT._eltype(e)
    ix,iu,id = ranges(e,i)
    vars = [ix;iu;id]
    e.oclk == 0 || push!(vars,clock(e,i))
    entries = Tuple{Int,Int,R}[]
    for (j,c) in enumerate(cols)
        if c > e.nx
            push!(entries,(j,vars[c],1.))
        elseif local_midpoint(e)
            push!(entries,(j,ix[c],1.),(j,id[c],-e.dtau/2))
        else
            push!(entries,(j,ix[c],0.5))
            left = left_column(e,i,c)
            left == 0 || push!(entries,(j,left,0.5))
        end
    end
    # Constant coefficients leave an empty block with no variable indices.
    ids = sort!(unique(Int[col for (_,col,_) in entries]))
    T = zeros(R,length(cols),length(ids))
    for (j,c,v) in entries
        T[j,searchsortedfirst(ids,c)] = v
    end
    MomentBlock(ids,T)
end

# dY = F*dX*F' + B*dz. C is the mixed derivative of the scalarized
# step with respect to the incoming matrix X and the local inputs z.
struct MomentFlow{R}
    F::Matrix{R}
    B::Matrix{R}
    C::Matrix{R}
end
MomentFlow(n,p,R=Float64) = MomentFlow(zeros(R,n,n),zeros(R,n*n,p),zeros(R,n*n,p))

include("curvature.jl")
include("feedback_curvature.jl")

mutable struct NewtonKrylov{R}
    blocks::Vector{MomentBlock{R}}
    cols::Vector{Int}
    parent::Vector{Int}
    open::Vector{MomentFlow{R}}
    feedback::Vector{FeedbackStep{R}}
    terminal::Matrix{R}
    scratch::NTuple{5,Matrix{R}}
    work::NTuple{6,Vector{R}}
    ready::Bool
    active::Bool
    solved::Bool
    iterations::Int
    fallbacks::Int
end

function NewtonKrylov(a)
    e,k,r = a.e,a.k,a.w.r
    R = CT._eltype(e)
    n = e.nx
    cols = sort!(unique(k.cols))
    p = length(cols)
    blocks = [stage_block(e,i,cols) for i in 1:e.M]
    terminal = zeros(R,n*n,0)
    if !(r.weight isa AbstractMatrix)
        ids = collect(first(ranges(e,e.M)))
        e.oclk == 0 || push!(ids,clock(e,e.M))
        terminal = zeros(R,n*n,length(ids))
        push!(blocks,MomentBlock(ids,Matrix{R}(I,length(ids),length(ids))))
    end
    parent = r.grid.parent
    open = k.openloop ? [MomentFlow(n,p,R) for _ in parent] : MomentFlow{R}[]
    feedback = k.openloop ? FeedbackStep{R}[] : [FeedbackStep(n,p,h) for h in r.dt]
    NewtonKrylov(blocks,cols,parent,open,feedback,terminal,ntuple(_->zeros(R,n,n),5),
        ntuple(_->zeros(R,e.nvar+e.ncon),6),false,false,false,0,0)
end

function moment_blocks!(nk,a,x,cache)
    e,w,k = a.e,a.w,a.k
    a.ensure_gradient!(x) || return false
    if !isempty(nk.terminal)
        # workspace_gradient! leaves the terminal adjoint including P(T) in seq[6].
        weight = k.openloop ? w.r.P[end] : w.seq[6]
        terminal_block!(nk.blocks[end],nk.terminal,w.r,weight)
    end
    ok = moment_chunks!(w) do j,t
        u = cache[j]
        for i in j:length(w.chunk):e.M
            b,z = nk.blocks[i],w.r.z[i]
            fill!(b.D,0.)
            # Substeps share the frozen coefficients. Sum their adjoints
            # before differentiating the coefficient Jacobian once.
            k.jac!(t.nz,z)
            fill!(u.coeff.adjoint,0.)
            for l in interval_steps(w.r,i)
                if k.openloop
                    open_step!(nk.open[l],b.D,l,t,k,w,u)
                else
                    feedback_step!(nk.feedback[l],b.D,l,t,k,w,u)
                end
                u.coeff.adjoint .+= t.raw
            end
            add_contracted!(b.D, k.contract, z, u.coeff.adjoint, u.coeff.values)
            sym!(b.D)
        end
    end
    ok && all(b->all(isfinite,b.D),nk.blocks) && all(isfinite,nk.terminal) &&
        all(finite_flow,nk.open) && all(s->finite_flow(s.fp) && finite_flow(s.fs),nk.feedback)
end
finite_flow(f) = all(isfinite,f.F) && all(isfinite,f.B) && all(isfinite,f.C)
finite_flow(f::RiccatiTangent) = finite_flow(f.flow) && all(isfinite,f.J) &&
    all(isfinite,f.L) && all(isfinite,f.mixed)

# The sparse preconditioner already contains T'DT. Apply the remaining
# cross-stage terms by differentiating the moment and adjoint recursions.
function coupling!(out,nk,x,alpha=1)
    for b in nk.blocks
        mul!(b.dz,b.T,view(x,b.ids))
        fill!(b.dg,0.)
    end
    if isempty(nk.feedback)
        open_coupling!(nk)
    else
        feedback_coupling!(nk)
    end
    for b in nk.blocks
        mul!(view(out,b.ids),b.T',b.dg,eltype(out)(alpha),1)
    end
    out
end

function open_coupling!(nk)
    P,W = nk.scratch
    fill!(P,0.)
    for (i,f) in enumerate(nk.open)
        b = nk.blocks[nk.parent[i]]
        mul!(b.dg,f.C',vec(P),1,1)
        mul!(W,f.F,P)
        mul!(P,W,f.F')
        mul!(vec(P),f.B,b.dz,1,1)
    end
    if isempty(nk.terminal)
        fill!(P,0.)
    else
        b = nk.blocks[end]
        mul!(b.dg,nk.terminal',vec(P))
        mul!(vec(P),nk.terminal,b.dz)
    end
    for i in reverse(eachindex(nk.open))
        b,f = nk.blocks[nk.parent[i]],nk.open[i]
        mul!(b.dg,f.B',vec(P),1,1)
        mul!(W,f.F',P)
        mul!(P,W,f.F)
        mul!(vec(P),f.C,b.dz,1,1)
    end
end

# Apply projected CG to K = K0 + E. K0 includes the current MadNLP barrier
# and regularization. Starting with K0⁻¹ rhs makes all subsequent right hand
# sides primal. Track K0*p by recurrence to avoid another sparse product.
function newton_solve!(B,x,nk)
    r,v,p,q,Ep,step = nk.work
    fill!(r,0.)
    T = eltype(r)
    coupling!(r,nk,x,-1)
    # MadNLP refines the outer residual with the same cross-stage product.
    rtol = max(T(1e-6),32eps(T))
    tol = max(T(1e-10),rtol*norm(r,Inf))
    # rho is a squared preconditioned residual.
    rho_tol = max(T(1e-14),(32eps(T))^2)
    fill!(step,0.)
    fill!(p,0.)
    fill!(q,0.)
    prev = one(T)
    initial = zero(T)
    for j in 1:60
        if isfinite(tol) && norm(r,Inf) <= tol
            x .+= step
            return true
        end
        nk.iterations += 1
        base_solve!(B.base,copyto!(v,r))
        rho = dot(r,v)
        j == 1 && (initial = rho)
        # A residual in the range of the constraint transpose can still
        # change the multipliers after the primal step has converged.
        if rho <= initial*rho_tol || rho <= 0
            coupling!(fill!(Ep,0.),nk,v)
            if norm(Ep,Inf) <= 100tol
                x .+= step .+ v
                return true
            end
        end
        rho > 0 || return false
        beta = j == 1 ? zero(T) : rho/prev
        p .= v .+ beta.*p
        q .= r .+ beta.*q
        coupling!(fill!(Ep,0.),nk,p)
        denom = dot(p,q)+dot(p,Ep)
        denom > 0 || return false
        alpha = rho/denom
        step .+= alpha.*p
        r .-= alpha.*(q.+Ep)
        prev = rho
    end
    false
end

function newton_callbacks(a)
    cb = a.cb
    nk = NewtonKrylov(a)
    cache = [a.k.openloop ? open_work(a,nk.cols) : feedback_work(a,nk.cols) for _ in a.w.chunk]
    O = (;I=copy(cb.O.I),J=copy(cb.O.J))
    n0,n1 = length(a.nominal.O.I),length(O.I)
    for b in nk.blocks
        append_triangle!(O,b.ids)
    end
    function objh!(out,x)
        nk.active = false
        nk.ready = moment_blocks!(nk,a,x,cache)
        if !nk.ready
            cb.objh!(view(out,1:n1),x)
            fill!(view(out,n1+1:length(out)),0.)
            return out
        end
        a.nominal.objh!(view(out,1:n0),x)
        fill!(view(out,n0+1:n1),0.)
        pack_curvature!(out,n1,(b.T'*b.D*b.T for b in nk.blocks))
        out
    end
    function restart!()
        nk.iterations = nk.fallbacks = 0
        nk.ready = nk.active = false
    end
    merge(cb,(;O,objh! = Callback(CT._eltype(a.e),objh!))),restart!,nk
end
