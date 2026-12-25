# Explicit feedback gains extend the decision vector. Only the moment
# objective reads these extra columns. The nominal callbacks use the
# original mean variables and the sparse patterns from oracle.jl.
function covariance_oracle(e,k,nominal,base,counts,w,L_guess,L_lb,L_ub)
    T = CT._eltype(e)
    n,m,M = e.nx,e.nu,e.M
    L = isnothing(L_guess) ? riccati_gains(w,k) : copy(L_guess)
    lo = repeat(vec(something(L_lb,fill(-Inf,m,n))),M)
    hi = repeat(vec(something(L_ub,fill(Inf,m,n))),M)
    all(lo .<= hi) || throw(ArgumentError("inconsistent gain bounds"))
    meta = (;x0=T[base.x0;clamp.(vec(L),lo,hi)],lvar=T[base.lvar;lo],uvar=T[base.uvar;hi])
    # Nominal stencils have zero columns in the gain block.
    meanpart(v) = view(v,1:e.nvar)
    function nominal_grad!(out,v)
        fill!(out,0.)
        nominal.grad!(meanpart(out),meanpart(v))
        out
    end
    nom = merge(nominal,(;
        obj=Callback(T,v->nominal.obj(meanpart(v))),
        grad! = Callback(T,nominal_grad!),
        objh! = Callback(T,(o,v)->nominal.objh!(o,meanpart(v))),
        res! = Callback(T,(o,v)->nominal.res!(o,meanpart(v))),
        jac! = Callback(T,(o,v)->nominal.jac!(o,meanpart(v))),
        hess! = Callback(T,(o,v,y)->nominal.hess!(o,meanpart(v),y))))
    covariance_oracle(e,k,nom,meta,counts,w)
end

function covariance_oracle(e,k,nom,meta,counts,w)
    T = CT._eltype(e)
    n,m,M = e.nx,e.nu,e.M
    gains(v) = reshape(view(v,e.nvar+1:length(v)),m,n,M)
    r = w.r
    Σ = [zeros(T,n,n) for _ in r.allP]
    c = r.nodes[1].c
    ws = cov_workspace(c)
    stages = [cov_stage(c,k) for _ in 1:M]
    tape = [(;stage=stages[i],pair=cov_pair(c,stages[i],r.allP[j],Σ[j],r.dt[j],
                    r.allP[j+1],Σ[j+1])) for i in 1:M for j in interval_steps(r,i)]
    HL = [zeros(T,n*m,n*m) for _ in 1:M]
    function forward!(v,Hu)
        try
            cost = cov_forward!(e,k,w,v,gains(v),Σ,tape,ws)
            hasproperty(w,:chance) && isfinite(cost) ?
                explicit_penalty!(w,e,v,Σ,cost) : cost
        catch err
            err isa MomentFailure || rethrow()
            Inf
        end
    end
    function pullback!(out,Hu)
        cov_gradient!(out,e,k,w,Σ,tape,HL,Hu,ws)
        hasproperty(w,:chance) && add_mean_gradient!(out,e,w.chance,r.allP,Σ)
        out
    end
    (;cb,update!,invalidate!) = moment_callbacks(e,nom,meta.x0,forward!,pullback!;HL)
    function evaluate(v)
        cost = update!(v)
        isfinite(cost) || return nothing
        allP,allΣ = copy.(r.allP),copy.(Σ)
        (;cost,P=allP[r.grid.edge],Σ=allΣ[r.grid.edge],L=copy(gains(v)),allP,allΣ)
    end
    (;e,cb,meta,evaluate,nominal=nom,counts,w,k,invalidate!)
end
