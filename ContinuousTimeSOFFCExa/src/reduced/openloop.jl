# Propagate the SOOC covariance and compute its cost and adjoint without
# observations or feedback.

openloop_running(c,P0,P1) = (dot(c.Q,P0)+dot(c.Q,P1))/2

# The upper right block of r(Θ) vanishes. Its top left block is U
# throughout a frozen interval, independent of the incoming covariance.
function openloop_factor!(fac,pade)
    n = size(fac.factors,1)
    copyto!(fac.factors,view(pade,1:n,1:n))
    factor!(fac)
end

function openloop_cost!(w)
    r = w.r
    P = r.allP
    cost = 0.
    for i in eachindex(r.U)
        steps = interval_steps(r,i)
        node = r.nodes[first(steps)]
        fac = openloop_factor!(r.U[i],node.fp.E)
        for j in steps
            graph_step!(P[j+1],fac,node.fp.E,P[j])
            cost += r.dt[j]*openloop_running(node.c,P[j],P[j+1])
        end
    end
    cost + dot(r.allS[end],P[end])
end

function openloop_integral(c,P0,h,m)
    n = size(P0,1)
    f,fac = flow_storage(n,eltype(c.A)),lu_storage(n,eltype(c.A))
    refresh_flow!(f,h/m,c.A,c.D,c.V)
    openloop_factor!(fac,f.E)
    X,Y = copy(P0),similar(P0)
    cost = 0.
    for j in 1:m
        graph_step!(Y,fac,f.E,X)
        cost += openloop_running(c,X,Y)
        X,Y = Y,X
    end
    (h/m)*cost
end

function openloop_adjoint!(w)
    r = w.r
    ΩP = w.lp
    ΛP = copyto!(w.seq[1],r.allS[end])
    for i in reverse(eachindex(r.U))
        Q,halfstep = r.nodes[r.grid.edge[i]].c.Q,r.grid.dt[i]/2
        for j in reverse(interval_steps(r,i))
            # Each state event prices P at its own node, before the pullback
            # through the preceding substep. This includes the terminal price.
            hasproperty(w,:chance) && (ΛP .+= w.chance.prices[j+1])
            ΛP .+= halfstep.*Q
            congruence!(ΩP[j],r.U[i],ΛP)
            ΛP .= ΩP[j] .+ halfstep.*Q
        end
    end
    # The only terminal-weight dependence is the trace against P(T).
    r.P[end]
end

function openloop_weights!(work,w,steps)
    r = w.r
    P = r.allP
    c = r.nodes[first(steps)].c
    ΩP = w.lp
    ΓA, _, ΓW, _, ΓQ = work.adj
    fill!(ΓA,0.)
    fill!(ΓW,0.)
    fill!(ΓQ,0.)
    for j in steps
        h = r.dt[j]
        graph_add!(work,ΓA,nothing,ΓW,r.nodes[j].fp,P[j],ΩP[j],h)
        ΓQ .+= (h/2).*(P[j].+P[j+1])
    end
    jm,ja,_,jg,_,_,jq = work.blocks
    fill!(jm,0.)
    mass_pullback!(work,c.fac,copyto!(ja,ΓA),c.A)
    mul!(jg,sym!(ΓW),c.G,2,0)
    mass_pullback!(work,c.fac,jg,c.G)
    copyto!(jq,ΓQ)
    nothing
end
