# The open-loop covariance follows the filter graph with D = 0. No inverse
# control weight, observations or backward regulator are needed.
openloop_running(c,P0,P1) = (dot(c.Q,P0)+dot(c.Q,P1))/2

# The upper right block of E vanishes. The graph denominator is E11
# throughout a frozen interval, independent of the incoming covariance.
function openloop_factor!(fac,E)
    n = size(fac.factors,1)
    copyto!(fac.factors,view(E,1:n,1:n))
    factor!(fac)
end

function openloop_cost!(w)
    r = w.r
    P = r.allP
    cost = 0.
    for i in eachindex(r.U)
        first = r.grid.edge[i]
        node = r.nodes[first]
        fac = openloop_factor!(r.U[i],node.fp.E)
        for j in first:r.grid.edge[i+1]-1
            graph_step!(P[j+1],fac,node.fp.E,P[j])
            cost += r.dt[j]*openloop_running(node.c,P[j],P[j+1])
        end
    end
    cost + dot(r.allS[end],P[end])
end

function openloop_integral(c,P0,h,m)
    n = size(P0,1)
    f,fac = flow_storage(n),lu_storage(n)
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
    a = copyto!(w.seq[1],r.allS[end])
    for i in reverse(eachindex(r.U))
        Q,h = r.nodes[r.grid.edge[i]].c.Q,r.grid.dt[i]/2
        for j in r.grid.edge[i+1]-1:-1:r.grid.edge[i]
            a .+= h.*Q
            congruence!(w.lp[j],r.U[i],a)
            a .= w.lp[j] .+ h.*Q
        end
    end
    # The only terminal-weight dependence is the trace against P(T).
    r.P[end]
end

function openloop_pullback!(g,Hu,work,k,w,steps,z)
    r = w.r
    P = r.allP
    c = r.nodes[first(steps)].c
    a,_,v,_,q = work.adj
    fill!(a,0.)
    fill!(v,0.)
    fill!(q,0.)
    for j in steps
        h = r.dt[j]
        graph_add!(work,a,nothing,v,r.nodes[j].fp,P[j],w.lp[j],h)
        q .+= (h/2).*(P[j].+P[j+1])
    end
    jm,ja,_,jg,_,_,jq = work.blocks
    ldiv!(c.fac',copyto!(ja,a))
    mul!(jg,sym!(v),c.G,2.,0.)
    ldiv!(c.fac',jg)
    mul!(jm,ja,c.A',-1.,0.)
    mul!(jm,jg,c.G',-1.,1.)
    copyto!(jq,q)
    coefficient_pullback!(g,Hu,work,k,c,z)
end
