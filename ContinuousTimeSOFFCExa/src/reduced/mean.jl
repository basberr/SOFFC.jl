# Map decision variables to midpoint states and assemble the sparse chain rule for
# residuals and derivatives.

# The final temporary block reads the true endpoint for the terminal cost.
# A free clock makes h*xdot bilinear. Average endpoints in that case
# so the midpoint pullback remains linear even with a descriptor lift.
local_midpoint(e) = e.code.nxd == e.nx && e.oclk == 0
clock(e,i) = i == 0 ? e.oclk+1 : (i-1)*e.nnode+e.code.otf+1

# Use exactly the same midpoint map for the mean dynamics and the moments.
function ranges(e,i)
    c,n,m,o = e.code,e.nx,e.nu,(i-1)*e.nnode
    o+1:o+n,o+c.ou+1:o+c.ou+m,o+c.oxd+1:o+c.oxd+c.nxd
end

# Return zero for the fixed left endpoint, otherwise the primal column.
@inline left_column(e, i, j) = i > 1 ? (i-2)*e.nnode + j :
    CT._free_initial(e.prob.data) ? CT._initial_columns(e)[j] : 0

function maps(e)
    c, n, m = e.code, e.nnode, e.nrow
    lifted = local_midpoint(e)
    T = CT._eltype(e)
    a, d = zeros(T,(e.M+1)*n), zeros(T,e.ncon)
    A, C = (Int[],Int[],T[]), (Int[],Int[],T[])
    entry!(T,i,j,w) = (push!(T[1],i); push!(T[2],j); push!(T[3],w))
    for t in 1:e.M, i in 1:n
        j, r = (t-1)*n+i, (t-1)*m+i
        if i > e.nx
            entry!(A,j,j,1)
            continue
        end
        # With a drift lift, x_mid = x_right - h*xdot/2 on the dynamics
        # manifold. This keeps nonlinear terms local to one stage.
        left = left_column(e,t,i)
        if lifted
            entry!(A,j,j,1)
            entry!(A,j,j+c.oxd,-e.dtau/2)
            entry!(C,r,j+c.oxd,e.dtau/2)
            left == 0 || entry!(C,r,left,-1)
        else
            # The generated residual already contains x_mid. Add
            # x_right - x_left - x_mid to get the midpoint defect.
            entry!(A,j,j,0.5)
            entry!(C,r,j,0.5)
            if left != 0
                entry!(A,j,left,0.5)
                entry!(C,r,left,-1.5)
            end
        end
    end
    if e.oclk != 0
        # The local kernel contributes tf_i in the last collocation row.
        for t in 1:e.M
            entry!(C,(t-1)*m+c.nPS,clock(e,t-1),-1)
        end
    end
    for i in 1:n
        entry!(A,e.M*n+i,(e.M-1)*n+i,1)
    end
    # A fixed initial mean enters only the affine offsets. Refresh them
    # identically at construction and after a boundary update.
    function sync!()
        CT._free_initial(e.prob.data) && return
        if lifted
            d[1:e.nx] .= .-e.x0c
        else
            a[1:e.nx] .= 0.5 .* e.x0c
            d[1:e.nx] .= -1.5 .* e.x0c
        end
    end
    sync!()
    sparse(A...,length(a),e.nvar), a, sparse(C...,e.ncon,e.nvar), d, sync!
end

# Compile the sparse chain rule once. ExaModels accepts repeated coordinates.
# A local off-diagonal Hessian entry represents both symmetric positions.
function stencil(At, rows, cols; C=nothing)
    T = eltype(At)
    I, J, src, weight = Int[], Int[], Int[], T[]
    function emit(i,j,k,w)
        push!(I,i); push!(J,j); push!(src,k); push!(weight,w)
    end
    for k in eachindex(rows)
        r, s = rows[k], cols[k]
        for q in nzrange(At,s)
            j, a = At.rowval[q], At.nzval[q]
            if C !== nothing
                emit(r,j,k,a)
            else
                for p in nzrange(At,r)
                    i = At.rowval[p]
                    r == s && i < j && continue
                    emit(max(i,j),min(i,j),k,a*At.nzval[p]*(i == j && r != s ? 2 : 1))
                end
            end
        end
    end
    if C !== nothing
        for (i,j,w) in zip(findnz(C)...)
            emit(i,j,length(rows)+1,w)
        end
    end
    raw = ones(T,length(rows)+1)
    function scatter!(out)
        @inbounds for k in eachindex(src)
            out[k] = weight[k]*raw[src[k]]
        end
        out
    end
    (; I, J, raw, scatter!, pattern! = (i,j) -> (append!(i,I); append!(j,J)))
end
