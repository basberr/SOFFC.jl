# Check closed-loop stability and covariance feasibility on the device for the
# full covariance formulation.

# Small dense matrices, one independent system per device lane.
# Solve A X = B in place with row pivoting. Both arguments are scratch.
@inline function _device_solve!(A,B)
    n = size(A,1)
    @inbounds for k in 1:n
        p = k
        for i in k+1:n
            abs(A[i,k]) > abs(A[p,k]) && (p = i)
        end
        a = A[p,k]
        isfinite(a) && !iszero(a) || return false
        if p != k
            for j in k:n
                A[k,j],A[p,j] = A[p,j],A[k,j]
            end
            for j in axes(B,2)
                B[k,j],B[p,j] = B[p,j],B[k,j]
            end
        end
        for i in k+1:n
            f = A[i,k]/a
            for j in k+1:n
                A[i,j] -= f*A[k,j]
            end
            for j in axes(B,2)
                B[i,j] -= f*B[k,j]
            end
        end
    end
    @inbounds for j in axes(B,2), i in n:-1:1
        s = B[i,j]
        for k in i+1:n
            s -= A[i,k]*B[k,j]
        end
        B[i,j] = s/A[i,i]
    end
    true
end

# Newton's matrix sign iteration preserves the half-plane of each eigenvalue.
# Once every Gershgorin disk lies strictly in the right half-plane, stop.
# A singular intermediate or inconclusive test rejects the line-search trial.
@inline function _positive_stable!(G,A,B)
    T = eltype(G)
    n = size(G,1)
    @inbounds for iter in 1:32
        positive = true
        a = zero(T)
        for i in 1:n
            radius = zero(T)
            for j in 1:n
                v = G[i,j]
                isfinite(v) || return false
                i == j || (radius += abs(v))
                a = max(a,abs(v))
                A[i,j] = v
                B[i,j] = T(i == j)
            end
            positive &= G[i,i] > radius
        end
        positive && return true
        _device_solve!(A,B) || return false
        b = zero(T)
        for j in 1:n, i in 1:n
            b = max(b,abs(B[i,j]))
        end
        μ = sqrt(b)/sqrt(a)
        for j in 1:n, i in 1:n
            G[i,j] = (μ*G[i,j]+B[i,j]/μ)/2
        end
    end
    false
end

# Use the precision of the solver even when the CPU eigenvalue check widens X.
@inline _psd_shift(::Type{T}, trace) where T =
    max(T(1e-8),8eps(T))*max(zero(trace),trace)

# Test the same trace-relative shift as the CPU eigmin check using
# symmetric elimination. A zero pivot is legal only for a zero column.
@inline function _device_psd!(A,shift;strict=false)
    n = size(A,1)
    @inbounds for k in 1:n
        d = A[k,k]+shift
        isfinite(d) && (strict ? d > 0 : d >= 0) || return false
        for j in k+1:n
            if iszero(d)
                iszero(A[j,k]) || return false
            else
                f = A[j,k]/d
                for i in j:n
                    A[i,j] -= f*A[i,k]
                end
            end
        end
    end
    true
end

@kernel function _domain_test!(ok,scratch,@Const(v),@Const(jac),@Const(indices),par,layout)
    t = @index(Global)
    (;n,width,op,os,scale,np,noise) = layout
    T = eltype(v)
    @inbounds begin
        G = view(scratch,:,:,1,t)
        A = view(scratch,:,:,2,t)
        B = view(scratch,:,:,3,t)
        valid = true
        if noise
            for total in (false,true)
                trace = zero(T)
                k = 0
                for j in 1:n, i in j:n
                    k += 1
                    x = v[(t-1)*width+op+k]*par[scale+k]
                    total && (x += v[(t-1)*width+os+k]*par[scale+np+k])
                    A[i,j] = x
                    i == j && (trace += x)
                end
                valid &= _device_psd!(A,_psd_shift(T,trace))
            end
        end
        for j in 1:n, i in 1:n
            k = indices[i,j,t]
            x = iszero(k) ? zero(T) : jac[k]
            G[i,j] = i == j ? x/2 : x
        end
        ok[t] = valid && _positive_stable!(G,A,B)
    end
end

function _device_domain(e,entries)
    n,b,T = e.nx,e.backend,_eltype(e)
    layout = (;n,width=e.nnode,op=e.code.oP,os=e.code.oS,scale=2+_npar(e.prob.data),
              np=e.npx,noise=_noise1(e.prob))
    indices = zeros(Int,n,n,e.M)
    for (t,rows) in enumerate(entries), (k,i,j) in rows
        indices[i,j,t] = k
    end
    ids = copyto!(KA.allocate(b,Int,size(indices)),indices)
    scratch = KA.allocate(b,T,(n,n,3,e.M))
    ok = KA.allocate(b,Bool,e.M)
    jac = KA.allocate(b,T,e.nnzj)
    function inside(x)
        # build_model validates the host starting point once.
        v = x isa Vector && b !== KA.CPU() ? _to_backend(b,T.(x)) : x
        jacobian!(jac,v,e)
        _domain_test!(b)(ok,scratch,v,jac,ids,e.par[],layout;ndrange=e.M)
        all(ok)  # The host scalar reduction waits for the domain kernel.
    end
end
