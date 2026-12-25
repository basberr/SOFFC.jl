# The threads the parallel loops use: `sweep_threads`, or all of Julia's.
_sweep_nthreads(opt) = opt.sweep_threads > 0 ? clamp(opt.sweep_threads, 1, Threads.nthreads()) :
                       Threads.nthreads()

# Bounds b[1] = 1 <= ... <= b[nch+1] = n + 1 cutting 1:n into nch chunks of about
# equal work.
function _balanced(work::Vector{Int}, nch::Int)
    n = length(work)
    nch = clamp(nch, 1, max(n, 1))
    b = fill(n + 1, nch + 1); b[1] = 1
    tot = sum(work; init=0)
    acc, c = 0, 1
    for i in 1:n
        acc += work[i]
        while c < nch && acc * nch >= c * tot
            c += 1; b[c] = i + 1
        end
    end
    b
end
# f(lo, hi) on each chunk of b, one chunk per thread (Polyester: its threads spin
# between loops, so the short loops of a CG iteration do not wait for sleeping threads)
function _pfor(f::F, b::Vector{Int}) where {F}
    nch = length(b) - 1
    if nch == 1
        f(b[1], b[2] - 1)
    else
        @batch per=thread for c in 1:nch
            f(b[c], b[c+1] - 1)
        end
    end
    nothing
end
# The same, f returning a Float64 per chunk: their sum (partial sums in `part`, one
# slot per chunk, so a reduction rides along a parallel loop at no extra pass)
function _pfor_sum(f::F, b::Vector{Int}, part::Vector{Float64}) where {F}
    nch = length(b) - 1
    nch == 1 && return f(b[1], b[2] - 1)
    @batch per=thread for c in 1:nch
        part[c] = f(b[c], b[c+1] - 1)
    end
    s = 0.0
    @inbounds for c in 1:nch; s += part[c]; end
    s
end
# ... their maximum
function _pfor_max(f::F, b::Vector{Int}, part::Vector{Float64}) where {F}
    nch = length(b) - 1
    nch == 1 && return f(b[1], b[2] - 1)
    @batch per=thread for c in 1:nch
        part[c] = f(b[c], b[c+1] - 1)
    end
    m = 0.0
    @inbounds for c in 1:nch; m = max(m, part[c]); end
    m
end
