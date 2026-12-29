# Partition solver work across threads and combine partial sums and residual
# maxima in chunk order.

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

# Reduce in chunk order, reusing one Float64 slot per chunk. _balanced always
# supplies at least one chunk, so its value can seed either reduction.
function _pfor_reduce(f::F, op::O, b::Vector{Int}, part::Vector{Float64}) where {F,O}
    nch = length(b) - 1
    nch == 1 && return Float64(f(b[1], b[2] - 1))
    @batch per=thread for c in 1:nch
        part[c] = f(b[c], b[c+1] - 1)
    end
    result = part[1]
    @inbounds for c in 2:nch
        result = op(result, part[c])
    end
    result
end
@inline _pfor_sum(f::F, b, part) where {F} = _pfor_reduce(f, +, b, part)
@inline _pfor_max(f::F, b, part) where {F} = _pfor_reduce(f, max, b, part)
