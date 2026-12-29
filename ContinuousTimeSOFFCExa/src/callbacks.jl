# Pass vectors and views to the CPU callbacks of both ExaModels oracles
# without allocating a new box for every view.

const _OracleView{T} = SubArray{T,1,Vector{T},Tuple{UnitRange{Int}},true}

# Vectors already travel by reference. Passing an inline SubArray through
# dynamic dispatch would box it. Stage its descriptor in a reusable slot.
_cpu_arg(slot, a) = a
function _cpu_arg(slot::Base.RefValue{V}, a::V) where V
    slot[] = a
    slot
end
_cpu_unwrap(a) = a
_cpu_unwrap(a::Base.RefValue) = a[]
