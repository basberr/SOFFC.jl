# Shared objective registration and CPU argument handling for both KKT methods.

# ExaModels requires absent second-derivative callbacks for a linear objective.
function _objective_oracle(nvar, f, grad!, hess!, rows, cols; hvp=nothing, kwargs...)
    linear = isempty(rows)
    ExaModels.ScalarNonlinearOracle(; nvar, f, grad!,
        (hess!)=linear ? nothing : hess!, (hvp!)=linear ? nothing : hvp,
        nnzh=length(rows), hess_rows=rows, hess_cols=cols, kwargs...)
end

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
