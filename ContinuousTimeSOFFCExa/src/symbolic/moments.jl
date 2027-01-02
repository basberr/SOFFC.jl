# Full KKT matrix rows. Keep the same products for the residual and both
# derivatives. Device kernels use ordinary symbolic code.
_factor_moments(prob, codegen) = codegen === :rgf && _hasP(prob)

function _moment_rows(X, terms, dt, scales)
    rhs = mapreduce(t -> foldl(*, t), +, terms)
    Num.(pack_vech(X .- dt .* rhs) ./ scales)
end

# Several products (and the lifted rows in the Hessian) may contribute to
# the same sparse entry. Keep each coordinate only once.
function _entry_index(rows, cols)
    index = Dict{Tuple{Int,Int},Int}(rc => k for (k, rc) in enumerate(zip(rows, cols)))
    function entry(r, c)
        get!(index, (r, c)) do
            push!(rows, r)
            push!(cols, c)
            length(rows)
        end
    end
end

function _moment_jacobian!(rows, cols, moments, nx, dt, w)
    entry = _entry_index(rows, cols)
    factors = Num[]
    ids = Dict{Num,Int}()
    function factor(x)
        get!(ids, Num(x)) do
            push!(factors, x)
            length(factors)
        end
    end
    ops = NTuple{4,Int32}[]
    pos = _vech_positions(nx)
    eye = Matrix{Int}(I, nx, nx)
    for (block, terms) in enumerate(moments)
        offset = nx + (block-1)*_np(nx)
        for k in offset+1:offset+_np(nx)
            entry(k, k) # identity in the scaled moment residual
        end
        for term in terms
            # Differentiate dt with the first factor, including free final time.
            product = (dt .* first(term), Base.tail(term)...)
            for (a, X) in enumerate(product)
                L = a == 1 ? eye : foldl(*, product[1:a-1])
                R = a == length(product) ? eye : foldl(*, product[a+1:end])
                # For each nonzero dX[i,j], scatter L[:,i] * dX[i,j] * R[j,:]
                # into the packed lower triangle. X already includes vech scales.
                dX = Symbolics.sparsejacobian(vec(collect(X)), w)
                for (k, col, d) in zip(findnz(dX)...)
                    _symzero(d) && continue
                    i, j = Tuple(CartesianIndices(X)[k])
                    for m in 1:nx
                        _symzero(L[m,i]) && continue
                        for n in 1:m
                            _symzero(R[j,n]) && continue
                            dest = entry(offset + pos[m,n], col)
                            push!(ops, (dest, factor(L[m,i]), factor(d), factor(R[j,n])))
                        end
                    end
                end
            end
        end
    end
    (; factors, ops)
end

# Differentiate each scalar triple in J once more. Store only the lower
# triangle of d(J'λ)/dw, with the original row for the multiplier.
function _moment_hessian!(rows, cols, plan, jrow, jcol, w)
    entry = _entry_index(rows, cols)
    df = copy(transpose(Symbolics.sparsejacobian(plan.factors, w)))
    ops = NTuple{5,Int32}[]
    for (k, i, j, l) in plan.ops
        row, col = jrow[k], jcol[k]
        for (u, v, t) in ((i,j,l), (j,l,i), (l,i,j)), g in nzrange(df, u)
            c = rowvals(df)[g]
            c > col && continue
            push!(ops, (entry(col, c), row, g, v, t))
        end
    end
    (; gradients=nonzeros(df), ops)
end

function _compile_moments(ast, cc, ::Type{T}) where T
    j, h = ast.jac_expr, ast.hes_expr
    rows, cols = ast.layout.jrow, ast.layout.jcol
    jops, hops = j.ops, h.ops
    start, offset = j.start, j.scale_offset
    nf, ng = j.n, h.n
    regular_j!, regular_h! = cc(j.regular), cc(h.regular)
    factors!, gradients! = cc(j.factors), cc(h.gradients)
    # Node codes are cached across engines and evaluated in parallel.
    workspace = Base.OncePerTask{Tuple{Vector{T},Vector{T}}}() do
        Vector{T}(undef, nf), Vector{T}(undef, ng)
    end
    # For row r with scale s, the scaled residual is w[r] - dt*rhs[r]/s.
    # The product list already incorporates dt and the input scales.
    function jac!(out, w, par)
        f, _ = workspace()
        regular_j!(out, w, par)
        factors!(f, w, par)
        fill!(view(out, start:length(out)), zero(T))
        @inbounds for (k, i, a, b) in jops
            out[k] += f[i] * f[a] * f[b]
        end
        @inbounds for k in start:length(out)
            out[k] = (rows[k] == cols[k]) - out[k] / par[offset + rows[k]]
        end
        out
    end
    function hess!(out, w, λ, par)
        f, df = workspace()
        fill!(out, zero(T))
        regular_h!(out, w, λ, par)
        factors!(f, w, par)
        gradients!(df, w, par)
        @inbounds for (k, row, g, a, b) in hops
            out[k] -= (λ[row] / par[offset + row]) * df[g] * f[a] * f[b]
        end
        out
    end
    jac!, hess!
end
