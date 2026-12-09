# =============================================================================
# sweeps_madnlp.jl --- MadNLP internals specialised for :sweeps
# =============================================================================
#
# Methods of MadNLP's own (internal) `mul!` (K x, threaded) and `regularize_diagonal!`
# (delta_w in the reduced space), specialised on a KKT system that carries a
# SweepSolver.  They depend on MadNLP's internals, so they are the first thing to check
# on a MadNLP update.
# =============================================================================

# ---- MadNLP's iterative refinement: K x, threaded ---------------------------------
# Each refinement pass of MadNLP forms b - K x on the full system, and its generic
# product is three single-threaded sparse products (the symmetric Hessian, J', J), a
# sizeable share of the IPM's time once the solves are cheap.  Here
# the same products as gathers over balanced chunks of rows, then MadNLP's own
# `_kktmul!` for the diagonals and the bound blocks: the same terms, summed per row
# in another order.

struct _KMul
    hp::Vector{Int32}; hc::Vector{Int32}; hq::Vector{Int32}   # H's strictly lower entries, by row
    jp::Vector{Int32}; jc::Vector{Int32}; jq::Vector{Int32}   # J's entries, by row
    chP::Vector{Int}; chD::Vector{Int}                         # chunks of primal / dual rows
end

function _KMul(H::SparseMatrixCSC, J::SparseMatrixCSC, nch::Int)
    n, m = size(H, 1), size(J, 1)
    hcp, hrv, jcp, jrv = H.colptr, H.rowval, J.colptr, J.rowval
    hp, hc, hq = _by_row(n) do f
        for j in 1:n, q in hcp[j]:hcp[j+1]-1
            hrv[q] > j && f(hrv[q], j, q)
        end
    end
    jp, jc, jq = _by_row(m) do f
        for j in 1:size(J, 2), q in jcp[j]:jcp[j+1]-1
            f(jrv[q], j, q)
        end
    end
    chP = _balanced([Int(hcp[i+1] - hcp[i] + hp[i+1] - hp[i] + jcp[i+1] - jcp[i]) + 1 for i in 1:n], nch)
    chD = _balanced([Int(jp[k+1] - jp[k]) + 1 for k in 1:m], nch)
    _KMul(hp, hc, hq, jp, jc, jq, chP, chD)
end

const _kktmul_fn = isdefined(MadNLP, :kktmul!) ? MadNLP.kktmul! : MadNLP._kktmul!

# In MadNLP >= 0.12, `create_kkt_system` wraps the linear solver in `LinearSolverBarrier`
# so `SparseKKTSystem` does not specialize on the solver type.  Unwrapping `SweepSolver`
# keeps `kkt::SparseKKTSystem{..., SweepSolver}` concrete so `mul!` and
# `regularize_diagonal!` dispatch without type piracy.
if isdefined(MadNLP, :LinearSolverBarrier)
    function MadNLP.create_kkt_system(::Type{MadNLP.SparseKKTSystem}, cb::MadNLP.SparseCallback,
        ::Type{SweepSolver}; kwargs...)
        kkt = invoke(MadNLP.create_kkt_system,
            Tuple{Type{MadNLP.SparseKKTSystem},MadNLP.SparseCallback,Type},
            MadNLP.SparseKKTSystem, cb, SweepSolver; kwargs...)
        ls = kkt.linear_solver
        ls isa MadNLP.LinearSolverBarrier || return kkt
        S = ls.wrapped
        S isa SweepSolver || return kkt
        MadNLP.SparseKKTSystem((f === :linear_solver ? S : getfield(kkt, f) for f in fieldnames(typeof(kkt)))...)
    end
end

function MadNLP.mul!(w::MadNLP.AbstractKKTVector{T},
    kkt::MadNLP.SparseKKTSystem{T,VT,MT,QN,<:SweepSolver}, x::MadNLP.AbstractKKTVector,
    alpha=one(T), beta=zero(T)) where {T,VT,MT,QN<:MadNLP.ExactHessian}
    S = kkt.linear_solver
    H, J = kkt.hess_com, kkt.jac_com
    wp, xp, wd, xd = MadNLP.primal(w), MadNLP.primal(x), MadNLP.dual(w), MadNLP.dual(x)
    if !(size(H, 1) == length(xp) == size(J, 2) && size(J, 1) == length(xd))
        # not the layout the gathers were built for (slacks): MadNLP's own product
        return invoke(MadNLP.mul!, Tuple{typeof(w),MadNLP.SparseKKTSystem{T,VT,MT,QN},
            typeof(x),typeof(alpha),typeof(beta)}, w, kkt, x, alpha, beta)
    end
    km = S.kmul === nothing ? (S.kmul = _KMul(H, J, length(S.chW) - 1)) : S.kmul
    hv, hrv, hcp, jv, jrv, jcp = H.nzval, H.rowval, H.colptr, J.nzval, J.rowval, J.colptr
    hp, hc, hq, jp, jc, jq = km.hp, km.hc, km.hq, km.jp, km.jc, km.jq
    b0 = iszero(beta)
    _pfor(km.chP) do lo, hi
        @inbounds for i in lo:hi
            acc = zero(T)
            for q in hcp[i]:hcp[i+1]-1          # column i of H: rows >= i, the diagonal once
                acc += hv[q] * xp[hrv[q]]
            end
            for k in hp[i]:hp[i+1]-1            # row i of H left of the diagonal
                acc += hv[hq[k]] * xp[hc[k]]
            end
            for q in jcp[i]:jcp[i+1]-1          # (J' x_dual)_i
                acc += jv[q] * xd[jrv[q]]
            end
            wp[i] = b0 ? alpha * acc : beta * wp[i] + alpha * acc
        end
    end
    _pfor(km.chD) do lo, hi
        @inbounds for k in lo:hi                # (J x_primal)_k
            acc = zero(T)
            for p in jp[k]:jp[k+1]-1
                acc += jv[jq[p]] * xp[jc[p]]
            end
            wd[k] = b0 ? alpha * acc : beta * wd[k] + alpha * acc
        end
    end
    _kktmul_fn(w, x, kkt.reg, kkt.du_diag, kkt.l_lower, kkt.u_lower, kkt.l_diag,
        kkt.u_diag, alpha, beta)
    w
end

# ---- MadNLP's regularisation in the reduced space (`sweep_reduced_regularization`) ----
# On the null space of the constraints the P/S variables are functions of y (z = T y,
# T = -J_zz^-1 J_zy), so delta_w on the y variables alone makes the reduced Hessian
# H~ + delta_w I: the shift an inertia correction needs, which the preconditioner carries
# exactly.  MadNLP's own rule (delta_w on every variable) gives H~ + delta_w (I + T'T)
# instead, whose T'T part the preconditioner does not see.

const _SweepKKT = MadNLP.SparseKKTSystem{<:Any,<:Any,<:Any,<:Any,<:SweepSolver}

# Dampen weak gain directions in the Newton system. Updating both diagonals
# gives the KKT factorisation and MadNLP's refinement product the same shift.
function MadNLP.set_aug_diagonal!(kkt::_SweepKKT, solver::MadNLP.AbstractMadNLPSolver{Float64})
    invoke(MadNLP.set_aug_diagonal!,
        Tuple{MadNLP.AbstractKKTSystem{Float64},MadNLP.AbstractMadNLPSolver{Float64}},
        kkt, solver)
    S = kkt.linear_solver
    shift = S.opt.sweep_gain_regularization
    iszero(shift) && return
    L = S.L
    @inbounds for b in 1:L.M, j in L.gains
        i = (b-1) * L.nnode + j
        kkt.reg[i] += shift
        kkt.pr_diag[i] += shift
    end
    return
end

function MadNLP.regularize_diagonal!(kkt::_SweepKKT, primal, dual)
    S = kkt.linear_solver
    if S.opt.sweep_reduced_regularization
        @inbounds for i in S.Yv
            kkt.reg[i] += primal
            kkt.pr_diag[i] += primal
        end
    else
        kkt.reg .+= primal
        kkt.pr_diag .+= primal
    end
    kkt.du_diag .-= dual
    return
end
