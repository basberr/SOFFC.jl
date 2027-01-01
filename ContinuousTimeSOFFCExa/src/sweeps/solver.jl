# Define the sweep solver, its options, MadNLP interface and solve statistics.

# The z variables and rows are the moment blocks, including the terminal
# cost-to-go or lifted observation inverse when present. The y block holds
# everything else. After a change of slack coordinates, J_yz = 0
# and J_zz is swept along time. Standard diagonal blocks act as X -> F X + X F'.
#
# The constraint preconditioner keeps the full Jacobian and the y Hessian.
# Applying its inverse takes a transposed sweep, a sparse solve for y, and
# a sweep. See docs/src/backends.md for the residual test and the fallback.

# M's trial shifts of H_yy (`_factorize_inner!`): Ipopt's inertia-correction ladder
# (first_hessian_perturbation, then x perturb_inc_fact_first, or x perturb_inc_fact
# after a shift was needed, restarting at perturb_dec_fact of the last one, within
# [min_hessian_perturbation, max_hessian_perturbation]).
const _MREG_FIRST = 1e-4
const _MREG_INC_FIRST = 100.0
const _MREG_INC = 8.0
const _MREG_DEC = 1 / 3
const _MREG_MIN = 1e-20
const _MREG_MAX = 1e20

Base.@kwdef mutable struct SweepOptions <: MadNLP.AbstractOptions
    sweep_layout::Union{Nothing,SweepLayout} = nothing   # set by build_solver
    sweep_tol::Float64 = 1e-8            # relative residual, PCG's preconditioned norm
    sweep_rtol::Union{Nothing,Float64} = nothing # reduced KKT residual target, nothing uses sweep_tol
    sweep_maxit::Int = 500               # Krylov iterations per solve before the direct fallback
    sweep_inner::Any = :auto             # direct solver for the deterministic-size KKT, built at the
                                         # first factorisation: a linear_solver symbol, a solver type,
                                         # or :auto (:blocktridiag with a sparse fallback)
    sweep_inner_opts::Dict{Symbol,Any} = Dict{Symbol,Any}()   # its options, over the package's defaults
    sweep_fallback::Bool = true          # a direct solver on the full KKT when the Krylov solve fails
    sweep_fallback_solver::Any = :auto   # ... which one: a linear_solver symbol, a solver type, or :auto
                                         # (MA97 with a licensed HSL, MUMPS otherwise); created on first use
    sweep_fallback_order::Symbol = :structural  # ... its pivot order: :structural (kktorder.jl; MA97 only:
                                         # read from the block structure, so the analysis takes a
                                         # fraction of a second) or :solver (the solver's own, METIS)
    sweep_pairing::Any = nothing         # set by build_solver: the KKT's structural pairing (KKTPairing)
    sweep_check_inertia::Bool = false    # diagnostic: compare PCG's verdict with MUMPS's true inertia
    sweep_verbose::Bool = false          # diagnostic: one line per factorisation and per solve
    sweep_mreg::Union{Bool,Symbol} = :auto  # true shifts H_yy locally, false delegates to MadNLP
    sweep_gain_regularization::Float64 = 0.0    # Newton diagonal shift on the scaled gain columns
    sweep_reduced_regularization::Bool = true    # MadNLP's delta_w on the y variables only (the
                                         # reduced Hessian in y gets delta_w I), not on P/S;
                                         # false: MadNLP's own rule, on every variable
    sweep_threads::Int = 0               # threads of the solver's parallel loops; 0: all of Julia's
    sweep_pipeline::Bool = true          # :covariance: the P and Sigma sweeps of a J_zz solve pipelined
                                         # on two threads (bit-identical; false: one after the other)
end

# A coupling block as (rows, columns, nzval positions, values), in KKT indices.
const _Coupling{T} = Tuple{Vector{Int},Vector{Int},Vector{Int},Vector{T}}

# One part of J_zz: the P blocks, or the S blocks with the tail.  J_zz is block diagonal
# between the two parts (under :covariance, the Σ rows also read P of their stage:
# `SweepSolver.cross`), and each part is block bidiagonal in time, swept stage by stage.
struct _LyapPart{T}
    v::Vector{UnitRange{Int}}; r::Vector{UnitRange{Int}}   # variables / rows of stage b
    ascending::Bool              # the forward sweep's stage order (S of :cost_to_go: M -> 1)
    tail::Bool                   # the tail s_N comes with this part
    # stage b's rows x the variables of the stage its forward sweep did just before
    # (b - 1 ascending, b + 1 or the tail descending); empty at the first stage
    c::Vector{_Coupling{T}}
    # the Lyapunov blocks: F read from n^2 entries, kept as its real Schur form T = Z' F Z
    # (T' too: the forward solves read its columns)
    posF::Array{Int,3}
    Z::Array{T,3}; T::Array{T,3}; Tt::Array{T,3}
    # the inverses of the small (<= 4 x 4) systems of T's block pairs, per stage, for the
    # forward (:, 1, b) and the transposed (:, 2, b) solve
    Mi::Array{T,3}
    # the F entries of the last Schur forms and their verdicts, per stage (NaN / false:
    # none yet), so that a retry with the same Jacobian keeps them
    Fv::Array{T,3}; Fok::Vector{Bool}
    buf::_PartBuf{T}
end

# x = J_part^-1 t at stage b's block (transposed: y = J_part^-T t); t is overwritten
@inline _lyap_stage!(x, p::_LyapPart, b, t, B::_PartBuf, pr, pc, transposed::Bool) =
    _lyap!(x, view(p.Z, :, :, b), view(p.T, :, :, b), view(p.Tt, :, :, b),
        view(p.Mi, :, transposed ? 2 : 1, b), t, B, pr, pc, transposed)

# Per-solver history, reset at the first Newton step of each solve. Until
# MadNLP enters its regular phase keep a definite preconditioner (this
# includes the initial least-squares solves).
Base.@kwdef mutable struct _SweepRegularization
    local_shift::Bool = true
    delegated::Bool = false
    stalled::Int = 0
    reference::Float64 = Inf
    trial::Bool = false                  # one early PCG retry per Newton step
end

# The counts of a SweepSolver, which `sweep_stats` reports
Base.@kwdef mutable struct _SweepCounts
    dual_init::Union{Nothing,NamedTuple} = nothing
    nsolve::Int = 0; nit::Int = 0         # KKT solves, PCG iterations
    maxit_seen::Int = 0; nfail::Int = 0   # the most in one solve; solves short of sweep_tol
    nfallback::Int = 0; ndirect::Int = 0  # fallbacks to the direct solver, its factorisations
    nnegcurv::Int = 0                     # negative curvature found (a wrong inertia)
    nmaxit::Int = 0                       # fallbacks after sweep_maxit iterations
    nmreg::Int = 0                        # factorisations where M shifted H_yy
    ndelegate::Int = 0                   # indefinite inner factorisations left to MadNLP
    nrecover::Int = 0                    # switches to local shifts after stalled Newton steps
    nretry::Int = 0                      # early PCG exits requesting regularisation
    nrestart::Int = 0                    # PCG restarts with a recomputed residual
    chk::Dict{Symbol,Int} = Dict{Symbol,Int}()    # sweep_check_inertia
end

"""
    SweepSolver

MadNLP linear solver for the SOFFC/SOOC KKT systems: P and S eliminated by
Lyapunov sweeps, projected PCG on the exact matrix (a factorisation with a dual
regularisation goes to the direct fallback), and `sweep_inner` on the
deterministic-size block (`:blocktridiag` by default).
`linear_solver = :sweeps`; see the header of `sweeps/solver.jl`.
"""
mutable struct SweepSolver{T<:LinearAlgebra.BlasReal} <: MadNLP.AbstractLinearSolver{T}
    csc::SparseMatrixCSC{T,Int32}
    L::SweepLayout
    opt::SweepOptions
    logger::MadNLP.MadNLPLogger
    Zv::Vector{Int}; Zc::Vector{Int}; Yv::Vector{Int}; Yc::Vector{Int}; Iy::Vector{Int}
    # J_zy and the two parts of J_zz as column-wise nzval positions (CSC order, Int32):
    # products read MadNLP's matrix in place, contiguously
    zy_ptr::Vector{Int32}; zy_pos::Vector{Int32}
    # (slack, moment, moment derivative position, slack derivative position)
    slack_map::Vector{NTuple{4,Int}}
    # the two parts of J_zz, P (1) and S + tail (2)
    parts::NTuple{2,_LyapPart{T}}
    # :covariance: Σ rows of stage b x P vars of stage b, and the second part's right-hand side
    cross::Vector{_Coupling{T}}
    coupled_rhs::Vector{T}
    pr::Vector{Int}; pc::Vector{Int}          # vech pairs (r >= c)
    # the tail block (identity in practice), dense
    tail_p::Matrix{Int}; tail_lu::Any
    # the deterministic-size KKT and its direct solver, created by the first
    # factorisation: MUMPS's analysis reads the values, and an analysis on the zeros
    # MadNLP builds its KKT with delays many more pivots
    Ky::SparseMatrixCSC{T,Int32}; Ky_p::Vector{Int}; inner::Any
    inner_type::Any; inner_opt::Any
    # work
    w::NTuple{8,Vector{T}}
    wy::Vector{T}
    # the fallback: the direct solver on the full KKT (sweep_fallback_solver), created on first
    # use; `always_direct`: the P/S blocks failed the structural check, so it takes every
    # factorisation; `mode_direct`: it decides the current one
    full::Any; epoch::Int; full_epoch::Int; always_direct::Bool; mode_direct::Bool
    # projected PCG: in each variable column of the (row-sorted) KKT, W = K[vars, vars]
    # ends at wend[j] and J = K[rows, vars] follows; the row-diagonal positions (a
    # nonzero there is a dual regularisation); work
    wend::Vector{Int32}
    cdp::Vector{Int}; dualreg::Bool; rejected::Bool
    pw::NTuple{8,Vector{T}}
    # the products, threaded as gathers: W's strictly lower entries by row (row i left
    # of the diagonal) and J_zy by z row, their values copied at each factorisation;
    # loop chunks balanced by entries
    wu_ptr::Vector{Int32}; wu_col::Vector{Int32}; wu_pos::Vector{Int32}; wu_val::Vector{T}
    zr_ptr::Vector{Int32}; zr_col::Vector{Int32}; zr_pos::Vector{Int32}; zr_val::Vector{T}
    chW::Vector{Int}; chJ::Vector{Int}; chZY::Vector{Int}; chZr::Vector{Int}
    mreg::_SweepRegularization
    cnt::_SweepCounts                     # statistics (`sweep_stats`)
    # M's own shift of H_yy (`sweep_mreg`): the y variables' diagonal in Ky, and the
    # shift of this factorisation and of the last one that needed it
    kyd::Vector{Int}; dM::Float64; dM_last::Float64
    part::Vector{Float64}                 # per-chunk partial sums of the fused dot products
    # J by row (positions in the KKT, variable columns, chunks), for the threaded
    # residual of PCG's acceptance test; built at its first use
    jrows::Any
    # the row indexes of MadNLP's hess_com / jac_com for the threaded K x of its
    # iterative refinement (`_KMul`); built at its first use
    kmul::Any
    # the Schur work spaces of the factorisation, one per chunk of stages
    schurws::Vector{_SchurWork{T}}
    # _zpipe!: stages finished by the leading sweep
    pipe::Threads.Atomic{Int}
    cpl::Any                             # noise_order = 1: the stages' coupled blocks (_Coupled{T}), or nothing
end

function _full_solver!(S::SweepSolver)
    if S.full === nothing              # created on first use: the values are known by then
        T, fopt = _fallback_solver(S.opt)
        pr = S.opt.sweep_fallback_order === :structural ? S.opt.sweep_pairing : nothing
        t0 = time()
        S.full = _direct_solver(T, S.csc, fopt, S.logger, pr)
        _vlog(S, "direct solver $(T) created (order $(pr === nothing ? "solver's" : "structural")) in $(round(time() - t0, digits=2)) s")
    end
    if S.full_epoch != S.epoch
        t0 = time()
        MadNLP.factorize!(S.full)
        S.full_epoch = S.epoch
        _vlog(S, "direct factorisation in $(round(time() - t0, digits=2)) s")
    end
    S.full
end
_inertia_ok(S::SweepSolver, (p, z, _)) = z == 0 && p == S.L.nvar
# MadNLP hands its linear solver a default logger, so the diagnostics print directly
_vlog(S::SweepSolver, msg) = (S.opt.sweep_verbose && println("    [sweeps] ", msg); nothing)

# ---- the rest of MadNLP's linear-solver interface ----------------------------

MadNLP.is_inertia(::SweepSolver) = true
function MadNLP.inertia(S::SweepSolver)
    S.mode_direct && return MadNLP.inertia(S.full)
    p, z, ng = MadNLP.inertia(S.inner)
    nz = length(S.Zv)
    (p + nz, Int(z), ng + nz)
end
# MadNLP calls `improve!` when its iterative refinement did not converge on our solves:
# a more stable pivoting of whichever direct factorisation the solve used.
function MadNLP.improve!(S::SweepSolver)
    S.rejected && return false            # request regularisation
    S.mode_direct || S.always_direct ? MadNLP.improve!(_full_solver!(S)) : MadNLP.improve!(S.inner)
end
MadNLP.introduce(S::SweepSolver) = "sweeps (P/S by Lyapunov sweeps, projected PCG; deterministic part: " *
    (S.inner === nothing ? string(nameof(S.inner_type)) : MadNLP.introduce(S.inner)) * ")"
MadNLP.input_type(::Type{SweepSolver}) = :csc
MadNLP.default_options(::Type{SweepSolver}) = SweepOptions()
MadNLP.is_supported(::Type{SweepSolver}, ::Type{T}) where {T<:Union{Float32,Float64}} = true
if isdefined(MadNLP, :create_linear_solver)
    MadNLP.create_linear_solver(::Type{SweepSolver}, csc::SparseMatrixCSC; kwargs...) =
        SweepSolver(csc; kwargs...)
end

"""
    sweep_stats(engine_or_solver) -> NamedTuple

Krylov work of a `:sweeps` solve: the number of KKT solves, the iterations (total,
per solve, maximum), the solves that did not reach `sweep_tol`, the fallbacks to the
full-KKT direct solver (`maxit_fallbacks` of them after `sweep_maxit` iterations) and
the factorisations it made, the inner `:blocktridiag` sparse fallbacks
(`inner_fallbacks`), the negative-curvature detections (each one a wrong inertia,
sent back to MadNLP), the factorisations where the preconditioner shifted `H_yy` and
its last shift. Under `sweep_mreg=:auto`, `delegated` counts indefinite inner
factorisations passed to MadNLP, `recoveries` counts switches due to stalled steps
and `pcg_retries` counts early exits requesting another regularisation.
`pcg_restarts` counts residual replacements on the same KKT matrix.
With `sweep_check_inertia = true`, the report also compares inertia verdicts
with MUMPS. Returns `nothing` for any other linear solver and for an engine
that has not been solved yet. `dual_init` records the adjoint's acceptance,
stationarity norms before and after the correction (excluding bound terms),
and multiplier magnitude, or `nothing` when no adjoint was attempted.
"""
function sweep_stats(S::SweepSolver)
    c = S.cnt
    n_inner_fb = S.inner isa AbstractBlockTridiagSolver ? S.inner.nfallback : 0
    (; solves=c.nsolve, iterations=c.nit, per_solve=c.nsolve == 0 ? 0.0 : round(c.nit / c.nsolve; digits=1),
        max=c.maxit_seen, unconverged=c.nfail, fallbacks=c.nfallback, maxit_fallbacks=c.nmaxit,
        direct_factorizations=c.ndirect, inner_fallbacks=n_inner_fb,
        delegated=c.ndelegate, recoveries=c.nrecover, pcg_retries=c.nretry, pcg_restarts=c.nrestart,
        negative_curvature=c.nnegcurv, m_shifts=c.nmreg, m_shift_last=S.dM_last,
        inertia_check=isempty(c.chk) ? nothing : NamedTuple(c.chk), dual_init=c.dual_init)
end
sweep_stats(e::Engine) = (c = e.cache[];
    c === nothing || c.solver === nothing ? nothing : sweep_stats(_unwrap_ls(c.solver.kkt.linear_solver)))
sweep_stats(::Any) = nothing          # another linear solver
