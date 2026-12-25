# =============================================================================
# scaling.jl --- optional O(1) normalisation of the covariance and cost-to-go
# =============================================================================
#
# The NLP carries P~ = P ./ sP and S~ = S ./ sS on vech, with sP = vech(d d') and
# sS = vech(e e'), d_i and e_i the square roots of the diagonals of P0 and Qf
# (widened by a guess trajectory when given), rounded to powers of two.  A
# symmetric congruence, and the flow rows are divided by the same scale, so the
# change of variables is exact; with scale 1 it is the identity bit for bit.
# The scales live in the kernel parameter vector, so `set_scales!` re-traces
# nothing. A fresh engine starts at unit scale. build_solver selects scaling.

"""
    _scale_from_diag(d, nx; rtol=1e-6) -> Vector{Float64}

Per-component scale from a diagonal: `sqrt`, rounded to a power of two. A component
that is zero, non-finite or negligible -- at most `rtol` times the largest finite
diagonal value, e.g. the numerically vanishing S diagonal of a state that does not
affect the cost -- takes 1: it is left unscaled rather than normalised to noise (a
factor that tiny would blow up any later guess in which the component matters). An
all-zero diagonal gives all ones.
"""
function _scale_from_diag(d::Vector{Float64}, nx::Int; rtol::Real=1e-6)
    dmax = maximum(x -> isfinite(x) ? x : 0.0, d; init=0.0)
    dmax > 0 || return ones(nx)
    [isfinite(x) && x > rtol * dmax ? 2.0^round(log2(sqrt(x))) : 1.0 for x in d]
end

"""
    _envelope_diag(boundary, traj_vech, di) -> Vector{Float64}

Componentwise max of the boundary diagonal and the largest value each diagonal
entry reaches along a trajectory (`np x N`).  Only ever enlarges the scale.
"""
function _envelope_diag(boundary::Vector{Float64}, traj_vech::AbstractMatrix, di::Vector{Int})
    [max(boundary[i], maximum(@view traj_vech[di[i], :])) for i in eachindex(di)]
end

# Estimate the covariance along the mean and controls used to initialize the model.
function _scaling_covariance(e::Engine, p0, x_guess, u_guess)
    prob, d = e.prob, e.prob.data
    X = _spread(something(x_guess, e.x0c), e.nx, d.N, "x_guess")
    U = _spread(something(u_guess, _interior.(d.u_lb, d.u_ub)), e.nu, e.M, "u_guess")
    @views X[:, 2:end-1] .= min.(max.(X[:, 2:end-1], d.x_lb), d.x_ub)
    @views X[:, end] .= min.(max.(X[:, end], d.xf_lb), d.xf_ub)
    U .= min.(max.(U, d.u_lb), d.u_ub)
    p = _npar(d) == 0 ? d.params : params(e)
    P, _, _ = _complete_moments(prob, X, U, fill(nominal_step(d), e.M), p,
        unpack_P(p0, e.nx), d.T; regulator=false, stage=_stage_code(prob, e.code.trace_key))
    all(isfinite, P) ? P : nothing
end

"""
    scales_P(engine) -> Vector{Float64}

The `sP` vector currently in force, in `vech` order; `Float64[]` if no covariance.
"""
function scales_P(e::Engine)
    e.hasP || return Float64[]
    o = 2 + _npar(e.prob.data)
    Float64[e.par[][o+k] for k in 1:e.npx]
end

"""
    scales_S(engine) -> Vector{Float64}

The second matrix scale in `vech` order, for `S` or `Σ` according to the formulation.
"""
function scales_S(e::Engine)
    e.hasW || return Float64[]
    o = 2 + _npar(e.prob.data) + (e.hasP ? e.npx : 0)
    Float64[e.par[][o+k] for k in 1:e.npx]
end

"""
    set_scales!(engine; sP=nothing, sS=nothing) -> engine

Overwrite the scaling factors for P and/or S without re-tracing.  The scaled
boundary data (`P0`, a constant `S_N`) are rescaled to match. Changing a scale
invalidates the built solver, including starts and bounds in the old units.
Call `solve(prob; engine=e, autoscale=false)` before using `resolve!` again.
"""
function set_scales!(e::Engine{T}; sP=nothing, sS=nothing) where {T}
    np = e.npx
    o = 2 + _npar(e.prob.data)
    blocks = ((sP, e.hasP, o, "sP", e.p0c, e.p0),
              (sS, e.hasW, o + (e.hasP ? np : 0), "sS", e.sTc, e.sT))
    for (s, has, _, name) in blocks
        s === nothing && continue
        has || error("this problem carries no $(name == "sP" ? "covariance" : "cost-to-go"), " *
                     "so $name means nothing")
        length(s) == np || error("$name has length $(length(s)), expected $np")
        all(x -> T(x) > 0 && isfinite(T(x)), s) || error("$name must be finite and positive in $T")
    end
    for (s, _, off, _, bc, bd) in blocks
        s === nothing && continue
        v = e.par[]
        all(k -> v[off+k] == T(s[k]), 1:np) && continue
        e.cache[] = nothing
        old = Float64[v[off+k] for k in 1:np]
        for k in 1:np
            v = Base.setindex(v, T(s[k]), off + k)
        end
        e.par[] = v
        nb = T.(Float64.(bc) .* (old ./ Float64[v[off+k] for k in 1:np]))
        copyto!(bc, nb)
        copyto!(bd, nb)
    end
    e
end

# Lyapunov sweeps require a diagonal change of state coordinates.
function _congruent_scales(e::Engine{T}) where {T}
    di = _diag_vech(e.nx)
    all((scales_P(e),scales_S(e))) do s
        isempty(s) && return true
        d = sqrt.(s[di])
        all(isapprox.(s,pack_vech(d * d'); rtol=8eps(T)))
    end
end

"""
    autoscale!(engine; target=:both, scale_P=nothing, scale_S=nothing,
               P_guess=nothing, S_guess=nothing, Σ_guess=nothing,
               x_guess=nothing, u_guess=nothing) -> NamedTuple

Compute the P scale from P0 and the S scale from Qf. In the covariance formulation
the second scale uses the diagonal envelope of `Σ_guess`, starting from zero,
and its diagonal square roots also scale the gain columns.
- `target`: `:both` / `true` (default), `:P`, `:S`, or `:none` / `false`.  A block
  left out is not reset, it keeps whatever scale it had.
- `scale_P`, `scale_S`: explicit booleans that override `target`.
- `P_guess`, `S_guess`: optional `np x N` trajectories (or anything `_spread`
  accepts) that widen the boundary-only scale by their envelope.  `build_solver`
  passes the guess's automatically. A Float32 engine without `P_guess` estimates
  the covariance along the starting `x_guess` and `u_guess` when scaling P.
"""
function autoscale!(e::Engine; target=:both, scale_P::Union{Nothing,Bool}=nothing, scale_S::Union{Nothing,Bool}=nothing,
    P_guess=nothing, S_guess=nothing, Σ_guess=nothing, x_guess=nothing, u_guess=nothing, kw...)
    Σ_guess !== nothing && !_covariance(e.prob) && throw(ArgumentError("Σ_guess requires formulation=:covariance"))
    do_P, do_S = if target in (:none, :off, false, nothing)
        (false, false)
    elseif target in (:P, :p, :cov)
        (true, false)
    elseif target in (:S, :s, :cost)
        (false, true)
    elseif target isa Tuple || target isa AbstractVector
        (:P in target || :p in target, :S in target || :s in target)
    else
        (true, true)
    end
    scale_P !== nothing && (do_P = scale_P)
    scale_S !== nothing && (do_S = scale_S)

    nx, np, N = e.nx, e.npx, e.M + 1
    di = _diag_vech(nx)
    function block_scale(boundary_vech, guess, name)
        dg = boundary_vech[di]
        guess === nothing || (dg = _envelope_diag(dg, _spread(guess, np, N, name), di))
        es = _scale_from_diag(dg, nx)
        pack_vech(es * transpose(es))
    end
    # the engine's current P0 (`update_boundary!`), physical
    sP_val = if e.hasP && do_P
        p0 = e.p0c .* scales_P(e)
        if _eltype(e) === Float32 && P_guess === nothing
            P_guess = _scaling_covariance(e, p0, x_guess, u_guess)
        end
        block_scale(p0, P_guess, "P_guess")
    end
    sS_val = if e.hasW && do_S
        boundary = _covariance(e.prob) ? zeros(np) : pack_vech(_terminal_S(e))
        block_scale(boundary, Σ_guess === nothing ? S_guess : Σ_guess, "second moment guess")
    end
    set_scales!(e; sP=sP_val, sS=sS_val)
    (sP = sP_val, sS = sS_val)
end
