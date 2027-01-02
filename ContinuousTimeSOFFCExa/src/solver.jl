# Select the KKT method and configure shared MadNLP options for warm starts,
# precision and linear solver selection.

const DEFAULT_MAX_ITER = 500

"""
    build_solver(prob; method=:full_kkt, kwargs...) -> MadNLPSolver

`build_model` plus the solver options, returning a `MadNLPSolver` ready for
`MadNLP.solve!`. Full KKT applies `autoscale` before the model is built.
Use `init` or `guess` to initialize the model. To restore a saved primal-dual state,
call [`solve`](@ref) with `warm=ws`. The `warm_start` option is available here
to configure MadNLP's initial barrier and bound push.

Both methods default to `max_iter=500`.
See [`solve`](@ref) for the Hessian choices and defaults.
The options below describe the default full KKT system.

`linear_solver = :auto` selects `:sweeps` with automatic moment scaling for
Float64 CPU models with P, the standard sparse KKT layout and
`nlp_scaling=false`. The initial mean may be fixed, free or bounded.
Explicit `:sweeps` on a deterministic model selects `:blocktridiag` on the
standard CPU layout and a sparse direct solver otherwise.

`sweep_dual_init = :auto` tries a moment adjoint for cold starts with
`:sweeps` at noise order zero unless `constr_mult_init_max` is supplied or
native chance rows require joint multiplier initialization.
Coupled first-order noise defaults to MadNLP's initialisation. Select `:madnlp` for
MadNLP's own rule or `:adjoint` to try the adjoint even with an explicit
least-squares limit. See `sweep_stats(engine).dual_init`.

`structural_restoration = true` (host default with `P` and a fixed start): when MadNLP's line search
fails, the point is first projected onto the flow rows (P, S re-solved; then x rolled
out too) and kept if it passes MadNLP's own test for leaving restoration; MadNLP's
elastic restoration runs otherwise (`initialization/restoration.jl`, `restoration_stats`).

`structural_order = true`: `linear_solver = :ma97` analyses the KKT with the
structural pivot order of `linalg/kktorder.jl` (`StructuralMa97`) instead of MA97's METIS,
unless `ma97_order` is passed; `false` restores MA97's own.

`noise_order = 1` problems (first-order multiplicative noise): the start's P, Σ and W
are solved from their own rows along the guess.  MadNLP's default push off the bounds
(1e-2) moves controls that sit at a bound and breaks those rows again; from a solution,
`warm_start = true` keeps the start.  `linear_solver = :sweeps` takes the
P <- Σ coupling of each stage by Woodbury, and a lifted W (H depending on x: W's rows
read P + Σ) as a third part of the stage by a Schur complement (sweeps/coupled.jl);
the structural restoration re-solves P, Σ and W together by Newton on their own rows
(x, u and the gains kept).

`gain_start` (`formulation = :covariance`): where the start's gains come from.
`:recursion` keeps the guess's mean (x, u) and replaces its gains by the best gains for
that mean: forward moments, backward multipliers of the moment rows, and every gain set
from its own stationarity, repeated to convergence (policy iteration on the moments,
`initialization/gainstart.jl`).  Under noise 1 these are smaller than the Riccati gains of the noise
along the mean, which can have no valid moments at all when the noise is large.  It runs
at the point MadNLP will start from: MadNLP's push off the bounds is applied first (same
rule and amounts), so the moments and gains are exact where the iterations begin.  A
guess without gains (a deterministic or SOOC `Solution`) is first completed along its
mean (`complete_guess`).  `:guess` keeps the guess's gains.  `:auto` (the default) is
`:recursion` under `noise_order = 1` unless the gains are given (`L_guess`, or a
noise-1 `:covariance` `Solution` as the guess), and `:guess` otherwise.
`restoration_stats(engine).gain_start` reports the passes.
"""
function build_solver(prob::AbstractOptimalControlProblem; method::Symbol=:full_kkt,
    warm=nothing, init=nothing, guess=nothing, kwargs...)
    isnothing(warm) || throw(ArgumentError(
        "build_solver cannot restore a warm state. Use solve(prob; warm=ws) instead."))
    guess = _initial_guess(prob, init, guess, method, get(kwargs, :tf_guess, nothing))
    last(_setup_solver(prob, nothing; method, guess, kwargs...))
end

_full_kkt_only(name) = throw(ArgumentError("$name requires method=:full_kkt"))

# Catch obsolete options before they reach MadNLP or disappear into extra guess fields.
function _check_removed_keywords(kw)
    (haskey(kw, :L_lb) || haskey(kw, :L_ub)) && throw(ArgumentError(
        "L_lb and L_ub were removed. Feedback gains are unbounded."))
    (haskey(kw, :scale_P) || haskey(kw, :scale_S)) && throw(ArgumentError(
        "scale_P and scale_S were removed. Use autoscale (target for autoscale!) " *
        "with :P, :S, true or false."))
end

# Both entry points construct the same model and solver. Only solve needs the
# engine afterwards to restore multipliers and assemble the solution.
function _setup_solver(prob, warm; method::Symbol=:full_kkt, gain_policy=nothing, linear_solver=:auto,
    backend=nothing, eval_on::Symbol=:auto, codegen::Symbol=:auto,
    eltype::Union{Nothing,Type{<:AbstractFloat}}=nothing,
    code=nothing, engine=nothing, tol=nothing,
    print_iter::Bool=false, print_level=print_iter ? MadNLP.INFO : MadNLP.ERROR,
    nlp_scaling::Bool=false, autoscale=:auto,
    guess=nothing, verbose::Bool=false,
    warm_start::Union{Nothing,Bool}=nothing, mu_init=nothing,
    use_cache::Bool=true, cache_dir::String=DEFAULT_CACHE_DIR,
    structural_restoration::Union{Nothing,Bool}=nothing, structural_order::Bool=true, gain_start::Symbol=:auto,
    sweep_dual_init::Symbol=:auto, _chance=nothing, _state_constraints=nothing,
    x_guess=nothing, u_guess=nothing, tf_guess=nothing, P_guess=nothing, S_guess=nothing,
    Σ_guess=nothing, L_guess=nothing, kwargs...)
    _check_removed_keywords(kwargs)
    if !isnothing(_state_constraints)
        isnothing(backend) || throw(ArgumentError("Nominal state constraints require a CPU solver"))
        isnothing(warm) || throw(ArgumentError("Restart nominal state constraints with a trajectory guess"))
    end
    common = (; _state_constraints, guess, linear_solver, tol, print_level, nlp_scaling, autoscale,
              warm_start, mu_init, x_guess, u_guess, tf_guess, P_guess, S_guess, Σ_guess, L_guess)
    if method === :reduced_kkt
        # Allow shared option sets with default values. Reject overrides before
        # synchronizing the caller's engine with new parameters and boundary data.
        isnothing(structural_restoration) || _full_kkt_only(:structural_restoration)
        structural_order || _full_kkt_only(:structural_order)
        gain_start === :auto || _full_kkt_only(:gain_start)
        sweep_dual_init === :auto || _full_kkt_only(:sweep_dual_init)
        isnothing(_chance) || _full_kkt_only(:_chance)
        e = _reduced_engine(prob; gain_policy, engine, code, verbose, backend, eval_on,
                            codegen, eltype, use_cache, cache_dir)
        ips = _build_reduced_solver(e; common..., use_cache, cache_dir, warm, kwargs...)
        return e, ips
    end
    isnothing(gain_policy) || throw(ArgumentError("gain_policy requires method=:reduced_kkt"))
    method === :full_kkt || throw(ArgumentError("method must be :full_kkt or :reduced_kkt"))
    engine isa ReducedEngine && throw(ArgumentError("a reduced engine needs method=:reduced_kkt"))
    sweep_dual_init in (:auto, :adjoint, :madnlp) ||
        throw(ArgumentError("sweep_dual_init must be :auto, :adjoint or :madnlp"))
    if engine === nothing
        e = Engine(prob; code, verbose, backend, eval_on, codegen, eltype, use_cache, cache_dir)
    else
        eltype === nothing || eltype === _eltype(engine) || throw(ArgumentError(
            "supplied engine has eltype $(_eltype(engine)), but eltype = $eltype was requested. " *
            "Build a new Engine(prob; eltype = $eltype) or omit `eltype`."))
        _check_engine_problem(prob, engine)
        e = engine
    end
    if warm !== nothing
        # Restore the saved units before writing the boundary and building the model.
        _restore_scales!(e, warm)
        common = merge(common, (; autoscale=false))
        kwargs = (; dual_initialized=true, kwargs...)
    end
    if engine !== nothing || warm !== nothing
        _sync_engine!(e, prob)
    end
    ips = _build_full_solver(prob, e; common..., structural_restoration,
                             structural_order, gain_start, sweep_dual_init, _chance, kwargs...)
    e, ips
end

"""
    _warm_opts(warm_start, mu_init, tol) -> Dict

Where the iterate starts:

    nothing   MadNLP's own defaults (the default)
    true      bound_push = bound_fac = mu_init = 1e-8  (the guess is ~optimal)
    false     bound_push = bound_fac = mu_init = 1e-2

`mu_min` is computed as MadNLP's own default barrier does,
`min(1e-4, tol) / (barrier_tol_factor + 1)`, so these options change only the
starting point.  Explicit `bound_push=` / `barrier=` keywords override all of it.
"""
function _warm_opts(warm_start::Union{Nothing,Bool}, mu_init, tol)
    (warm_start === nothing && mu_init === nothing) && return Dict{Symbol,Any}()
    push = warm_start === true ? 1e-8 : 1e-2
    mu = mu_init === nothing ? push : float(mu_init)
    barrier_tol_factor = 10.0                  # MadNLP's default
    mu_min = min(1e-4, tol) / (barrier_tol_factor + 1)
    o = Dict{Symbol,Any}(:barrier => MadNLP.MonotoneUpdate(mu_init=mu, mu_min=mu_min))
    warm_start === nothing || (o[:bound_push] = push; o[:bound_fac] = push)
    o
end

# MUMPS with Ipopt's defaults (its options `mumps_*`): MUMPS's automatic choice of
# ordering and scalings, Ipopt's pivot tolerances and workspace margin.  MadNLP's own
# defaults turn the scalings off and use AMD.
const _MUMPS_DEFAULTS = Dict{Symbol,Any}(
    :mumps_permuting_scaling => 7,
    :mumps_pivot_order => 7,
    :mumps_scaling => 77,
    :mumps_mem_percent => 1000,
    :mumps_pivtol => 1e-6,
    :mumps_pivtolmax => 1e-1,
)

# Hooks filled in by ext/MadNLPHSLExt.jl (MadNLP <= 0.11): HSL needs a licence,
# so MadNLPHSL is a weak dependency.  In MadNLP >= 0.12 HSL is built into MadNLP.
_ext_ls(::Val) = nothing
_ext_defaults(::Val) = nothing
_ext_hsl_functional(::Val) = false

_builtin_hsl() = isdefined(MadNLP, :Ma97Solver) && isdefined(MadNLP, :HSL)

function _solver_defaults(sym::Symbol)
    ext = _ext_defaults(Val(sym))
    ext === nothing || return ext
    if sym === :ma97 && _builtin_hsl()
        return Dict{Symbol,Any}(
            :ma97_order => MadNLP.METIS,
            :ma97_scaling => MadNLP.MC64,
            :ma97_u => 1e-8,
            :ma97_umax => 1e-4,
            :ma97_num_threads => Threads.nthreads(),
        )
    end
    nothing
end

"""
    hsl_functional() -> Bool

`false` unless HSL is available (built into MadNLP >= 0.12, or via `MadNLPHSL` on
MadNLP <= 0.11) AND the linked `HSL_jll` is a licensed build.
The registry's stub does not always error: its `ma57` returns a wrong answer.
"""
hsl_functional() = _builtin_hsl() ? MadNLP.HSL.LIBHSL_isfunctional() : _ext_hsl_functional(Val(:madnlphsl))
_default_sparse_solver() = hsl_functional() ? :ma97 : :mumps

function _ls(sym::Symbol)
    sym === :mumps && return MadNLP.MumpsSolver
    sym === :umfpack && return MadNLP.UmfpackSolver
    sym === :ldl && return MadNLP.LDLSolver
    sym === :cholmod && return MadNLP.CHOLMODSolver
    sym === :lapack && return MadNLP.LapackCPUSolver
    sym === :sweeps && return SweepSolver
    sym === :blocktridiag && return BlockTridiagSolver
    sym === :cudss && return (isdefined(MadNLP, :CUDSSSolver) ? MadNLP.CUDSSSolver : _gpu_ls(:CUDSSSolver))
    sym === :accelerate && isdefined(MadNLP, :AccelerateSolver) && return MadNLP.AccelerateSolver
    sym === :sds && isdefined(MadNLP, :SDSSolver) && return MadNLP.SDSSolver
    if _builtin_hsl()
        sym === :ma27 && return MadNLP.Ma27Solver
        sym === :ma57 && return MadNLP.Ma57Solver
        sym === :ma77 && return MadNLP.Ma77Solver
        sym === :ma86 && return MadNLP.Ma86Solver
        sym === :ma97 && return MadNLP.Ma97Solver
    end
    t = _ext_ls(Val(sym))
    t === nothing || return t
    error("unknown linear_solver :$sym" *
          (sym in (:ma27, :ma57, :ma77, :ma86, :ma97) ?
           "  -- HSL symbols need `using MadNLPHSL` (MadNLP <= 0.11) and a LICENSED HSL_jll" :
           sym === :accelerate ? "  -- :accelerate requires MadNLP >= 0.12 and `using AppleAccelerate`" :
           sym === :sds ? "  -- :sds requires MadNLP >= 0.12 and `import SparseDirectSolver`" : ""))
end

"Look a GPU linear solver up in a loaded MadNLPGPU, by name, without depending on it."
function _gpu_ls(name::Symbol)
    m = nothing
    for (pkg, mod) in Base.loaded_modules
        pkg.name == "MadNLPGPU" && (m = mod; break)
    end
    m === nothing && isdefined(Main, :MadNLPGPU) && (m = getfield(Main, :MadNLPGPU))
    m === nothing && error(
        "linear_solver :$(lowercase(string(name))) needs MadNLPGPU loaded.  " *
        "Add CUDA and MadNLPGPU to the project and `using MadNLPGPU` before " *
        "calling build_solver.")
    isdefined(m, name) || error("MadNLPGPU has no $name in this version")
    # MadNLPGPU declares its CUDA solvers as `nothing` until its CUDA extension
    # (CUDA, CUDSS, cuBLAS, cuSOLVER, cuSPARSE) has loaded.
    ls = getfield(m, name)
    ls === nothing && error(
        "MadNLPGPU.$name is not defined until its CUDA extension loads: " *
        "`using CUDA` (which brings CUDSS and the cu* libraries) before building the solver.")
    ls
end

_unwrap_ls(s) = isdefined(MadNLP, :LinearSolverBarrier) && s isa MadNLP.LinearSolverBarrier ? s.wrapped : s

function _solver_precision!(opts, ::Type{T}, d::ProblemData, stages) where T
    # RelaxBound pins can produce bound multipliers of order μ / brf.
    # Large multipliers can also mask stationarity errors on state and
    # native chance rows, even without an explicit pin.
    pinned(lo, hi) = any(i -> lo[i] == hi[i], eachindex(lo, hi))
    brf = opts[:bound_relax_factor]
    if opts[:fixed_variable_treatment] === MadNLP.RelaxBound && brf > 0 &&
       (!isempty(stages.rows) || pinned(d.x0_lb, d.x0_ub) || pinned(d.xf_lb, d.xf_ub) ||
        pinned(d.x_lb, d.x_ub) || pinned(d.u_lb, d.u_ub))
        get!(opts, :s_max, inv(brf))
    end
    if T !== Float64
        # MadNLP <= 0.11 does not auto-convert Float64 option values to T in MadNLPOptions{T}.
        for (k, v) in opts
            v isa AbstractFloat && hasfield(MadNLP.MadNLPOptions{T}, k) &&
                fieldtype(MadNLP.MadNLPOptions{T}, k) === T && (opts[k] = T(v))
        end
    end
    opts
end
