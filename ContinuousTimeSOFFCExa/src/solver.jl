# =============================================================================
# solver.jl --- MadNLP: linear-solver selection, MUMPS settings, build_solver
# =============================================================================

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

"""
    build_solver(prob; method=:full_kkt, kwargs...) -> MadNLPSolver

`build_model` plus the solver options, returning a `MadNLPSolver` ready for
`MadNLP.solve!`.  Full KKT applies `autoscale` before the model is built.  Takes
everything `solve` takes; unrecognised keywords are forwarded to MadNLP.

For `method=:reduced_kkt`, the solver defaults to 400 iterations.
See [`solve`](@ref) for the Hessian choices and defaults.
The options below describe the default full KKT system.

`linear_solver = :auto` selects `:sweeps` with automatic moment scaling for
Float64 CPU models with P, the standard sparse KKT layout and `nlp_scaling=false`.
Explicit `:sweeps` on a deterministic model selects `:blocktridiag` on the
standard Float64 layout and a sparse direct solver otherwise.

`sweep_dual_init = :auto` tries a moment adjoint for cold starts with
`:sweeps` at noise order zero unless `constr_mult_init_max` is supplied.
Coupled first-order noise defaults to MadNLP's initialisation. Select `:madnlp` for
MadNLP's own rule or `:adjoint` to try the adjoint even with an explicit
least-squares limit. See `sweep_stats(engine).dual_init`.

`structural_restoration = true` (the default, with `P`): when MadNLP's line search
fails, the point is first projected onto the flow rows (P, S re-solved; then x rolled
out too) and kept if it passes MadNLP's own test for leaving restoration; MadNLP's
elastic restoration runs otherwise (restoration.jl, `restoration_stats`).

`structural_order = true`: `linear_solver = :ma97` analyses the KKT with the
structural pivot order of kktorder.jl (`StructuralMa97`) instead of MA97's METIS,
unless `ma97_order` is passed; `false` restores MA97's own.

`noise_order = 1` problems (first-order multiplicative noise): the start's P, Σ and W
are solved from their own rows along the guess.  MadNLP's default push off the bounds
(1e-2) moves controls that sit at a bound and breaks those rows again; from a solution,
`warm_start = true` keeps the start.  `linear_solver = :sweeps` takes the
P <- Σ coupling of each stage by Woodbury, and a lifted W (H depending on x: W's rows
read P + Σ) as a third part of the stage by a Schur complement (sweeps_coupled.jl);
the structural restoration re-solves P, Σ and W together by Newton on their own rows
(x, u and the gains kept).

`gain_start` (`formulation = :covariance`): where the start's gains come from.
`:recursion` keeps the guess's mean (x, u) and replaces its gains by the best gains for
that mean: forward moments, backward multipliers of the moment rows, and every gain set
from its own stationarity, repeated to convergence (policy iteration on the moments,
gainstart.jl).  Under noise 1 these are smaller than the Riccati gains of the noise
along the mean, which can have no valid moments at all when the noise is large.  It runs
at the point MadNLP will start from: MadNLP's push off the bounds is applied first (same
rule and amounts), so the moments and gains are exact where the iterations begin.  A
guess without gains (a deterministic or SOOC `Solution`) is first completed along its
mean (`complete_guess`).  `:guess` keeps the guess's gains.  `:auto` (the default) is
`:recursion` under `noise_order = 1` unless the gains are given (`L_guess`, or a
noise-1 `:covariance` `Solution` as the guess), and `:guess` otherwise.
`restoration_stats(engine).gain_start` reports the passes.
"""
function build_solver(prob::AbstractOptimalControlProblem; method::Symbol=:full_kkt, gain_policy=nothing, linear_solver=:auto,
    backend=nothing, eval_on::Symbol=:auto, codegen::Symbol=:auto,
    eltype::Union{Nothing,Type{<:AbstractFloat}}=nothing,
    code=nothing, engine=nothing, max_iter=(method === :reduced_kkt ? 400 : 200), tol=nothing,
    print_level=MadNLP.ERROR, nlp_scaling::Bool=false, autoscale=:auto,
    scale_P::Union{Nothing,Bool}=nothing, scale_S::Union{Nothing,Bool}=nothing,
    guess=nothing, verbose::Bool=false,
    warm_start::Union{Nothing,Bool}=nothing, mu_init=nothing,
    use_cache::Bool=true, cache_dir::String=DEFAULT_CACHE_DIR,
    structural_restoration::Bool=true, structural_order::Bool=true, gain_start::Symbol=:auto,
    sweep_dual_init::Symbol=:auto, _chance=nothing,
    x_guess=nothing, u_guess=nothing, tf_guess=nothing, P_guess=nothing, S_guess=nothing,
    Σ_guess=nothing, L_guess=nothing, L_lb=nothing, L_ub=nothing, kwargs...)
    if method === :reduced_kkt
        e = _reduced_engine(prob;gain_policy,engine,code,verbose,backend,eval_on,codegen,eltype,use_cache,cache_dir)
        return _build_reduced_solver(e;guess,linear_solver,max_iter,tol,print_level,nlp_scaling,
            autoscale,warm_start,mu_init,use_cache,cache_dir,x_guess,u_guess,tf_guess,L_guess,L_lb,L_ub,
            P_guess,S_guess,Σ_guess,kwargs...)
    end
    isnothing(gain_policy) || throw(ArgumentError("gain_policy requires method=:reduced_kkt"))
    method === :full_kkt || throw(ArgumentError("method must be :full_kkt or :reduced_kkt"))
    engine isa ReducedEngine && throw(ArgumentError("a reduced engine needs method=:reduced_kkt"))
    sweep_dual_init in (:auto, :adjoint, :madnlp) ||
        throw(ArgumentError("sweep_dual_init must be :auto, :adjoint or :madnlp"))
    if engine === nothing
        e = Engine(prob; code=code, verbose=verbose, backend=backend, eval_on=eval_on,
            codegen=codegen, eltype=eltype, use_cache=use_cache, cache_dir=cache_dir)
    else
        eltype === nothing || eltype === _eltype(engine) || throw(ArgumentError(
            "supplied engine has eltype $(_eltype(engine)), but eltype = $eltype was requested. " *
            "Build a new Engine(prob; eltype = $eltype) or omit `eltype`."))
        # `prob` is what gets solved: its x0, P0 and parameter values go into the engine
        _check_engine_problem(prob, engine)
        e = _sync_engine!(engine, prob)
    end
    T = _eltype(e)
    tol = tol === nothing ? (T === Float32 ? 1e-4 : 1e-6) : float(tol)
    condensed_preset = isdefined(MadNLP, :CondensedPreset) &&
        get(kwargs, :preset, nothing) === MadNLP.CondensedPreset
    kkt_sys = get(kwargs, :kkt_system,
        condensed_preset ? MadNLP.SparseCondensedKKTSystem : MadNLP.SparseKKTSystem)
    fvt = get(kwargs, :fixed_variable_treatment, MadNLP.RelaxBound)
    eqt = get(kwargs, :equality_treatment, MadNLP.EnforceEquality)
    standard_layout = T === Float64 && kkt_sys === MadNLP.SparseKKTSystem &&
                      fvt === MadNLP.RelaxBound && eqt === MadNLP.EnforceEquality
    cpu = e.model_backend === nothing || e.model_backend === KA.CPU()
    auto_sweeps = linear_solver === :auto && e.hasP && cpu && standard_layout && !nlp_scaling
    if linear_solver === :auto
        linear_solver = auto_sweeps ? :sweeps : (_is_metal(e.model_backend) ? :sds : :mumps)
    end
    # Keep explicit solver configurations and manually scaled engines unchanged.
    if autoscale === :auto
        autoscale = (auto_sweeps || (!isnothing(_chance) && linear_solver === :sweeps)) && isnothing(scale_P) && isnothing(scale_S) &&
                    all(isone, scales_P(e)) && all(isone, scales_S(e))
    end
    isnothing(tf_guess) && hasproperty(guess,:tf) && (tf_guess = guess.tf)
    # Zero gains and Σ = 0 give the gains no curvature (R ⊗ Σ): start instead from
    # the moments and Riccati gains completed along the guessed (or interior) controls.
    if _covariance(prob) && guess === nothing && warm_start !== false &&
       all(isnothing, (P_guess, Σ_guess, L_guess))
        d = prob.data
        u0 = u_guess === nothing ? _interior.(d.u_lb, d.u_ub) : u_guess
        guess = x_guess === nothing ? complete_guess(prob, u0) : complete_guess(prob, x_guess, u0)
    end
    # Explicit `x_guess=` and friends win over `guess=`.
    gk = guess === nothing ? NamedTuple() : _guess_from(e, guess)
    # gain_start = :recursion from a guess without gains (a deterministic or SOOC
    # solution: no Σ, no L, and a SOOC P is the open-loop state covariance, not the
    # filter error's): completed along its mean first, since the recursion's first
    # forward pass needs moments to start from (from zero moments the noise-1 moment
    # Newton fails)
    gmode = _gain_start_mode(gain_start, prob, guess, L_guess)
    if gmode === :recursion && warm_start !== false && haskey(gk, :x_guess) &&
       !haskey(gk, :L_guess) && all(isnothing, (Σ_guess, L_guess))
        d = prob.data
        u0 = something(u_guess, get(gk, :u_guess, nothing), _interior.(d.u_lb, d.u_ub))
        gk = _guess_from(e, complete_guess(prob, something(x_guess, gk.x_guess), u0))
    end
    xg = x_guess === nothing ? get(gk, :x_guess, nothing) : x_guess
    ug = u_guess === nothing ? get(gk, :u_guess, nothing) : u_guess
    pg = P_guess === nothing ? get(gk, :P_guess, nothing) : P_guess
    sg = S_guess === nothing ? get(gk, :S_guess, nothing) : S_guess
    Σg = Σ_guess === nothing ? get(gk, :Σ_guess, nothing) : Σ_guess
    gain = L_guess === nothing ? get(gk, :L_guess, nothing) : L_guess
    # The scale is a change of variables, so it comes before the model; a guess
    # widens it (see `_envelope_diag`).
    if autoscale ∉ (false, :none, :off, nothing) || scale_P !== nothing || scale_S !== nothing
        autoscale!(e; target=autoscale, scale_P=scale_P, scale_S=scale_S,
            P_guess=pg, S_guess=sg, Σ_guess=Σg, x_guess=xg, u_guess=ug)
    end
    # gain_start = :recursion replaces the gains anyway: a start outside the closed-loop
    # domain (an unconverged solution's gains) is built with its gains shrunk instead,
    # the recursion's own ladder (_START_SCALES), rather than refused
    model = nothing
    scales = gmode === :recursion && gain !== nothing ? _START_SCALES : (1.0,)
    for (i, a) in enumerate(scales)
        try
            model = Base.invokelatest(build_model, e; _chance, x_guess=xg, u_guess=ug, tf_guess,
                P_guess=pg, S_guess=sg, Σ_guess=Σg,
                L_guess=gain === nothing ? nothing : a .* gain, L_lb=L_lb, L_ub=L_ub)
            break
        catch err
            (i < length(scales) && err isa ArgumentError &&
             occursin("closed-loop domain", err.msg)) || rethrow()
        end
    end
    # noise_order = 1: the start's P, Σ (and W) solved from their own rows along the
    # guess, which `complete_guess` filled from the noise along the mean
    gm1 = nothing
    gain_stats = nothing
    if gmode === :recursion && e.hasP && model.meta.x0 isa Vector{Float64}
        # the guess's gains replaced by the best gains for its mean (gainstart.jl), at
        # the point MadNLP will actually start from: its push off the bounds applied first
        # (the same rule and amounts, so that MadNLP's own push is then a no-op), the
        # moments and gains made exact there
        # (invokelatest: with codegen = :eval the generated functions can be newer than
        # this call's world, when the engine was built in the same top-level block)
        gm1 = Base.invokelatest(_gain_map, e)
        lv, uv = Vector{Float64}(model.meta.lvar), Vector{Float64}(model.meta.uvar)
        bp = float(get(kwargs, :bound_push, warm_start === true ? 1e-8 : 1e-2))
        bf = float(get(kwargs, :bound_fac, warm_start === true ? 1e-8 : 1e-2))
        v1 = _madnlp_push!(Vector{Float64}(model.meta.x0), lv, uv, bp, bf)
        w1, rs = Base.invokelatest(_gain_recursion, e, v1; gm=gm1, lb=lv, ub=uv)
        gain_stats = rs
        if w1 === nothing
            @warn("gain_start = :recursion: neither the guess's gains nor L = 0 have " *
                  "valid moments along the guess; starting from the guess as it is")
        else
            copyto!(model.meta.x0, w1)
            rs.converged || @debug("gain_start = :recursion stopped ($(rs.why)) after " *
                                   "$(rs.passes) passes, change $(rs.change)")
        end
        _noise1(prob) || (gm1 = nothing)
    elseif gmode === :recursion && e.hasP
        gain_start === :recursion && throw(ArgumentError(
            "gain_start = :recursion currently requires Float64 on CPU " *
            "(got $(typeof(model.meta.x0))); use gain_start = :guess or eltype = Float64."))
        @warn("gain_start = :recursion skipped for $(typeof(model.meta.x0)) " *
              "(requires Vector{Float64}); starting from the guess as it is")
    elseif _noise1(prob) && e.hasP && model.meta.x0 isa Vector{Float64}
        gm1 = Base.invokelatest(_gain_map, e)
        w1 = Base.invokelatest(_sigma_newton!, gm1, e, copy(model.meta.x0))
        w1 === nothing ? @warn("noise_order = 1: the start's moments could not be " *
              "solved from their rows; starting from the guess as it is") :
        copyto!(model.meta.x0, w1)
    elseif _noise1(prob) && e.hasP
        @warn("noise_order = 1 moment initialization skipped for $(typeof(model.meta.x0)) " *
              "(requires Vector{Float64}); starting from the guess as it is")
    end
    ls = linear_solver isa Symbol ? _ls(linear_solver) : linear_solver
    lsym = linear_solver isa Symbol ? linear_solver : nothing
    if ls === SweepSolver && e.hasP && !_congruent_scales(e)
        auto_sweeps || throw(ArgumentError(
            "linear_solver=:sweeps requires scales of the form pack_vech(d*d'). Use :mumps for arbitrary positive factors."))
        lsym, ls = :mumps, _ls(:mumps)
    end
    if ls === SweepSolver
        if nlp_scaling
            @warn("linear_solver = :sweeps needs nlp_scaling = false: " *
                  "MadNLP's row scaling would break the Lyapunov form of the P/S blocks; " *
                  "overriding to nlp_scaling = false")
            nlp_scaling = false
        end
        # :sweeps is a CPU solver by design: its sweeps are sequential in time (stage b
        # needs stage b - 1), each stage is a few small dense operations (nx x nx Schur
        # forms and Lyapunov solves). A GPU would run one tiny kernel per stage, in sequence.
        cpu || throw(ArgumentError(
            "linear_solver = :sweeps is a CPU solver by design (sequential sweeps in time " *
            "over small dense stage blocks), but this model and " *
            "MadNLP live on $(e.model_backend).  On a GPU use linear_solver = :cudss; " *
            "for :sweeps, solve on the CPU (no `backend`)."))
        # With no moment variables, solve the deterministic KKT directly.
        # Alternate KKT layouts need a sparse solver.
        if !e.hasP
            lsym = standard_layout ? :blocktridiag : _default_sparse_solver()
            ls = _ls(lsym)
        end
    end
    if ls === BlockTridiagSolver
        _eltype(e) === Float64 || throw(ArgumentError(
            "linear_solver = :blocktridiag only supports Float64 (got $(_eltype(e))); " *
            "use :mumps or an HSL solver instead."))
        kkt_sys === MadNLP.SparseKKTSystem || throw(ArgumentError(
            "linear_solver = :blocktridiag requires the default SparseKKTSystem " *
            "(got kkt_system = $kkt_sys); use :mumps or an HSL solver instead."))
        fvt === MadNLP.RelaxBound || throw(ArgumentError(
            "linear_solver = :blocktridiag requires fixed_variable_treatment = MadNLP.RelaxBound " *
            "(got $fvt); use :mumps or an HSL solver instead."))
        eqt === MadNLP.EnforceEquality || throw(ArgumentError(
            "linear_solver = :blocktridiag requires equality_treatment = MadNLP.EnforceEquality " *
            "(got $eqt); use :mumps or an HSL solver instead."))
    end
    # MA97 on the full KKT: the structural pivot order, unless the caller chose an
    # ordering (kktorder.jl; MA97's own METIS analysis is slow on these KKTs)
    pairing = nothing
    use_kkt_ordering = false
    if lsym === :ma97 && structural_order && !haskey(kwargs, :ma97_order) &&
       !haskey(kwargs, :kkt_ordering) &&
       (_has_kkt_ordering() && hsl_functional() || _structural_ma97_available())
        pairing = try
            _kkt_pairing(e, sweep_layout(e))
        catch err
            err isa InterruptException && rethrow()
            @debug "no structural pairing: $(sprint(showerror, err))"
            nothing
        end
        if pairing !== nothing
            if _has_kkt_ordering() && _builtin_hsl()
                use_kkt_ordering = true
            elseif _structural_ma97_available()
                ls = StructuralMa97
            end
        end
    end
    # `RelaxBound` rather than MadNLP's `MakeParameter`: the latter deletes fixed
    # variables (an `xf` pin), which makes `resolve!` impossible.  The tight
    # `bound_relax_factor` keeps pins exact to ~1e-18 in Float64 (scaled in Float32).
    brf = T === Float64 ? 1e-12 : Float64(max(T(tol), 10 * eps(T)))
    # MadNLP hardcodes `acceptable_tol = 1e-6`, which is tighter than Float32's default
    # `tol = 1e-4` and prevents `SOLVED_TO_ACCEPTABLE_LEVEL` at the Float32 ULP floor.
    acc_tol = tol > 1e-6 ? 10 * tol : 1e-6
    opts = Dict{Symbol,Any}(:max_iter => max_iter, :tol => tol,
        :acceptable_tol => acc_tol,
        :print_level => print_level, :nlp_scaling => nlp_scaling, :linear_solver => ls,
        :fixed_variable_treatment => MadNLP.RelaxBound, :bound_relax_factor => brf)
    if ls === MadNLP.MumpsSolver
        merge!(opts, _MUMPS_DEFAULTS)
        if kkt_sys === MadNLP.SparseCondensedKKTSystem
            # MadNLP constructs the condensed matrix's sparsity before filling its values.
            # Disable value-based matching during MUMPS analysis of that pattern.
            opts[:mumps_permuting_scaling] = 0
        end
    end
    ls === StructuralMa97 && (opts[:ma97_pairing] = pairing)
    use_kkt_ordering && (opts[:kkt_ordering] = StructuralOrdering(pairing))
    ls === BlockTridiagSolver && (opts[:sweep_layout] = sweep_layout(e))
    if ls === SweepSolver
        opts[:sweep_layout] = sweep_layout(e)
        # With coupled first-order noise, even a small adjoint residual can
        # lead the next step outside the feasible covariance domain.
        # An explicit least-squares limit requests MadNLP's initialization.
        # Explicit dual_initialization_method and dual_initialized still win.
        if sweep_dual_init === :adjoint ||
           (sweep_dual_init === :auto && !_noise1(prob) && !haskey(kwargs, :constr_mult_init_max))
            opts[:dual_initialization_method] = _SweepAdjoint
        end
        # the fallback's pivot order comes from this pairing (kktorder.jl); without
        # one (an unexpected layout) the fallback orders the KKT itself
        opts[:sweep_pairing] = try
            _kkt_pairing(e, opts[:sweep_layout])
        catch err
            err isa InterruptException && rethrow()
            @debug "no structural pairing: $(sprint(showerror, err))"
            nothing
        end
        # Leave margin for MadNLP's refinement check on the full KKT system.
        rtol_cap = T === Float64 ? _SWEEP_RTOL : 1e-5
        opts[:sweep_rtol] = min(float(get(kwargs, :richardson_tol, tol^(5 / 4))), rtol_cap)
        T === Float64 || haskey(kwargs, :sweep_tol) || (opts[:sweep_tol] = 1e-4)
        # MadNLP's inertia-free (and inertia-ignoring) regularisation adds a dual
        # delta_c with every delta_w.  That sends :sweeps to its direct fallback at every
        # such factorisation (no null space, so no projected CG).  This Jacobian
        # has full row rank by construction (J_zz invertible, identity in x_{t+1}), so
        # delta_c is not needed: off unless set explicitly.
        icm = get(kwargs, :inertia_correction_method, nothing)
        icm isa Type && (icm <: MadNLP.InertiaFree || icm <: MadNLP.InertiaIgnore) &&
            !haskey(kwargs, :jacobian_regularization_value) &&
            (opts[:jacobian_regularization_value] = 0.0)
    end
    if lsym !== nothing
        ext = _solver_defaults(lsym)
        ext === nothing || merge!(opts, ext)
    end
    merge!(opts, _warm_opts(warm_start, mu_init, tol))
    merge!(opts, Dict{Symbol,Any}(kwargs))          # explicit keywords win
    # MadNLP's restoration first tries the flows re-solved (restoration.jl); a user's
    # intermediate_callback is kept inside
    if structural_restoration && e.hasP && (isnothing(_chance) || !_chance.native)
        opts[:intermediate_callback] = _Restorer(e,
            get(opts, :intermediate_callback, MadNLP.NoUserCallback()), gm1, gain_stats)
    end
    if T !== Float64
        # MadNLP <= 0.11 does not auto-convert Float64 option values to T in MadNLPOptions{T}.
        for (k, v) in opts
            v isa AbstractFloat && hasfield(MadNLP.MadNLPOptions{T}, k) &&
                fieldtype(MadNLP.MadNLPOptions{T}, k) === T && (opts[k] = T(v))
        end
    end
    ips = Base.invokelatest(MadNLP.MadNLPSolver, model; opts...)
    # A parameter change alters no dimension, sparsity or bound: `resolve!`
    # reuses this model and solver.
    e.cache[] = (model=model, solver=ips, last=nothing)
    isnothing(_chance) || (e.cache[] = merge(e.cache[], (;chance=_chance)))
    ips
end
