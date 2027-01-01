# Assemble the full KKT model and configure its linear solver, scaling,
# gain initialization and restoration in MadNLP.

function _build_full_solver(prob, e; guess, linear_solver, max_iter=DEFAULT_MAX_ITER, tol, print_level,
        nlp_scaling, autoscale, warm_start, mu_init, x_guess, u_guess, tf_guess,
        P_guess, S_guess, Σ_guess, L_guess,
        structural_restoration, structural_order, gain_start, sweep_dual_init, _chance, _state_constraints, kwargs...)
    T = _eltype(e)
    tol = tol === nothing ? (T === Float32 ? 1e-4 : 1e-6) : float(tol)
    condensed_preset = isdefined(MadNLP, :CondensedPreset) &&
        get(kwargs, :preset, nothing) === MadNLP.CondensedPreset
    kkt_sys = get(kwargs, :kkt_system,
        condensed_preset ? MadNLP.SparseCondensedKKTSystem : MadNLP.SparseKKTSystem)
    fvt = get(kwargs, :fixed_variable_treatment, MadNLP.RelaxBound)
    eqt = get(kwargs, :equality_treatment, MadNLP.EnforceEquality)
    standard_layout = kkt_sys === MadNLP.SparseKKTSystem &&
                      fvt === MadNLP.RelaxBound && eqt === MadNLP.EnforceEquality
    cpu = e.model_backend === nothing || e.model_backend === KA.CPU()
    if !cpu && (linear_solver === :sweeps || linear_solver === SweepSolver)
        throw(ArgumentError("linear_solver=:sweeps requires a CPU backend. " *
            "Omit backend for sweeps or use linear_solver=:auto on the GPU."))
    end
    if _free_initial(prob.data)
        structural_restoration = false
    end
    auto_sweeps = T === Float64 && linear_solver === :auto && e.hasP && cpu && standard_layout && !nlp_scaling
    if linear_solver === :auto
        linear_solver = auto_sweeps ? :sweeps : _is_metal(e.model_backend) ? :sds :
            nameof(typeof(e.model_backend)) === :CUDABackend ? :cudss : :mumps
    end
    # Keep explicit solver configurations and manually scaled engines unchanged.
    if autoscale === :auto
        autoscale = (auto_sweeps || (!isnothing(_chance) && linear_solver === :sweeps)) &&
                    all(isone, scales_P(e)) && all(isone, scales_S(e))
    end
    isnothing(tf_guess) && hasproperty(guess,:tf) && (tf_guess = guess.tf)
    tf = _initial_time(prob.data, tf_guess)
    # Zero gains and Σ = 0 give the gains no curvature (R ⊗ Σ): start instead from
    # the moments and Riccati gains completed along the guessed (or interior) controls.
    if _covariance(prob) && guess === nothing && warm_start !== false &&
       all(isnothing, (P_guess, Σ_guess, L_guess))
        d = prob.data
        u0 = u_guess === nothing ? _interior.(d.u_lb, d.u_ub) : u_guess
        guess = x_guess === nothing ? complete_guess(prob, u0; tf) : complete_guess(prob, x_guess, u0; tf)
    end
    # Explicit `x_guess=` and friends win over `guess=`.
    gk = guess === nothing ? NamedTuple() : _guess_from(e, guess; tf_guess=tf)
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
        gk = _guess_from(e, complete_guess(prob, something(x_guess, gk.x_guess), u0; tf))
    end
    xg = x_guess === nothing ? get(gk, :x_guess, nothing) : x_guess
    ug = u_guess === nothing ? get(gk, :u_guess, nothing) : u_guess
    pg = P_guess === nothing ? get(gk, :P_guess, nothing) : P_guess
    sg = S_guess === nothing ? get(gk, :S_guess, nothing) : S_guess
    Σg = Σ_guess === nothing ? get(gk, :Σ_guess, nothing) : Σ_guess
    gain = L_guess === nothing ? get(gk, :L_guess, nothing) : L_guess
    # The scale is a change of variables, so it comes before the model; a guess
    # widens it (see `_envelope_diag`).
    if autoscale ∉ (false, :none, :off, nothing)
        autoscale!(e; target=autoscale, P_guess=pg, S_guess=sg, Σ_guess=Σg, x_guess=xg, u_guess=ug)
    end
    # gain_start = :recursion replaces the gains anyway: a start outside the closed-loop
    # domain (an unconverged solution's gains) is built with its gains shrunk instead,
    # the recursion's own ladder (_START_SCALES), rather than refused
    model = nothing
    stages = nothing
    scales = gmode === :recursion && gain !== nothing ? _START_SCALES : (1.0,)
    for (i, a) in enumerate(scales)
        try
            stages = StateStages()
            model = Base.invokelatest(build_model, e; _chance, _state_constraints, _stages=stages, x_guess=xg, u_guess=ug, tf_guess=tf,
                P_guess=pg, S_guess=sg, Σ_guess=Σg,
                L_guess=gain === nothing ? nothing : a .* gain)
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
    if gmode === :recursion && e.hasP && model.meta.x0 isa Vector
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
        w1, rs = Base.invokelatest(_gain_recursion, e, v1; gm=gm1)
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
            "gain_start = :recursion currently requires CPU storage " *
            "(got $(typeof(model.meta.x0))); use gain_start = :guess."))
        @warn("gain_start = :recursion skipped for $(typeof(model.meta.x0)) " *
              "(requires CPU storage); starting from the guess as it is")
    elseif _noise1(prob) && e.hasP && model.meta.x0 isa Vector
        gm1 = Base.invokelatest(_gain_map, e)
        w1 = Base.invokelatest(_sigma_newton!, gm1, e, Vector{Float64}(model.meta.x0))
        w1 === nothing ? @warn("noise_order = 1: the start's moments could not be " *
              "solved from their rows; starting from the guess as it is") :
        copyto!(model.meta.x0, w1)
    elseif _noise1(prob) && e.hasP
        @warn("noise_order = 1 moment initialization skipped for $(typeof(model.meta.x0)) " *
              "(requires CPU storage); starting from the guess as it is")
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
        # With no moment variables, solve the deterministic KKT directly.
        # Alternate KKT layouts need a sparse solver.
        if !e.hasP
            lsym = standard_layout ? :blocktridiag : _default_sparse_solver()
            ls = _ls(lsym)
        end
    end
    if ls === BlockTridiagSolver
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
    if isnothing(_state_constraints) && lsym === :ma97 && structural_order && !haskey(kwargs, :ma97_order) &&
       !haskey(kwargs, :kkt_ordering) &&
       (_has_kkt_ordering() && hsl_functional() || _structural_ma97_available())
        pairing = _try_kkt_pairing(e)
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
    if !isnothing(_state_constraints)
        # RelaxBound pins can generate multipliers of order μ / brf. Scaling
        # by those multipliers can declare convergence with the initial barrier
        # still active, leaving even unrelated state inequalities far from optimal.
        opts[:s_max] = inv(brf)
    end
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
    if ls === BlockTridiagSolver || ls === SweepSolver
        opts[:sweep_layout] = sweep_layout(e, stages)
    end
    if ls === SweepSolver
        native_chance = !isnothing(_chance) && _chance.native
        if native_chance && !isnothing(_chance.region)
            # A bounded target integrates over the projected covariance.
            # Dampen its step too when inertia correction is needed, and
            # keep shifts of the inner preconditioner local to that solve.
            opts[:sweep_reduced_regularization] = false
            opts[:sweep_mreg] = true
        end
        # Native chance multipliers enter moment stationarity. Initialize
        # them jointly, as for coupled first-order noise. Explicit dual
        # initialization and least-squares limits still take precedence.
        if sweep_dual_init === :adjoint ||
           (sweep_dual_init === :auto && !native_chance && !_noise1(prob) &&
            !haskey(kwargs, :constr_mult_init_max))
            opts[:dual_initialization_method] = _SweepAdjoint
        end
        # the fallback's pivot order comes from this pairing (kktorder.jl); without
        # one (an unexpected layout) the fallback orders the KKT itself
        isempty(stages.rows) && (opts[:sweep_pairing] = _try_kkt_pairing(e, opts[:sweep_layout]))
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
    # Device iterations use MadNLP's native restoration. The optional
    # problem-specific restoration needs a host trajectory and dense LAPACK.
    if isnothing(_state_constraints) && something(structural_restoration,cpu || isnothing(e.backend)) && e.hasP && (isnothing(_chance) || !_chance.native)
        opts[:intermediate_callback] = _Restorer(e,
            get(opts, :intermediate_callback, MadNLP.NoUserCallback()), gm1, gain_stats)
    end
    _solver_precision!(opts,T)
    ips = Base.invokelatest(MadNLP.MadNLPSolver, model; opts...)
    # A parameter change alters no dimension, sparsity or bound: `resolve!`
    # reuses this model and solver.
    e.cache[] = (model=model, solver=ips, last=nothing, structure=_structure_snapshot(e.prob.data))
    isnothing(_state_constraints) || (e.cache[] = merge(e.cache[], (;state_constraints=true)))
    isnothing(_chance) || (e.cache[] = merge(e.cache[], (;chance=_chance)))
    ips
end
