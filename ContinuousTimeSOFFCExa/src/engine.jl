# =============================================================================
# engine.jl --- the layout: node blocks, tail, clock, sparsity counts, boundary data
# =============================================================================
#
# One NODE BLOCK per stage: stage t holds x, P, u and the lifted helpers at node
# t+1, and S_t, the cost-to-go at node t (the S row runs backward).  `x_1`, `P_1`
# and a constant `S_N = Qpsi` are data, not variables.
#
#     v = [ node_1 | ... | node_M | s_N (tail, optional) | tf_0 (clock, optional) ]
#
# Every row is produced by the node kernel, except the constant -1 each
# collocation row carries on its neighbour:
#
#     rx    x+ - dt*xdot+               -x_t
#     rP    vech(P+ - dt*flowP)         -vech(P_t)
#     rS    vech(S  + dt*flowS)         -vech(S_{t+1})   (s_N or the constant at t = M)
#     rtf   tf_t                        -tf_{t-1}        (the clock at t = 1)

struct Engine{T<:AbstractFloat,P<:AbstractOptimalControlProblem,C<:NodeCode,B,VT<:AbstractVector{T},VI,R}
    prob::P
    code::C
    backend::B          # where the oracle runs (`nothing` = Polyester)
    M::Int
    nx::Int
    nu::Int
    npx::Int
    nnode::Int
    nflow::Int
    ndiff::Int
    nrow::Int
    nvar::Int
    ncon::Int
    dtau::T             # the kernel step: physical dt when fixed, 1/(N-1) when free
    hasP::Bool
    hasW::Bool
    nnzj_sch::Int
    nnzj_flow::Int
    nnzj::Int
    nnzh::Int
    otail::Int          # 0 = no tail; else s_N is v[otail+1 : otail+np]
    rtail::Int          # ... and its rows r[rtail+1 : rtail+np]
    oclk::Int           # 0 = fixed horizon; else v[oclk+1] is tf_0
    # `(model, solver, last)` once `build_solver` has run, for `resolve!`.
    cache::Base.RefValue{Any}
    # Boundary data on the oracle's backend, and their CPU shadows.  `p0`/`sT`
    # are stored SCALED, since the rows that read them are.
    x0::VT
    p0::VT
    sT::VT
    # Kernel parameters [ dtau | tau | p... | sP... | sS... ] in a Ref, so values
    # can be overwritten without rebuilding; read by constraints AND objective.
    par::R
    x0c::Vector{T}
    p0c::Vector{T}
    sTc::Vector{T}
    model_backend::Any  # where the ExaModel (and so MadNLP) lives
    # Objective work arrays on the oracle's backend: one stage cost per lane, the
    # Hessian values for `obj_hprod!`, and the stage/terminal Hessian stencils.
    objbuf::VT
    ohbuf::VT
    olr::VI
    olc::VI
    opr::VI
    opc::VI
end

_eltype(::Engine{T}) where {T} = T
_is_metal(backend) = backend !== nothing && nameof(typeof(backend)) === :MetalBackend

function _solver_type(precision,backend)
    T = something(precision,_is_metal(backend) ? Float32 : Float64)
    T in (Float32,Float64) || throw(ArgumentError("eltype must be Float32 or Float64"))
    _is_metal(backend) && T !== Float32 && throw(ArgumentError("Metal requires Float32"))
    T
end

# From KernelAbstractions 0.10, `KA.CPU()` is PoCL: its kernels go through
# GPUCompiler like a device's, so their arguments must be isbits there too.
const _KA_CPU_COMPILES = pkgversion(KA) >= v"0.10"

"Whether `backend` compiles its kernels through GPUCompiler (a device, or PoCL)."
_compiles_kernels(backend) =
    backend !== nothing && (_KA_CPU_COMPILES || backend !== KA.CPU())

_to_backend(::Nothing, v::Vector) = v
function _to_backend(backend, v::Vector{T}) where {T}
    d = KA.allocate(backend, T, length(v))
    copyto!(d, v)
    d
end

Base.show(io::IO, e::Engine{T}) where {T} = print(io,
    "Engine{", T, "}(:", kind_of(e.prob), " N=", e.prob.data.N, " nvar=", e.nvar,
    " ncon=", e.ncon, " node=", e.nnode, " flow=", e.nflow,
    e.otail == 0 ? "" : " S_N=var",
    e.oclk == 0 ? "" : " tf=var",
    " nnzj=", e.nnzj, " nnzh=", e.nnzh,
    " backend=", e.backend === nothing ? "polyester" : string(e.backend),
    e.model_backend === e.backend ? "" : " model=" * string(e.model_backend), ")")

"""
    Engine(prob; method=:full_kkt, backend=nothing, eval_on=:auto, codegen=:auto, code=nothing, ...)

For `method=:reduced_kkt`, a GPU backend handles the sparse linear system.
Deterministic problems can also run the midpoint oracle and MadNLP on the
GPU with `eval_on=:device`. Pass the same method to [`solve`](@ref) when
reusing the engine. The default `:auto` preserves its evaluation mode.

The following options describe the full KKT engine.

The layout: node blocks, the tail, the clock, the sparsity counts, the boundary
data and the kernel parameter vector.  Traces the node code unless handed one.

`backend` decides where the ORACLE runs; `eval_on` whether it follows a device
backend:

  * `:device` (what `:auto` means) -- residual, Jacobian and Hessian run as
    KernelAbstractions kernels on `backend`.
  * `:host` -- the model, MadNLP and the linear solver stay on `backend`, the
    oracle runs on the host; this trades a copy per evaluation for not compiling
    the oracle through GPUCompiler.  See docs/src/backends.md.

A supplied `code` must match the problem's traced maps, dimensions, clock layout
and parameter names in order. The horizon grid, boundary values, boxes and
numerical parameter values may differ.
"""
function Engine(prob::AbstractOptimalControlProblem; method::Symbol=:full_kkt, gain_policy=nothing,
    code::Union{Nothing,NodeCode}=nothing,
    verbose::Bool=false, backend=nothing, eval_on::Symbol=:auto, codegen::Symbol=:auto,
    eltype::Union{Nothing,Type{<:AbstractFloat}}=nothing,
    use_cache::Bool=true, cache_dir::String=DEFAULT_CACHE_DIR)
    method === :reduced_kkt && return _reduced_engine(prob;gain_policy,code,verbose,backend,eval_on,
        codegen,eltype,use_cache,cache_dir)
    isnothing(gain_policy) || throw(ArgumentError("gain_policy requires method=:reduced_kkt"))
    method === :full_kkt || throw(ArgumentError("method must be :full_kkt or :reduced_kkt"))
    d = prob.data
    _check_initial_state_box(d.x0, d.x_lb, d.x_ub)
    M = d.N - 1
    M >= 3 || error("need N >= 4 so the first and last stage are distinct")
    eval_on in (:auto, :device, :host) ||
        error("eval_on must be :auto, :device or :host, got :$eval_on")
    model_backend = backend
    T = _solver_type(eltype,model_backend)
    eval_on === :host && (backend = nothing)
    ondevice = _compiles_kernels(backend)
    # A RuntimeGeneratedFunction is not isbits, so a device forces `:eval`.
    cg = codegen === :auto ? (backend === nothing ? :rgf : :eval) : codegen
    ondevice && cg === :rgf &&
        error("codegen = :rgf emits RuntimeGeneratedFunctions, which are not " *
              "isbits and cannot be passed into a GPU kernel.  Use :eval.")
    model_backend !== nothing && model_backend !== KA.CPU() && !_ka_extension_loaded[] &&
        error("ExaModels' KernelAbstractions extension is not loaded, so the device " *
              "Hessian methods that carry the objective were not defined.")
    cd = code === nothing ?
         build_node_code(prob; verbose=verbose, codegen=cg, eltype=T, use_cache=use_cache,
             cache_dir=cache_dir) : code
    if code !== nothing
        cd_eltype = get(cd.times, :eltype, Float64)
        cd_eltype === T || throw(ArgumentError(
            "the supplied NodeCode was materialized for $cd_eltype, but this Engine has " *
            "eltype = $T. Rebuild it with build_node_code(prob; eltype = $T)."))
    end
    if ondevice
        strat = get(cd.times, :strategy, :rgf)
        strat === :eval || error(
            "the NodeCode passed in was built with codegen = :$strat, whose " *
            "kernels are RuntimeGeneratedFunctions and are not isbits.  Rebuild " *
            "it with build_node_code(prob; codegen = :eval) before using a GPU " *
            "backend.")
    end

    nx, nu, np = d.nx, d.nu, _np(d.nx)
    hasP, hasW = _hasP(prob), _hasW(prob)
    qc = cd.fixed_Qf
    # A NodeCode bakes in the problem's shape; reusing it on another shape reads
    # the wrong slots or integrates the wrong horizon, silently.
    cd.kind === kind_of(prob) ||
        error("NodeCode is for :$(cd.kind) but the problem is :$(kind_of(prob))")
    cd.npar == _npar(d) || error(
        "the NodeCode passed in was traced with $(cd.npar) parameter(s) but this " *
        "problem declares $(_npar(d)).  Rebuild it with build_node_code(prob).")
    ((cd.nx, cd.nu, cd.ntf) == (nx, nu, _free_time(d) ? 1 : 0) &&
     (cd.tail !== nothing) == (hasW && !_covariance(prob) && qc === nothing)) || error(
        "the NodeCode passed in was traced for a different problem: nx = $(cd.nx), " *
        "nu = $(cd.nu), free horizon = $(cd.ntf == 1), S_N a variable = " *
        "$(cd.tail !== nothing); this problem has nx = $nx, nu = $nu, free horizon " *
        "= $(_free_time(d)), S_N a variable = $(hasW && !_covariance(prob) && qc === nothing).  Rebuild " *
        "it with build_node_code(prob).")
    if code !== nothing
        cd.trace_key === nothing && error(
            "the supplied NodeCode has no trace provenance. Rebuild it with build_node_code(prob).")
        isequal(cd.trace_key, compute_trace_key(prob)) || error(
            "the supplied NodeCode was traced for different plant maps, costs, dimensions, " *
            "or parameter names/order. Rebuild it with build_node_code(prob).")
    end
    _check_mass_pd(prob)
    _check_observation(prob, d.x0, 0.0, _pnum(d))

    nrow = cd.nflow
    tl = cd.tail
    # One -1 per collocation row per stage: x and P rows have none at t = 1, S rows
    # none at t = M unless there is a tail, the tf row one at every stage.
    nzs = (M - 1) * (nx + (hasP ? np : 0) + (hasW ? np : 0)) +
          (tl === nothing ? 0 : np) + (cd.ntf > 0 ? M : 0)
    otail = tl === nothing ? 0 : M * cd.nnode
    rtail = tl === nothing ? 0 : M * nrow
    ntv = tl === nothing ? 0 : tl.nv
    ntr = tl === nothing ? 0 : tl.nr
    ntj = tl === nothing ? 0 : length(tl.jrow)
    nth = tl === nothing ? 0 : length(tl.hrow)
    oclk = cd.ntf > 0 ? M * cd.nnode + ntv : 0
    nclk = cd.ntf > 0 ? 1 : 0

    x0c = Vector{T}(d.x0)
    p0c = hasP ? Vector{T}(pack_vech(float.(d.P0))) : T[]
    sTc = if _covariance(prob)
        zeros(T, np)
    elseif hasW
        initial = isnothing(qc) ? _qf_at(prob, d.x0, d.T, d.params, _weight_code(prob, cd.trace_key)) : qc
        Vector{T}(pack_vech(initial))
    else
        T[]
    end
    x0d, p0d, sTd = _to_backend(backend, x0c), _to_backend(backend, p0c),
                    _to_backend(backend, sTc)
    nsc = (hasP ? np : 0) + (hasW ? np : 0)       # the scales, initialised to 1
    par = Ref(SVector{2 + _npar(d) + nsc,T}(
        T(_kernel_step(d)), zero(T), (_npar(d) == 0 ? () : map(T, Tuple(values(d.params))))...,
        ntuple(_ -> one(T), nsc)...))
    ob = cd.obj
    olr, olc, opr, opc = (_to_backend(backend, collect(a))
                          for a in (ob.l_hrow, ob.l_hcol, ob.phi_hrow, ob.phi_hcol))
    onnzh = (M - 1) * length(ob.l_hrow) + length(ob.phi_hrow)
    Engine{T,typeof(prob),typeof(cd),typeof(backend),typeof(x0d),typeof(olr),typeof(par)}(
        prob, cd, backend, M, nx, nu, np, cd.nnode, cd.nflow, cd.nPS, nrow,
        M * cd.nnode + ntv + nclk, M * nrow + ntr, T(_kernel_step(d)), hasP, hasW,
        nzs, length(cd.jrow), nzs + M * length(cd.jrow) + ntj,
        M * length(cd.hrow) + nth, otail, rtail, oclk, Ref{Any}(nothing),
        x0d, p0d, sTd, par, x0c, p0c, sTc, model_backend,
        _to_backend(backend, zeros(T, M)), _to_backend(backend, zeros(T, onnzh)),
        olr, olc, opr, opc)
end

"""
    _check_mass_pd(prob)

Error unless the mass matrix is positive definite at the initial state (it cannot
be checked symbolically; symmetry is checked in the trace).
"""
function _check_mass_pd(prob)
    prob.mass_matrix === nothing && return nothing
    d = prob.data
    M0 = Matrix(float.(_u1(prob, prob.mass_matrix, collect(float.(d.x0)), 0.0, _pnum(d))))
    isposdef(Symmetric(M0)) || error(
        "the mass matrix must be symmetric positive definite, but M(x0) has " *
        "eigenvalues $(eigvals(Symmetric(M0))).")
    nothing
end

function _check_HHt_pd(HH, ny, t, p)
    if size(HH) == (ny, ny) && all(isfinite, HH)
        F = cholesky(Symmetric(HH); check=false)
        # Scale each pivot by its channel variance so quiet sensors remain valid.
        if issuccess(F) && all(i -> abs2(F.U[i,i]) > ny * eps(Float64) * HH[i,i], 1:ny)
            return nothing
        end
    end
    error("Observation noise H*H' must be finite, of size ($ny, $ny), and positive definite to working precision at t=$t, parameters=$p.")
end

function _check_observation(prob, x, t, p)
    _hasW(prob) && prob.H !== nothing || return
    H = Matrix(float.(_u1(prob, prob.H, x, t, p)))
    _check_HHt_pd(H * H', prob.data.ny, t, p)
end

# Check the actual grid and per-stage clocks of a restart or converged solution.
function _check_observation_trajectory(e::Engine, v)
    e.hasW && e.prob.H !== nothing || return
    z = Array(v)
    d, c = e.prob.data, e.code
    p = _npar(d) == 0 ? d.params : params(e)
    for b in 1:e.M
        o = (b - 1) * e.nnode
        tf = c.ntf == 0 ? d.T : z[o+c.otf+1]
        x = z[o+c.ox+1:o+c.ox+e.nx]
        _check_observation(e.prob, x, b * (tf / e.M), _with_tf(d, p, tf))
    end
end

"""
    _at(par, t) -> SVector

The parameter vector as stage `t` sees it: slot 2 set to the time of node `t+1`,
`t*dtau`.  A new SVector on the stack, still isbits.
"""
@inline _at(par::SVector{N,T}, t) where {N,T} = Base.setindex(par, T(t) * par[1], 2)

"""
    params(engine) -> NamedTuple

The declared scalar parameters currently in force, by name.  Empty when the
problem declares none.

See also [`update_params!`](@ref).
"""
function params(e::Engine)
    d = e.prob.data
    _npar(d) == 0 && return NamedTuple()
    NamedTuple{keys(d.params)}(ntuple(i -> e.par[][2+i], _npar(d)))
end

"""
    update_params!(engine; kw...) -> engine

Overwrite declared scalar parameters WITHOUT re-tracing or rebuilding.

    e = Engine(prob)                       # traces once
    update_params!(e; sigma = 2.0)
    sol = resolve!(e)                      # rebuilds nothing at all

The constraint kernels and the objective both read the engine's parameter vector,
so this one write reaches both.

Only `resolve!` solves with these values: `solve(prob; engine = e)` solves `prob`,
and so first copies `prob`'s own parameter values and initial condition into `e`
(the same holds for `update_boundary!`).

See also [`params`](@ref), [`resolve!`](@ref).
"""
update_params!(e::Engine; kw...) = _update_params!(e, e.x0c, kw)

function _update_params!(e::Engine{T}, x0, kw, prob=e.prob) where {T}
    d = e.prob.data
    _npar(d) == 0 && error(
        "this problem declares no parameters; add `params = (...)` to ProblemData " *
        "and write the plant and cost as f(x,u,t,p) / phi(x,t,p).")
    ks = keys(d.params)
    v = e.par[]
    for (k, val) in kw
        i = findfirst(==(k), ks)
        i === nothing && error("unknown parameter :$k; declared: $(ks)")
        v = Base.setindex(v, T(val), 2 + i)
    end
    p = NamedTuple{ks}(ntuple(i -> Float64(v[2+i]), length(ks)))
    _check_observation(prob, Float64.(x0), 0.0, _pnum(d, p))
    e.par[] = v
    e
end

"""
    update_boundary!(engine; x0 = ..., P0 = ...) -> engine

Overwrite the initial condition, with nothing rebuilt: `x0` and `P0` are data
read by the residual, not generated code.  The model's start values are not
touched; see `resolve!`.
"""
update_boundary!(e::Engine; x0=nothing, P0=nothing) = _update_boundary!(e,e.prob,x0,P0)

function _update_boundary!(e::Engine{T}, prob, x0, P0) where {T}
    x = if x0 !== nothing
        v = collect(float.(x0))
        length(v) == e.nx || error("x0 has length $(length(v)), expected $(e.nx)")
        _check_initial_state_box(v, e.prob.data.x_lb, e.prob.data.x_ub)
        _check_observation(prob, v, 0.0, _pnum(prob.data, params(e)))
        Vector{T}(v)
    end
    p = if P0 !== nothing
        e.hasP || error("this problem carries no covariance, so P0 means nothing")
        size(P0) == (e.nx, e.nx) || error("P0 is $(size(P0)), expected $(e.nx) x $(e.nx)")
        Vector{T}(pack_vech(Matrix(float.(P0))) ./ scales_P(e))
    end
    if x !== nothing
        copyto!(e.x0c, x)
        copyto!(e.x0, x)
    end
    if p !== nothing
        copyto!(e.p0c, p)
        copyto!(e.p0, p)
    end
    e
end

"Remember the solution of a solve on `e`'s built model, for a warm `resolve!`."
function _remember!(e::Engine, st)
    ca = e.cache[]
    if st.status in (MadNLP.SOLVE_SUCCEEDED, MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL)
        try
            _check_observation_trajectory(e, st.solution)
        catch
            ca === nothing || (e.cache[] = merge(ca, (last=nothing,)))
            rethrow()
        end
    end
    ca === nothing || (e.cache[] = merge(ca, (last=copy(st.solution),)))
    e
end

"""
    resolve!(engine; warm = true, warm_barrier = true, x0 = nothing, check_psd = true,
             check_weights = true) -> Solution

Solve again with the same ExaModel and MadNLP solver after `update_params!`
or `update_boundary!`. Reduced KKT rechecks automatic moment subdivisions
when the data change and resizes moment storage if needed. A change of
scales requires rebuilding the solver with `solve(prob; engine=e, autoscale=false)`.
`warm = true` restarts at the previous solution; `x0` is a full primal start of
length `nvar` (not the initial state -- that is `update_boundary!`).

MadNLP keeps its multipliers across solves and restarts only its barrier, at
`mu_init`.  With `warm_barrier = true`, a warm restart after a converged solve
(monotone barrier) sets the barrier from the larger of the primal and dual errors
`E` on the new problem, measured by MadNLP in a zero-iteration pass. For automatic
`:sweeps` with `E < mu_init`, complementarity caps this estimate. In all cases
the initial barrier stays within MadNLP's `[mu_min, mu_init]`.

MadNLP's counters are reset first, so every call gets the full `max_iter` and
`sol.iter` (like `sol.time` and `sol.stats.counters`) is the work of this call.

Engines returned by `solve_chance` reject `resolve!`. Repeat the
`solve_chance` call with `guess=result.solution` to restart.
"""
function resolve!(e::Engine; warm::Bool=true, warm_barrier::Bool=true, x0=nothing,
    check_psd::Bool=true, check_weights::Bool=true)
    _resolve!(e; warm, warm_barrier, x0, check_psd, check_weights)
end

_prepare_restart!(e::Engine, v) = nothing

function _resolve!(e; warm, warm_barrier, x0, check_psd, check_weights)
    # A raw restart skips initial feasibility and the chance multiplier updates.
    hasproperty(e.cache[],:chance) && throw(ArgumentError(
        "use solve_chance with guess=result.solution to restart a chance-constrained solve"))
    st,t = _resolve_stats!(e;warm,warm_barrier,x0)
    _finish(e,st,t,check_psd,check_weights)
end

# Chance updates need the accepted point after each inner solve. Construct
# the trajectory and run solution diagnostics only when returning to the user.
function _resolve_stats!(e; warm, warm_barrier, x0)
    ca = e.cache[]
    ca === nothing && error(
        "nothing has been built for this engine yet; call `solve(prob; engine = e)` " *
        "once before `resolve!`.")
    if x0 !== nothing
        length(x0) == length(ca.model.meta.x0) || error(
            "resolve!(e; x0 = ...) expects the FULL primal start vector, " *
            "length $(length(ca.model.meta.x0)) for this model -- got length " *
            "$(length(x0)).  This is not the initial STATE (length $(e.nx)); " *
            "for that, call `update_boundary!(e; x0 = ...)` before `resolve!`.")
        copyto!(ca.model.meta.x0, x0)
    elseif warm && ca.last !== nothing
        copyto!(ca.model.meta.x0, ca.last)
    end
    _check_observation_trajectory(e, ca.model.meta.x0)
    _prepare_restart!(e, ca.model.meta.x0)
    warmb = warm_barrier && warm && x0 === nothing && ca.last !== nothing
    # A second `solve!` broadcasts the model's full x0 into MadNLP's primal
    # vector, which fails if `MakeParameter` removed the fixed variables (hence
    # `RelaxBound` in `build_solver`).
    nred = length(MadNLP.variable(ca.solver.x))
    length(ca.model.meta.x0) == nred || error(
        "`resolve!` cannot restart this solver: MadNLP's primal vector has " *
        "$nred entries against the model's $(length(ca.model.meta.x0)), because " *
        "`fixed_variable_treatment = MakeParameter` removed fixed variables.  " *
        "Re-run the first `solve` without overriding `fixed_variable_treatment`.")
    _reset_counters!(ca.solver.cnt)
    mu0 = warmb ? _warm_barrier(ca.solver) : nothing
    r = ca.solver.intermediate_callback
    if r isa _Restorer
        r.tried = r.accepted = 0
        r.last_k = -3  # outside the two-iteration cooldown
        r.gain_start = nothing
    end
    S = _unwrap_ls(ca.solver.kkt.linear_solver)
    if S isa SweepSolver
        S.cnt = _SweepCounts()
        S.dM_last = 0.0
        S.inner isa BlockTridiagSolver && (S.inner.nfallback = 0)
    end
    t = @elapsed st = if mu0 === nothing
        Base.invokelatest(MadNLP.solve!, ca.solver)
    else
        b = ca.solver.opt.barrier
        keep = b.mu_init
        b.mu_init = mu0
        try
            Base.invokelatest(MadNLP.solve!, ca.solver)
        finally
            b.mu_init = keep
        end
    end
    _remember!(e, st)
    st,t
end

"""
    _warm_barrier(solver) -> mu_init or nothing

The barrier a warm `resolve!` should start at, or `nothing` for MadNLP's own: only
after a converged solve under a monotone barrier.  The restart point's KKT error on the
current problem comes from a zero-iteration `solve!` (one evaluation of the model, no
factorisation), which leaves the multipliers as they are.  That pass is silenced (its log
would otherwise end in "Maximum Number of Iterations Exceeded" before every warm resolve).
"""
function _warm_barrier(ips)
    b = ips.opt.barrier
    b isa MadNLP.MonotoneUpdate || return nothing
    ips.status in (MadNLP.SOLVE_SUCCEEDED, MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL) || return nothing
    keep = ips.opt.max_iter
    logger = MadNLP.get_logger(ips)
    keep_pl, keep_fpl = logger.print_level, logger.file_print_level
    ips.opt.max_iter = 0
    logger.print_level = MadNLP.ERROR
    logger.file_print_level = MadNLP.ERROR
    try
        Base.invokelatest(MadNLP.solve!, ips)
    finally
        ips.opt.max_iter = keep
        logger.print_level, logger.file_print_level = keep_pl, keep_fpl
    end
    _reset_counters!(ips.cnt)
    E = max(ips.inf_pr, ips.inf_du)
    isfinite(E) || return nothing
    # A parameter change can disturb the moment equations while leaving
    # the bound slacks and their multipliers on the central path. Raising
    # μ to the stationarity error then pushes interior controls away from
    # the warm point. Preserve complementarity on nearby sweep restarts.
    S = _unwrap_ls(ips.kkt.linear_solver)
    if S isa SweepSolver && S.opt.sweep_mreg === :auto && E < b.mu_init
        compl = MadNLP.get_inf_compl(ips)
        isfinite(compl) && (E = min(E, compl))
    end
    clamp(E, b.mu_min, b.mu_init)
end

# MadNLP's restart (`reinitialize!`) keeps its counters, and `max_iter` is checked
# against the cumulative iteration count: without this, a `resolve!` would only
# get the iterations the earlier solves left over.  Reset in place, since the
# counter object is shared with MadNLP's refinement iterator.
function _reset_counters!(cnt::MadNLP.MadNLPCounters)
    for f in fieldnames(MadNLP.MadNLPCounters)
        T = fieldtype(MadNLP.MadNLPCounters, f)
        T === Bool && setfield!(cnt, f, false)
        T <: Integer && T !== Bool && setfield!(cnt, f, zero(T))
        T <: AbstractFloat && setfield!(cnt, f, zero(T))
    end
    hasfield(MadNLP.MadNLPCounters, :phases) && empty!(cnt.phases)
    cnt.start_time = isdefined(MadNLP, :_now) ? MadNLP._now() : time()
    cnt
end

"""
    _check_engine_problem(prob, e)

`build_solver(prob; engine = e)` reuses `e`'s traced code and layout for `prob`;
refuse a `prob` they do not fit.  The functions must be the same maps (`_same_fn`)
and the data equal, except for the values `_sync_engine!` then copies into the
engine: the initial condition `x0`/`P0` and the parameter values (same names).
"""
function _check_engine_problem(prob, e::Engine)
    _engine_fits(prob, e) && return nothing
    error("`engine` was built for a different problem than the one passed in: only " *
          "the initial condition (x0, P0) and the parameter values may differ.  A " *
          "closure that captures a value (`k -> (x, u, t) -> ... k ...`) is another " *
          "problem for each value: declare it in `params` to sweep it on one engine, " *
          "or build a new Engine for this problem.")
end

"Can `e`'s traced code and layout solve `prob`?  (See `_check_engine_problem`.)"
_engine_fits(prob, e::Engine) = _same_problem(prob, e.prob)
function _same_problem(prob, q)
    prob === q && return true
    a, b = prob.data, q.data
    _covariance(prob) == _covariance(q) || return false
    _noise1(prob) == _noise1(q) || return false
    _cross_terms(prob) == _cross_terms(q) || return false
    same_fns = typeof(prob) == typeof(q) &&
        all(f -> f in (:data, :formulation, :noise_order, :cross_terms) ||
                 _same_fn(getfield(prob, f), getfield(q, f)), fieldnames(typeof(q)))
    same_field(f) = f in (:x0, :P0, :params) || isequal(getfield(a, f), getfield(b, f)) ||
                    (a.Qf isa Function && f === :Qf && _same_fn(a.Qf, b.Qf))
    same_data = all(same_field, fieldnames(ProblemData)) &&
        (a.params === nothing) == (b.params === nothing) &&
        (a.params === nothing || keys(a.params) == keys(b.params))
    same_fns && same_data
end

"""
    _same_fn(f, g) -> Bool

Are two user maps the same?  Identical, or closures of one type whose captured
values are equal (recursively, a closure may capture a closure).  The type alone is
not enough: `make(k) = (x, u, t) -> ... k ...` gives one closure type for every `k`,
and the engine's trace holds the first `k` as a constant.  Anything not comparable
by `isequal` (a captured variable that is reassigned, held in a `Core.Box`) counts
as different, which only costs a new Engine.
"""
function _same_fn(f, g)
    f === g && return true
    typeof(f) === typeof(g) || return false
    all(i -> _same_captured(getfield(f, i), getfield(g, i)), 1:nfields(f))
end
_same_captured(a, b) = a isa Function ? _same_fn(a, b) : (a === b || isequal(a, b))

"""
    _sync_engine!(e, prob) -> e

Copy `prob`'s initial condition and parameter values into `e`, so that
`build_solver(prob; engine = e)` solves `prob` and not whatever the engine held.
"""
function _sync_engine!(e::Engine, prob)
    d = prob.data
    d.params === nothing || _update_params!(e, d.x0, pairs(d.params))
    update_boundary!(e; x0=d.x0, P0=e.hasP ? d.P0 : nothing)
    e
end
