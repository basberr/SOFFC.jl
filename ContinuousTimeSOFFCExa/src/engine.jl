# Construct both KKT engines. The full model uses Engine directly and the
# reduced model wraps a deterministic Engine for its mean trajectory.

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

# The nominal engine owns the deterministic trace. Keep the original stochastic
# problem on the outer engine so accessors and continuation see the right model.
struct ReducedEngine{P,E,B}
    prob::P
    nominal::E
    model_backend::B
    trace_key::NamedTuple  # the stochastic maps are absent from nominal.code
    gain_policy::Symbol
    P0::Matrix{Float64}
    nx::Int
    nu::Int
    M::Int
    nvar::Int
    ncon::Int
    cache::Base.RefValue{Any}
end

_eltype(::Engine{T}) where {T} = T
_eltype(e::ReducedEngine) = _eltype(e.nominal)

# Set in `__init__`; `Engine()` checks it before allowing a device model.
const _ka_extension_loaded = Ref(false)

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

For `method=:reduced_kkt` this returns a reduced engine wrapping a deterministic
CPU engine. A GPU backend only factors and solves the sparse linear system.
Use `eval_on=:host` or leave the default `:auto`. Pass the same method to [`solve`](@ref) when reusing the engine.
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
    ninitial = length(d.x0_lb)
    nzs += ninitial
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
        M * cd.nnode + ntv + nclk + ninitial, M * nrow + ntr, T(_kernel_step(d)), hasP, hasW,
        nzs, length(cd.jrow), nzs + M * length(cd.jrow) + ntj,
        M * length(cd.hrow) + nth, otail, rtail, oclk, Ref{Any}(nothing),
        x0d, p0d, sTd, par, x0c, p0c, sTc, model_backend,
        _to_backend(backend, zeros(T, M)), _to_backend(backend, zeros(T, onnzh)),
        olr, olc, opr, opc)
end

# The optional first node follows the tail and initial clock. Its fixed
# components have equal bounds, so every node uses the same state ordering.
_initial_columns(e::Engine) = e.nvar-e.nx+1:e.nvar
_initial_mean(e::Engine, v, fixed=e.x0c) =
    _free_initial(e.prob.data) ? view(v, _initial_columns(e)) : fixed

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
