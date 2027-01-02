# =============================================================================
# diagnostics.jl --- the checks: gpu_readiness, check_derivatives, oracle_report
# =============================================================================

"""
    gpu_readiness(e::Engine) -> NamedTuple

Check the conditions a GPU launch imposes, on a machine that may have no GPU:
every kernel argument must be `isbits`.  It does not prove a CUDA kernel
compiles; it proves the arguments are admissible.
"""
function gpu_readiness(e::Engine)
    c = e.code
    kern = c.tail === nothing ?
           (res=c.res!, jac=c.jac!, hess=c.hess!) :
           (res=c.res!, jac=c.jac!, hess=c.hess!,
        tail_res=c.tail.res!, tail_jac=c.tail.jac!, tail_hess=c.tail.hess!)
    bits = NamedTuple{keys(kern)}(map(f -> isbitstype(typeof(f)), values(kern)))
    (kernels_isbits=bits,
        all_kernels_isbits=all(values(bits)),
        strategy=get(c.times, :strategy, :rgf),
        step_isbits=isbitstype(typeof(e.par[])),
        boundary_on_device=(typeof(e.x0) === typeof(e.p0) === typeof(e.sT)),
        boundary_type=string(typeof(e.x0)),
        backend=e.backend === nothing ? "polyester (CPU)" : string(e.backend),
        model_backend=e.model_backend === nothing ? "CPU" : string(e.model_backend),
        eval_on=(e.backend === nothing && e.model_backend !== nothing) ? :host :
                (e.backend === nothing ? :cpu : :device),
        ready=all(values(bits)) && isbitstype(typeof(e.par[])))
end

"A reproducible probe point: the cold start perturbed, with the lifted block made
consistent with the perturbed `(x, u)`.  `P`/`S` are in the NLP's scaled units."
function _probe_point(e::Engine; seed::Int=20260905)
    rng = Random.MersenneTwister(seed)
    prob, c, d = e.prob, e.code, e.prob.data
    nx, nu, np = e.nx, e.nu, e.npx
    p = _npar(d) == 0 ? d.params : params(e)
    v = zeros(e.nvar)
    _free_initial(d) && (v[_initial_columns(e)] .= e.x0c)
    stage = e.hasP ? _stage_code(prob, c.trace_key) : nothing
    for t in 1:e.M
        o = (t - 1) * e.nnode
        xs = [d.x0[k] + 0.1 * randn(rng) for k in 1:nx]
        us = [_interior(d.u_lb[k], d.u_ub[k]) + 0.1 * randn(rng) for k in 1:nu]
        ps = e.hasP ? [e.p0c[k] + 0.01 * randn(rng) for k in 1:np] : Float64[]
        ss = e.hasW ? [e.sTc[k] + 0.01 * randn(rng) for k in 1:np] : Float64[]
        v[o+c.ox+1:o+c.ox+nx] = xs
        e.hasP && (v[o+c.oP+1:o+c.oP+np] = ps)
        e.hasW && (v[o+c.oS+1:o+c.oS+np] = ss)
        v[o+c.ou+1:o+c.ou+nu] = us
        if _covariance(prob)
            v[o+c.ou+nu+1:o+c.oxd] .= randn(rng, nu * nx)
        end
        tf = c.ntf > 0 ? d.T + 0.05 * randn(rng) : d.T
        c.ntf > 0 && (v[o+c.otf+1] = tf)
        _init_lifts!(v, o, c, prob, xs, us, t * (tf / e.M), _with_tf(d, p, tf), stage)
    end
    e.oclk == 0 || (v[e.oclk+1] = d.T + 0.05 * randn(rng))
    if c.tail !== nothing
        ot = e.M * e.nnode
        xN = v[(e.M-1)*e.nnode+c.ox+1:(e.M-1)*e.nnode+c.ox+nx]
        tf = c.ntf > 0 ? v[(e.M-1)*e.nnode+c.otf+1] : d.T
        v[ot+1:ot+np] = pack_vech(_qf_at(prob, xN, tf, p, stage.weights)) ./ scales_S(e)
    end
    v
end

"""
    check_derivatives(prob; engine, code, v, ndir=6, full_hess=false) -> NamedTuple

The assembled `J` and `H` against ForwardDiff applied to `residual_oop` -- the
residual the solver evaluates -- and the objective's gradient and Hessian against
ForwardDiff on `obj_val_oop`.  Matrix-free: one directional derivative per direction.

This checks the full KKT formulation. Returns the relative errors, the nonzero
counts, the dimensions and the engine.
"""
function check_derivatives(prob::AbstractOptimalControlProblem;
    engine=nothing, code=nothing, v=nothing, ndir::Int=6,
    full_hess::Bool=false, rtol::Float64=1e-6, seed::Int=20260905,
    use_cache::Bool=true, cache_dir::String=DEFAULT_CACHE_DIR)

    engine isa ReducedEngine && throw(ArgumentError(
        "check_derivatives checks full KKT only. For reduced KKT, compare the midpoint gradient with finite differences on a fixed substep grid."))
    e = engine === nothing ?
        Engine(prob; code=code, use_cache=use_cache, cache_dir=cache_dir) : engine
    vv = v === nothing ? _probe_point(e; seed=seed) : v
    rng = Random.MersenneTwister(seed + 1)

    Ij, Jj = Int[], Int[]
    jac_structure!(Ij, Jj, e)
    jv = zeros(e.nnzj)
    jacobian!(jv, vv, e)
    Jm = sparse(Ij, Jj, jv, e.ncon, e.nvar)

    jerr = 0.0
    for _ in 1:ndir
        dd = randn(rng, e.nvar)
        num = ForwardDiff.derivative(a -> residual_oop(vv .+ a .* dd, e), 0.0)
        jerr = max(jerr, norm(Jm * dd - num) / max(1.0, norm(num)))
    end

    y = randn(rng, e.ncon)
    Ih, Jh = Int[], Int[]
    hess_structure!(Ih, Jh, e)
    hv = zeros(e.nnzh)
    hessian!(hv, vv, y, e)
    L = sparse(Ih, Jh, hv, e.nvar, e.nvar)
    Hm = L + transpose(L) - Diagonal(L)

    herr = 0.0
    for _ in 1:ndir
        dd = randn(rng, e.nvar)
        if full_hess
            num = ForwardDiff.gradient(
                z -> ForwardDiff.derivative(a -> dot(y, residual_oop(z .+ a .* dd, e)), 0.0), vv)
            herr = max(herr, norm(Hm * dd - num) / max(1.0, norm(num)))
        else
            num = ForwardDiff.derivative(a ->
                    ForwardDiff.derivative(b -> dot(y, residual_oop(vv .+ (a + b) .* dd, e)), 0.0), 0.0)
            herr = max(herr, abs(dot(dd, Hm * dd) - num) / max(1.0, abs(num)))
        end
    end

    oge, ohe, owe, ove, ope = _check_objective(e, vv, ndir, seed + 2)

    (ok=(jerr <= rtol && herr <= rtol && oge <= rtol && ohe <= rtol && owe <= rtol &&
         ove <= rtol && ope <= rtol),
        jac_relerr=jerr, hess_relerr=herr,
        obj_grad_relerr=oge, obj_hess_relerr=ohe, obj_weight_relerr=owe,
        obj_val_relerr=ove, obj_hprod_relerr=ope,
        nnzj=e.nnzj, nnzh=e.nnzh, obj_nnzh=obj_nnzh(e),
        nvar=e.nvar, ncon=e.ncon,
        nnode=e.nnode, nflow=e.nflow, ndiff=e.ndiff, engine=e)
end

"""
    _check_objective(e, v, ndir, seed) -> (grad, hess, weight, val, hprod relerrs)

`obj_grad!` and `obj_hess!` against ForwardDiff on `obj_val_oop`, `obj_weight`
scaling the whole Hessian block and nothing else, the parallel `obj_val` against
`obj_val_oop`, and `obj_hprod!` against the assembled Hessian.
"""
function _check_objective(e::Engine, v::AbstractVector, ndir::Int, seed::Int)
    rng = Random.MersenneTwister(seed)
    g = zeros(e.nvar)
    obj_grad!(g, v, e)
    fv = obj_val(v, e)
    verr = abs(fv - obj_val_oop(v, e)) / max(1.0, abs(fv))

    Io, Jo = Int[], Int[]
    obj_hess_structure!(Io, Jo, e)
    ho = zeros(length(Io))
    obj_hess!(ho, v, e, 1.0)
    Lo = sparse(Io, Jo, ho, e.nvar, e.nvar)
    Ho = Lo + transpose(Lo) - Diagonal(Lo)

    gerr, herr = 0.0, 0.0
    for _ in 1:ndir
        dd = randn(rng, e.nvar)
        num = ForwardDiff.derivative(a -> obj_val_oop(v .+ a .* dd, e), 0.0)
        gerr = max(gerr, abs(dot(g, dd) - num) / max(1.0, abs(num)))
        num2 = ForwardDiff.derivative(a ->
            ForwardDiff.derivative(b -> obj_val_oop(v .+ (a + b) .* dd, e), 0.0), 0.0)
        herr = max(herr, abs(dot(dd, Ho * dd) - num2) / max(1.0, abs(num2)))
    end

    hw = zeros(length(Io))
    obj_hess!(hw, v, e, 2.5)
    werr = isempty(ho) ? 0.0 :
           maximum(abs, hw .- 2.5 .* ho) / max(1.0, maximum(abs, ho))
    # obj_hprod! against the assembled Hessian times a random vector.
    uu = randn(rng, e.nvar)
    Hu = obj_hprod!(zeros(e.nvar), v, uu, e, 2.5)
    perr = norm(Hu - 2.5 .* (Ho * uu)) / max(1.0, norm(2.5 .* (Ho * uu)))
    (gerr, herr, werr, verr, perr)
end

"""
    oracle_report(e; nrep=200) -> NamedTuple

Internal benchmark for the time and allocations of the three constraint-oracle
calls. Polyester's closure adds a fixed allocation cost per call. Allocations
that grow with `N` indicate a regression.
"""
function oracle_report(e::Engine; nrep::Int=200)
    v = _probe_point(e)
    y = randn(e.ncon)
    r = zeros(e.ncon)
    jv = zeros(e.nnzj)
    hv = zeros(e.nnzh)
    residual!(r, v, e)
    jacobian!(jv, v, e)
    hessian!(hv, v, y, e)
    tr = @elapsed for _ in 1:nrep
        residual!(r, v, e)
    end
    tj = @elapsed for _ in 1:nrep
        jacobian!(jv, v, e)
    end
    th = @elapsed for _ in 1:nrep
        hessian!(hv, v, y, e)
    end
    (res_ms=1e3tr / nrep, jac_ms=1e3tj / nrep, hess_ms=1e3th / nrep,
        res_alloc=(@allocated residual!(r, v, e)),
        jac_alloc=(@allocated jacobian!(jv, v, e)),
        hess_alloc=(@allocated hessian!(hv, v, y, e)))
end
