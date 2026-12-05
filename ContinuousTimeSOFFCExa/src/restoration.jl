# =============================================================================
# restoration.jl --- structural feasibility restoration
# =============================================================================
#
# When MadNLP's line search fails it enters its feasibility restoration: every row
# becomes elastic (slacks p, n), and each iteration factorises a KKT with a row
# diagonal.  :sweeps cannot solve that KKT, so each restoration iteration goes to the
# direct fallback, and the restoration's linearisation of the quadratic Riccati rows
# fares no better than the line search's.
#
# These problems have a cheaper way back to feasibility.  For given controls the
# flow rows determine everything else: the mean by the implicit step, P by the
# filter Riccati forward from P0, S by the control Riccati backward from Qf(x_N).
# So at the restoration's entry the point is projected onto those rows,
#
#   1. P and S re-solved at the current (x, u)        (complete_guess's Riccati steps)
#   2. failing that, x rolled out from x0 under u too (lifted variables recomputed),
#
# and handed back to the regular iterations if it passes MadNLP's own test for
# leaving restoration: strictly inside the bounds, acceptable to the filter, and
# theta <= required_infeasibility_reduction * theta at entry.  Otherwise MadNLP's
# restoration runs as before.  Each projection is a sweep over the stages with small
# dense Newton solves, no KKT factorisation.
#
# The hook is MadNLP's intermediate callback: `build_solver` installs a `_Restorer`
# (wrapping any user callback), and `MadNLP.robust!` is specialised on solvers that
# carry one, so it works with every linear solver.

"""
    _Restorer(engine, inner) <: MadNLP.AbstractUserCallback

MadNLP's intermediate callback for a toolbox solve: forwards to `inner` (the
user's callback, or MadNLP's no-op) and carries the engine for the structural
restoration.
"""
mutable struct _Restorer{CB} <: MadNLP.AbstractUserCallback
    e::Engine
    inner::CB
    tried::Int                 # restoration entries where the projection was tried
    accepted::Int              # ... and accepted
    last_k::Int                # the iteration of the last accepted projection
    gmap::Any                  # noise_order = 1: the moment Newton's _GainMap, built on first use
end
_Restorer(e::Engine, inner) = _Restorer(e, inner, 0, 0, typemin(Int) ÷ 2, nothing)
(r::_Restorer)(solver, status::MadNLP.AbstractUserCallbackStatus) = r.inner(solver, status)::Bool

# The moment Newton's stage blocks for the projections under noise_order = 1 (built once).
_restorer_gmap(r::_Restorer) = !_noise1(r.e.prob) ? nothing :
    r.gmap === nothing ? (r.gmap = _gain_map(r.e)) : r.gmap

# a MadNLPSolver whose intermediate callback (its last type parameter) is a _Restorer
const _RestoringSolver = MadNLP.MadNLPSolver{<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,
    <:_Restorer}

function MadNLP.robust!(solver::_RestoringSolver)
    r = solver.intermediate_callback
    # Restoration called at a point that already meets the acceptable tolerances: nothing
    # to restore, stop there (Ipopt does the same: "restoration phase called at acceptable
    # point").  A line search that stalls at an optimum would otherwise hand it to
    # MadNLP's elastic restoration, which can run off from there.
    MadNLP.get_inf_total(solver) <= MadNLP.get_opt(solver).acceptable_tol &&
        return MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL
    st = _structural_restore!(solver, r)
    st === nothing ? invoke(MadNLP.robust!, Tuple{MadNLP.AbstractMadNLPSolver}, solver) : st
end

"""
    restoration_stats(engine) -> NamedTuple or nothing

For the last solve on `engine`: how often it entered restoration and tried the
structural projection (`tried`), and how often that was accepted (`accepted`;
MadNLP's elastic restoration ran the other times), and the passes of the gain
recursion that made the start (`gain_start`, `nothing` without one).  `nothing` when no
structural projection was installed (no `P`, or `structural_restoration = false`).
"""
function restoration_stats(e::Engine)
    c = e.cache[]
    c === nothing && return nothing
    r = c.solver.intermediate_callback
    r isa _Restorer || return nothing
    (tried=r.tried, accepted=r.accepted, gain_start=get(_GAIN_START, e.cache, nothing))
end

# ---- the state weight Q of every stage, from the generated residual ---------------
# The S row of stage b is (S_b - dt (A'S_b + S_b A - S_b BRB S_b + Q)) / s_S - S_{b+1} / s_S,
# so with every S set to zero its residual is -dt vech(Q) / s_S: one evaluation of the
# compiled residual gives the Q of all stages, the very one the rows use.  Natively
# Q is half the Hessian of the user's `l` in x, nested ForwardDiff at every stage, most
# of the cost of a projection's linearisation.  The last stage (its neighbour S_N can be a constant) is taken
# natively, and one random stage is checked against the native value at every call:
# an engine whose rows do not have that form (a mismatch) keeps the native path.
# (keyed by the engine's `cache` Ref: an Engine is immutable, which a WeakKeyDict refuses)
const _STAGE_Q = WeakKeyDict{Any,Any}()       # engine.cache => (layout, ok::Ref{Bool}, rng)
function _stage_Q(e::Engine, v, X, U, dts, p, scS)
    st = get!(_STAGE_Q, e.cache) do
        (L=sweep_layout(e), ok=Ref(true), rng=Random.Xoshiro(0x51a9e))
    end
    # (the dictionary's values are untyped: the work is behind a function barrier)
    _stage_Q(e, v, X, U, dts, p, scS, st.L::SweepLayout, st.ok::Base.RefValue{Bool}, st.rng::Random.Xoshiro)
end
function _stage_Q(e::Engine, v, X, U, dts, p, scS, L::SweepLayout, ok::Base.RefValue{Bool},
    rng::Random.Xoshiro)
    ok[] || return nothing
    prob, M, nx, npx = e.prob, e.M, e.nx, e.npx
    (length(L.rS) == M && all(r -> length(r) == npx, L.rS)) || (ok[] = false; return nothing)
    w = Vector{Float64}(Array(v))
    @inbounds for b in 1:M, i in L.vS[b]; w[i] = 0.0; end
    @inbounds for i in L.vT; w[i] = 0.0; end
    r = _host_residual(w, e)
    Qs = Vector{Matrix{Float64}}(undef, M)
    q = Vector{Float64}(undef, npx)
    for b in 1:M-1
        o = first(L.rS[b]) - L.nvar - 1
        s = -1 / dts[b]
        @inbounds for k in 1:npx; q[k] = s * r[o+k] * scS[k]; end
        Qs[b] = unpack_P(q, nx)
    end
    Qs[M] = _weight_Q(prob, X[:, M+1], U[:, M], M * dts[M], _stage_params(prob.data, p, dts[M]))
    if M > 1
        b = rand(rng, 1:M-1)
        Qn = _weight_Q(prob, X[:, b+1], U[:, b], b * dts[b], _stage_params(prob.data, p, dts[b]))
        if !(all(isfinite, Qs[b]) && isapprox(Qs[b], Qn; rtol=1e-7, atol=1e-9 * max(1.0, norm(Qn))))
            ok[] = false
            return nothing
        end
    end
    Qs
end

# ---- the whole linearisation of a projection from the generated kernels -----------
# When no row is lifted (no state-dependent mass matrix) and C, W, R do not depend on
# (x, u), every coefficient of the flow rows is in the compiled code's own output:
#   A, B     the x rows are x_t - dt f(x_t, u_t) - x_{t-1}: their Jacobian in x_t is
#            I - dt A, in u_t it is -dt B (one compiled Jacobian evaluation)
#   G G', Q  the P and S rows with every P and S set to zero are -dt vech(G G') / s_P
#            and -dt vech(Q) / s_S (one compiled residual evaluation; `_stage_Q`)
#   C'WC, R^-1   constant in (x, u): taken natively once per parameter set and step
# so the user's maps are not called (natively, ForwardDiff on them is most of what a
# projection costs).
# The first stage's G G' (its neighbour P_0 is a constant) and the last stage's Q are
# native, and one random stage is checked against the native linearisation at every
# call: a mismatch keeps the native path for that engine.
mutable struct _LinCache
    ok::Bool
    posA::Array{Int32,3}; posB::Array{Int32,3}       # positions in the Jacobian's values
    key::Vector{Float64}                             # parameters and steps of the constants
    CWs::Vector{Matrix{Float64}}; Ris::Vector{Matrix{Float64}}
    vals::Vector{Float64}; r::Vector{Float64}; w::Vector{Float64}
    rng::Random.Xoshiro
    L::SweepLayout
end
const _STAGE_LIN = WeakKeyDict{Any,_LinCache}()      # engine.cache => its cache

function _lin_cache(e::Engine)
    c = e.code
    M, nx, nu, nnode, nrow = e.M, e.nx, e.nu, e.nnode, e.nrow
    supported = e.hasP && e.backend === nothing && c.nxd == 0 && isempty(c.icC) &&
                c.nw2 == 0 && c.nr2 == 0
    posA, posB = zeros(Int32, nx, nx, M), zeros(Int32, nx, nu, M)
    ok = supported
    if supported
        I, J = Int[], Int[]
        jac_structure!(I, J, e)
        for k in eachindex(I)
            t, i = fldmod1(I[k], nrow)
            (t <= M && i <= nx) || continue
            tc, jc = fldmod1(J[k], nnode)
            tc == t || continue
            if c.ox < jc <= c.ox + nx
                posA[i, jc-c.ox, t] == 0 || (ok = false)       # a duplicate entry
                posA[i, jc-c.ox, t] = k
            elseif c.ou < jc <= c.ou + nu
                posB[i, jc-c.ou, t] == 0 || (ok = false)
                posB[i, jc-c.ou, t] = k
            end
        end
    end
    _LinCache(ok, posA, posB, Float64[], Matrix{Float64}[], Matrix{Float64}[],
        zeros(ok ? e.nnzj : 0), zeros(ok ? e.ncon : 0), zeros(ok ? e.nvar : 0),
        Random.Xoshiro(0x11a), sweep_layout(e))
end

function _stage_lin(e::Engine, v, X, U, dts, p, scP, scS)
    lc = get!(() -> _lin_cache(e), _STAGE_LIN, e.cache)
    lc.ok || return nothing
    length(v) == e.nvar || return nothing
    prob, M, nx, nu, npx, hasW, L = e.prob, e.M, e.nx, e.nu, e.npx, e.hasW, lc.L
    # the constants C'WC and R^-1, per stage: again when the parameters or the steps change
    key = try
        vcat(p === nothing ? Float64[] : Float64[float(x) for x in values(p)], dts)
    catch
        lc.ok = false
        return nothing
    end
    if key != lc.key
        CWs = Vector{Matrix{Float64}}(undef, M)
        Ris = Vector{Matrix{Float64}}(undef, M)
        # (names of its own: C0, W0, R0 are also assigned below, at function scope, which
        # would make these the function's locals, one captured variable raced on by all
        # threads -- a stage then got another stage's C'WC and R^-1)
        Threads.@threads :dynamic for t in 1:M
            _, _, _, _, Ct, Wt, Rt = _init_node(prob, X[:, t+1], U[:, t], t * dts[t], _stage_params(prob.data, p, dts[t]))
            CWs[t] = hasW ? transpose(Ct) * Wt * Ct : zeros(nx, nx)
            Ris[t] = Rt
        end
        lc.CWs, lc.Ris, lc.key = CWs, Ris, key
    end
    # one Jacobian, and one residual with P = S = 0
    w, r, vals = lc.w, lc.r, lc.vals
    copyto!(w, v)
    @inbounds for b in 1:M, i in L.vP[b]; w[i] = 0.0; end
    if hasW
        @inbounds for b in 1:M, i in L.vS[b]; w[i] = 0.0; end
        @inbounds for i in L.vT; w[i] = 0.0; end
    end
    residual!(r, w, e)
    jacobian!(vals, v, e)
    As = Vector{Matrix{Float64}}(undef, M)
    GGs = Vector{Matrix{Float64}}(undef, M)
    BRs = Vector{Matrix{Float64}}(undef, hasW ? M : 0)
    Qs = Vector{Matrix{Float64}}(undef, hasW ? M : 0)
    posA, posB, Ris = lc.posA, lc.posB, lc.Ris
    q = Vector{Float64}(undef, npx)
    B = Matrix{Float64}(undef, nx, nu)
    BR = Matrix{Float64}(undef, nx, nu)
    @inbounds for t in 1:M
        h = dts[t]
        A = Matrix{Float64}(undef, nx, nx)
        for j in 1:nx, i in 1:nx
            k = posA[i, j, t]
            A[i, j] = ((i == j ? 1.0 : 0.0) - (k == 0 ? 0.0 : vals[k])) / h
        end
        As[t] = A
        if t > 1
            o = first(L.rP[t]) - L.nvar - 1
            for k in 1:npx; q[k] = -r[o+k] * scP[k] / h; end
            GGs[t] = unpack_P(q, nx)
        end
        if hasW
            for j in 1:nu, i in 1:nx
                k = posB[i, j, t]
                B[i, j] = k == 0 ? 0.0 : -vals[k] / h
            end
            mul!(BR, B, Ris[t])
            BRs[t] = BR * transpose(B)
            if t < M
                o = first(L.rS[t]) - L.nvar - 1
                for k in 1:npx; q[k] = -r[o+k] * scS[k] / h; end
                Qs[t] = unpack_P(q, nx)
            end
        end
    end
    # native at the two ends, and at one random stage as a check of everything
    _, _, _, G1, _, _, _ = _init_node(prob, X[:, 2], U[:, 1], dts[1], _stage_params(prob.data, p, dts[1]))
    GGs[1] = G1 * transpose(G1)
    hasW && (Qs[M] = _weight_Q(prob, X[:, M+1], U[:, M], M * dts[M], _stage_params(prob.data, p, dts[M])))
    b = M > 2 ? rand(lc.rng, 2:M-1) : 1
    _, An, Bn, Gn, C0, W0, R0 = _init_node(prob, X[:, b+1], U[:, b], b * dts[b], _stage_params(prob.data, p, dts[b]))
    close(a, c) = all(isfinite, a) && isapprox(a, c; rtol=1e-6, atol=1e-8 * max(1.0, norm(c)))
    good = close(As[b], An) && close(GGs[b], Gn * transpose(Gn))
    if good && hasW
        good = close(BRs[b], Bn * R0 * transpose(Bn)) && close(lc.CWs[b], transpose(C0) * W0 * C0) &&
               (b == M || close(Qs[b], _weight_Q(prob, X[:, b+1], U[:, b], b * dts[b], _stage_params(prob.data, p, dts[b]))))
    end
    if !good
        lc.ok = false
        return nothing
    end
    (As=As, GGs=GGs, CWs=lc.CWs, BRs=BRs, Qs=Qs)
end

# The NLP point with the flow rows re-solved: P and S at the current (x, u), and with
# `roll` the mean rolled out from x0 under u first.  Engine units (P/S scaled).
#
# noise_order = 1 (formulation = :covariance): the P rows carry the noise the feedback
# makes, so they read L and Sigma (and a lifted W reads P and Sigma); the Riccati step of
# `_project_mean` puts the noise along the mean only, off those rows.  There P, Sigma and W
# are re-solved together by the moment Newton (`_sigma_newton!`, x, u, L kept), from the
# point itself, and failing that from `_project_mean`'s point (how `build_solver` makes a
# start consistent).  `gm`: the solve's _GainMap (its stage blocks are large: built once per solve).
function _project_flows(e::Engine, v::AbstractVector; roll::Bool, gm=nothing)
    _noise1(e.prob) || return _project_mean(e, v; roll=roll)
    gm = gm === nothing ? _gain_map(e) : gm
    if !roll
        w = _sigma_newton!(gm, e, Vector{Float64}(Array(v)))
        w === nothing || return (w, 0)
    end
    w0, nfell = _project_mean(e, v; roll=roll)
    w = _sigma_newton!(gm, e, w0)
    w === nothing && error("noise_order = 1: the moment Newton did not converge at this point")
    (w, nfell)
end

function _project_mean(e::Engine, v::AbstractVector; roll::Bool)
    prob = e.prob
    d = prob.data
    c = e.code
    M, nnode, np = e.M, e.nnode, e.npx
    N = M + 1
    X, U, _, _, _ = _unflatten(e, v)
    dts = c.ntf > 0 ? [Float64(v[(t-1)*nnode+c.otf+1]) / M for t in 1:M] : fill(nominal_step(d), M)
    tN = c.ntf > 0 ? M * dts[M] : d.T
    # the live parameter values; `nothing` when none are declared (what the maps take)
    p = _npar(d) == 0 ? d.params : params(e)
    nroll = 0
    if roll
        X, nroll = _mean_roll(prob, U, dts; p=p, x0=e.x0c)
    end
    scP, scS = scales_P(e), scales_S(e)
    P0 = unpack_P(e.p0c .* scP, e.nx)
    # (after a roll the mean has moved: the weights are then taken natively, at the new x)
    # (with a cross weight, the residual at S = 0 gives Q - N R^-1 N', not Q, and the
    # Riccati needs A - B R^-1 N': the weights are then taken natively too)
    cross = e.code.cross && !_covariance(prob)
    lin = roll || cross || _covariance(prob) ? nothing : _stage_lin(e, v, X, U, dts, p, scP, scS)
    Qs = (lin !== nothing || roll || cross || !e.hasW || _covariance(prob)) ? nothing : _stage_Q(e, v, X, U, dts, p, scS)
    P, S, nfell = _complete_moments(prob, X, U, dts, p, P0, tN; Qs=Qs, lin=lin,
        regulator=e.hasW && !_covariance(prob), cross=cross)
    w = Vector{Float64}(Array(v))
    covariance = _covariance(prob)
    if covariance
        stages = reshape(view(w, 1:M*nnode), nnode, M)
        gains = reshape(view(stages, c.ou+e.nu+1:c.oxd, :), e.nu, e.nx, M)
        S = _feedback_roll(prob, X, U, P, S, dts, p; L=gains ./ _gain_column_scales(scS, e.nx)).Σ
    end
    for t in 1:M
        o = (t - 1) * nnode
        if roll
            for k in 1:e.nx
                w[o+c.ox+k] = X[k, t+1]
            end
            _write_lifted!(w, o, c, _init_node(prob, X[:, t+1], U[:, t], t * dts[t], _stage_params(prob.data, p, dts[t])))
        end
        for k in 1:np
            w[o+c.oP+k] = P[k, t+1] / scP[k]
        end
        if e.hasW
            for k in 1:np
                w[o+c.oS+k] = S[k, covariance ? t+1 : t] / scS[k]
            end
        end
    end
    if e.hasW && e.otail != 0
        for k in 1:np
            w[e.otail+k] = S[k, N] / scS[k]
        end
    end
    w, nroll + nfell
end

function _structural_restore!(solver, r::_Restorer)
    e = r.e
    e.hasP || return nothing
    cnt = MadNLP.get_cnt(solver)
    # just back from a projection: twice in a row means it did not help, so this
    # time MadNLP's restoration runs
    0 <= cnt.k - r.last_k <= 2 && return nothing
    x = MadNLP.get_x(solver)
    v = MadNLP.primal(x)
    length(v) == e.nvar || return nothing          # slacks would break the layout
    r.tried += 1
    c = MadNLP.get_c(solver)
    logger = MadNLP.get_logger(solver)
    theta_ref = MadNLP.get_theta(c)
    vold, cold, objold = copy(v), copy(c), MadNLP.get_obj_val(solver)
    xl, xu = Array(MadNLP.primal(MadNLP.get_xl(solver))), Array(MadNLP.primal(MadNLP.get_xu(solver)))
    mu = MadNLP.get_mu(solver)
    opt = MadNLP.get_opt(solver)
    for roll in (false, true)
        t0 = time()
        w, nfell = try
            _project_flows(e, vold; roll=roll, gm=_restorer_gmap(r))
        catch err
            err isa InterruptException && rethrow()
            MadNLP.@debug(logger, "structural restoration: projection failed ($(sprint(showerror, err)))")
            continue
        end
        all(i -> xl[i] < w[i] < xu[i], eachindex(w)) || continue
        Tv = eltype(v)
        copyto!(v, Tv === Float64 ? w : Tv.(w))
        MadNLP.eval_cons_wrapper!(solver, c, x)
        MadNLP.set_obj_val!(solver, MadNLP.eval_f_wrapper(solver, x))
        theta = MadNLP.get_theta(c)
        varphi = MadNLP.get_varphi(MadNLP.get_obj_val(solver), MadNLP.get_x_lr(solver),
            MadNLP.get_xl_r(solver), MadNLP.get_xu_r(solver), MadNLP.get_x_ur(solver), mu)
        if MadNLP.is_filter_acceptable(MadNLP.get_filter(solver), theta, varphi) &&
           theta <= opt.required_infeasibility_reduction * theta_ref
            _leave_restoration!(solver, mu)
            r.accepted += 1
            r.last_k = cnt.k
            MadNLP.@info(logger, "Structural restoration ($(roll ? "x, P, S" : "P, S") re-solved, " *
                "$(round(time() - t0, digits=2)) s): constraint violation " *
                "$(round(theta_ref, sigdigits=3)) -> $(round(theta, sigdigits=3))" *
                (nfell > 0 ? " ($nfell steps not converged)" : ""))
            return MadNLP.REGULAR
        end
        copyto!(v, vold)
        copyto!(c, cold)
        MadNLP.set_obj_val!(solver, objold)
    end
    MadNLP.@debug(logger, "structural restoration not accepted; MadNLP's restoration follows")
    nothing
end

# What MadNLP does when its restoration succeeds: bound multipliers kept within
# kappa_sigma of mu/s, constraint multipliers from the least-squares system (zero if
# large).  The gradient and Jacobian are taken at the projected point.
function _leave_restoration!(solver, mu)
    T = eltype(MadNLP.full(MadNLP.get_x(solver)))
    x = MadNLP.get_x(solver)
    opt = MadNLP.get_opt(solver)
    kkt = MadNLP.get_kkt(solver)
    MadNLP.eval_grad_f_wrapper!(solver, MadNLP.get_f(solver), x)
    opt.jacobian_constant || MadNLP.eval_jac_wrapper!(solver, kkt, x)
    MadNLP.reset_bound_dual!(MadNLP.primal(MadNLP.get_zl(solver)), MadNLP.primal(x),
        MadNLP.primal(MadNLP.get_xl(solver)), mu, opt.kappa_sigma)
    MadNLP.reset_bound_dual!(MadNLP.primal(MadNLP.get_zu(solver)), MadNLP.primal(MadNLP.get_xu(solver)),
        MadNLP.primal(x), mu, opt.kappa_sigma)
    MadNLP.set_initial_rhs!(solver, kkt)
    MadNLP.initialize!(kkt)
    MadNLP.factorize_wrapper!(solver)
    d = MadNLP.get_d(solver)
    MadNLP.solve_refine_wrapper!(d, solver, MadNLP.get_p(solver), MadNLP.get__w4(solver))
    y = MadNLP.get_y(solver)
    if norm(MadNLP.dual(d), Inf) > opt.constr_mult_init_max
        fill!(y, zero(T))
    else
        copyto!(y, MadNLP.dual(d))
    end
    MadNLP.set_ftype!(solver, "P")
    cnt = MadNLP.get_cnt(solver)
    cnt.k += 1
    cnt.t += 1
    nothing
end
