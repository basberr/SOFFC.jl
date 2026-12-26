# Identify a symbolic trace by the plant and cost expressions and the problem
# structure that determines the generated code.

# Base can sample large arrays when hashing. A change anywhere in a map can
# change the kernels, so include the shape and every entry.
_trace_map_hash(A::AbstractArray) = foldl((h, x) -> hash(x, h), A; init=hash(size(A)))
_trace_map_hash(::Nothing) = nothing

"""
    compute_trace_key(prob) -> NamedTuple

The problem data that determine the kernels: symbolic plant and cost expressions,
the dimensions, the clock layout and the ordered parameter names. The grid,
boundary values, boxes and numerical parameter values are supplied by the engine.
"""
function compute_trace_key(prob::AbstractOptimalControlProblem)
    d = prob.data
    nx, nu = d.nx, d.nu
    xv = Symbolics.variables(:x, 1:nx)
    uv = Symbolics.variables(:u, 1:nu)
    # Time symbolic, as in the trace: a literal would fold time-only terms away.
    tau_sym = Symbolics.variable(:tnode)
    tfv = _free_time(d) ? Symbolics.variables(:tf, 1:1) : Num[]
    tphys = _free_time(d) ? tau_sym * tfv[1] : tau_sym
    psym = _with_tf(d, _npar(d) == 0 ? nothing :
                       NamedTuple{keys(d.params)}(Tuple(Symbolics.variables(:par, 1:_npar(d)))),
        _free_time(d) ? tfv[1] : nothing)

    fr = collect(_u2(prob, prob.f_rhs, xv, uv, tphys, psym))
    Gr = hasproperty(prob, :G_rhs) && prob.G_rhs !== nothing ?
         collect(_u2(prob, prob.G_rhs, xv, uv, tphys, psym)) : nothing
    Mm = prob.mass_matrix === nothing ? nothing : collect(_u1(prob, prob.mass_matrix, xv, tphys, psym))
    gm = hasproperty(prob, :g) && prob.g !== nothing ?
         collect(_u1(prob, prob.g, xv, tphys, psym)) : nothing
    Hm = hasproperty(prob, :H) && prob.H !== nothing ?
         collect(_u1(prob, prob.H, xv, tphys, psym)) : nothing
    hash_plant = hash(map(_trace_map_hash, (fr, Gr, Mm, gm, Hm)))

    # An omitted Qf is 1/2 d2phi/dx2, already covered by hashing phi.
    lr = _u2(prob, prob.l, xv, uv, tphys, psym)
    phir = _u1(prob, prob.phi, xv, tphys, psym)
    Qf = _hasP(prob) ? d.Qf : nothing
    qf_entry = Qf isa Function ? (:fn, _trace_map_hash(collect(Num.(_u1(prob, Qf, xv, tphys, psym))))) :
               Qf === nothing || isempty(Qf) ? (:from_phi,) : (:mat, _trace_map_hash(Qf))
    lmr = prob.l_mean === nothing ? nothing : _u2(prob, prob.l_mean, xv, uv, tphys, psym)
    pmr = prob.phi_mean === nothing ? nothing : _u1(prob, prob.phi_mean, xv, tphys, psym)
    hash_cost = hash((lr, phir, qf_entry, lmr, pmr))

    (
        kind             = kind_of(prob),
        covariance       = _covariance(prob),
        noise_order      = _noise1(prob) ? 1 : 0,
        cross_terms      = _cross_terms(prob),
        dims             = (d.nx, d.nu, d.nw, d.ny),
        free_time        = _free_time(d),
        param_names      = d.params === nothing ? nothing : keys(d.params),
        hash_plant       = hash_plant,
        hash_cost        = hash_cost,
    )
end
