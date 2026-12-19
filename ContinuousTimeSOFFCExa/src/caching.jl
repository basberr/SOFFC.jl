# =============================================================================
# caching.jl --- persistent disk cache of traced ASTs, and the session cache
# =============================================================================

"""
Where traced ASTs are stored: `ContinuousTimeSOFFCExa/` in the user's cache
directory, `\$XDG_CACHE_HOME` when set, `~/.cache` otherwise.  Never inside the
package, which `Pkg.add` installs read-only.
"""
const DEFAULT_CACHE_DIR = joinpath(
    let x = get(ENV, "XDG_CACHE_HOME", "")
        isempty(x) ? joinpath(homedir(), ".cache") : x
    end, "ContinuousTimeSOFFCExa")

struct TailAST
    nv::Int
    nr::Int
    nin::Int
    res_expr::Any
    jac_expr::Any
    hes_expr::Any
    jrow::Vector{Int32}
    jcol::Vector{Int32}
    hrow::Vector{Int32}
    hcol::Vector{Int32}
end

struct ObjectiveAST
    l_val_expr::Any
    l_grad_expr::Any
    l_hexpr::Any
    l_hrow::Vector{Int32}
    l_hcol::Vector{Int32}
    phi_val_expr::Any
    phi_grad_expr::Any
    phi_hexpr::Any
    phi_hrow::Vector{Int32}
    phi_hcol::Vector{Int32}
end

"What `build_node_code` produces before compilation, and what is stored on disk."
struct NodeAST
    layout::NodeLayout
    res_expr::Any
    jac_expr::Any
    hes_expr::Any
    tail_ast::Union{Nothing,TailAST}
    obj_ast::ObjectiveAST
    times::NamedTuple
end

# The source files that shape the AST.  Their code (not comments or docstrings)
# is part of the cache key, so editing the generator invalidates old traces.
# Files that only consume the AST are left out.
const _GENERATOR_FILES = ("build.jl", "utils.jl", "weights.jl", "problems.jl",
                          "nodecode.jl", "coefficients.jl", "caching.jl")

# Drop line numbers and docstrings, so only code changes change the fingerprint.
# Hashed through `string` because `hash` of an Expr can reach a GlobalRef, whose
# hash is not stable across processes.  A macrocall's second argument is its
# line, which `show` never prints: it is blanked, not dropped, or the next
# argument -- the whole function under a docstring -- would take its slot and
# vanish from the string.
function _strip_noise(x)
    x isa LineNumberNode && return nothing
    x isa Expr || return x
    args = Any[]
    for (i, a) in enumerate(x.args)
        if x.head === :macrocall && i == 2
            push!(args, nothing)
            continue
        end
        a isa LineNumberNode && continue
        x.head === :macrocall && a isa String && continue
        push!(args, _strip_noise(a))
    end
    Expr(x.head, args...)
end

_code_fingerprint(path::AbstractString) =
    hash(string(_strip_noise(Meta.parseall(read(path, String)))))

const _GENERATOR_FINGERPRINT =
    hash(map(f -> _code_fingerprint(joinpath(@__DIR__, f)), _GENERATOR_FILES))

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

"Namespace and version the trace key for the disk and session caches."
compute_cache_key(prob::AbstractOptimalControlProblem, trace_key=compute_trace_key(prob)) =
    (problem_name=prob.data.problem_name, trace=trace_key, generator=_GENERATOR_FINGERPRINT,
     versions=(VERSION, pkgversion(Symbolics), pkgversion(Symbolics.SymbolicUtils)))

"""
    cache_filepath(prob, key; cache_dir=DEFAULT_CACHE_DIR) -> String

`<problem_name>_<kind>_<digest>.jls`: the name for a human, the digest to make the
path unique.
"""
function cache_filepath(prob::AbstractOptimalControlProblem, key; cache_dir::String=DEFAULT_CACHE_DIR)
    fname = "$(prob.data.problem_name)_$(kind_of(prob))_$(string(hash(key), base=16)).jls"
    joinpath(cache_dir, fname)
end

cache_filepath(prob::AbstractOptimalControlProblem; cache_dir::String=DEFAULT_CACHE_DIR) =
    cache_filepath(prob, compute_cache_key(prob); cache_dir=cache_dir)

# The SESSION cache: compiled NodeCode for the life of the process, keyed on the
# disk key plus `codegen`.  Handing back the same object keeps the kernel types,
# so everything specialised on them (Polyester drivers, KA kernels) is reused.
const _SESSION_CODE = Dict{Any,NodeCode}()

"""
    load_cached_node_ast(prob; cache_dir, verbose=false, key=nothing) -> NodeAST or nothing

The stored AST on a hit, `nothing` on a miss or an unreadable file.
"""
function load_cached_node_ast(prob::AbstractOptimalControlProblem;
    cache_dir::String=DEFAULT_CACHE_DIR, verbose::Bool=false, key=nothing, ast_type=NodeAST)
    say(s) = verbose && (println(s); flush(stdout))
    t0 = time()
    key = key === nothing ? compute_cache_key(prob) : key
    fpath = cache_filepath(prob, key; cache_dir=cache_dir)
    if !isfile(fpath)
        say("  [cache miss] $(basename(fpath)) not present -- tracing")
        return nothing
    end
    ast = try
        payload = open(Serialization.deserialize, fpath, "r")
        # Checked against the payload too: the digest makes a collision unlikely,
        # not impossible.
        (payload isa NamedTuple && get(payload, :key, nothing) == key) ? payload.ast : nothing
    catch e
        say("  [cache miss] error reading $fpath: $e")
        return nothing
    end
    if ast isa ast_type
        say("  [cache hit] loaded NodeAST from $fpath in $(round(time() - t0, digits=4)) s")
        return ast
    end
    say("  [cache miss] key mismatch for $fpath")
    nothing
end

"""
    save_cached_node_ast(prob, ast; cache_dir, verbose=false, key=nothing) -> path
"""
function save_cached_node_ast(prob::AbstractOptimalControlProblem, ast::Union{NodeAST,Tuple};
    cache_dir::String=DEFAULT_CACHE_DIR, verbose::Bool=false, key=nothing)
    mkpath(cache_dir)
    key = key === nothing ? compute_cache_key(prob) : key
    fpath = cache_filepath(prob, key; cache_dir=cache_dir)
    t0 = time()
    # Written beside the target and renamed into place, so another process never
    # reads a half-written file (`mv` is a rename within one directory).
    tmp, io = mktemp(cache_dir; cleanup=false)
    try
        Serialization.serialize(io, (key=key, ast=ast))
        close(io)
        mv(tmp, fpath; force=true)
    catch
        close(io)
        rm(tmp; force=true)
        rethrow()
    end
    verbose && println("  [cache saved] wrote NodeAST to $fpath in $(round(time() - t0, digits=4)) s")
    fpath
end

"""
    materialize_node_code(ast::NodeAST, trace_key; codegen::Symbol=:eval, eltype::Type{<:AbstractFloat}=Float64) -> NodeCode

Compile the stored `Expr` trees: `:eval` gives isbits functions (GPU and CPU),
`:rgf` RuntimeGeneratedFunctions (CPU only).  `Float64` literals in the AST are
converted to `eltype` so `Float32` / Metal kernels contain no `Float64` constants.
"""
function materialize_node_code(ast::NodeAST, trace_key; codegen::Symbol=:eval,
    eltype::Type{<:AbstractFloat}=Float64)
    t0 = time()
    cc(ex) = _compile_expr(ex, codegen, eltype)
    t = ast.tail_ast
    tail = t === nothing ? nothing :
           TailCode(t.nv, t.nr, t.nin, cc(t.res_expr), cc(t.jac_expr), cc(t.hes_expr),
               t.jrow, t.jcol, t.hrow, t.hcol)
    o = ast.obj_ast
    obj = ObjectiveCode(cc(o.l_val_expr), cc(o.l_grad_expr), cc(o.l_hexpr),
        o.l_hrow, o.l_hcol, cc(o.phi_val_expr), cc(o.phi_grad_expr), cc(o.phi_hexpr),
        o.phi_hrow, o.phi_hcol)
    res!, jac!, hess! = cc(ast.res_expr), cc(ast.jac_expr), cc(ast.hes_expr)
    times = merge(ast.times, (materialize=time() - t0, strategy=codegen, eltype=eltype))
    NodeCode(ast.layout, res!, jac!, hess!, tail, obj, times, trace_key)
end

# `<name>_<kind>_<hex digest>.jls`, matched exactly so "arm" does not also match
# "arm_2".
_is_cache_file(f, name) =
    occursin(Regex("^" * (name === nothing ? ".+" : "\\Q$name\\E") *
                   "_(det|sooc|soffc)_[0-9a-f]+\\.jls\$"), f)

"""
    clear_cache!(problem_name=nothing; cache_dir=DEFAULT_CACHE_DIR)

Remove cached ASTs, and the matching compiled code held for this session; only
those of `problem_name` when it is given.
"""
function clear_cache!(problem_name::Union{Nothing,String}=nothing; cache_dir::String=DEFAULT_CACHE_DIR)
    lock(_POINT_LOCK) do
        filter!(kv -> problem_name !== nothing && first(kv).problem_name != problem_name, _POINT_CODE)
    end
    for k in collect(keys(Midpoint.traces))
        (problem_name === nothing || k.problem_name == problem_name) && delete!(Midpoint.traces, k)
    end
    for k in collect(keys(_SESSION_CODE))
        (problem_name === nothing || first(k).problem_name == problem_name) &&
            delete!(_SESSION_CODE, k)
    end
    isdir(cache_dir) || return
    for f in readdir(cache_dir)
        _is_cache_file(f, problem_name) || continue
        rm(joinpath(cache_dir, f); force=true)
        println("  [cache cleared] removed $(joinpath(cache_dir, f))")
    end
end
