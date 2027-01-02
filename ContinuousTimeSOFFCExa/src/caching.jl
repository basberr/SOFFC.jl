# Manage session and disk caches for generated kernels. Full and reduced KKT
# share the node cache and use the same generator fingerprint.

"""
Where traced ASTs are stored: `ContinuousTimeSOFFCExa/` in the user's cache
directory, `\$XDG_CACHE_HOME` when set, `~/.cache` otherwise.  Never inside the
package, which `Pkg.add` installs read-only.
"""
const DEFAULT_CACHE_DIR = joinpath(
    let x = get(ENV, "XDG_CACHE_HOME", "")
        isempty(x) ? joinpath(homedir(), ".cache") : x
    end, "ContinuousTimeSOFFCExa")

# The source files that shape the AST.  Their code (not comments or docstrings)
# is part of the cache key, so editing the generator invalidates old traces.
# Files that only consume the AST are left out.
const _GENERATOR_FILES = (
    "problems.jl", "utils.jl", "symbolic/nodecode.jl", "symbolic/coefficients.jl",
    "symbolic/weights.jl", "symbolic/moments.jl", "symbolic/build.jl",
    "symbolic/codegen.jl", "symbolic/trace_key.jl",
)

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

"Namespace and version the trace key for the disk and session caches."
compute_cache_key(prob::AbstractOptimalControlProblem, trace_key=compute_trace_key(prob); codegen=:rgf) =
    (problem_name=prob.data.problem_name, trace=trace_key, generator=_GENERATOR_FINGERPRINT,
     factored=_factor_moments(prob, codegen),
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
const _CODE_LOCK = ReentrantLock()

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
    build_node_code(prob; verbose=false, codegen=:rgf, use_cache=true, cache_dir) -> NodeCode

Trace the node-local flow constraints and the objective, and emit their kernels.

The descriptor equations are linear in the lifted variables at fixed state,
control, time and parameters. Lifting avoids a symbolic solve with the mass
matrix.
"""
function build_node_code(prob::AbstractOptimalControlProblem;
    verbose::Bool=false, codegen::Symbol=:rgf,
    eltype::Type{<:AbstractFloat}=Float64,
    use_cache::Bool=true, cache_dir::String=DEFAULT_CACHE_DIR)

    # Every NodeCode carries its provenance, including code traced without a cache.
    trace_key = compute_trace_key(prob)
    use_cache || return _build_node_code(prob, trace_key, nothing, verbose, codegen, eltype, cache_dir)
    key = compute_cache_key(prob, trace_key; codegen)
    lock(_CODE_LOCK) do
        _build_node_code(prob, trace_key, key, verbose, codegen, eltype, cache_dir)
    end
end

function _build_node_code(prob, trace_key, key, verbose, codegen, eltype, cache_dir)
    if key !== nothing
        hit = get(_SESSION_CODE, (key, codegen, eltype), nothing)
        if hit !== nothing
            verbose && (println("  [session hit] reusing compiled node code for ",
                prob.data.problem_name, " :", kind_of(prob),
                " (codegen = :", codegen, ", eltype = ", eltype, ")");
                flush(stdout))
            return hit
        end
        cached_ast = load_cached_node_ast(prob; cache_dir=cache_dir, verbose=verbose, key=key)
        cached_ast !== nothing &&
            return _SESSION_CODE[(key, codegen, eltype)] = materialize_node_code(
                cached_ast, key.trace; codegen=codegen, eltype=eltype)
    end

    ast = _trace_node_ast(prob, verbose; factored=_factor_moments(prob, codegen))
    cd = materialize_node_code(ast, trace_key; codegen=codegen, eltype=eltype)
    key === nothing && return cd
    save_cached_node_ast(prob, ast; cache_dir=cache_dir, verbose=verbose, key=key)
    _SESSION_CODE[(key, codegen, eltype)] = cd
end

# Cache by the same symbolic trace as NodeCode, never by parameter values.
const _POINT_CODE = Dict{Any, Any}()
const _POINT_LOCK = ReentrantLock()

function _point_code(build, prob, trace)
    key = (; problem_name=prob.data.problem_name, trace, build)
    lock(_POINT_LOCK) do
        get!(_POINT_CODE, key) do
            _build_point_code(build, prob)
        end
    end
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
    lock(_CODE_LOCK) do
        # Both session caches key compiled kernels by (trace key, options...).
        keep(entry) = problem_name !== nothing && first(entry.first).problem_name != problem_name
        filter!(keep, Midpoint.traces)
        filter!(keep, _SESSION_CODE)
        isdir(cache_dir) || return
        for f in readdir(cache_dir)
            _is_cache_file(f, problem_name) || continue
            rm(joinpath(cache_dir, f); force=true)
            println("  [cache cleared] removed $(joinpath(cache_dir, f))")
        end
    end
end
