"""
    saveload(filename; kwargs...)

Save or load a warm-start trajectory from a JLD2 file.

**Load mode** (called without `xopt`): pass only `filename` (and optionally
`isSoffc`, `prefix`).  Returns `(xopt, uopt, tsopt, popt)` for a `Det` or
`Sooc` file (`popt`, the open-loop covariance `vech(P)`, is `nothing` for a
`Det`) or `(xopt, uopt, tsopt, Kopt, Lopt, sopt, popt, σopt)` for a `Soffc`
file.  If the exact file is not found, the nearest file of the same kind (by
edit distance) in `iniguess/` is loaded as a fallback.  All values are
`nothing` when no file is found.

**Save mode** (called with `xopt`, `uopt`, `tsopt` keyword arguments, and
`popt` for a `Sooc` or `Soffc`): writes the trajectory to `filename` and
returns `nothing`.

# Arguments

- `filename`  : path to the JLD2 file (typically inside the `iniguess/` directory)
- `isSoffc`   : `true` to also save/load LQG fields `Kopt`, `Lopt`, `sopt`, `σopt`
- `prefix`    : problem-name prefix used when searching for the nearest fallback file
"""
function saveload(filename; xopt=nothing, uopt=nothing, tsopt=nothing, popt=nothing,
                            isSoffc::Bool=false, prefix::String="",
                            Kopt=nothing, Lopt=nothing, sopt=nothing, σopt=nothing)

    # -------------------- SAVE part
    if !isnothing(xopt)
        mkpath(dirname(filename))
        data = Dict{String,Any}("xopt" => xopt, "uopt" => uopt, "tsopt" => tsopt)
        isnothing(popt) || (data["popt"] = popt)
        isSoffc && merge!(data, Dict("Kopt" => Kopt, "Lopt" => Lopt, "sopt" => sopt, "σopt" => σopt))
        JLD2.save(filename, data)
        return nothing
    end

    # -------------------- LOAD part

    # nearest-file fallback among files of the same kind (_det/_sooc/_soffc)
    m = match(r"_(det|sooc|soffc)\.jld2$", filename)
    suffix = m === nothing ? (isSoffc ? "_soffc.jld2" : "_sooc.jld2") : m.match

    # Nearest file name as fallback; nothing on any error
    function nearest_file()
        try
            all_files = readdir(DIR_REF[] * "/iniguess")
            matching  = filter(f -> startswith(f, prefix) && endswith(f, suffix), all_files)
            name, _   = findnearest(basename(filename), matching, Levenshtein())
            DIR_REF[] * "/iniguess/" * name
        catch
            nothing
        end
    end

    # Contents of `path`, or nothing if the file is absent
    try_load(path) = isfile(path) ? JLD2.load(path) : nothing

    d = try_load(filename)
    if d !== nothing
        @info "Exact file loaded: $filename"
    elseif (nearestfile = nearest_file()) !== nothing && (d = try_load(nearestfile)) !== nothing
        @info "Nearest file loaded: $nearestfile"
    else
        @info "No file found"
        d = Dict{String,Any}()
    end

    get_(k) = get(d, k, nothing)
    return isSoffc ?
        (get_("xopt"), get_("uopt"), get_("tsopt"), get_("Kopt"), get_("Lopt"), get_("sopt"), get_("popt"), get_("σopt")) :
        (get_("xopt"), get_("uopt"), get_("tsopt"), get_("popt"))
end
