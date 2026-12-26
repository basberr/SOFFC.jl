# Convert toolbox control guesses into the stage samples and nodal states
# required by the selected transcription.

function _initial_guess(prob, init, guess, method, tf_guess)
    isnothing(init) && return guess
    isnothing(guess) || throw(ArgumentError("provide either init or guess"))
    build_iniguess(prob, init; method, tf_guess)
end

function _control_endpoint(u, nu)
    u isa Real && return fill(Float64(u), nu)
    u isa AbstractVector && length(u) == nu ||
        throw(DimensionMismatch("a control endpoint must be a scalar or a vector of length $nu"))
    Float64.(u)
end

function _control_samples(d, init, midpoint)
    nu, N = d.nu, d.N
    if init isa AbstractMatrix
        if size(init) == (nu, N-1)
            return clamp.(Float64.(init), d.u_lb, d.u_ub)
        end
        size(init) == (nu, N) || throw(DimensionMismatch(
            "init expects $nu × $N node controls or $nu × $(N-1) stage controls"))
        nodes = Float64.(init)
    elseif init isa NTuple{2,Any}
        a, b = _control_endpoint.(init, nu)
        nodes = a .+ (b .- a) .* range(0., 1.; length=N)'
    elseif init isa Union{Real,AbstractVector}
        u = clamp.(_control_endpoint(init, nu), d.u_lb, d.u_ub)
        return repeat(u, 1, N-1)
    else
        throw(ArgumentError("init expects a solution, a trajectory NamedTuple, a scalar, a control vector, (u0, uf), or a control matrix"))
    end
    # Match ContinuousTimeSOFFC: clamp node samples before averaging.
    nodes = clamp.(nodes, d.u_lb, d.u_ub)
    midpoint ? (nodes[:,1:end-1] + nodes[:,2:end]) / 2 : nodes[:,2:end]
end

"""
    build_iniguess(prob, init; method=:full_kkt, tf_guess=nothing)

Return a trajectory suitable for `solve`, `build_solver` or `solve_chance`.
A scalar or length-`nu` vector supplies constant controls. A pair `(u0, uf)`
interpolates scalar or vector endpoints at the N state nodes. A `nu × N`
matrix gives the nodes directly. Full KKT takes the right endpoints and
reduced KKT averages adjacent controls. A `nu × (N-1)` matrix already holds
stage samples. The mean rollout uses the same discretization as the solve.

Native solutions and trajectory named tuples pass through unchanged.
"""
function build_iniguess(prob::AbstractOptimalControlProblem, init; method=:full_kkt, tf_guess=nothing)
    init isa Union{Solution,NamedTuple} && return init
    init === :file && throw(ArgumentError("use ContinuousTimeSOFFC.solve!(cfg; init=:file) to load a toolbox trajectory"))
    method in (:full_kkt, :reduced_kkt) || throw(ArgumentError("unknown KKT method $method"))
    d = prob.data
    midpoint = method === :reduced_kkt
    u = _control_samples(d, init, midpoint)
    tf = _free_time(d) ? clamp(something(tf_guess, d.T), d.Tmin, d.Tmax) : d.T
    isfinite(tf) || throw(ArgumentError("tf_guess must be finite"))
    x, failed = _mean_roll(prob, u, tf / (d.N-1); midpoint)
    failed == 0 || @warn "Mean initialization did not converge on $failed intervals."
    x = clamp.(x, d.x_lb, d.x_ub)
    midpoint ? (; x, u, tf) : complete_guess(prob, x, u; tf)
end
