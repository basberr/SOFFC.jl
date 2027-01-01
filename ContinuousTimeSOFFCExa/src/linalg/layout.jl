# Locate moment variables and constraints in the KKT system, including terminal
# and lifted blocks.

# Stage of each extra nominal or chance constraint and of each MadNLP inequality slack.
# Zero marks a row coupling both endpoints.
struct StateStages
    rows::Vector{Int}
    slacks::Vector{Int}
end
StateStages() = StateStages(Int[], Int[])
_has_interior(stages, M) = any(i -> 0 < i < M, stages.rows)

"""
    SweepLayout

Where the P/S blocks sit in MadNLP's KKT order: variables `1:nvar`, then rows
(`nvar + r`).  Built from an `Engine` by [`sweep_layout`](@ref).
"""
struct SweepLayout
    covariance::Bool
    n::Int                        # KKT size, nvar + ncon
    nvar::Int
    nx::Int
    np::Int
    M::Int
    nnode::Int
    nrow::Int
    gains::UnitRange{Int}         # gain variables relative to the stage's first column
    vP::Vector{UnitRange{Int}}    # P variables of block b (empty without P)
    rP::Vector{UnitRange{Int}}    # P rows of stage b
    vS::Vector{UnitRange{Int}}    # S variables of block b (empty without S)
    rS::Vector{UnitRange{Int}}    # S rows of stage b
    vT::UnitRange{Int}            # the tail s_N (empty without a tail)
    rT::UnitRange{Int}            # the tail rows
    coupled::Bool                 # noise_order = 1: the P rows also read Σ of their stage
    vW::Vector{UnitRange{Int}}    # noise_order = 1 with W lifted (H(x)): W variables of block b,
    rW::Vector{UnitRange{Int}}    # and its rows, which read P + Σ (empty otherwise)
    events::StateStages
end

"""
    sweep_layout(e::Engine) -> SweepLayout

The KKT index ranges of every P/S block, from the node layout.  Row order inside
a stage is [x | P | S | t_f | defining rows] (`build_node_code`).
"""
# MadNLP inserts one primal slack per inequality before all dual rows.
# Additional state rows follow the flow and terminal moment rows.
function sweep_layout(e::Engine, events=StateStages())
    nslack = length(events.slacks)
    ncon = e.ncon + length(events.rows)
    c = e.code
    nx, np, M, nnode, nrow, nvar = e.nx, e.npx, e.M, e.nnode, e.nrow, e.nvar + nslack
    oPr = nx                                  # first P row after the x rows
    oSr = nx + (e.hasP ? np : 0)
    vP = e.hasP ? [(b-1)*nnode+c.oP .+ (1:np) for b in 1:M] : UnitRange{Int}[]
    rP = e.hasP ? [nvar + (b-1)*nrow + oPr .+ (1:np) for b in 1:M] : UnitRange{Int}[]
    vS = e.hasW ? [(b-1)*nnode+c.oS .+ (1:np) for b in 1:M] : UnitRange{Int}[]
    rS = e.hasW ? [nvar + (b-1)*nrow + oSr .+ (1:np) for b in 1:M] : UnitRange{Int}[]
    vT = e.otail == 0 ? (1:0) : e.otail .+ (1:np)
    rT = e.otail == 0 ? (1:0) : nvar + e.rtail .+ (1:np)
    # noise_order = 1 with a state-dependent H: W̃ = E[H H']^-1 is lifted and its rows read
    # P + Σ, so W joins z (the third part of each stage block, sweeps/coupled.jl).  Its rows
    # come after the lifted and C rows among the defining rows, before R's.
    nw = _noise1(e.prob) && e.hasW ? c.nw2 : 0
    oWr = c.nflow - c.nr2 - c.nw2
    vW = nw > 0 ? [(b-1)*nnode+c.ow .+ (1:nw) for b in 1:M] : UnitRange{Int}[]
    rW = nw > 0 ? [nvar + (b-1)*nrow + oWr .+ (1:nw) for b in 1:M] : UnitRange{Int}[]
    gains = c.ou+e.nu+1:c.oxd
    SweepLayout(_covariance(e.prob), nvar + ncon, nvar, nx, np, M, nnode, nrow, gains,
        vP, rP, vS, rS, vT, rT, _noise1(e.prob), vW, rW, events)
end
