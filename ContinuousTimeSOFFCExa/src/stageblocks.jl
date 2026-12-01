# =============================================================================
# stageblocks.jl --- the stage-block algebra shared by the coupled sweeps
# (sweeps_coupled.jl), the moment Newton (momentblocks.jl) and the gain recursion
# (gainstart.jl)
# =============================================================================
#
# Under noise_order = 1 a stage block of J_zz is
#
#     D_b = [ Lyap(F_P) + E_PP    E_PΣ      ]     rows [P; Σ] x variables [P; Σ]
#           [ cross_b              Lyap(F_Σ) ]
#
# D0 (D without E) is block lower triangular: two Lyapunov solves and the cross
# product.  E has few nonzero rows R, so with U the unit columns of R and V = E[R, :]
# (Woodbury):
#
#     D^-1 = D0^-1 - Z C^-1 V D0^-1,          Z = D0^-1 U,   C = I + V Z
#     D^-T = D0^-T - D0^-T V' C^-T U' D0^-T
#
# The three users store D0 differently (the sweeps on K's own entries and Schur forms,
# the moment Newton on dense stage blocks), so what is shared is the algebra: the
# Lyapunov operator's entries, from which both read E, and the Woodbury steps.  The
# Lyapunov solves themselves are `_lyap!` (sweeps_lyap.jl), whose small Schur-block inverses
# are orientation-specific: a user that solves both ways keeps both (`_small_invs!`
# with transposed = false and true).
# =============================================================================

# The vech entry (row (a, c), column (l, m)) of the Lyapunov operator X -> F X + X F',
# F(i, k) the entry accessor
@inline function _lyap_entry(F::Fn, a, c, l, m) where {Fn}
    if l != m
        (c == m ? F(a, l) : 0.0) + (c == l ? F(a, m) : 0.0) +
            (a == l ? F(c, m) : 0.0) + (a == m ? F(c, l) : 0.0)
    else
        (c == l ? F(a, l) : 0.0) + (a == l ? F(c, l) : 0.0)
    end
end

# loc <- D^-1 t, given loc = D0^-1 t: the Woodbury correction on the r = nr rows of E
# (V: E's rows, Z = D0^-1 U, F = lu(I + V Z); w: scratch, length >= nr).  nr is passed
# because V, Z keep the shape of the last stage factorisation with rows.
@inline function _woodbury!(loc, V, Z, F, w, nr::Int)
    nr == 0 && return loc
    wv = view(w, 1:nr)
    mul!(wv, view(V, 1:nr, :), loc)
    ldiv!(F, wv)
    mul!(loc, view(Z, :, 1:nr), wv, -1.0, 1.0)
end

# The transposed correction's coefficients, given loc = D0^-T t:
# s = C^-T (D0^-T t)[R] in view(w, 1:length(R)).  D^-T t = loc - D0^-T V' s: a user that
# stores Zt = D0^-T V' applies `loc -= Zt s`; one that does not solves once more.
@inline function _woodbury_t_coef!(w, loc, R, F)
    s = view(w, 1:length(R))
    @inbounds for i in eachindex(R); s[i] = loc[R[i]]; end
    ldiv!(transpose(F), s)
end
