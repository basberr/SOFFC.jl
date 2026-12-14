# =============================================================================
# riccati.jl --- Scheme-compatible discrete Riccati and Lyapunov solvers for SOFFC
#
# Solves continuous-time estimation and control matrix differential equations
# using scheme-exact Newton-Sylvester iterations matching each discretization
# scheme (:euler, :euler_implicit, :trapz, and orthogonal collocation:
# :gaussradau, :gausslegendre, :gaussradau_backward) to machine precision.
#
# MATHEMATICAL OVERVIEW:
# ─────────────────────────────────────────────────────────────────────────────
# 1. Estimation Riccati Equation (Kalman-Bucy filter error covariance P(t)):
#      dP/dt = A*P + P*A' - P*C'*inv(H*H')*C*P + G*G',    P(0) = P0
#    Kalman filter gain:
#      K(t)  = P(t)*C(t)'*inv(H(t)*H(t)')
#    When C = 0 (e.g. open-loop / SOOC), the quadratic measurement term drops out,
#    yielding the linear continuous Lyapunov differential equation:
#      dP/dt = A*P + P*A' + G*G'
#
# 2. Control Riccati Equation (cost-to-go S(t)):
#      -dS/dt = A'*S + S*A - S*B*inv(R)*B'*S + Q,   S(T) = Qf
#    Optimal state-feedback gain:
#      L(t)   = inv(R(t))*B(t)'*S(t)
#    (equivalently, S solves the closed-loop Lyapunov equation
#     -dS/dt = ACL'*S + S*ACL + L'*R*L + Q with ACL = A - B*L)
#
# 3. State Estimate Covariance Lyapunov Equation (Σ(t)):
#    For chance-constrained SOFFC, total state covariance is Cov(x) = Σ + P,
#    where Σ(t) = Cov(x̂(t)) tracks the dispersion of state estimates driven by
#    measurement innovation noise P*V*P = K*(H*H')*K':
#      dΣ/dt   = ACL*Σ + Σ*ACL' + P*C'*inv(H*H')*C*P,     Σ(0) = 0
#
# 4. Discrete Transcription & Newton-Sylvester Steps:
#    Each implicit time step or collocation node requires solving:
#      R(X) = X - Xref - h * flow(X) = 0
#    where flow(X) = A*X + X*A' - X*V*X + W.
#
# 5. Collocation Stage Equations (simplified Newton, RADAU5-style):
#    Collocation couples all Nc nodes in each mesh interval:
#      X_j = X_boundary + ts * sum_m A_IRK[j, m] * flow(X_m)
#    The coupled system is solved per mesh with a frozen mean Jacobian; the
#    eigendecomposition A_IRK = T Λ T⁻¹ decouples each Newton step into Nc
#    Sylvester equations (see `_solve_colloc_mesh!`).
# =============================================================================

# ─────────────────────────────────────────────────────────────────────────────
# Matrix utilities & single-step solvers
# ─────────────────────────────────────────────────────────────────────────────

# Note: Positive semi-definite projection uses `make_psd(A, 0.0)` from `utils.jl`.
# Unlike make_psd's default ϵ=1e-8 for strict positive definiteness, Riccati and Lyapunov
# matrices can legitimately have exact zero eigenvalues (e.g. Σ(0) = 0 or singular stage
# cost Q), so an exact floor of 0.0 is used.

"""
    _flow_interval_fallback(flow_fn, rate_fn, X0, dt; safety=0.1, maxsteps=20_000)

Adaptive forward sub-stepping integration fallback used when Newton-Sylvester
iterations fail to converge on a stiff or large step.
"""
function _flow_interval_fallback(flow_fn, rate_fn, X0::AbstractMatrix{Float64}, dt::Float64;
    safety::Float64=0.1, maxsteps::Int=20_000)
    X = copy(X0)
    s = 0.0
    k = 0
    while s < dt && k < maxsteps
        ds = min(dt - s, safety / max(rate_fn(X), 1e-12))
        Xn = X .+ ds .* flow_fn(X)
        X = (Xn .+ Xn') ./ 2
        all(isfinite, X) || return (X, false)
        s += ds
        k += 1
    end
    return (X, s >= dt)
end

# Collapse a flow integration into its reported mesh residual. A failed adaptive
# sub-stepping fallback (non-finite, or `maxsteps` exhausted before covering the
# step) leaves a matrix that is *silently plausible* — often finite but simply
# not integrated to the end of the interval. Returning Inf makes that state
# unmistakable to callers, which treat a non-finite residual as divergence.
function _flow_return(max_mesh_res::Float64, fallback_failures::Int)
    fallback_failures == 0 && return max_mesh_res
    @warn "Riccati/Lyapunov sub-stepping fallback failed to cover $(fallback_failures) " *
          "interval(s) (stiff dynamics or too coarse a grid). The affected steps are " *
          "not integrated to completion; reporting a non-finite residual so the caller " *
          "falls back to the continuous ODE solution."
    return Inf
end

"""
    _newton_riccati_step(res_fn, jac_fn, X0; rtol=1e-11, maxit=60)

Solve the discrete implicit Riccati/Lyapunov matrix root problem R(X) = 0 via Newton's method.

Given residual R(X) = X - Xref - h * flow(X) = 0 with flow(X) = A*X + X*A' - X*V*X + W:
The Fréchet derivative of flow in direction Δ is:
    Dflow(X)[Δ] = (A - X*V)*Δ + Δ*(A - X*V)'
Thus the linearized residual R(X + Δ) ≈ R(X) + DR(X)[Δ] = 0 is:
    Δ - h*(A - X*V)*Δ - h*Δ*(A - X*V)' = -R(X)
Dividing by 2 and defining jac = h*(A - X*V) = jac_fn(X) and L = 0.5*I - jac:
    L*Δ + Δ*L' = -R(X)
Solving the Sylvester equation L*D + D*L' = R(X) with `LinearAlgebra.sylvester`
gives the Newton search direction D. Backtracking Armijo line search ensures
monotone residual norm reduction ||R(X + α*D)|| < ||R(X)|| to machine precision.
"""
function _newton_riccati_step(res_fn, jac_fn, X0::AbstractMatrix{Float64};
    rtol::Float64=1e-11, maxit::Int=60)
    X = copy(X0)
    scale = max(1.0, norm(X0))
    tol = rtol * scale
    R = res_fn(X)
    nR = norm(R)

    for _ in 1:maxit
        nR <= tol && return (X, true)

        # Sylvester matrix: L = 0.5*I - h*(A - X*V)
        L = Matrix(0.5I, size(X)) .- jac_fn(X)
        D = try
            sylvester(L, Matrix(L'), R)
        catch
            return (X, false)
        end
        all(isfinite, D) || return (X, false)

        alpha = 1.0
        moved = false
        for _ in 1:25
            Xn = X .+ alpha .* D
            Xn = (Xn .+ Xn') ./ 2
            Rn = res_fn(Xn)
            nn = norm(Rn)
            if isfinite(nn) && nn < nR
                X = Xn
                R = Rn
                nR = nn
                moved = true
                break
            end
            alpha /= 2
        end
        moved || break
    end

    return (X, nR <= tol)
end

# ─────────────────────────────────────────────────────────────────────────────
# Coupled collocation stage solver
# ─────────────────────────────────────────────────────────────────────────────

"""
    _stage_eigen(MU)

Eigendecomposition `MU = T * Diagonal(λ) * inv(T)` of the stage-coupling matrix restricted
to the unknown nodes of a mesh. `ok` is false when `MU` is empty or `T` is ill-conditioned.
"""
function _stage_eigen(MU::AbstractMatrix{Float64})
    isempty(MU) && return (λ=ComplexF64[], T=zeros(ComplexF64, 0, 0), Tinv=zeros(ComplexF64, 0, 0), ok=false)
    E = eigen(MU)
    T = Matrix{ComplexF64}(E.vectors)
    κ = cond(T)
    return (λ=ComplexF64.(E.values), T=T, Tinv=inv(T), ok=isfinite(κ) && κ < 1e8)
end

"""
    _solve_colloc_mesh!(X, cols, unk, M, Xb, ts, flow_fn, jac_fn, eig; rtol=1e-12, maxit=50)

Solve the coupled collocation equations of one mesh,

    Fᵢ = X[cols[unk[i]]] - Xb - ts * Σₘ M[i,m] * flow(X[cols[m]]) = 0,    i = 1..s,

for the s = length(unk) unknown nodes; nodes `cols[m]`, m ∉ unk, are given.

With 𝓛ₘ(Δ) = JₘΔ + ΔJₘ' and Jₘ = jac_fn(Xₘ, cols[m], 1), the Newton system is

    Δᵢ - ts * Σₘ M[i,m] * 𝓛ₘ(Δₘ) = -Fᵢ.

Simplified Newton (Hairer & Wanner, RADAU5): freeze 𝓛ₘ ≈ 𝓛̄ built from the mean Jacobian
J̄ over the unknown nodes and diagonalise M[:, unk] = T Λ T⁻¹ (`eig`). The change of
variables Δ̃ = (T⁻¹ ⊗ I)Δ, F̃ = (T⁻¹ ⊗ I)F decouples the system into s Sylvester equations

    (I/2 - ts λₖ J̄) Δ̃ₖ + Δ̃ₖ (I/2 - ts λₖ J̄)ᵀ = -F̃ₖ    (transpose, not adjoint).

The residual is exact, so the fixed point is the exact collocation solution; the
contraction factor is O(ts ‖Jₘ - J̄‖), independent of the stiffness ts ‖J̄‖. If the
iteration fails to contract, full Newton on the coupled system (exact Jacobians,
Kronecker form, backtracking on ‖F‖) takes over.

Returns the relative residual maxᵢ ‖Fᵢ‖ / max(1, maxᵢ ‖Xᵢ‖), taking the maximum of the
pre- and post-PSD-projection residuals so that any perturbation introduced by `make_psd`
is surfaced to the caller.
"""
function _solve_colloc_mesh!(X::Vector{<:AbstractMatrix}, cols, unk, M::AbstractMatrix{Float64},
    Xb::AbstractMatrix, ts::Float64, flow_fn, jac_fn, eig;
    rtol::Float64=1e-12, maxit::Int=50)
    s = length(unk)
    s == 0 && return 0.0
    n = size(Xb, 1)
    idx = [cols[m] for m in unk]

    # ts * Σ_{m ∉ unk} M[i,m] * flow(X_m): constant during the solve
    Fknown = [zeros(n, n) for _ in 1:s]
    for m in setdiff(eachindex(cols), unk)
        fm = flow_fn(X[cols[m]], cols[m])
        for i in 1:s
            Fknown[i] .+= (ts * M[i, m]) .* fm
        end
    end

    function residual(Xu)
        f = [flow_fn(Xu[l], idx[l]) for l in 1:s]
        return [Xu[i] .- Xb .- Fknown[i] .- ts .* sum(M[i, unk[l]] .* f[l] for l in 1:s) for i in 1:s]
    end
    symm(Y) = (Y .+ Y') ./ 2

    Xu = [Matrix{Float64}(X[j]) for j in idx]
    F = residual(Xu)
    nF = maximum(norm, F)
    tol() = rtol * max(1.0, maximum(norm, Xu))

    # Simplified Newton, decoupled by the eigenvectors of M[:, unk]
    if eig.ok
        (; λ, T, Tinv) = eig
        for _ in 1:maxit
            nF <= tol() && break
            Jbar = sum(jac_fn(Xu[l], idx[l], 1.0) for l in 1:s) ./ s
            Ft = [sum(Tinv[k, i] .* F[i] for i in 1:s) for k in 1:s]
            Dt = map(1:s) do k
                L = Matrix{ComplexF64}(0.5I, n, n) .- (ts * λ[k]) .* Jbar
                sylvester(L, Matrix(transpose(L)), Ft[k])
            end
            Xn = [symm(Xu[i] .+ real.(sum(T[i, k] .* Dt[k] for k in 1:s))) for i in 1:s]
            Fn = residual(Xn)
            nFn = maximum(norm, Fn)
            (isfinite(nFn) && nFn < nF) || break
            Xu, F, nF = Xn, Fn, nFn
        end
    end

    # Full Newton: vec(JΔ + ΔJ') = (I ⊗ J + J ⊗ I) vec(Δ)
    if nF > tol()
        m2 = n * n
        In = Matrix{Float64}(I, n, n)
        blk(i) = (i-1)*m2+1:i*m2
        for _ in 1:maxit
            nF <= tol() && break
            K = map(1:s) do l
                J = jac_fn(Xu[l], idx[l], 1.0)
                kron(In, J) .+ kron(J, In)
            end
            Jac = Matrix{Float64}(I, s * m2, s * m2)
            for i in 1:s, l in 1:s
                Jac[blk(i), blk(l)] .-= (ts * M[i, unk[l]]) .* K[l]
            end
            d = try
                Jac \ (-reduce(vcat, vec.(F)))
            catch
                break
            end
            all(isfinite, d) || break
            α = 1.0
            moved = false
            for _ in 1:25
                Xn = [symm(Xu[i] .+ α .* reshape(d[blk(i)], n, n)) for i in 1:s]
                Fn = residual(Xn)
                nFn = maximum(norm, Fn)
                if isfinite(nFn) && nFn < nF
                    Xu, F, nF = Xn, Fn, nFn
                    moved = true
                    break
                end
                α /= 2
            end
            moved || break
        end
    end

    Xp = [make_psd(Xu[i], 0.0) for i in 1:s]
    for i in 1:s
        X[idx[i]] .= Xp[i]
    end
    nF_post = maximum(norm, residual(Xp))
    return max(nF, nF_post) / max(1.0, maximum(norm, Xp))
end

# ─────────────────────────────────────────────────────────────────────────────
# Core Scheme-Compatible Discrete Matrix Flow Integrators
# ─────────────────────────────────────────────────────────────────────────────

"""
    _solve_discrete_forward_flow!(X, tspan, flow_fn, jac_fn, X0, disc, colloc; rate_fn=nothing)

Integrate matrix differential equation dX/dt = flow(X, t) forward from X(t1) = X0
matching the NLP discretization scheme (`:euler`, `:euler_implicit`, `:trapz`, or collocation).
Unified core for estimation Riccati (P), state estimate covariance (Σ), and open-loop Lyapunov.
"""
function _solve_discrete_forward_flow!(X::Vector{<:AbstractMatrix}, tspan::AbstractVector,
    flow_fn, jac_fn, X0::AbstractMatrix, disc::Symbol,
    colloc::Union{Nothing,OrthogonalCollocation}=nothing;
    rate_fn=nothing)
    N = length(tspan)
    X[1] .= Matrix(float.(X0))

    max_mesh_res = 0.0
    fallback_failures = 0

    if disc == :euler
        # Explicit Euler: X_{j+1} = X_j + dt * flow(X_j, j)
        for j in 1:N-1
            dt = tspan[j+1] - tspan[j]
            X[j+1] .= make_psd(X[j] .+ dt .* flow_fn(X[j], j), 0.0)
        end

    elseif disc == :euler_implicit
        # Implicit Euler: X_{j+1} - X_j - dt * flow(X_{j+1}, j+1) = 0
        for j in 1:N-1
            dt = tspan[j+1] - tspan[j]
            res(X_next) = X_next .- X[j] .- dt .* flow_fn(X_next, j + 1)
            jac(X_next) = jac_fn(X_next, j + 1, dt)
            X_next, ok = _newton_riccati_step(res, jac, X[j+1])
            if !ok && !isnothing(rate_fn)
                X_next, ok_fb = _flow_interval_fallback(X_val -> flow_fn(X_val, j + 1), X_val -> rate_fn(X_val, j + 1), X[j], dt)
                ok_fb || (fallback_failures += 1)
            end
            X[j+1] .= make_psd(X_next, 0.0)
        end

    elseif disc == :trapz
        # Trapezoidal rule: X_{j+1} - [X_j + 0.5*dt*flow(X_j, j)] - 0.5*dt*flow(X_{j+1}, j+1) = 0
        for j in 1:N-1
            dt = tspan[j+1] - tspan[j]
            h = 0.5 * dt
            Xref = X[j] .+ h .* flow_fn(X[j], j)
            res(X_next) = X_next .- Xref .- h .* flow_fn(X_next, j + 1)
            jac(X_next) = jac_fn(X_next, j + 1, h)
            X_next, ok = _newton_riccati_step(res, jac, X[j+1])
            if !ok && !isnothing(rate_fn)
                X_next, ok_fb = _flow_interval_fallback(X_val -> flow_fn(X_val, j + 1), X_val -> rate_fn(X_val, j + 1), X[j], dt)
                ok_fb || (fallback_failures += 1)
            end
            X[j+1] .= make_psd(X_next, 0.0)
        end

    elseif is_colloc(disc)
        # Orthogonal collocation: Σₘ D[j,m] X_m = ts * flow(X_j) at each collocation node.
        # Inverting the block of D acting on the unknown nodes gives the implicit
        # Runge-Kutta form  X_j = X_boundary + ts * Σₘ M[j,m] * flow(X_m),
        # solved for all nodes of a mesh at once by `_solve_colloc_mesh!`.
        (; D, Nnodes, Nmeshes, w, get_col, get_range) = colloc
        ts = (tspan[end] - tspan[1]) / (2 * Nmeshes)

        AIRK = inv(D[:, 2:Nnodes+1])
        if colloc.direction == :backward
            # :gaussradau_backward: node 1 is the left boundary; row j of AIRK gives
            # node j+1 (j < Nnodes) and the right mesh end (j = Nnodes).
            unk = 2:Nnodes
            M = AIRK[1:Nnodes-1, :]
        else
            # :gaussradau (forward) and :gausslegendre: all nodes are unknown.
            unk = 1:Nnodes
            M = AIRK
        end
        eig = _stage_eigen(M[:, unk])

        for k in 1:Nmeshes
            range_k = get_range(k)
            col_k = get_col(k)
            X_boundary = X[range_k[1]]

            res_k = _solve_colloc_mesh!(X, col_k, unk, M, X_boundary, ts, flow_fn, jac_fn, eig)
            max_mesh_res = max(max_mesh_res, res_k)

            if colloc.direction == :backward
                X[range_k[end]] .= make_psd(
                    X_boundary .+ ts .* sum(AIRK[Nnodes, m] .* flow_fn(X[col_k[m]], col_k[m]) for m in 1:Nnodes),
                    0.0
                )
            elseif disc == :gausslegendre
                X[range_k[end]] .= make_psd(
                    X_boundary .+ ts .* sum(w[j] .* flow_fn(X[col_k[j]], col_k[j]) for j in 1:Nnodes),
                    0.0
                )
            end
        end
    end
    return _flow_return(max_mesh_res, fallback_failures)
end

"""
    _solve_discrete_backward_flow!(X, tspan, flow_fn, jac_fn, Xf, disc, colloc; rate_fn=nothing)

Integrate matrix differential equation -dX/dt = flow(X, t) backward from X(tN) = Xf
matching the NLP discretization scheme (`:euler`, `:euler_implicit`, `:trapz`, or collocation).
Unified core for backward flows (control Riccati `S`).
"""
function _solve_discrete_backward_flow!(X::Vector{<:AbstractMatrix}, tspan::AbstractVector,
    flow_fn, jac_fn, Xf::AbstractMatrix, disc::Symbol,
    colloc::Union{Nothing,OrthogonalCollocation}=nothing;
    rate_fn=nothing)
    N = length(tspan)
    X[N] .= Matrix(float.(Xf))

    max_mesh_res = 0.0
    fallback_failures = 0

    if disc == :euler
        # Explicit backward Euler: X_j = X_{j+1} + dt * flow(X_{j+1}, j+1)
        for j in N-1:-1:1
            dt = tspan[j+1] - tspan[j]
            X[j] .= make_psd(X[j+1] .+ dt .* flow_fn(X[j+1], j + 1), 0.0)
        end

    elseif disc == :euler_implicit
        # Implicit backward Euler: X_j - X_{j+1} - dt * flow(X_j, j) = 0
        for j in N-1:-1:1
            dt = tspan[j+1] - tspan[j]
            res(X_prev) = X_prev .- X[j+1] .- dt .* flow_fn(X_prev, j)
            jac(X_prev) = jac_fn(X_prev, j, dt)
            X_prev, ok = _newton_riccati_step(res, jac, X[j])
            if !ok && !isnothing(rate_fn)
                X_prev, ok_fb = _flow_interval_fallback(X_val -> flow_fn(X_val, j), X_val -> rate_fn(X_val, j), X[j+1], dt)
                ok_fb || (fallback_failures += 1)
            end
            X[j] .= make_psd(X_prev, 0.0)
        end

    elseif disc == :trapz
        # Trapezoidal rule backward: X_j - [X_{j+1} + 0.5*dt*flow(X_{j+1}, j+1)] - 0.5*dt*flow(X_j, j) = 0
        for j in N-1:-1:1
            dt = tspan[j+1] - tspan[j]
            h = 0.5 * dt
            Xref = X[j+1] .+ h .* flow_fn(X[j+1], j + 1)
            res(X_prev) = X_prev .- Xref .- h .* flow_fn(X_prev, j)
            jac(X_prev) = jac_fn(X_prev, j, h)
            X_prev, ok = _newton_riccati_step(res, jac, X[j])
            if !ok && !isnothing(rate_fn)
                X_prev, ok_fb = _flow_interval_fallback(X_val -> flow_fn(X_val, j), X_val -> rate_fn(X_val, j), X[j+1], dt)
                ok_fb || (fallback_failures += 1)
            end
            X[j] .= make_psd(X_prev, 0.0)
        end

    elseif is_colloc(disc)
        # Backward flow dX/dt = -flow(X), stage equations written from the mesh end:
        #   X_j = X_end + ts * Σₘ M[j,m] * flow(X_m),
        # solved for all unknown nodes of a mesh at once by `_solve_colloc_mesh!`.
        (; D, Nnodes, Nmeshes, w, get_col, get_range) = colloc
        ts = (tspan[end] - tspan[1]) / (2 * Nmeshes)

        AIRK = inv(D[:, 2:Nnodes+1])
        if colloc.direction == :backward
            # :gaussradau_backward: nodes 1..Nnodes precede the mesh end, and D has zero
            # row sums ⇒ X_j = X_end - ts * Σₘ inv(D[:, 1:Nnodes])[j,m] * flow(X_m).
            unk = 1:Nnodes
            M = -inv(D[:, 1:Nnodes])
        elseif disc == :gausslegendre
            # X_j = X_start - ts Σₘ AIRK[j,m] fₘ and X_end = X_start - ts Σₘ wₘ fₘ
            # ⇒ X_j = X_end + ts Σₘ (wₘ - AIRK[j,m]) fₘ.
            unk = 1:Nnodes
            M = [w[m] - AIRK[j, m] for j in 1:Nnodes, m in 1:Nnodes]
        else
            # :gaussradau: X_end = X_Nnodes (given), so the same elimination uses row Nnodes of AIRK.
            unk = 1:Nnodes-1
            M = [AIRK[Nnodes, m] - AIRK[j, m] for j in 1:Nnodes-1, m in 1:Nnodes]
        end
        eig = _stage_eigen(M[:, unk])

        for k in Nmeshes:-1:1
            range_k = get_range(k)
            col_k = get_col(k)
            X_boundary = X[range_k[end]]

            res_k = _solve_colloc_mesh!(X, col_k, unk, M, X_boundary, ts, flow_fn, jac_fn, eig)
            max_mesh_res = max(max_mesh_res, res_k)

            # Mesh start X_start = X_end + ts Σₘ cₘ fₘ (for :gaussradau_backward it is node 1).
            if colloc.direction != :backward
                coef = disc == :gausslegendre ? w : AIRK[Nnodes, :]
                X[range_k[1]] .= make_psd(
                    X_boundary .+ ts .* sum(coef[j] .* flow_fn(X[col_k[j]], col_k[j]) for j in 1:Nnodes),
                    0.0
                )
            end
        end
    end
    return _flow_return(max_mesh_res, fallback_failures)
end

# ─────────────────────────────────────────────────────────────────────────────
# Discrete Estimation Riccati Solver (P)
# Solves dP/dt = A*P + P*A' - P*C'*inv(H*H')*C*P + G*G' forward from P0.
# The open-loop (SOOC) Lyapunov flow is NOT handled here — it has no Lqg to
# operate on and goes through `solve_discrete_lyapunov` instead.
# ─────────────────────────────────────────────────────────────────────────────

function solve_discrete_P!(lqg::Lqg, colloc::Union{Nothing,OrthogonalCollocation}=nothing)
    (; tspan, A, G, C, H, P, P0, K) = lqg
    N = length(tspan)

    GG = [G[j] * G[j]' for j in 1:N]
    invHH = [inv(H[j] * H[j]') for j in 1:N]
    CWC = [C[j]' * invHH[j] * C[j] for j in 1:N]

    flow_P(P_val, j) = A[j] * P_val .+ P_val * A[j]' .- P_val * CWC[j] * P_val .+ GG[j]
    jac_P(P_val, j, h) = h .* (A[j] .- P_val * CWC[j])
    rate_P(X, j) = 2 * opnorm(A[j], 1) + 2 * opnorm(CWC[j], 1) * opnorm(X, 1)

    max_err = _solve_discrete_forward_flow!(P, tspan, flow_P, jac_P, P0, lqg.discretization, colloc; rate_fn=rate_P)

    # Kalman filter gain K(t) = P(t) * C(t)' * inv(H(t)*H(t)')
    for j in 1:N
        K[j] .= P[j] * C[j]' * invHH[j]
    end

    return max_err
end

# ─────────────────────────────────────────────────────────────────────────────
# Discrete Control Riccati Solver (S)
# Solves -dS/dt = A'*S + S*A - S*B*inv(R)*B'*S + Q backward from Qf and computes
# the control gain L = inv(R)*B'*S.
# ─────────────────────────────────────────────────────────────────────────────

function solve_discrete_S!(lqg::Lqg, colloc::Union{Nothing,OrthogonalCollocation}=nothing)
    (; tspan, A, B, R, Q, S, L, Qf) = lqg
    N = length(tspan)

    invR = [inv(R[j]) for j in 1:N]
    W = [B[j] * invR[j] * B[j]' for j in 1:N]

    flow_S(S_val, j) = A[j]' * S_val .+ S_val * A[j] .- S_val * W[j] * S_val .+ Q[j]
    jac_S(S_val, j, h) = h .* (A[j]' .- S_val * W[j])
    rate_S(X, j) = 2 * opnorm(A[j], 1) + 2 * opnorm(W[j], 1) * opnorm(X, 1)

    max_err_S = _solve_discrete_backward_flow!(S, tspan, flow_S, jac_S, Qf, lqg.discretization, colloc; rate_fn=rate_S)

    # Optimal feedback control gain: L = inv(R) * B' * S
    for j in 1:N
        L[j] .= invR[j] * B[j]' * S[j]
    end

    return max_err_S
end

# ─────────────────────────────────────────────────────────────────────────────
# Discrete State Estimate Covariance Solver (Σ) for chance-constrained problems
# Solves dΣ/dt = ACL*Σ + Σ*ACL' + P*C'*inv(H*H')*C*P forward from Σ(0) = 0.
# ─────────────────────────────────────────────────────────────────────────────

function solve_discrete_Σ!(lqg::Lqg, colloc::Union{Nothing,OrthogonalCollocation}=nothing)
    (; tspan, A, B, C, H, P, L, Σ) = lqg
    N = length(tspan)
    nx = size(A[1], 1)

    invHH = [inv(H[j] * H[j]') for j in 1:N]
    V = [C[j]' * invHH[j] * C[j] for j in 1:N]
    ACL = [A[j] - B[j] * L[j] for j in 1:N]
    Σ_noise = [P[j] * V[j] * P[j] for j in 1:N]

    flow_Σ(Σ_val, j) = ACL[j] * Σ_val .+ Σ_val * ACL[j]' .+ Σ_noise[j]
    jac_Σ(Σ_val, j, h) = h .* ACL[j]
    rate_Σ(X, j) = 2 * opnorm(ACL[j], 1)

    max_err = _solve_discrete_forward_flow!(Σ, tspan, flow_Σ, jac_Σ, zeros(nx, nx), lqg.discretization, colloc; rate_fn=rate_Σ)

    return max_err
end

# ─────────────────────────────────────────────────────────────────────────────
# Top-level exact solver and warm-start completion
# ─────────────────────────────────────────────────────────────────────────────

"""
    solve_estimation_and_control_exact!(lqg::Lqg, colloc=nothing; chance_bounds=false)

Solve the continuous-time LQG estimation and control Riccati problems using a scheme-exact
Newton-Sylvester discrete algebraic solver. Each Riccati step matches the specific
discretization scheme (`:euler`, `:euler_implicit`, `:trapz`, or orthogonal collocation)
to machine precision, driving initial constraint defects to zero.
"""
function solve_estimation_and_control_exact!(lqg::Lqg,
    colloc::Union{Nothing,OrthogonalCollocation}=nothing;
    chance_bounds::Union{Bool,Symbol}=false)
    # Warm start from the continuous ODE solution
    solve_estimation_and_control_ode!(lqg; chance_bounds=chance_bounds)

    # Snapshot continuous ODE solution in case discrete refinement diverges
    P_ode = [copy(p) for p in lqg.P]
    S_ode = [copy(s) for s in lqg.S]
    K_ode = [copy(k) for k in lqg.K]
    L_ode = [copy(l) for l in lqg.L]
    Σ_ode = [copy(σ) for σ in lqg.Σ]

    # Refine P forward
    max_err_P = solve_discrete_P!(lqg, colloc)

    # Refine S and L backward
    max_err_S = solve_discrete_S!(lqg, colloc)

    # Refine Σ if chance bounds are present
    max_err_Σ = _chance_any(chance_bounds) ? solve_discrete_Σ!(lqg, colloc) : 0.0

    max_err = max(max_err_P, max_err_S, max_err_Σ)

    # Check for divergence or non-finite values in discrete refinement.
    # Every refined quantity is checked, not just P and S: L is built from S and
    # K from P, so a NaN can reach the gains without S ever blowing up, and the
    # restore below rewrites all five arrays regardless.
    _all_finite(mats) = all(m -> all(isfinite, m), mats)
    max_ode_S = maximum(norm, S_ode)
    max_disc_S = maximum(norm, lqg.S)
    diverged = !isfinite(max_err) ||
               !_all_finite(lqg.P) || !_all_finite(lqg.S) ||
               !_all_finite(lqg.K) || !_all_finite(lqg.L) ||
               (_chance_any(chance_bounds) && !_all_finite(lqg.Σ)) ||
               (max_disc_S > max(1e6, 100 * max_ode_S))

    if diverged
        reason = !isfinite(max_err) ?
                 "an interval was left partially integrated (residual = $(max_err))" :
                 "max ||S|| = $(max_disc_S) vs ODE ||S|| = $(max_ode_S)"
        @warn "Discrete Riccati refinement (:ode_exact) rejected ($(reason)). Falling back to continuous ODE solution (:ode)."
        for j in eachindex(lqg.tspan)
            lqg.P[j] .= P_ode[j]
            lqg.S[j] .= S_ode[j]
            lqg.K[j] .= K_ode[j]
            lqg.L[j] .= L_ode[j]
            lqg.Σ[j] .= Σ_ode[j]
        end
    elseif is_colloc(lqg.discretization) && max_err > 1e-8
        # max_err: max over meshes of the relative collocation residual ‖F‖ / max(1, ‖X‖),
        # including any residual introduced by PSD projection (signals solver failure or non-PSD stage overshoot)
        errs = join(("$(name) ≈ $(round(e, sigdigits=3))" for (name, e) in
                     (("P", max_err_P), ("S", max_err_S), ("Σ", max_err_Σ)) if e > 1e-8), ", ")
        @warn "Discrete Riccati collocation refinement (:ode_exact) did not converge on some meshes (relative collocation residual: $(errs)). " *
              "The stage equations may have no real PSD solution when ts·‖XW‖ is large (stiff boundary layer); refine the mesh (Nmeshes)."
    end

    return nothing
end

# ─────────────────────────────────────────────────────────────────────────────
# Mean Dynamics Discrete Solver
# ─────────────────────────────────────────────────────────────────────────────

"""
    solve_discrete_mean(fun, disc, colloc, x0, u_mat, tsolver, ref, T, par_array, nx)

Integrate the nonlinear mean dynamics ẋ = f(x, u) forward from x0 using the exact discrete
integration scheme matching the collocation or single-step discretization.

For implicit Euler, trapezoidal, and collocation nodes, the nonlinear step equation is:
    res(z) = z - xref - h * f(z, u, t) = 0
Solved via Newton-Raphson: linearizing with system Jacobian Az = ∂f/∂x gives
    J * Δz = -res(z),   where J = I - h * Az.
Returns `(x_mat, true)` on success, or `(nothing, false)` upon failure or divergence.
"""
function solve_discrete_mean(fun::Funcs, disc::Symbol, colloc::Union{Nothing,OrthogonalCollocation},
    x0::AbstractVector, u_mat::AbstractMatrix, tsolver::AbstractVector,
    ref, T::Real, par_array, nx::Int)
    N_pts = length(tsolver)
    # Mean drift and its Jacobian. With xref_mean the reference is the state itself,
    # so the Newton Jacobian is the total derivative of f(z, u, t, z) (by AD), not
    # A_fun (the partial ∂f/∂x at fixed xᵣ).
    fx(z, u, t) = fun.f_fun(z, u, t, _xr(fun, ref, z, t, T), par_array)
    Jx(z, u, t) = fun.xref_mean ?
                  DI.jacobian(zz -> fx(zz, u, t), DI.AutoForwardDiff(), z) :
                  vec2mat(fun.A_fun(z, u, t, ref(t, T), par_array), nx, nx, fun.i_nnzA)
    x_mat = zeros(eltype(x0), nx, N_pts)
    x_mat[:, 1] .= x0

    if disc == :euler
        for j in 1:N_pts-1
            dt = tsolver[j+1] - tsolver[j]
            fj = fx(x_mat[:, j], u_mat[:, j], tsolver[j])
            x_mat[:, j+1] .= x_mat[:, j] .+ dt .* fj
            if !all(isfinite, @view x_mat[:, j+1])
                return nothing, false
            end
        end

    elseif disc in (:euler_implicit, :implicit_midpoint)
        mid = disc === :implicit_midpoint
        for j in 1:N_pts-1
            dt = tsolver[j+1] - tsolver[j]
            u_next = mid ? (u_mat[:,j] + u_mat[:,j+1])/2 : u_mat[:,j+1]
            t_next = mid ? tsolver[j] + dt/2 : tsolver[j+1]
            x_prev = x_mat[:, j]
            f_prev = fx(x_prev, u_mat[:, j], tsolver[j])
            z = copy(x_prev) .+ dt .* f_prev
            converged = false
            for _ in 1:20
                stage = mid ? (x_prev + z)/2 : z
                fz = fx(stage, u_next, t_next)
                res = z .- x_prev .- dt .* fz
                if norm(res, Inf) < 1e-10
                    converged = true
                    break
                end
                Az = Jx(stage, u_next, t_next)
                J = I - (mid ? dt/2 : dt) .* Az
                z .-= J \ res
                if !all(isfinite, z)
                    break
                end
            end
            if !converged || !all(isfinite, z)
                return nothing, false
            end
            x_mat[:, j+1] .= z
        end

    elseif disc == :trapz
        for j in 1:N_pts-1
            dt = tsolver[j+1] - tsolver[j]
            h = 0.5 * dt
            u_j = u_mat[:, j]
            u_next = u_mat[:, j+1]
            t_j = tsolver[j]
            t_next = tsolver[j+1]
            x_prev = x_mat[:, j]
            fj = fx(x_prev, u_j, t_j)
            xref = x_prev .+ h .* fj
            z = copy(x_prev) .+ dt .* fj
            converged = false
            for _ in 1:20
                fz = fx(z, u_next, t_next)
                res = z .- xref .- h .* fz
                if norm(res, Inf) < 1e-10
                    converged = true
                    break
                end
                Az = Jx(z, u_next, t_next)
                J = I - h .* Az
                z .-= J \ res
                if !all(isfinite, z)
                    break
                end
            end
            if !converged || !all(isfinite, z)
                return nothing, false
            end
            x_mat[:, j+1] .= z
        end

    elseif is_colloc(disc)
        isnothing(colloc) && return nothing, false
        (; D, Nnodes, Nmeshes, w, get_col, get_range) = colloc
        ts_eff = 0.5 * (tsolver[end] - tsolver[1]) / Nmeshes

        # In collocation for mean dynamics, interior nodes are initialized flat from x_start.
        # Up to 15 Gauss-Seidel sweeps are allowed to ensure contractive convergence
        # from this cold flat start across nonlinear dynamic modes.
        if colloc.direction == :backward
            A_fwd = inv(D[:, 2:Nnodes+1])
            for k in 1:Nmeshes
                rng = get_range(k)
                col = get_col(k)
                x_start = x_mat[:, rng[1]]
                for j in 1:Nnodes
                    x_mat[:, col[j]] .= x_start
                end
                for sweep in 1:15
                    max_delta = 0.0
                    for j in 1:Nnodes-1
                        idx_j = col[j+1]
                        t_j = tsolver[idx_j]
                        u_j = u_mat[:, idx_j]
                        xref = copy(x_start)
                        for m in 1:Nnodes
                            if m != j + 1
                                idx_m = col[m]
                                fm = fx(x_mat[:, idx_m], u_mat[:, idx_m], tsolver[idx_m])
                                xref .+= ts_eff * A_fwd[j, m] .* fm
                            end
                        end
                        h = ts_eff * A_fwd[j, j+1]
                        z = copy(x_mat[:, idx_j])
                        converged = false
                        for _ in 1:10
                            fz = fx(z, u_j, t_j)
                            res = z .- xref .- h .* fz
                            if norm(res, Inf) < 1e-10
                                converged = true
                                break
                            end
                            Az = Jx(z, u_j, t_j)
                            J = I - h .* Az
                            z .-= J \ res
                            if !all(isfinite, z)
                                break
                            end
                        end
                        if !converged || !all(isfinite, z)
                            return nothing, false
                        end
                        max_delta = max(max_delta, norm(z - x_mat[:, idx_j], Inf))
                        x_mat[:, idx_j] .= z
                    end
                    max_delta < 1e-10 && break
                end
                x_mat[:, rng[end]] .= x_start .+ ts_eff .* sum(
                    A_fwd[Nnodes, m] .* fx(x_mat[:, col[m]], u_mat[:, col[m]], tsolver[col[m]])
                    for m in 1:Nnodes
                )
                if !all(isfinite, @view x_mat[:, rng[end]])
                    return nothing, false
                end
            end
        else
            Dcol = D[:, 2:Nnodes+1]
            AIRK = inv(Dcol)
            for k in 1:Nmeshes
                rng = get_range(k)
                col = get_col(k)
                x_start = x_mat[:, rng[1]]
                for j in 1:Nnodes
                    x_mat[:, col[j]] .= x_start
                end
                for sweep in 1:15
                    max_delta = 0.0
                    for j in 1:Nnodes
                        idx_j = col[j]
                        t_j = tsolver[idx_j]
                        u_j = u_mat[:, idx_j]
                        xref = copy(x_start)
                        for m in 1:Nnodes
                            if m != j
                                idx_m = col[m]
                                fm = fx(x_mat[:, idx_m], u_mat[:, idx_m], tsolver[idx_m])
                                xref .+= ts_eff * AIRK[j, m] .* fm
                            end
                        end
                        h = ts_eff * AIRK[j, j]
                        z = copy(x_mat[:, idx_j])
                        converged = false
                        for _ in 1:10
                            fz = fx(z, u_j, t_j)
                            res = z .- xref .- h .* fz
                            if norm(res, Inf) < 1e-10
                                converged = true
                                break
                            end
                            Az = Jx(z, u_j, t_j)
                            J = I - h .* Az
                            z .-= J \ res
                            if !all(isfinite, z)
                                break
                            end
                        end
                        if !converged || !all(isfinite, z)
                            return nothing, false
                        end
                        max_delta = max(max_delta, norm(z - x_mat[:, idx_j], Inf))
                        x_mat[:, idx_j] .= z
                    end
                    max_delta < 1e-10 && break
                end
                # :gaussradau is right-inclusive (col[end] == rng[end]), so the mesh
                # endpoint is itself a collocation node and the sweep already wrote it.
                # :gausslegendre has a separate endpoint, closed by the quadrature rule.
                if disc == :gausslegendre
                    x_mat[:, rng[end]] .= x_start .+ ts_eff .* sum(
                        w[j] .* fx(x_mat[:, col[j]], u_mat[:, col[j]], tsolver[col[j]])
                        for j in 1:Nnodes
                    )
                end
                if !all(isfinite, @view x_mat[:, rng[end]])
                    return nothing, false
                end
            end
        end
    else
        return nothing, false
    end

    return x_mat, true
end

# ─────────────────────────────────────────────────────────────────────────────
# Discrete Open-Loop Lyapunov State Covariance Solver
# Solves dP/dt = A*P + P*A' + G*G' forward along (x_mat, u_mat) without needing
# an artificial dummy Lqg structure.
# ─────────────────────────────────────────────────────────────────────────────

"""
    solve_discrete_lyapunov(fun, disc, colloc, x_mat, u_mat, tsolver, ref, T, par_array, nx, nw, P0)

Compute the open-loop state covariance trajectory P along (x_mat, u_mat) by solving the
discrete Lyapunov equation dP/dt = A*P + P*A' + G*G' matching the discretization scheme.
Directly integrates the forward Lyapunov flow without allocating a dummy `Lqg` struct.
Returns `(P_vech_mat, true)` on success, or `(nothing, false)` on failure.
"""
function solve_discrete_lyapunov(fun::Funcs, disc::Symbol, colloc::Union{Nothing,OrthogonalCollocation},
    x_mat::AbstractMatrix, u_mat::AbstractMatrix, tsolver::AbstractVector,
    ref, T::Real, par_array, nx::Int, nw::Int, P0::AbstractMatrix)
    N_pts = length(tsolver)
    A_list = [vec2mat(fun.A_fun(x_mat[:, j], u_mat[:, j], tsolver[j], _xr(fun, ref, x_mat[:, j], tsolver[j], T), par_array), nx, nx, fun.i_nnzA) for j in 1:N_pts]
    G_list = [vec2mat(fun.G_fun(x_mat[:, j], u_mat[:, j], tsolver[j], _xr(fun, ref, x_mat[:, j], tsolver[j], T), par_array), nx, nw, fun.i_nnzG) for j in 1:N_pts]
    GG = [G_list[j] * G_list[j]' for j in 1:N_pts]

    flow_lyap(P_val, j) = A_list[j] * P_val .+ P_val * A_list[j]' .+ GG[j]
    jac_lyap(P_val, j, h) = h .* A_list[j]
    rate_lyap(X, j) = 2 * opnorm(A_list[j], 1)

    P_list = [zeros(nx, nx) for _ in 1:N_pts]
    # A non-finite residual means an interval was left partially integrated
    # (see `_flow_return`); the trajectory is finite but wrong, so reject it.
    max_err = try
        _solve_discrete_forward_flow!(P_list, tsolver, flow_lyap, jac_lyap, P0, disc, colloc; rate_fn=rate_lyap)
    catch
        Inf
    end
    isfinite(max_err) || return nothing, false

    P_traj = reduce(hcat, [vech(P_list[j]) for j in 1:N_pts])
    all(isfinite, P_traj) || return nothing, false

    return P_traj, true
end
