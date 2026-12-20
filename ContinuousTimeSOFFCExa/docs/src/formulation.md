# Formulation

`SOFFCProblem` supports two formulations for the feedback law
`u_applied = u − L * (x̂ − x)`, where `x` is the nominal state and `x̂` is the
state estimate (the convention of `ContinuousTimeSOFFC`). Both optimize the nominal
control `u` and propagate the estimation-error covariance `P`. The full KKT system stores `−L` internally. The reduced KKT system, `sol.L`, `feedback_gain_cov`, `L_guess`, `L_lb` and `L_ub` all use `L`.

| Constructor keyword | Feedback gain | Second matrix |
|---|---|---|
| `formulation=:cost_to_go` (default at `noise_order=0`) | Recover the unconstrained LQG gain from the regulator Riccati equation. | Cost-to-go matrix `S`, propagated backward. |
| `formulation=:covariance` (optional at order zero, required at order one) | Full KKT optimizes a held gain. Reduced KKT eliminates unconstrained feedback by default and supports held gains with `gain_policy=:explicit`. | Estimate covariance `Σ`, propagated forward. The modeled state covariance is `P + Σ`. |

See the [user guide](@ref "Feedback formulation") for solver calls and output shapes.

## Reduced midpoint transcription

With `method=:reduced_kkt`, MadNLP enforces the nominal dynamics and bounds.
The reduced solver integrates the moments for each trial trajectory.
This removes their variables and equality constraints from the NLP.
One control can still affect costs many intervals away. The adjoints
below account for that dependence.

### What the solver chooses

Use ``N`` intervals and ``N+1`` state nodes, indexed from 0 to ``N``.
In Julia, `data.N` counts **nodes**, so `data.N == N + 1` in this notation.
With fixed final time, fixed ``x_0`` and no auxiliary variables, define

```math
v=(x_1,u_0,\ldots,x_N,u_{N-1}),\qquad
\bar x_k=(x_k+x_{k+1})/2,\qquad h=T/N .
```

Here ``x_k`` and ``u_k`` are vectors. A component ``v_i`` is a scalar.
At ``\bar t_k=(k+1/2)h``, impose

```math
M(\bar x_k,\bar t_k)(x_{k+1}-x_k)
=h f_{\rm rhs}(\bar x_k,u_k,\bar t_k).
```

A descriptor model can add drift variables. With fixed time and a full
drift lift, the code uses ``x_{k+1}-h\dot x_k/2`` for the midpoint state.
The dynamics make this equal to the endpoint average on a feasible path.
The derivative follows the actual expression used at each trial point.

### How the cost is evaluated

Start with the order-zero SOFFC formulation `:cost_to_go`, one step per
interval and no mixed cost weight. Freeze the coefficients at each
nominal midpoint. Given ``v``, propagate the filter forward from the
initial covariance and the regulator backward from the terminal weight.

```math
\begin{aligned}
 P_0&=P_{\rm init}, & P_{k+1}&=\Phi^P_k(P_k,v),\\
 S_N&=Q_f(v),       & S_k&=\Phi^S_k(S_{k+1},v).
\end{aligned}
```

The two sweeps share one integrator. In the direction of each sweep it
advances ``X'=A X+X A^\top+W-X D X``. The table gives the coefficients
for each call. Here ``A,B,C`` are drift and observation Jacobians, ``G,H``
are noise amplitudes and ``Q,R`` are the state and control weights.
Write ``Y=H H^\top`` for the sensor noise covariance.

| Step | ``X_{\rm in}`` | ``X_{\rm out}`` | Drift | Source | Quadratic weight |
|---|---|---|---|---|---|
| Filter | ``P_k`` | ``P_{k+1}`` | ``A`` | ``W=GG^\top`` | ``D=C^\top Y^{-1}C`` |
| Regulator | ``S_{k+1}`` | ``S_k`` | ``A^\top`` | ``Q`` | ``D_u=BR^{-1}B^\top`` |
| SOOC | ``P_k`` | ``P_{k+1}`` | ``A`` | ``W=GG^\top`` | ``0`` |

The [2/2] Padé step computes ``X_{\rm out}=\Phi(X_{\rm in},v)``.
First, `refresh_flow!` builds a matrix that depends only on the frozen
coefficients and step length. The Padé numerator equals the denominator
plus ``\Theta``, so the code uses one solve and adds the identity.

```math
\Theta=h\begin{bmatrix}-A^\top&D\\W&A\end{bmatrix},\qquad
r(\Theta)=I+(I-\Theta/2+\Theta^2/12)^{-1}\Theta .
```

Then `step!` and `graph_step!` apply this matrix to the current input
and solve for the output on the right.

```math
Z_0=\begin{bmatrix}I\\X_{\rm in}\end{bmatrix},\qquad
Z_1=\begin{bmatrix}U\\V\end{bmatrix}=r(\Theta)Z_0,\qquad
X_{\rm out} U=V .
```

The solver saves the pivoted LU factors of ``U`` for the gradient.
With a mixed weight, the regulator first completes the square as in
[The cross weight](@ref).

Let ``J_{\rm nom}`` be the midpoint running cost plus the nominal terminal
cost. Bars on matrices denote averages of adjacent nodes. Before substituting
the two trajectories the cost is

```math
\begin{aligned}
F(v,P,S) &= J_{\rm nom}(v)+\operatorname{tr}(Q_f P_N) \\
 &\quad + h\sum_{k=0}^{N-1}
 \left[\operatorname{tr}(Q_k\bar P_k)
 +\operatorname{tr}(\bar S_k\bar P_k D_k\bar P_k)\right].
\end{aligned}
```

Det uses only ``J_{\rm nom}``. SOOC drops the term involving ``S`` and
propagates the state covariance with the third row of the table.
Its denominator ``U`` is independent of the incoming covariance, so
substeps with identical coefficients and length reuse one factorization.

### How the adjoints give the gradient

MadNLP needs the derivative of ``J(v)=F(v,P(v),S(v))``. Holding the
moments fixed gives only the direct cost derivative. Computing every
``dP_k/dv_i`` and ``dS_k/dv_i`` would require repeating the sensitivity
calculation for each decision variable.

**Reverse one step.** Suppose a change in its output contributes
``\langle\Lambda,dX_{\rm out}\rangle`` to the cost, where
``\langle A,B\rangle=\operatorname{tr}(A^\top B)``. The output adjoint
``\Lambda`` includes all later uses of this output. Vary one scalar
``v_i``. It can change both the incoming matrix and the local coefficients.
The chain rule separates those effects.

```math
\langle\Lambda,dX_{\rm out}\rangle =
\underbrace{\langle\Omega,dX_{\rm in}\rangle}_{\text{pass to the input}}
+\underbrace{\langle\Lambda,\partial_{v_i}\Phi\rangle\,dv_i}_{\text{add to the gradient}},
\qquad \Omega=U^{-1}\Lambda U^{-\top}.
```

In ``\partial_{v_i}\Phi`` the input is fixed. This derivative has the
shape of ``X_{\rm out}``. Pairing it with ``\Lambda`` gives one number.
The input term goes to the step that produced ``X_{\rm in}``.

To see why `congruence!` computes ``\Omega``, hold the coefficients fixed.
Write ``r_{ab}`` for the blocks of ``r(\Theta)``. Differentiating
``X_{\rm out}U=V`` gives

```math
dX_{\rm out}=(r_{22}-X_{\rm out}r_{12})\,dX_{\rm in}\,U^{-1}
=U^{-\top}dX_{\rm in}\,U^{-1}.
```

The last equality follows from symplecticity and symmetry of the moments.
Moving the factors around the trace gives the stated ``\Omega``.

**Add the cost at each node.** Differentiate the running cost with
respect to the midpoint matrices, suppressing the interval index.

```math
W^P=h(Q+D\bar P\bar S+\bar S\bar P D),\qquad
W^S=h\bar P D\bar P .
```

Each endpoint receives half of each derivative (`halfWP`, `halfWS`).
Summing the adjacent halves gives ``F_{P_k}`` and ``F_{S_k}``, the
partial derivatives of ``F`` with respect to the node matrices.
At the last node also add ``Q_f`` to ``F_{P_N}``.

**Reverse both sweeps.** Start the filter adjoint at
``\Lambda^P_N=F_{P_N}`` and visit intervals from ``N-1`` down to 0.
Start the regulator adjoint at ``\Lambda^S_0=F_{S_0}`` and visit
intervals from 0 to ``N-1``. Each step uses its own denominator.

```math
\begin{aligned}
 \Omega^P_k &=(U^P_k)^{-1}\Lambda^P_{k+1}(U^P_k)^{-\top}, &
 \Lambda^P_k &= F_{P_k}+\Omega^P_k,\\
 \Omega^S_k &=(U^S_k)^{-1}\Lambda^S_k(U^S_k)^{-\top}, &
 \Lambda^S_{k+1} &= F_{S_{k+1}}+\Omega^S_k .
\end{aligned}
```

**Collect the gradient.** Each transfer replaces one unknown moment
variation by the preceding one. Only the two boundary variations remain.
The initial covariance is fixed.
The regulator boundary can depend on ``v``, which leaves one extra term.

```math
\begin{aligned}
\frac{dJ}{dv_i} =
 &\ \frac{\partial F}{\partial v_i}
 +\left\langle\Lambda^S_N,\frac{\partial Q_f}{\partial v_i}\right\rangle\\
 &+\sum_{k=0}^{N-1}\left[
 \left\langle\Lambda^P_{k+1},\frac{\partial\Phi^P_k}{\partial v_i}\right\rangle+
 \left\langle\Lambda^S_k,\frac{\partial\Phi^S_k}{\partial v_i}\right\rangle
 \right].
\end{aligned}
```

The first term holds both moment trajectories fixed. It includes the
nominal cost and the direct dependence on ``Q_k``, ``D_k`` and ``Q_f``.
The sum covers both trajectories, pairing each step with the adjoint of
its **output**.

If ``Q_f`` varies, the terminal trace contributes ``P_N`` and the
regulator boundary contributes ``\Lambda^S_N``. In `workspace_gradient!`
the two contributions combine as
``\Gamma_{Q_f}=P_N+\Lambda^S_N``. See [Reduced moment multipliers](@ref) for how
the code accumulates all components together. Both Hessian options use
the same gradient.

### Explicit covariance feedback

The explicit formulation adds one held gain `L` per interval to `v`.
Use the Lyapunov step for the estimate covariance `Σ` with drift
`A − B L` and forcing `P̄ D P̄`. In exact arithmetic, this step
preserves a stationary covariance and positive semidefiniteness for
positive semidefinite inputs and nonsingular solves. The running correction
is the covariance row in [The objective](@ref) evaluated at the two
averaged covariances. The terminal correction uses `P_N + Σ_N`.

With `noise_order=1`, the effective noise depends on both covariances.
Predict them with a half step, recompute the noise at that midpoint and
take a full step from the **original** inputs. The reverse pass includes
both computations and the mass solve `M G = G_rhs`.

### Substeps and free time

The model chooses subdivisions from the initial trajectory and fixes
them for the entire solve. This keeps the objective and gradient on the
same grid. Each substep uses its own length and averaged moments with
the nominal coefficients frozen over the control interval. Sum each
interval's derivative contributions before differentiating its coefficients.

For SOFFC, the default rule estimates quadrature error from the cost-to-go model.
It compares the running cost on each interval with the result of doubling
its substep count. Precise measurements can make the filter covariance
change rapidly near the initial time. A large terminal weight can produce
a similar transient in the regulator as it runs backward from the final
time. The first and last SOFFC intervals therefore allow up to 16,384
substeps each. Interior intervals and all SOOC intervals allow up to 32.
These subdivisions add no control variables.

A fast estimate covariance can escape that check. For `:covariance`, the
solver also takes at least `min(32, ceil(h ρ))` substeps, where `ρ` is
the spectral radius of `A − B L` at the initial gain, clipped to any supplied bounds. These are
heuristics. Check grid refinement for stiff dynamics or first-order noise.

With free time the solver uses `τ = t / tf`. Local clock variables agree
by equality constraints. The midpoint state averages the endpoints and
the lifted drift stays in physical units. Multiplying drift, input,
observation and running weights by `tf` and both noise amplitudes by
`sqrt(tf)` scales the Riccati equations and running cost by `tf`.
The gradient includes this scaling, the physical sampling time, explicit
dependence on `p.tf` and the terminal weight at `t = tf`. This applies to
both covariance gain policies and to both noise orders.

A probability is a node quantity, so it has no integration factor.
For a path event at phase ``τ``, let ``g=g(x,τT,T)``, ``a=∇_x g``,
``V=P+Σ`` and ``σ=\sqrt{a^\top V a + ε}``. At fixed state and covariance,
the duration derivative of its margin is

```math
D_T(g + κσ) = D_T g + κ (D_T a)^\top V a / σ,
\qquad D_T = τ\partial_t + \partial_T .
```

The first term moves the boundary. The second accounts for a change
in its normal. The covariance adjoints already account for changes in
``V``. At the endpoint the same separation applies to the target map
and its state Jacobian, with ``τ=1``.

### Eliminating unconstrained feedback

The reduced covariance default `gain_policy=:eliminated` computes feedback inside
the oracle. The current implementation minimizes over the gain at each
time. It freezes the nominal coefficients over a control interval, but
the cost-to-go matrix S(t) evolves backward from the terminal condition.
With mixed cost weight `Nc` and the public sign convention, the gain solves
`R L(t) = Bᵀ S(t) + Ncᵀ` with the effective weights on that substep.

**Why do unbounded gains still need two policies?** If the effective control
weight is positive definite, the equation above gives a minimizing gain
at each time. This choice can vary even when the nominal control is fixed.
If the controller holds a single gain over an interval, the same change
to L affects every substep. At an unconstrained optimum the **sum** of
the substep contributions to the cost gradient must vanish. Individual
contributions can be nonzero. Use `gain_policy=:explicit` for a held gain
or for bounds.

For order-zero noise the usual two Riccati sweeps suffice. First-order
noise couples the sweeps. On each moment substep, the covariances change
the effective noise and the cost of that noise changes the effective
weights. The solver iterates until the two corrections agree. Removing gain
bounds alone guarantees neither a positive definite effective weight nor
convergence of this inner iteration. If it fails even after a restart,
the oracle returns an infinite trial cost so the line search can backtrack.

Let `J₀` denote the additive-noise stochastic cost, evaluated with the
current effective process covariance `W`, sensor covariance `Y` and
joint cost weight `Bc`. Write `ΓW = ∂J₀/∂W` and likewise for the other
coefficients. The adjoints give the joint covariance per substep of length `h`.

```
Bc = [Q Nc; Ncᵀ R]     Cov = [ΓQ X; Xᵀ ΓR] / h     X = ½ ∂J₀/∂Nc
```

The factor ½ accounts for the two off-diagonal blocks that vary together.
In the continuous limit `ΓQ/h`, `X/h` and `ΓR/h` are the state,
state-control and control covariances. Write `Fⱼ = [Gxⱼ Guⱼ]` for the
Jacobian of each solved process diffusion column and `Hxᵢ` for the
sensor noise Jacobians. `policy_target!` computes shifts relative to
the original coefficients.

```
ΔW  = ∑ Fⱼ Cov Fⱼᵀ
ΔY  = ∑ Hxᵢ (ΓQ/h) Hxᵢᵀ
ΔBc = (∑ Fⱼᵀ ΓW Fⱼ + blockdiag(∑ Hxᵢᵀ ΓY Hxᵢ, 0)) / h
```

These shifts can induce a mixed cost even when the input `Nc` vanishes.
With a tilde denoting the effective coefficients, the stochastic objective
and the recovered positive-sign gain are

```
J = J₀(W̃,Ỹ,B̃c) − ∑ (⟨ΓW,ΔW⟩ + ⟨ΓY,ΔY⟩)
L(t) = R̃⁻¹ (Bᵀ S(t) + Ñcᵀ)
```

The sum runs over substeps. It removes the noise cost counted in both
the noise and weight shifts. At a fixed point its derivative cancels the
implicit changes in the covariances and noise derivatives. This leaves
the usual coefficient derivatives and the explicit noise-map weights
`2 ΓW Fⱼ Cov` and `2 ΓY Hxᵢ (ΓQ/h)` in `policy_pullback!`. The resulting
gradient is accurate up to the inner tolerance. The Hessian still uses
local control curvature and positive SR1 updates.

The regulator adjoint gives the estimate covariance at the nodes after
adding the second half of the innovation quadrature. Recovering L requires
only a solve with the effective effort matrix. No inverse of Σ or dense
trajectory Hessian is needed. A sweep costs linear work in the number of
substeps, with cubic dense matrix operations for fixed channel counts.
First-order noise multiplies this cost by the number of inner iterations.

Strong multiplicative noise can prevent convergence. Check the solve status,
PSD, grid refinement and the cost of the feedback used in simulation.
See [Reduced feedback iteration](@ref) for stopping and retry conditions.

## Descriptor dynamics

A descriptor model supplies the mass matrix and the right-hand side separately.
The equations below suppress the physical time and any declared parameters.

```
M(x) ẋ = f_rhs(x, u)
```

Differentiating that identity gives the linearisation without forming `M⁻¹`:

```
M ẋ = f_rhs
M A = ∂f_rhs/∂x − T,     T[:,j] = (∂M/∂x_j) ẋ
M B = ∂f_rhs/∂u
M G = G_rhs
```

The `_rhs` suffix denotes the supplied descriptor quantity. The explicit drift
and diffusion solve `M f = f_rhs` and `M G = G_rhs`.

## Lifting

The remaining sections describe the **full KKT** transcription with
implicit Euler. Its moment variables, collocation rows and terminal tail
are explicit. The reduced solver reuses the nominal descriptor lift and
computes its moments internally. In the full KKT equations below, `W`
names the lifted inverse sensor covariance (``Y^{-1}`` in the reduced
notation). The process covariance is written out as `G G'`.

Where a mass-matrix solve is needed, a deterministic stage introduces only
`ẋ`. A stage with moment equations also lifts active entries of `A`, `B` and
`G`. The NLP enforces the defining identities as constraints. For fixed state, control,
time and parameters, these equations are linear in the lifted variables. They
avoid introducing a symbolic mass-matrix inverse. The supplied model and cost
can contain nonpolynomial functions, such as trigonometric terms.

Nonlinear terms use variables from a single stage block. Coupling to
neighbouring blocks is linear, so the Lagrangian Hessian is block-diagonal and
the derivatives of nonlinear terms can be traced one block at a time.

### What is lifted

| quantity      | lifted when                            | defining row              |
|---------------|----------------------------------------|---------------------------|
| `ẋ`           | some row of `M` still needs a solve    | `M ẋ − f_rhs = 0`         |
| `A`, `B`, `G` | stochastic problems, active columns of the mass rows | `M A − ∂f_rhs/∂x + T = 0`, `M B − ∂f_rhs/∂u = 0`, `M G − G_rhs = 0` |
| `C = ∂g/∂x`   | `C` depends on the state               | `c − C(x) = 0`            |
| `W = (HH')⁻¹` | `H` depends on the state               | `vech((HH') W + W (HH') − 2I) = 0` |
| `R⁻¹`         | `:cost_to_go` and `R` depends on `(x, u)` | `vech(R Ri + Ri R − 2I) = 0`       |

The Hessian of the drift constraint differentiates `f_rhs` twice. In a
stochastic problem, differentiating a defining row containing `∂f_rhs/∂x`
twice can introduce third derivatives of `f_rhs`. The generator accumulates
the multiplier-weighted terms directly into the sparse Lagrangian Hessian.

The two inverses are symmetric, so they are carried as their `vech`
(`n(n+1)/2` variables) with the symmetrised rows above (`n(n+1)/2` rows). For a
symmetric positive definite `Z` the equation `Z X + X Z = 2I` has the unique
solution `X = Z⁻¹`. In an eigenbasis of `Z`, each entry of `X` is determined
by the sum of the corresponding two positive eigenvalues. The full equation
`Z X = I` would give `n²` rows for the same symmetric unknowns. The matrix
`HH'` must be positive definite, so `H` needs full row rank. The engine checks
this at the initial condition and on the nodes of starting, restarted and
converged trajectories. For inverses computed during tracing, the code adds a
small diagonal shift relative to the matrix's trace.

A row of `M` that already reads `e_i'` gives `A[i,:] = ∂f_rhs[i,:]/∂x` outright and
is not lifted. Kinematic rows `q̇ = v`, first-order lag states and delay states are
all free this way. A row whose only nonzero is a state-independent diagonal — `J
q̈ = τ` — is divided through by it first, which turns it into a free row too.

The flows of `P`, `S`, and `Σ` appear directly in their collocation rows.
Each row reads its own stage and subtracts the neighboring matrix with a
constant coefficient, so its curvature stays local to the stage.

### Active columns

`M` must be symmetric positive definite along the trajectory. The trace checks
symmetry, and the engine checks positive definiteness at the initial state.
Symmetry makes each identity row an identity column, decoupling those rows
from the remaining mass block. A column can be omitted from that block when
its defining right-hand side is structurally zero there. The trace retains
the following candidate columns.

```
A, column j    ∂f_rhs/∂x_j or ∂M/∂x_j has a structurally nonzero entry on a mass row
B, column j    ∂f_rhs/∂u_j has a structurally nonzero entry on a mass row
G, column j    G_rhs[:,j] has a structurally nonzero entry on a mass row
```

The criterion for `A` keeps a column even when the two terms in its right-hand
side happen to cancel.

## Time and the collocation rows

The discretisation runs on `τ ∈ [0,1]` and physical time is `t = tf·τ`. The step
the kernels are handed is `h_τ`; with a fixed horizon `tf` is folded into it and
`h_τ` *is* the physical step.

The full KKT equations use Julia's one-based indexing and `N = data.N`
nodes. Each of the `N−1` stage blocks covers one interval, indexed by `b`,
from node `b` to node `b+1`, with physical step `h = tf/(N−1)`.
The nominal control `u_b = sol.u[:, b]` acts on that interval. Evaluate
`A, B, G, C, H, Q, R` at the right endpoint using that control.
Write `D = C'(HH')⁻¹C` as in the filter above. The innovation term is
`P_{b+1} D P_{b+1}`. Both SOFFC formulations use the forward rows

```
x_{b+1} − x_b = h ẋ_{b+1}
P_{b+1} − P_b = h (A P_{b+1} + P_{b+1} A' + G G' − P_{b+1} D P_{b+1})
```

with `x₁ = x0` and `P₁ = P0`. Each symmetric matrix is stored as `vech`,
the lower triangle in column-major order.

### Cost-to-go row

With `formulation=:cost_to_go`, block `b` stores `S_b`. The backward row
and the recovered gain use the toolbox’s positive cost-to-go convention.

```
S_b − S_{b+1} = h (A' S_b + S_b A − (S_b B + Nc) R⁻¹ (B' S_b + Nc') + Q)
S_N = Qpsi
L_b = R⁻¹ (B' S_b + Nc')
```

`Nc = ½∂²l/∂x∂u` (called `N` in the code) is the cross weight when `cross_terms=true`. With the default
`cross_terms=false`, `Nc = 0` and the row uses `A' S + S A − S B R⁻¹ B' S + Q`.

### Estimate-covariance row

With `formulation=:covariance`, block `b` stores the free gain `L_b` and
the right-endpoint covariance `Σ_{b+1}`. Define `F = A − B L_b`. The forward
row is

```
Σ_{b+1} − Σ_b = h (F Σ_{b+1} + Σ_{b+1} F' + P_{b+1} D P_{b+1})
Σ₁ = 0
```

Thus `sol.u[:, b]` pairs with `sol.L[:, :, b]` and `sol.Σ[:, b+1]`.
With `linear_solver=:sweeps`, the linearized covariance rows can be solved
for `P` first and then `Σ`, since only the latter depends on both matrices.
The transpose solve uses the reverse order.

### [Multiplicative noise (`noise_order = 1`)](@id multiplicative-noise)

By default the noise maps are evaluated along the mean: `G(x̄, ū)` and
`H(x̄)`. With `SOFFCProblem(...; formulation=:covariance, noise_order=1)`
they are expanded to first order around it. Write `δx = e + δx̂`, where `e`
is the filter error (covariance `P`) and `δx̂ = x̂ − x̄` the estimate's
deviation (covariance `Σ`). The applied control deviates by `δu = −L δx̂`.
For column `k` of `G`, with `Gx_k = ∂G_k/∂x` and `Gu_k = ∂G_k/∂u`:

```
G_k(x, u) ≈ G_k + Gx_k e + (Gx_k − Gu_k L) δx̂
E[G G'] = G G' + sum_k [ Gx_k P Gx_k' + (Gx_k − Gu_k L) Σ (Gx_k − Gu_k L)' ]
E[H H'] = H H' + sum_k [ Hx_k (P + Σ) Hx_k' ]
```

`E[G G']` replaces `G G'` in the `P` row, since only the error sees the
process noise.

With a mass matrix, `G = M⁻¹ G_rhs` and its Jacobians are never formed
symbolically. Like `A`, `B` and `G`, they are lifted on the mass rows only,
with linear defining rows

```
M ∂G_k/∂x_j = ∂G_rhs_k/∂x_j − (∂M/∂x_j) G_k,      M ∂G_k/∂u_j = ∂G_rhs_k/∂u_j
```

for the `(k, j)` that are structurally nonzero there (`jgcols`). The identity rows keep the explicit derivative. `W = E[H H']⁻¹` replaces `(H H')⁻¹` in both rows. It is
lifted whenever `H` depends on the state, because it then reads `P` and `Σ`.

The filter gain stays `K = P C' W`. With that gain the cross covariance
`E[e δx̂']` has zero forcing, `K C P − K E[HH'] K' = 0`, so the error stays
orthogonal to the estimate. The state covariance is therefore still `P + Σ`.

The `P` rows then read `L` and `Σ`, so the filter depends on the control and
separation is lost. The gain stationarity is still right-multiplied by `Σ`,
so the gain recursion of the start applies unchanged; its re-solve takes `P`,
`Σ` and `W` together by Newton, stage by stage. For affine noise maps these
expectation identities are exact for the specified deviation moments. With
nonlinear dynamics or observations, the state and estimate moments still come
from the linearised model.

Solvers and projections:

- `:sweeps` handles the coupling. Each stage block is the covariance
  triangle plus a correction on the few `P` rows the feedback noise reaches,
  solved by Woodbury. When `H` depends on the state, the lifted `W` (which
  reads `P + Σ`) is a third part of the stage, bordered by a Schur complement
  on its `ny(ny+1)/2` unknowns.
- The structural restoration stays on. It re-solves `P`, `Σ` and `W`
  together by the same Newton on the stage blocks, with `x`, `u` and the gains
  kept, instead of the Riccati step with the noise along the mean, which would
  land off the first-order `P` rows.

## The objective

Both formulations use the same nominal running cost `l` and terminal cost
`phi`. The table gives the uncertainty corrections added to those costs.
The table uses **full KKT** endpoint samples. For [reduced midpoint](@ref "How the cost is evaluated"),
use midpoint coefficients and average the neighboring moments first.
Each method sums the running costs with weight `h` and adds the terminal cost once.

| Formulation | Running correction in block `b` | Terminal correction |
|---|---|---|
| `:cost_to_go` | `tr(Q P_{b+1}) + tr(S_b P_{b+1} D P_{b+1})` | `tr(Qpsi P_N)` |
| `:covariance` | `tr(Q (P_{b+1} + Σ_{b+1})) + tr((L_b' R L_b − Nc L_b − L_b' Nc') Σ_{b+1})` | `tr(Qpsi (P_N + Σ_N))` |

The cost-to-go implementation evaluates the innovation term as
`tr(W C P_{b+1} S_b P_{b+1} C')`, with `W = (HH')⁻¹`, so the final
product has observation dimension `ny × ny`.

The covariance objective charges for variability of the physical state through
`P + Σ`. Feedback effort depends only on `Σ` because the controller acts on the
estimate. Under the LQG cost assumptions below, substituting the recovered
Riccati gain into the covariance formulation and summing its implicit Euler
rows gives the cost-to-go objective on the same grid. Bounds on `L` can change
the optimum.

The running weights are the half-Hessians `Q = ½∂²l/∂x²`, `Nc = ½∂²l/∂x∂u` and
`R = ½∂²l/∂u²`, so that a deviation costs `δx'Q δx + 2 δx'Nc δu + δu'R δu`. The
terminal weight `Qpsi` defaults to `½∂²phi/∂x²` and can be supplied through `Qf`.

### The cross weight

Both SOFFC formulations accept `cross_terms=true` on `SOFFCProblem`. By
default the mixed Hessian block is zero in the feedback approximation. The
nominal running cost always uses the full `l`.

Only feedback sees `Nc`. With `δx = e + δx̂` and `δu = −L δx̂`, the error `e` and the
estimate's deviation `δx̂` are uncorrelated, so

```
E[2 δx'Nc δu] = −2 tr(Nc L E[δx̂ δx']) = −tr((Nc L + L'Nc') Σ)
```

and `tr(Q P)`, the cost of the error, is unchanged. Open loop (`SOOCProblem`) has
`δu = 0`, so it ignores `Nc`.

- `:covariance`: `Nc` enters the running cost above. The gain stationarity becomes
  `(R L − B' S^Σ − Nc') Σ = 0` (with `S^Σ` the multiplier of the `Σ` rows, in the sign used by the gain recursion), and under `noise_order = 1` it becomes
  `L = (R + Σₖ Guₖ' S^P Guₖ)⁻¹ (B' S^Σ + Σₖ Guₖ' S^P Gxₖ + Nc')`. The gain start
  takes it from the generated derivatives, so nothing else changes.
- `:cost_to_go`: the regulator Riccati and the gain above. The filter part
  `tr(Q P) + tr(S P D P)` keeps its form. Equivalently, the row is the plain Riccati in
  `A − B R⁻¹ Nc'` and `Q − Nc R⁻¹ Nc'`, and that form is what `complete_guess` and the
  structural projections integrate.

For order-zero noise, the equivalence holds on the implicit Euler grid.
With `Q_L = Q − Nc L − L'Nc' + L'R L` and the
gain `L_b = R⁻¹ (B' S_b + Nc')`, the `S` row reads `S_b − S_{b+1} = h (F' S_b +
S_b F + Q_L)` with `F = A − B L_b`. The `tr(S_b Σ_{b+1})` terms cancel at each
stage and `tr(S_b Σ_b) − tr(S_{b+1} Σ_{b+1})` telescopes across stages, so the
covariance objective at the Riccati gains equals the cost-to-go objective on the
grid (tested to 1e-10).

**What the theory covers.** The expansion is justified (Berret & Jean,
arXiv:2603.04994, hypothesis (H)) for a cost that is quadratic in `(x, u)` with
`R ≻ 0`, `Q ⪰ 0` and `Qpsi ⪰ 0`. Hypothesis (H) also assumes no x–u cross term.
That part of it is the classical LQG extension: the same separation holds for any
cost whose joint weight `[Q Nc; Nc' R]` is positive semidefinite, i.e.
`Q − Nc R⁻¹ Nc' ⪰ 0`. The half-Hessians of a general cost are a heuristic
extension, and the code does not project them onto the PSD cone. Two things help
you stay inside the theory:

- `l_mean(x,u,t)` and `phi_mean(x,t)`, optional keywords of every problem type,
  are costed **along the mean only**: they are added to the objective, and left
  out of `Q`, `Nc`, `R`, `Qpsi` and the variance terms. Non-quadratic or non-convex
  terms belong there, and so does a cross term you want costed along the mean only.
- `weights_report(sol)` runs after every solve, and `solve` warns when it fails.
  It checks `R ≻ 0`, `Q ⪰ 0` and `Qpsi ⪰ 0` along the solution. With mixed
  curvature enabled, it also checks `Q − Nc R⁻¹ Nc' ⪰ 0`.

## Positive semidefiniteness

The NLP puts a lower bound of zero on the diagonal entries of `P` and `S`
and leaves the off-diagonal entries free. The estimate covariance `Σ` of
`:covariance` has no bounds: each of its rows is a linear Lyapunov step with
positive semidefinite forcing, so `Σ` is positive semidefinite wherever the
rows hold and the closed loop stays inside the Lyapunov domain
(`Re λ(I/2 − h(A − BL)) > 0` at every stage). The objective returns `Inf`
outside that domain, so MadNLP's line search backtracks. A start outside it
raises an error. `solve` checks positive
semidefiniteness after solving by default. For `:cost_to_go`, inspect
`psd_report(sol).cov` and `.cost` for `P` and `S`. For `:covariance`, inspect
`.cov` and `.Σ` for `P` and `Σ`. A singular estimate covariance is valid,
including `Σ₁ = 0`.

If a block fails, the report gives the most negative eigenvalue outside
tolerance and its node. Check convergence and boundary data, and compare
with a finer grid to assess discretisation error.

## Terminal weight

`Qf` (that is, `Qpsi`) has three forms, tested in this order:

1. a **function** of `x` — used as written; this is where a Gauss-Newton weight
   goes, see `gn_weight`;
2. a nonempty **matrix** — pinned to that constant;
3. **omitted** — `½∂²phi/∂x²`, exact.

In `:cost_to_go`, `Qpsi` supplies both the terminal condition `S_N` and
the weight on `P_N`. When the terminal weight depends on an endpoint
variable, a tail block defines `S_N`. In `:covariance`, `Qpsi` weights
`P_N + Σ_N` directly in the terminal objective.
