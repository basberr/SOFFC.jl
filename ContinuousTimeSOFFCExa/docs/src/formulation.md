# Formulation

`SOFFCProblem` supports two formulations for the feedback law
`u_applied = u − L * (x̂ − x)`, where `x` is the nominal state and `x̂` is the
state estimate (the convention of `ContinuousTimeSOFFC`). Both optimize the nominal
control `u` and propagate the estimation-error covariance `P`. The full KKT system stores `−L` internally. The reduced KKT system, `sol.L`, `feedback_gain_cov`, `L_guess`, `L_lb` and `L_ub` all use `L`.

| Constructor keyword | Feedback gain | Second matrix |
|---|---|---|
| `formulation=:cost_to_go` (default) | Recover the unconstrained LQG gain from the regulator Riccati equation. | Cost-to-go matrix `S`, propagated backward. |
| `formulation=:covariance` | Optimize `L` at each stage, optionally with bounds `L_lb` and `L_ub`. | Estimate covariance `Σ`, propagated forward. The modeled state covariance is `P + Σ`. |

See the [user guide](@ref "Feedback formulation") for solver calls and output shapes.

## Reduced midpoint transcription

The experimental `method=:reduced_kkt` uses implicit midpoint for all three
problem types. For a fixed step of length `h`, the nominal dynamics satisfy

```
xₘ = (xᵢ + xᵢ₊₁)/2
M(xₘ,tₘ) (xᵢ₊₁ − xᵢ) = h f_rhs(xₘ,uᵢ,tₘ)
```

Det evaluates the running cost at these midpoints and the terminal cost
at the final node. MadNLP receives the exact Hessian of this discrete
Lagrangian, including the dynamics constraints. There is no SR1 history.
SOOC keeps the nominal variables and constraints and adds a covariance
cost to the objective. Both stochastic models differentiate their moment
propagation internally. No moment equality rows or terminal tail enter the NLP.

For free-time Det, SOOC and cost-to-go, the integration coordinate is
`τ = t / tf`. Each interval has a local duration variable tied to the
same final time by equality constraints. The midpoint state is the average
of the endpoint states. The descriptor derivative remains in physical
units. The moment oracle multiplies drift, input, observation and running
weights by `tf`, and both noise amplitudes by `sqrt(tf)`. This multiplies
each continuous Riccati right-hand side and the running cost by `tf`.
The oracle differentiates the scaling, physical sampling time, any
explicit dependence on `p.tf` and the terminal weight at `t = tf`.
The nominal and moment grids share the same normalized time coordinate.

On a moment substep of length h, for a Riccati flow
`X′ = A X + X Aᵀ + V − X D X`, form

```
T = h [-Aᵀ D; V A]
E = I + (I − T/2 + T²/12)⁻¹ T
[U; W] = E [I; X]
X₊ = W U⁻¹
```

The implementation uses pivoted LU solves. For an output gradient Y, the
input gradient is `U⁻¹ Y U⁻ᵀ`. A forward filter sweep and a backward
regulator sweep use this same routine. Both are reversed for the gradient.
The regulator completes the square when a mixed weight is present.

**SOOC.** The state covariance satisfies the Lyapunov equation
`P′ = A P + P Aᵀ + G Gᵀ`, with initial value `P0`. Set `D = 0` in the
flow above. Then `E₁₂ = 0` and the denominator `U = E₁₁` is independent of
`P`. Substeps with the same frozen coefficients and length reuse one LU
factorization. Each substep adds `h tr(Q (P + P₊)/2)` to the cost, and
the terminal contribution is `tr(Qf P(T))`.

Starting with `Λ(T) = Qf`, the backward pass through a substep is

```
Y = Λ₊ + h Q/2
Λ = h Q/2 + U⁻¹ Y U⁻ᵀ
```

The solver also differentiates the frozen coefficients, the terminal
weight and any free-time scaling. SOOC requires no observation model,
feedback gain or inverse of the control weight. See [the scalar example](@ref "Det and SOOC on a scalar system").

With the default `gain_policy=:explicit` the covariance formulation uses a forward
Lyapunov step. Write `F = A − B L`, `Pₘ = (P + P₊)/2` and `Bᵢ = Pₘ D Pₘ`.
The oracle reuses the Padé step above for

```
Σ′ = F Σ + Σ Fᵀ + Bᵢ
(X, A, V, D) = (Σ, F, Bᵢ, 0)
```

For frozen coefficients this leaves any stationary covariance unchanged.
It preserves positive semidefiniteness in exact arithmetic when Σ and
Bᵢ are positive semidefinite and the solves are nonsingular. The
stochastic running cost uses averages of adjacent P and Σ values.
For order-one noise, a half step with the initial effective noise
covariances predicts the midpoint P and Σ. The full step starts again
from the original moments and uses the predicted effective noise.
The adjoint differentiates both steps, including the derivatives of
`M G = G_rhs` for state-dependent mass. Rate and conditioning should be
checked by grid refinement for stiff or saturated problems.

The default substep counts use a cost-to-go quadrature estimate on the
starting trajectory. The estimate can miss fast transients of Σ when
the regulator is nearly stationary. For `:covariance`, the solver also
computes the spectral radius ρ of `A − B L` at each stage using the initial
bounded gain. It takes at least `ceil(h ρ)` substeps over the interval of
length h, subject to a cap of 32. The counts stay fixed throughout the
solve, so the adjoint differentiates a fixed map.

These are heuristics. Neither the initial spectrum nor the quadrature
estimate bounds the error for later gains or coupled first-order noise.
Set `substeps=fill(2,N-1)` to override both rules and check a fixed
subdivision without increasing the number of controls.

### Eliminating unconstrained feedback

The experimental `gain_policy=:eliminated` option computes feedback inside
the oracle. The current implementation minimizes over the gain at each
time. It freezes the nominal coefficients over a control interval, but
the cost-to-go matrix S(t) evolves backward from the terminal condition.
Using the public sign convention, the gain solves
`R L(t) = Bᵀ S(t) + Nᵀ` with the effective weights on that substep.

For example, consider a scalar integrator with unit effort and terminal
weights and zero running state and mixed weights. With additive noise,
`L(t) = S(t) = 1/(1 + T - t)`. All coefficients are constant, yet the
gain rises from 0.5 to 1 over the last unit of time.

Elimination alone places no restriction on time variation. Eliminating
a held gain would require minimizing the interval cost over one shared
matrix. Use the default `gain_policy=:explicit` for one held gain per
interval or for gain bounds.

For additive noise the usual two Riccati sweeps suffice. For first-order
noise the forward and backward equations are coupled. The oracle iterates
on small matrices at each **moment substep**. Let J₀ be the discretized
additive-noise stochastic cost, with process and measurement covariances
V and W and joint cost weight Bc. For a substep of length h, differentiate
J₀ at the current effective coefficients using the existing moment adjoints.

```
Bc = [Q  N; Nᵀ R]                 M = [X Z; Zᵀ U] = (∂J₀/∂Bc) / h
Λ = (∂J₀/∂V) / h                  Ω = (∂J₀/∂W) / h
```

All matrix derivatives use the Frobenius inner product. In particular
`2h Z = ∂J₀/∂N`. In the continuous limit X, Z and U are the state,
state-control and control covariances. Λ and Ω measure the marginal cost
of additional process and sensor noise. They depend on the whole horizon.

Write `Fⱼ = [Gxⱼ Guⱼ]` for the Jacobian of each solved process diffusion
column and `Hxᵢ` for the sensor noise Jacobians. Form new shifts relative
to the original coefficients.

```
ΔV  = ∑ Fⱼ M Fⱼᵀ
ΔW  = ∑ Hxᵢ X Hxᵢᵀ
ΔBc = ∑ Fⱼᵀ Λ Fⱼ + blockdiag(∑ Hxᵢᵀ Ω Hxᵢ, 0)
```

These shifts can induce a mixed cost even when the input N vanishes.
Repeat the Riccati sweeps at the effective coefficients until the shifts
agree. With effective coefficients denoted by a tilde, the stochastic
objective and the recovered positive-sign gain are

```
J = J₀(Ṽ,W̃,B̃c) − ∑ h (⟨Λ,ΔV⟩ + ⟨Ω,ΔW⟩)
L(t) = R̃⁻¹ (Bᵀ S(t) + Ñᵀ)
```

The subtraction removes a double count. At a fixed point, the derivative
of J₀ with respect to the effective weights pairs M with the change in
the noise prices. Its derivative with respect to effective noise pairs the
prices with the change in M. The subtraction cancels both implicit terms.
This leaves the usual coefficient derivatives and the explicit noise-map
weights `2h Λ Fⱼ M` and `2h Ω Hxᵢ X`. Thus the gradient is the stationary
envelope derivative up to the inner tolerance. The Hessian still uses local
control curvature and positive SR1 updates.

The regulator adjoint gives the estimate covariance at the nodes after
adding the second half of the innovation quadrature. Recovering L requires
only a solve with the effective effort matrix. No inverse of Σ or dense
trajectory Hessian is needed. A sweep costs linear work in the number of
substeps, with cubic dense matrix operations for fixed channel counts.
First-order noise multiplies this cost by the number of inner iterations.

The oracle starts each new evaluation from the last converged corrections.
Within an iteration, the local Padé flows depend only on the current
corrections and frozen nominal data. Julia threads build them independently
across moment substeps. The Riccati propagation and adjoint recursions then
follow their time order. The convergence test uses the largest relative
block residual over all substeps, with a scale floor of `1e-4` and tolerance
`1e-10`. A failed iteration can restart from zero corrections.

The inner iteration reuses the last shifts. It stops at a maximum block
residual of `1e-10`, scaling each block by the larger of `1e-4` and the
largest absolute target entry. It retries from zero after a failed solve
or 80 iterations and rejects an unsuccessful trial. Strong multiplicative
noise can prevent convergence. Check the optimization status, PSD, mesh
refinement and the cost of the feedback actually used in simulation.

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

For `N` nodes there are `N−1` stage blocks. Block `b` covers the interval
from node `b` to node `b+1`, with physical step `h = tf/(N−1)`.
The nominal control `u_b = sol.u[:, b]` acts on that interval. Evaluate
`A, B, G, C, H, Q, R` at the right endpoint using that control.
Write `CWC = C'(HH')⁻¹C` and `D = P_{b+1} CWC P_{b+1}` for the innovation
term. Both SOFFC formulations use the forward rows

```
x_{b+1} − x_b = h ẋ_{b+1}
P_{b+1} − P_b = h (A P_{b+1} + P_{b+1} A' + G G' − D)
```

with `x₁ = x0` and `P₁ = P0`. Each symmetric matrix is stored as `vech`,
the lower triangle in column-major order.

### Cost-to-go row

With `formulation=:cost_to_go`, block `b` stores `S_b`. The backward row
and the recovered gain use the toolbox’s positive cost-to-go convention.

```
S_b − S_{b+1} = h (A' S_b + S_b A − (S_b B + N) R⁻¹ (B' S_b + N') + Q)
S_N = Qpsi
L_b = R⁻¹ (B' S_b + N')
```

`N = ½∂²l/∂x∂u` is the cross weight when `cross_terms=true`. With the default
`cross_terms=false`, `N = 0` and the row uses `A' S + S A − S B R⁻¹ B' S + Q`.

### Estimate-covariance row

With `formulation=:covariance`, block `b` stores the free gain `L_b` and
the right-endpoint covariance `Σ_{b+1}`. Define `F = A − B L_b`. The forward
row is

```
Σ_{b+1} − Σ_b = h (F Σ_{b+1} + Σ_{b+1} F' + D)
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
The discrete objective sums the running costs with weight `h` and adds the
terminal cost once.

| Formulation | Running correction in block `b` | Terminal correction |
|---|---|---|
| `:cost_to_go` | `tr(Q P_{b+1}) + tr(S_b D)` | `tr(Qpsi P_N)` |
| `:covariance` | `tr(Q (P_{b+1} + Σ_{b+1})) + tr((L_b' R L_b − N L_b − L_b' N') Σ_{b+1})` | `tr(Qpsi (P_N + Σ_N))` |

The cost-to-go implementation evaluates the innovation term as
`tr(W C P_{b+1} S_b P_{b+1} C')`, with `W = (HH')⁻¹`, so the final
product has observation dimension `ny × ny`.

The covariance objective charges for variability of the physical state through
`P + Σ`. Feedback effort depends only on `Σ` because the controller acts on the
estimate. Under the LQG cost assumptions below, substituting the recovered
Riccati gain into the covariance formulation and summing its implicit Euler
rows gives the cost-to-go objective on the same grid. Bounds on `L` can change
the optimum.

The running weights are the half-Hessians `Q = ½∂²l/∂x²`, `N = ½∂²l/∂x∂u` and
`R = ½∂²l/∂u²`, so that a deviation costs `δx'Q δx + 2 δx'N δu + δu'R δu`. The
terminal weight `Qpsi` defaults to `½∂²phi/∂x²` and can be supplied through `Qf`.

### The cross weight

Both SOFFC formulations accept `cross_terms=true` on `SOFFCProblem`. By
default the mixed Hessian block is zero in the feedback approximation. The
nominal running cost always uses the full `l`.

Only feedback sees `N`. With `δx = e + δx̂` and `δu = −L δx̂`, the error `e` and the
estimate's deviation `δx̂` are uncorrelated, so

```
E[2 δx'N δu] = −2 tr(N L E[δx̂ δx']) = −tr((N L + L'N') Σ)
```

and `tr(Q P)`, the cost of the error, is unchanged. Open loop (`SOOCProblem`) has
`δu = 0`, so it ignores `N`.

- `:covariance`: `N` enters the running cost above. The gain stationarity becomes
  `(R L − B' S^Σ − N') Σ = 0` (with `S^Σ` the multiplier of the `Σ` rows, in the sign used by the gain recursion), and under `noise_order = 1` it becomes
  `L = (R + Σₖ Guₖ' S^P Guₖ)⁻¹ (B' S^Σ + Σₖ Guₖ' S^P Gxₖ + N')`. The gain start
  takes it from the generated derivatives, so nothing else changes.
- `:cost_to_go`: the regulator Riccati and the gain above. The filter part
  `tr(Q P) + tr(S D)` keeps its form. Equivalently, the row is the plain Riccati in
  `A − B R⁻¹ N'` and `Q − N R⁻¹ N'`, and that form is what `complete_guess` and the
  structural projections integrate.

The discrete equivalence still holds. With `Q_L = Q − N L − L'N' + L'R L` and the
gain `L_b = R⁻¹ (B' S_b + N')`, the `S` row reads `S_b − S_{b+1} = h (F' S_b +
S_b F + Q_L)` with `F = A − B L_b`. The `tr(S_b Σ_{b+1})` terms cancel at each
stage and `tr(S_b Σ_b) − tr(S_{b+1} Σ_{b+1})` telescopes across stages, so the
covariance objective at the Riccati gains equals the cost-to-go objective on the
grid (tested to 1e-10).

**What the theory covers.** The expansion is justified (Berret & Jean,
arXiv:2603.04994, hypothesis (H)) for a cost that is quadratic in `(x, u)` with
`R ≻ 0`, `Q ⪰ 0` and `Qpsi ⪰ 0`. Hypothesis (H) also assumes no x–u cross term.
That part of it is the classical LQG extension: the same separation holds for any
cost whose joint weight `[Q N; N' R]` is positive semidefinite, i.e.
`Q − N R⁻¹ N' ⪰ 0`. The half-Hessians of a general cost are a heuristic
extension, and the code does not project them onto the PSD cone. Two things help
you stay inside the theory:

- `l_mean(x,u,t)` and `phi_mean(x,t)`, optional keywords of every problem type,
  are costed **along the mean only**: they are added to the objective, and left
  out of `Q`, `N`, `R`, `Qpsi` and the variance terms. Non-quadratic or non-convex
  terms belong there, and so does a cross term you want costed along the mean only.
- `weights_report(sol)` runs after every solve, and `solve` warns when it fails.
  It checks `R ≻ 0`, `Q ⪰ 0` and `Qpsi ⪰ 0` along the solution. With mixed
  curvature enabled, it also checks `Q − N R⁻¹ N' ⪰ 0`.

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
