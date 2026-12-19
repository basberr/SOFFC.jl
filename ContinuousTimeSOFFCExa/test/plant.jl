# =============================================================================
# plant.jl --- part of ContinuousTimeSOFFCExa's test suite
#
# ONE small plant, shared by every test file, so the suite tests the module and
# not five different systems.  A damped mass-spring, in DESCRIPTOR form:
#
#     M(x) xdot = f_rhs(x, u),   M = [1 0; 0 m(x)],   x = [position, velocity]
#
# `M` is deliberately NOT the identity, and deliberately STATE-DEPENDENT: row 2
# needs the real lifting machinery (`liftrows == [2]`), row 1 does not (`qdot =
# v` is already an identity row) -- so one plant exercises identity-row
# detection AND lifting in the same trace, which is the thing `build_node_code`
# exists to get right.  Making `m` depend on `x` matters: a CONSTANT row is
# rescaled to the identity for free by `_prescale_free_rows!` before lifting
# ever runs (see build.jl), so a constant mass matrix would silently test
# nothing here.  nx = 2, nu = 1, nw = 1, ny = 1 keeps every solve under a second.
# =============================================================================

using LinearAlgebra
using ContinuousTimeSOFFCExa

# MadNLP 0.12 uses a solver marker and can wrap the runtime MUMPS state.
is_mumps(ls) = startswith(MadNLP.introduce(ContinuousTimeSOFFCExa._unwrap_ls(ls)), "MUMPS")

const PLANT_m, PLANT_k, PLANT_c = 2.0, 3.0, 0.5

M_plant(x, t=0.0) = [1.0 0.0; 0.0 (PLANT_m + 0.1 * x[1]^2)]
f_plant(x, u, t=0.0) = [x[2], u[1] - PLANT_k * x[1] - PLANT_c * x[2]]
G_plant(x, u, t=0.0) = reshape([0.0, 1.0], 2, 1)      # process noise on velocity
g_plant(x, t=0.0) = [x[1]]                            # position observed
H_plant(x, t=0.0) = reshape([0.3], 1, 1)

ell_plant(x, u, t=0.0) = 10.0 * x[1]^2 + 1.0 * x[2]^2 + 0.1 * u[1]^2
phi_plant(x, t=0.0) = 20.0 * x[1]^2 + 2.0 * x[2]^2

"""
A `ProblemData` at horizon `N`, `T` seconds, starting from rest at `x1 = 1`.

Trailing keywords go straight to `ProblemData`, so a test that needs one of the
optional blocks -- `Tmin`/`Tmax` for a free horizon, `Qf` for the tail, `xf` for
a terminal box -- asks for it here rather than restating the whole plant.
"""
plant_data(N::Int; T::Float64=2.0, kw...) = ProblemData(; problem_name="test_plant",
    nx=2, nu=1, nw=1, ny=1, N=N, T=T,
    x0=[1.0, 0.0], P0=1e-4 * Matrix(1.0I, 2, 2),
    x_lb=[-10.0, -10.0], x_ub=[10.0, 10.0], u_lb=[-50.0], u_ub=[50.0], kw...)

build_det(N::Int; T=2.0) = DetProblem(plant_data(N; T=T), f_plant, ell_plant, phi_plant;
    mass_matrix=M_plant)
build_sooc(N::Int; T=2.0) = SOOCProblem(plant_data(N; T=T), f_plant, G_plant, ell_plant,
    phi_plant; mass_matrix=M_plant)
build_soffc(N::Int; T=2.0) = SOFFCProblem(plant_data(N; T=T), f_plant, G_plant, g_plant,
    H_plant, ell_plant, phi_plant; mass_matrix=M_plant)
