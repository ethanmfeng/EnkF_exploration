"""
systems.py
==========
All filtering system definitions: dataclasses, dynamics, observation
operators and their Jacobians, prior samplers, and posterior grids.

DYNAMICS CATALOGUE
──────────────────
2D systems
  dyn_rot        : x_{n+1} = R(θ) x_n          rigid rotation (neutral, ρ=1)
  dyn_stable     : x_{n+1} = 0.80 R(θ) x_n     contractive rotation (ρ=0.80)
  dyn_unstable   : x_{n+1} = R D R^T x_n       mixed stable/unstable (λ∈{1.08,0.88})
  dyn_nonlin     : x_{n+1} = f_sin(x_n)         sinusoidal-mixing nonlinear map
  dyn_vanderpol  : Van der Pol oscillator (RK4)  ẋ₁=x₂, ẋ₂=μ(1-x₁²)x₂-x₁

OBSERVATION CATALOGUE
──────────────────────
Linear
  h_lin    : h(x) = x                               J = I
  h_p1     : h(x) = x₁                              J = [1, 0]

Nonlinear — saturating / bounded range
  h_at     : h(x) = arctan(2x)                      J_ii = 2/(1+4x_i²)
  h_trig   : h(x) = [sin(πx₁/2), tanh(x₁+x₂)]

Nonlinear — algebraic coupling
  h_cq     : h(x) = [x₁²+x₂, x₁−x₂²]              sign-changing Jacobian
  h_cr     : h(x) = [x₁x₂, x₁²−x₂²]               bilinear; multi-valued

Lorenz observation operators
  h63_tanh : tanh-scaled partial (x, z)            monotone, bounded
  h63_lin  : identity (full state)                  WW≡EnKF sanity
  h96_tanh : tanh-scaled partial every-other        monotone, bounded
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional, Dict, Tuple
from functools import reduce


# ══════════════════════════════════════════════════════════════════════
#  DATACLASSES
# ══════════════════════════════════════════════════════════════════════

@dataclass
class System1D:
    """1D system for verification only."""
    name: str
    U:    Callable      # potential  x -> scalar
    dU:   Callable      # gradient
    d2U:  Callable      # second derivative (WW metric = 1/d2U)
    h:    Callable      # observation
    dh:   Callable      # observation derivative
    domain: tuple = (-4., 4.)


@dataclass
class System2D:
    """
    2D filtering problem.

    Dynamics:  x_{n+1} = dynamics(x_n) + ξ,  ξ ~ N(0, Σ)
    Obs:       y_n     = h(x_n) + η,          η ~ N(0, Γ)
    Prior:     x ~ exp(-U(x))  (log-concave)

    All callables are particle-batched unless noted:
      dynamics : (N,2) → (N,2)   deterministic part; noise added in forecast
                                  (used only when f_ode is None)
      h        : (N,2) → (N,m)   observation function
      jac_h    : (2,)  → (m,2)   analytic Jacobian at a single particle
      grad_U   : (2,)  → (2,)    gradient of prior potential (for Langevin)
      U        : (N,2) → (N,)    potential (for posterior grid visualisation)
      f_ode    : (2,)  → (2,)    ODE RHS for RK4 integration; when set,
                                  forecast_2d integrates obs_skip steps of
                                  size dt_int instead of calling dynamics once.
    """
    name:     str
    dynamics: Callable
    h:        Callable
    jac_h:    Callable
    grad_U:   Callable
    Sigma:    np.ndarray    # (2,2) process noise covariance
    Gamma:    np.ndarray    # (m,m) obs noise covariance
    obs_dim:  int
    U:        Optional[Callable] = None
    domain:   tuple = (-4.5, 4.5)
    note:     str   = ""
    x0_true:  np.ndarray = field(default_factory=lambda: np.array([0.8, -0.5]))
    f_ode:    Optional[Callable] = None   # (2,)→(2,) ODE RHS; enables RK4 sub-stepping
    dt_int:   float              = 0.10   # RK4 timestep
    obs_skip: int                = 1      # number of RK4 steps per observation interval


@dataclass
class SystemLorenz:
    """
    General ND chaotic system (Lorenz-63, Lorenz-96).

    No analytical prior U is available for Lorenz systems.
    WW-EnKF therefore uses the ensemble covariance as the metric:
        Ĉ = Cov({x̂_i})  ≈  [∇²Û]⁻¹   (Brascamp-Lieb proxy)
    All filters coincide for linear h; differences are purely from
    nonlinear h via per-particle Jacobian J_i = ∇h(x̂_i).
    """
    name:     str
    d:        int
    obs_dim:  int
    f:        Callable      # vector field  (d,)→(d,)
    h:        Callable      # (N,d)→(N,m) batched obs
    jac_h:    Callable      # (d,)→(m,d) per-particle Jacobian
    Sigma:    np.ndarray    # (d,d) process noise covariance
    Gamma:    np.ndarray    # (m,m) obs noise covariance
    dt:       float
    obs_skip: int
    spin_up:  int = 3000
    note:     str = ""


# ══════════════════════════════════════════════════════════════════════
#  RK4 UTILITY
# ══════════════════════════════════════════════════════════════════════

def rk4_step(f: Callable, x: np.ndarray, dt: float) -> np.ndarray:
    """One RK4 integration step for ODE ẋ = f(x)."""
    k1 = f(x)
    k2 = f(x + 0.5*dt*k1)
    k3 = f(x + 0.5*dt*k2)
    k4 = f(x + dt*k3)
    return x + (dt/6.)*(k1 + 2*k2 + 2*k3 + k4)


# ══════════════════════════════════════════════════════════════════════
#  1D SYSTEMS
# ══════════════════════════════════════════════════════════════════════

SYSTEMS_1D: Dict[str, System1D] = {
    "gauss_linear": System1D(
        name="Gaussian prior, h=x",
        U   = lambda x: 0.5*x**2,
        dU  = lambda x: x,
        d2U = lambda x: np.ones_like(np.asarray(x, float)),
        h   = lambda x: x,
        dh  = lambda x: np.ones_like(np.asarray(x, float)),
    ),
}


# ══════════════════════════════════════════════════════════════════════
#  2D SYSTEM BUILDER
# ══════════════════════════════════════════════════════════════════════

def build_2d_systems(theta: float, sigma: float, gamma: float,
                     obs_skip: int = 5, dt_int: float = 0.02) -> Dict[str, System2D]:
    """
    Construct the full 2D system registry.

    Parameters
    ----------
    theta    : rotation angle (radians) for rotation-based dynamics
    sigma    : isotropic dynamics noise std  (Σ = σ²I)
    gamma    : isotropic obs noise std       (Γ = γ²I per obs dimension)
    obs_skip : RK4 steps per observation interval (for ODE systems)
    dt_int   : RK4 integration timestep; T_obs = obs_skip × dt_int
    """
    R   = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta),  np.cos(theta)]])
    Sig = sigma**2 * np.eye(2)
    G2  = gamma**2 * np.eye(2)
    G1  = gamma**2 * np.eye(1)
    T_obs = obs_skip * dt_int   # total observation interval

    # ── PRIORS ────────────────────────────────────────────────────────
    # Gaussian:  U(x) = |x|²/2,  ∇U = x,  [∇²U]⁻¹ = I
    def gU_gauss(x): return x.copy()
    def U_gauss(X):  return 0.5*(X[:,0]**2 + X[:,1]**2)

    # Quartic:   U(x) = Σ xᵢ⁴/4 + xᵢ²/2,  ∇U = x³+x,  [∇²U(x)]⁻¹ = diag(1/(3xᵢ²+1))
    # Log-concave: ∇²U(x) = diag(3x²+1) ≥ I > 0 everywhere.
    # Non-Gaussian and non-trivially anisotropic — activates WW metric variation.
    def gU_quartic(x): return np.array([x[0]**3+x[0], x[1]**3+x[1]])
    def U_quartic(X):  return X[:,0]**4/4 + X[:,0]**2/2 + X[:,1]**4/4 + X[:,1]**2/2

    # ── OBSERVATION OPERATORS ──────────────────────────────────────────
    # All h: (N,2)→(N,m), all jac_h: (2,)→(m,2)

    # --- Linear ---
    # h(x) = x,  J = I₂
    def h_lin(X):    return X.copy()
    def jh_lin(x):   return np.eye(2)

    # h(x) = [x₁],  J = [1, 0]
    def h_p1(X):     return X[:, 0:1]
    def jh_p1(x):    return np.array([[1., 0.]])

    # --- Saturating (arctan) ---
    # h(x) = arctan(2x),  J = diag(2/(1+4xᵢ²))
    # Range: (-π/2, π/2) per component. Jacobian → 0 for large |x|.
    def h_at(X):     return np.stack([np.arctan(2*X[:,0]), np.arctan(2*X[:,1])], 1)
    def jh_at(x):    return np.diag([2./(1+4*x[0]**2), 2./(1+4*x[1]**2)])

    # --- Algebraic coupling (coupled quadratic) ---
    # h(x) = [x₁²+x₂,  x₁−x₂²],  J = [[2x₁, 1],[1, -2x₂]]
    # Jacobian changes sign: det J = -4x₁x₂-1, may be near-singular near origin.
    def h_cq(X):     return np.stack([X[:,0]**2+X[:,1], X[:,0]-X[:,1]**2], 1)
    def jh_cq(x):    return np.array([[2*x[0], 1.],[1., -2*x[1]]])

    # --- Bilinear (cross-product) ---
    # h(x) = [x₁x₂,  x₁²−x₂²],  J = [[x₂, x₁],[2x₁, -2x₂]]
    # Note: h(-x) ≠ h(x) in general, but h has multiple preimages
    # near x=0 → difficult for per-particle updates.
    def h_cr(X):     return np.stack([X[:,0]*X[:,1], X[:,0]**2-X[:,1]**2], 1)
    def jh_cr(x):    return np.array([[x[1], x[0]],[2*x[0], -2*x[1]]])

    # ── DYNAMICS (discrete maps — used as fallback when f_ode is None) ──

    # Rigid rotation: x_{n+1} = R(θ) xₙ,  ρ(A) = 1  (neutral stability)
    def dyn_rot(X):      return (R @ X.T).T

    # Stable contraction: x_{n+1} = 0.80 R xₙ,  ρ(A) = 0.80
    A_st = 0.80 * R
    def dyn_stable(X):   return (A_st @ X.T).T

    # Mixed stable/unstable: eigenvalues {1.08, 0.88}
    # One expanding mode, one contracting. Tests detectability requirement.
    D_un = np.diag([1.08, 0.88]);  A_un = R @ D_un @ R.T
    def dyn_unstable(X): return (A_un @ X.T).T

    # Nonlinear sinusoidal mixing (bounded, approximately contractive)
    # xᵢ_{n+1} = 0.85 xᵢ + 0.20 sin(x_{j}),  model error in forecast step.
    def dyn_nonlin(X):
        x1, x2 = X[:,0], X[:,1]
        return np.stack([0.85*x1 + 0.20*np.sin(x2),
                         0.85*x2 + 0.20*np.sin(x1)], 1)

    # Van der Pol oscillator (discrete map via embedded RK4 — legacy fallback)
    VDP_MU = 0.5
    def _vdp_rhs(x): return np.array([x[1], VDP_MU*(1-x[0]**2)*x[1] - x[0]])
    def dyn_vanderpol(X):
        out = np.empty_like(X)
        for i in range(len(X)):
            xi = X[i].copy()
            for _ in range(obs_skip):
                xi = rk4_step(_vdp_rhs, xi, dt_int)
            out[i] = xi
        return out

    # ── ODE GENERATORS (for RK4 sub-stepping via f_ode) ───────────────
    # Each f_ode(x) is a per-particle (2,)→(2,) vector field such that
    # integrating for T_obs = obs_skip × dt_int recovers the discrete map.

    # Rotation ODE: ẋ = Ω x, Ω = [[0,-ω],[ω,0]], ω = θ/T_obs
    # e^{Ω T_obs} = R(θ) exactly.
    omega_rot = theta / T_obs
    Omega_rot = np.array([[0., -omega_rot], [omega_rot, 0.]])
    def f_ode_rot(x):   return Omega_rot @ x

    # Stable rotation ODE: ẋ = [[γ,-ω],[ω,γ]] x
    # eigenvalues e^{(γ±iω)T_obs} = 0.80·e^{±iθ}  →  γ = ln(0.80)/T_obs
    gamma_st = np.log(0.80) / T_obs
    A_ode_st = np.array([[gamma_st, -omega_rot], [omega_rot, gamma_st]])
    def f_ode_stable(x): return A_ode_st @ x

    # Unstable ODE: ẋ = R diag([λ₁,λ₂]) Rᵀ x, λₖ = ln(dₖ)/T_obs
    lam_un = np.log(np.array([1.08, 0.88])) / T_obs
    A_ode_un = R @ np.diag(lam_un) @ R.T
    def f_ode_unstable(x): return A_ode_un @ x

    # Van der Pol ODE: ẋ₁=x₂, ẋ₂=μ(1-x₁²)x₂-x₁  (same _vdp_rhs defined above)

    # ── FACTORY HELPER ────────────────────────────────────────────────
    def mk(name, gU, U, h, jh, dyn, G, m, note="", f_ode=None, **kw):
        return System2D(name=name, dynamics=dyn, h=h, jac_h=jh,
                        grad_U=gU, U=U, Sigma=Sig, Gamma=G, obs_dim=m,
                        note=note, f_ode=f_ode, dt_int=dt_int,
                        obs_skip=obs_skip, **kw)

    vdp_note_detail = (f"Van der Pol: ẋ₁=x₂, ẋ₂=0.5(1-x₁²)x₂-x₁ "
                       f"(RK4, {obs_skip}×Δt={dt_int} = T_obs={T_obs:.3f}). "
                       f"Stable limit cycle. x₁=displacement, x₂=velocity.")

    return {
        # ── Sanity checks ─────────────────────────────────────────────
        "gauss_linear_rot": mk(
            "Gauss · h=x · rotation  [all filters ≡]",
            gU_gauss, U_gauss, h_lin, jh_lin, dyn_rot, G2, 2,
            f_ode=f_ode_rot,
            note="Linear h + Gaussian: EnKF=WW=PC at τ=1 (exact Kalman). Sanity."),

        # ── Group A: fixed rotation, varying h and prior ──────────────
        "gauss_arctan_rot": mk(
            "Gauss · h=arctan(2x) · rotation  [J_i effect only]",
            gU_gauss, U_gauss, h_at, jh_at, dyn_rot, G2, 2,
            f_ode=f_ode_rot,
            note="Gaussian prior: metric trivial (I). Difference is per-particle J_i only."),

        "quartic_arctan_rot": mk(
            "Quartic · h=arctan(2x) · rotation  [full WW regime]",
            gU_quartic, U_quartic, h_at, jh_at, dyn_rot, G2, 2,
            f_ode=f_ode_rot,
            note="Both metric [∇²U]⁻¹ and J_i vary per particle. Full WW test."),

        "quartic_coupled_rot": mk(
            "Quartic · h=[x₁²+x₂, x₁−x₂²] · rotation",
            gU_quartic, U_quartic, h_cq, jh_cq, dyn_rot, G2, 2,
            f_ode=f_ode_rot,
            note="Coupled quadratic h; Jacobian sign changes near origin."),

        "quartic_bilinear_rot": mk(
            "Quartic · h=[x₁x₂, x₁²−x₂²] · rotation",
            gU_quartic, U_quartic, h_cr, jh_cr, dyn_rot, G2, 2,
            f_ode=f_ode_rot,
            note="Bilinear h with multiple preimages; hardest for per-particle update."),

        "quartic_partial_rot": mk(
            "Quartic · h=x₁ (partial) · rotation",
            gU_quartic, U_quartic, h_p1, jh_p1, dyn_rot, G1, 1,
            f_ode=f_ode_rot,
            note="Only x₁ observed; x₂ inferred through rotational mixing."),

        # ── Group B: fixed quartic+arctan, varying dynamics ───────────
        "quartic_arctan_stable": mk(
            "Quartic · h=arctan · stable dynamics (ρ=0.80)",
            gU_quartic, U_quartic, h_at, jh_at, dyn_stable, G2, 2,
            f_ode=f_ode_stable),

        "quartic_arctan_unstable": mk(
            "Quartic · h=arctan · unstable dynamics (λ=1.08)",
            gU_quartic, U_quartic, h_at, jh_at, dyn_unstable, G2, 2,
            f_ode=f_ode_unstable,
            note="One expanding eigenvalue (1.08); tests detectability condition."),

        "quartic_arctan_nonlin_dyn": mk(
            "Quartic · h=arctan · sinusoidal-mixing dynamics",
            gU_quartic, U_quartic, h_at, jh_at, dyn_nonlin, G2, 2,
            note="Nonlinear discrete map — no ODE form; uses single map application."),

        # ── Group C: Van der Pol dynamics ─────────────────────────────
        "quartic_arctan_vdp": mk(
            "Quartic · h=arctan · Van der Pol dynamics (μ=0.5)",
            gU_quartic, U_quartic, h_at, jh_at, dyn_vanderpol, G2, 2,
            f_ode=_vdp_rhs,
            note=vdp_note_detail),

        "gauss_lin_vdp": mk(
            "Gauss · h=x · Van der Pol dynamics  [WW≡EnKF on nonlin dyn]",
            gU_gauss, U_gauss, h_lin, jh_lin, dyn_vanderpol, G2, 2,
            f_ode=_vdp_rhs,
            note=("Linear h on Van der Pol: tests how filters handle nonlinear "
                  "dynamics alone (no h nonlinearity). WW≡EnKF expected.")),

        "quartic_bilinear_vdp": mk(
            "Quartic · h=[x₁x₂, x₁²−x₂²] · Van der Pol dynamics",
            gU_quartic, U_quartic, h_cr, jh_cr, dyn_vanderpol, G2, 2,
            f_ode=_vdp_rhs,
            note="Hardest case: nonlinear dynamics + bilinear h."),
    }


# ══════════════════════════════════════════════════════════════════════
#  LORENZ SYSTEM BUILDERS
# ══════════════════════════════════════════════════════════════════════

def build_lorenz63(p: dict) -> SystemLorenz:
    """
    Lorenz-63 with tanh-scaled partial observation.

    State: (x, y, z)  — chaotic attractor (σ=10, ρ=28, β=8/3)
    Obs:   h(x,y,z) = [tanh(x/15), tanh((z−25)/15)]  — partial, bounded

    tanh scaling maps the attractor (x∈[-20,20], z∈[5,45]) into (-1,1),
    avoiding the aliasing of raw sin/cos on the attractor extent.
    y is unobserved; detectable through chaotic (x,y,z) coupling.
    """
    sig, rho, beta = p['sig_dyn'], p['rho'], p['beta']
    dt, skip, sp, go = p['dt'], p['obs_skip'], p['sigma_proc'], p['gamma_obs']

    def f(x): return np.array([sig*(x[1]-x[0]), x[0]*(rho-x[2])-x[1], x[0]*x[1]-beta*x[2]])

    def h(X):  # (N,3)→(N,2)
        return np.stack([np.tanh(X[:,0]/15.), np.tanh((X[:,2]-25.)/15.)], 1)
    def jac_h(x):  # (3,)→(2,3)
        s0 = 1./(15.*np.cosh(x[0]/15.)**2)
        s2 = 1./(15.*np.cosh((x[2]-25.)/15.)**2)
        return np.array([[s0, 0., 0.], [0., 0., s2]])

    return SystemLorenz(
        name=f"Lorenz-63  h=tanh([x/15,(z-25)/15])  Δt_obs={dt*skip:.2f}",
        d=3, obs_dim=2, f=f, h=h, jac_h=jac_h,
        Sigma=sp**2*np.eye(3), Gamma=go**2*np.eye(2),
        dt=dt, obs_skip=skip,
        note="Partial tanh obs (x,z); y hidden. Monotone, bounded in (-1,1).",
    )


def build_lorenz63_linear(p: dict) -> SystemLorenz:
    """
    Lorenz-63 with full linear observation h(x,y,z) = (x,y,z).
    Used as WW≡EnKF sanity check on chaotic dynamics.
    """
    sig, rho, beta = p['sig_dyn'], p['rho'], p['beta']
    dt, skip, sp, go = p['dt'], p['obs_skip'], p['sigma_proc'], p['gamma_obs']
    def f(x): return np.array([sig*(x[1]-x[0]), x[0]*(rho-x[2])-x[1], x[0]*x[1]-beta*x[2]])
    def h(X):     return X.copy()
    def jac_h(x): return np.eye(3)
    return SystemLorenz(
        name="Lorenz-63  h=x (linear full)  [WW≡EnKF sanity]",
        d=3, obs_dim=3, f=f, h=h, jac_h=jac_h,
        Sigma=sp**2*np.eye(3), Gamma=go**2*np.eye(3),
        dt=dt, obs_skip=skip,
        note="Full linear obs: all filters must agree (no h nonlinearity).",
    )


def build_lorenz96(p: dict) -> SystemLorenz:
    """
    Lorenz-96 with tanh-scaled partial observation.

    State: x ∈ ℝᵈ  (lattice; d=10 default)
    Obs:   h_k(x) = tanh(x_{2k} / 3.5)  for k=0,...,m-1  (every-other component)

    tanh/3.5 maps attractor (σ≈3.6 per component for F=8) into (-1,1).
    Unobserved components inferred through Lorenz-96 coupling dynamics.
    """
    d, F = p['d'], p['F']
    dt, skip, sp, go = p['dt'], p['obs_skip'], p['sigma_proc'], p['gamma_obs']
    obs_idx = np.arange(0, d, 2);  m = len(obs_idx)

    def f(x): return (np.roll(x,-1)-np.roll(x,2))*np.roll(x,1) - x + F

    def h(X):  # (N,d)→(N,m)
        return np.tanh(X[:, obs_idx] / 3.5)
    def jac_h(x):  # (d,)→(m,d)
        J = np.zeros((m, d))
        for k, i in enumerate(obs_idx):
            J[k, i] = 1./(3.5*np.cosh(x[i]/3.5)**2)
        return J

    return SystemLorenz(
        name=f"Lorenz-96  d={d}  F={F}  h=tanh(x[::2]/3.5)  Δt_obs={dt*skip:.2f}",
        d=d, obs_dim=m, f=f, h=h, jac_h=jac_h,
        Sigma=sp**2*np.eye(d), Gamma=go**2*np.eye(m),
        dt=dt, obs_skip=skip,
        note=f"Partial tanh obs (every-other of d={d}). Jacobian sech²(x/3.5)/3.5.",
    )


# ══════════════════════════════════════════════════════════════════════
#  SAMPLERS
# ══════════════════════════════════════════════════════════════════════

def sample_prior_1d(sys1d: System1D, n: int, seed: int = 0) -> np.ndarray:
    """Overdamped Langevin MCMC:  x ← x − dt ∇U + √(2dt) ξ."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    for _ in range(5000):
        x = x - 0.02*sys1d.dU(x) + np.sqrt(0.04)*rng.standard_normal(n)
    return x


def sample_prior_2d(sys: System2D, n: int, seed: int = 0) -> np.ndarray:
    """Overdamped Langevin MCMC from exp(−U) in ℝ²."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 2))
    for _ in range(10000):
        g = np.stack([sys.grad_U(x[i]) for i in range(n)])
        x = x - 0.02*g + np.sqrt(0.04)*rng.standard_normal((n, 2))
    return x


def lorenz_attractor_ic(sys_lor: SystemLorenz, seed: int = 0) -> np.ndarray:
    """Spin up from a near-attractor IC to obtain a point on the attractor."""
    rng = np.random.default_rng(seed)
    x = (np.array([1., 0., 0.]) if sys_lor.d == 3
         else rng.standard_normal(sys_lor.d))
    for _ in range(sys_lor.spin_up):
        x = rk4_step(sys_lor.f, x, sys_lor.dt)
    return x


# ══════════════════════════════════════════════════════════════════════
#  TRUE POSTERIOR GRID (2D, for visualisation only)
# ══════════════════════════════════════════════════════════════════════

def true_posterior_2d(sys: System2D, y_obs: np.ndarray,
                      n_grid: int = 80) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate the unnormalized posterior on a regular grid:
        p(x | y) ∝ exp(−U(x)) · exp(−½‖h(x)−y‖²_Γ)

    Returns (XX, YY, P) where P is normalised to integrate to 1 over the grid.
    """
    lo, hi = sys.domain
    xg = np.linspace(lo, hi, n_grid)
    XX, YY = np.meshgrid(xg, xg)
    XY = np.stack([XX.ravel(), YY.ravel()], 1)

    lp    = -sys.U(XY)
    resid = sys.h(XY) - y_obs
    Ginv  = np.linalg.inv(sys.Gamma)
    lp   -= 0.5*np.einsum('ni,ij,nj->n', resid, Ginv, resid)
    lp   -= lp.max()
    P     = np.exp(lp).reshape(n_grid, n_grid)
    P    /= P.sum() * ((hi-lo)/(n_grid-1))**2
    return XX, YY, P
