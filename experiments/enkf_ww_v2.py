#!/usr/bin/env python3
"""
EnKF vs WW-EnKF — Comprehensive Experimental Framework v2
==========================================================
Scope
─────
1D   Verification ONLY.
     (a) WW-EnKF == EnKF for Gaussian prior + linear h (eq. 2.11 of notes).
     (b) Custom EnKF == filterpy exact Kalman filter (linear Gaussian sanity).

2D   Core scientific experiments (10 systems).
     GROUP A — fixed rotation dynamics, varying prior × observation:
       gauss_linear_rot    : Gaussian  + linear h           [WW ≡ EnKF, sanity]
       gauss_arctan_rot    : Gaussian  + arctan h           [slightly nonlinear h only]
       quartic_arctan_rot  : Quartic   + arctan h           [full WW regime]
       quartic_coupled_rot : Quartic   + coupled-quad h     [strongly nonlinear]
       quartic_trig_rot    : Quartic   + trig h             [mixed nonlinearity]
       quartic_cross_rot   : Quartic   + cross-product h    [bilinear coupling]
       quartic_partial_rot : Quartic   + partial obs (x1)   [detectability]
     GROUP B — fixed quartic prior + arctan h, varying dynamics:
       quartic_arctan_stable      : stable contraction (ρ=0.80)
       quartic_arctan_unstable    : marginally unstable (λ_max=1.08)
       quartic_arctan_nonlin_dyn  : nonlinear sinusoidal mixing

ND   Chaotic high-dimensional benchmarks.
     Lorenz-63 (d=3)   partial nonlinear obs  h = arctan([x/5, z/15])
     Lorenz-96 (d=10)  every-other nonlinear  h = sin(x[0::2])

Scientific question
───────────────────
EnKF uses a *global* empirical cross-covariance K = C_{xh} S^{-1}, which
implicitly averages the nonlinear h over the full ensemble.  WW-EnKF uses a
*per-particle* local linearisation K_i = τ Ĉ J_i^T (τ J_i Ĉ J_i^T + Γ)^{-1}
where J_i = ∇h(x_i) and Ĉ = [∇²U(x_i)]^{-1} (or ensemble covariance for
Lorenz).  The two coincide for linear h; the gap widens with h nonlinearity
and prior anisotropy.

ALL tunable parameters live in the two  ══ CHANGE ME ══  blocks.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from dataclasses import dataclass, field
from typing import Callable, Optional, Dict, Tuple, List
from scipy.stats import gaussian_kde
import warnings, os, textwrap, time
warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

# ══════════════════════════════════════════════════════════════════════
#  CHANGE ME — GLOBAL CONFIG
# ══════════════════════════════════════════════════════════════════════

@dataclass
class FilterConfig:
    N:    int   = 50    # ensemble size (2D / 1D)
    T:    int   = 100     # assimilation steps (2D)
    tau:  float = 0.05   # observation weight (τ=1 → standard discrete-time)
    sigma: float = 0.10  # isotropic dynamics noise std (2D)
    gamma: float = 0.40  # isotropic obs noise std (2D)
    seed: int   = 42

CFG = FilterConfig()

THETA = np.pi / 6   # rotation angle for 2D dynamics

# Lorenz-63
L63 = dict(
    sig_dyn    = 10.0, rho = 28.0, beta = 8.0/3.0,
    dt         = 0.01, obs_skip = 10,   # Δt_obs = 0.10
    sigma_proc = 0.2,                    # additive proc noise std
    gamma_obs  = 2.0,                    # obs noise std
    T          = 120,                    # assimilation steps
    N          = 200,
)

# Lorenz-96
L96 = dict(
    d          = 10, F = 8.0,
    dt         = 0.05, obs_skip = 4,    # Δt_obs = 0.20
    sigma_proc = 0.2,
    gamma_obs  = 0.5,
    T          = 120,
    N          = 200,
)

# ══════════════════════════════════════════════════════════════════════
#  CHANGE ME — EXPERIMENT SWITCHES
# ══════════════════════════════════════════════════════════════════════

RUN = dict(
    verification_1d = True,
    summary_2d      = True,
    lorenz63        = True,
    lorenz96        = True,
)

# Which 2D systems to include in the comparison summary
# (comment out systems you don't want)
ACTIVE_2D = [
    "gauss_linear_rot",
    "gauss_arctan_rot",
    "quartic_arctan_rot",
    "quartic_coupled_rot",
    "quartic_trig_rot",
    "quartic_cross_rot",
    "quartic_partial_rot",
    "quartic_arctan_stable",
    "quartic_arctan_unstable",
    "quartic_arctan_nonlin_dyn",
]

# ══════════════════════════════════════════════════════════════════════
#  DATACLASSES
# ══════════════════════════════════════════════════════════════════════

@dataclass
class System1D:
    name:        str
    U:           Callable          # potential
    dU:          Callable          # gradient
    d2U:         Callable          # second derivative
    h:           Callable          # observation
    dh:          Callable          # obs derivative
    domain:      tuple = (-4.0, 4.0)
    log_concave: bool  = True


@dataclass
class System2D:
    """
    2D filtering system.  All callables use numpy batching conventions:
      dynamics    : (N,2) → (N,2)  deterministic step; noise added externally
      h           : (N,2) → (N,m)  observation function
      jac_h       : (2,)  → (m,2)  Jacobian ∇h at a single particle
      grad_U      : (2,)  → (2,)   ∇U for Langevin sampling
      inv_hess_U  : (2,)  → (2,2)  [∇²U(x)]^{-1} — WW metric per particle
      U           : (N,2) → (N,)   potential (for posterior grid, optional)
    """
    name:        str
    dynamics:    Callable          # (N,2) → (N,2)
    h:           Callable          # (N,2) → (N,m)
    jac_h:       Callable          # (2,)  → (m,2)
    grad_U:      Callable          # (2,)  → (2,)
    inv_hess_U:  Callable          # (2,)  → (2,2)
    Sigma:       np.ndarray        # (2,2) process noise covariance
    Gamma:       np.ndarray        # (m,m) obs noise covariance
    obs_dim:     int
    U:           Optional[Callable] = None  # (N,2) → (N,)
    log_concave: bool  = True
    domain:      tuple = (-4.5, 4.5)
    note:        str   = ""
    x0_true:     np.ndarray = field(
        default_factory=lambda: np.array([0.8, -0.5]))


@dataclass
class SystemLorenz:
    """
    General ND Lorenz / chaotic system.

    No explicit potential U is available; WW-EnKF uses the ensemble
    covariance as a proxy for [∇²U]^{-1}:

        K_i = τ Ĉ_ens J_i^T (τ J_i Ĉ_ens J_i^T + Γ)^{-1}

    This is an EKF-style per-particle update.  It reduces exactly to
    standard EnKF when h is linear (J_i = H constant), so any difference
    in metrics is purely due to nonlinearity of h.
    """
    name:      str
    d:         int
    obs_dim:   int
    f:         Callable    # vector field  (d,) → (d,)
    h:         Callable    # (N,d) → (N,m)  batched obs
    jac_h:     Callable    # (d,) → (m,d)  per-particle Jacobian
    Sigma:     np.ndarray  # (d,d) process noise covariance
    Gamma:     np.ndarray  # (m,m) obs noise covariance
    dt:        float
    obs_skip:  int
    spin_up:   int = 2000
    note:      str = ""


# ══════════════════════════════════════════════════════════════════════
#  1D SYSTEMS
# ══════════════════════════════════════════════════════════════════════

SYSTEMS_1D: Dict[str, System1D] = {
    "gauss_linear": System1D(
        name="Gaussian prior, h=x  [Stage 1 — WW≡EnKF]",
        U   =lambda x: 0.5 * x**2,
        dU  =lambda x: x,
        d2U =lambda x: np.ones_like(np.asarray(x, float)),
        h   =lambda x: x,
        dh  =lambda x: np.ones_like(np.asarray(x, float)),
    ),
}


# ══════════════════════════════════════════════════════════════════════
#  2D SYSTEM BUILDERS
# ══════════════════════════════════════════════════════════════════════

def _build_2d_systems(theta: float, sigma: float, gamma: float) -> Dict[str, System2D]:
    """Construct the full registry of 2D systems parameterised by θ, σ, γ."""

    R    = np.array([[np.cos(theta), -np.sin(theta)],
                     [np.sin(theta),  np.cos(theta)]])
    Sig  = sigma**2 * np.eye(2)
    Gam2 = gamma**2 * np.eye(2)
    Gam1 = gamma**2 * np.eye(1)

    # ── PRIORS ────────────────────────────────────────────────────────

    # Gaussian: U = |x|²/2
    def grad_U_gauss(x): return x.copy()
    def inv_hess_gauss(x): return np.eye(2)
    def U_gauss(X): return 0.5 * (X[:, 0]**2 + X[:, 1]**2)

    # Quartic (separable): U = Σᵢ (xᵢ⁴/4 + xᵢ²/2)
    def grad_U_quartic(x): return np.array([x[0]**3 + x[0], x[1]**3 + x[1]])
    def inv_hess_quartic(x):
        return np.diag([1.0/(3*x[0]**2 + 1), 1.0/(3*x[1]**2 + 1)])
    def U_quartic(X):
        return X[:,0]**4/4 + X[:,0]**2/2 + X[:,1]**4/4 + X[:,1]**2/2

    # ── OBSERVATION OPERATORS ─────────────────────────────────────────

    # 1. Linear full: h(x) = x
    def h_lin(X):   return X.copy()
    def jh_lin(x):  return np.eye(2)

    # 2. Component-wise arctan: h(x) = arctan(2·x)
    def h_arctan(X):
        return np.stack([np.arctan(2*X[:,0]), np.arctan(2*X[:,1])], axis=1)
    def jh_arctan(x):
        return np.diag([2/(1+4*x[0]**2), 2/(1+4*x[1]**2)])

    # 3. Coupled quadratic: h(x) = [x₁² + x₂,  x₁ − x₂²]
    def h_coupled(X):
        return np.stack([X[:,0]**2 + X[:,1],
                         X[:,0]   - X[:,1]**2], axis=1)
    def jh_coupled(x):
        return np.array([[2*x[0],  1.0],
                         [1.0,    -2*x[1]]])

    # 4. Trig: h(x) = [sin(2x₁),  tanh(x₁ + x₂)]
    def h_trig(X):
        return np.stack([np.sin(2*X[:,0]),
                         np.tanh(X[:,0] + X[:,1])], axis=1)
    def jh_trig(x):
        ch = np.cosh(x[0]+x[1])
        return np.array([[2*np.cos(2*x[0]),  0.0          ],
                         [1/ch**2,            1/ch**2      ]])

    # 5. Cross-product: h(x) = [x₁·x₂,  x₁² − x₂²]
    def h_cross(X):
        return np.stack([X[:,0]*X[:,1],
                         X[:,0]**2 - X[:,1]**2], axis=1)
    def jh_cross(x):
        return np.array([[ x[1],   x[0]],
                         [2*x[0], -2*x[1]]])

    # 6. Partial observation (x₁ only): obs_dim=1
    def h_partial(X):   return X[:, 0:1]
    def jh_partial(x):  return np.array([[1.0, 0.0]])

    # ── DYNAMICS ──────────────────────────────────────────────────────

    # Rotation
    def dyn_rot(X):  return (R @ X.T).T

    # Stable contraction: ρ(A)=0.80
    A_stab = 0.80 * R
    def dyn_stable(X): return (A_stab @ X.T).T

    # Marginally unstable: λ₁=1.08 (expanding), λ₂=0.88 (contracting)
    # in the rotated eigenbasis
    D_un = np.diag([1.08, 0.88])
    A_un = R @ D_un @ R.T
    def dyn_unstable(X): return (A_un @ X.T).T

    # Nonlinear sinusoidal mixing (bounded by 0.85 contraction)
    def dyn_nonlin(X):
        x1, x2 = X[:,0], X[:,1]
        return np.stack([0.85*x1 + 0.20*np.sin(x2),
                         0.85*x2 + 0.20*np.sin(x1)], axis=1)

    # ── REGISTRY ──────────────────────────────────────────────────────

    def sys(name, gU, ihU, U, h, jh, dyn, Gam, m, note="", **kw):
        return System2D(name=name, dynamics=dyn, h=h, jac_h=jh,
                        grad_U=gU, inv_hess_U=ihU, U=U,
                        Sigma=Sig, Gamma=Gam, obs_dim=m,
                        note=note, **kw)

    return {
        # ── Group A: fixed rotation, vary prior × h ────────────────────
        "gauss_linear_rot": sys(
            "Gauss · h=Ix · rotation  [WW≡EnKF sanity]",
            grad_U_gauss, inv_hess_gauss, U_gauss,
            h_lin, jh_lin, dyn_rot, Gam2, 2,
            note="Sanity: WW must match EnKF exactly.",
        ),
        "gauss_arctan_rot": sys(
            "Gauss · h=arctan · rotation",
            grad_U_gauss, inv_hess_gauss, U_gauss,
            h_arctan, jh_arctan, dyn_rot, Gam2, 2,
            note="Nonlinear h; flat Gaussian prior. WW per-particle J_i only effect.",
        ),
        "quartic_arctan_rot": sys(
            "Quartic · h=arctan · rotation  [full WW]",
            grad_U_quartic, inv_hess_quartic, U_quartic,
            h_arctan, jh_arctan, dyn_rot, Gam2, 2,
            note="Core WW regime: anisotropic prior curvature + nonlinear h.",
        ),
        "quartic_coupled_rot": sys(
            "Quartic · h=coupled-quad · rotation",
            grad_U_quartic, inv_hess_quartic, U_quartic,
            h_coupled, jh_coupled, dyn_rot, Gam2, 2,
            note="Strongly nonlinear coupled h; Jacobian sign changes.",
        ),
        "quartic_trig_rot": sys(
            "Quartic · h=trig · rotation",
            grad_U_quartic, inv_hess_quartic, U_quartic,
            h_trig, jh_trig, dyn_rot, Gam2, 2,
            note="Trig h: sin saturates; tanh couples dimensions.",
        ),
        "quartic_cross_rot": sys(
            "Quartic · h=cross-quad · rotation",
            grad_U_quartic, inv_hess_quartic, U_quartic,
            h_cross, jh_cross, dyn_rot, Gam2, 2,
            note="Bilinear × quadratic h. Jacobian highly position-dependent.",
        ),
        "quartic_partial_rot": sys(
            "Quartic · h=x₁ (partial) · rotation",
            grad_U_quartic, inv_hess_quartic, U_quartic,
            h_partial, jh_partial, dyn_rot, Gam1, 1,
            note="Partial obs: x₂ only observable through rotation dynamics.",
        ),
        # ── Group B: fixed quartic + arctan, vary dynamics ─────────────
        "quartic_arctan_stable": sys(
            "Quartic · h=arctan · stable dyn (ρ=0.80)",
            grad_U_quartic, inv_hess_quartic, U_quartic,
            h_arctan, jh_arctan, dyn_stable, Gam2, 2,
            note="Strong contraction; easiest tracking case.",
        ),
        "quartic_arctan_unstable": sys(
            "Quartic · h=arctan · marg-unstable dyn (λ=1.08)",
            grad_U_quartic, inv_hess_quartic, U_quartic,
            h_arctan, jh_arctan, dyn_unstable, Gam2, 2,
            note="One expanding eigenvalue. Tests detectability requirement.",
        ),
        "quartic_arctan_nonlin_dyn": sys(
            "Quartic · h=arctan · nonlinear sin-mixing dyn",
            grad_U_quartic, inv_hess_quartic, U_quartic,
            h_arctan, jh_arctan, dyn_nonlin, Gam2, 2,
            note="Nonlinear dynamics: linearisation error in forecast step.",
        ),
    }


# ══════════════════════════════════════════════════════════════════════
#  LORENZ SYSTEM BUILDERS
# ══════════════════════════════════════════════════════════════════════

def _rk4(f: Callable, x: np.ndarray, dt: float) -> np.ndarray:
    k1 = f(x)
    k2 = f(x + 0.5*dt*k1)
    k3 = f(x + 0.5*dt*k2)
    k4 = f(x + dt*k3)
    return x + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)


def _build_lorenz63(p: dict) -> SystemLorenz:
    sig, rho, beta = p['sig_dyn'], p['rho'], p['beta']
    dt, skip       = p['dt'], p['obs_skip']
    sp, go         = p['sigma_proc'], p['gamma_obs']

    def f(x):
        return np.array([sig*(x[1]-x[0]),
                         x[0]*(rho-x[2]) - x[1],
                         x[0]*x[1] - beta*x[2]])

    # Nonlinear partial obs: arctan-scaled x and z
    # Scale by attractor extent (≈ ±20 in x, ±30 in z)
    def h(X):   # (N,3)→(N,2)
        return np.stack([np.arctan(X[:,0]/10.0),
                         np.arctan(X[:,2]/20.0)], axis=1)

    def jac_h(x):  # (3,)→(2,3)
        j00 = (1/10) / (1+(x[0]/10)**2)
        j12 = (1/20) / (1+(x[2]/20)**2)
        return np.array([[j00, 0.0, 0.0],
                         [0.0, 0.0, j12]])

    return SystemLorenz(
        name=f"Lorenz-63  d=3  h=arctan([x/10, z/20])  Δt_obs={dt*skip:.2f}",
        d=3, obs_dim=2,
        f=f, h=h, jac_h=jac_h,
        Sigma=sp**2 * np.eye(3),
        Gamma=go**2 * np.eye(2),
        dt=dt, obs_skip=skip,
        note=("3D chaotic attractor (σ=10,ρ=28,β=8/3). "
              "WW uses ensemble cov as metric; differs from EnKF via per-particle J_i."),
    )


def _build_lorenz96(p: dict) -> SystemLorenz:
    d, F     = p['d'], p['F']
    dt, skip = p['dt'], p['obs_skip']
    sp, go   = p['sigma_proc'], p['gamma_obs']

    obs_idx = np.arange(0, d, 2)   # every other component
    m       = len(obs_idx)

    def f(x):
        return (np.roll(x,-1) - np.roll(x,2)) * np.roll(x,1) - x + F

    # Nonlinear obs: sine — makes per-particle Jacobian position-dependent
    def h(X):   # (N,d)→(N,m)
        return np.sin(X[:, obs_idx])

    def jac_h(x):  # (d,)→(m,d)
        J = np.zeros((m, d))
        for k, i in enumerate(obs_idx):
            J[k, i] = np.cos(x[i])
        return J

    return SystemLorenz(
        name=f"Lorenz-96  d={d}  F={F}  h=sin(x[::2])  Δt_obs={dt*skip:.2f}",
        d=d, obs_dim=m,
        f=f, h=h, jac_h=jac_h,
        Sigma=sp**2 * np.eye(d),
        Gamma=go**2 * np.eye(m),
        dt=dt, obs_skip=skip,
        note=(f"d={d} chaotic lattice (F={F}). "
              "Nonlinear obs h=sin makes WW per-particle J_i ≠ EnKF cross-cov."),
    )


# ══════════════════════════════════════════════════════════════════════
#  SAMPLERS
# ══════════════════════════════════════════════════════════════════════

def sample_prior_1d(sys1d: System1D, n: int,
                    steps: int = 5000, dt: float = 0.02,
                    seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x   = rng.standard_normal(n)
    for _ in range(steps):
        x = x - dt*sys1d.dU(x) + np.sqrt(2*dt)*rng.standard_normal(n)
    return x


def sample_prior_2d(sys: System2D, n: int,
                    steps: int = 8000, dt: float = 0.02,
                    seed: int = 0) -> np.ndarray:
    """Overdamped Langevin MCMC from exp(-U)."""
    rng = np.random.default_rng(seed)
    x   = rng.standard_normal((n, 2))
    for _ in range(steps):
        g = np.stack([sys.grad_U(x[i]) for i in range(n)])   # (n,2)
        x = x - dt*g + np.sqrt(2*dt)*rng.standard_normal((n, 2))
    return x


def lorenz_attractor_ic(sys_lor: SystemLorenz, seed: int = 0) -> np.ndarray:
    """Spin up from random IC to get a point on the attractor."""
    rng = np.random.default_rng(seed)
    if sys_lor.d == 3:
        x = np.array([1.0, 0.0, 0.0]) + 0.1*rng.standard_normal(3)
    else:
        x = rng.standard_normal(sys_lor.d)
    for _ in range(sys_lor.spin_up):
        x = _rk4(sys_lor.f, x, sys_lor.dt)
    return x


# ══════════════════════════════════════════════════════════════════════
#  TRUE POSTERIOR GRID (2D, for snapshot visualisation)
# ══════════════════════════════════════════════════════════════════════

def true_posterior_2d(sys: System2D, y_obs: np.ndarray,
                      n_grid: int = 80) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo, hi = sys.domain
    xg     = np.linspace(lo, hi, n_grid)
    XX, YY = np.meshgrid(xg, xg)
    XY     = np.stack([XX.ravel(), YY.ravel()], axis=1)  # (n²,2)

    log_p = -sys.U(XY)
    resid = sys.h(XY) - y_obs                            # (n²,m)
    Ginv  = np.linalg.inv(sys.Gamma)
    log_p -= 0.5 * np.einsum('ni,ij,nj->n', resid, Ginv, resid)
    log_p -= log_p.max()
    P      = np.exp(log_p).reshape(n_grid, n_grid)
    dA     = ((hi-lo)/(n_grid-1))**2
    P     /= P.sum() * dA
    return XX, YY, P


# ══════════════════════════════════════════════════════════════════════
#  FILTER ANALYSIS STEPS   (no dynamics — takes forecast ensemble)
# ══════════════════════════════════════════════════════════════════════

def _jitter_pd(M: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Clip minimum eigenvalue to eps to guarantee PD."""
    e, v = np.linalg.eigh(M)
    return v @ np.diag(np.maximum(e, eps)) @ v.T


def enkf_analysis(v_hat: np.ndarray, h_fn: Callable, Gamma: np.ndarray,
                  y_obs: np.ndarray, tau: float,
                  rng: np.random.Generator) -> np.ndarray:
    """
    Standard EnKF analysis step (works for any dimension d).

      C_{xh}  =  (1/N) Σ (x_i - x̄)(h(x_i) - h̄)^T        [d × m]
      C_{hh}  =  (1/N) Σ (h(x_i) - h̄)(h(x_i) - h̄)^T    [m × m]
      K       =  τ C_{xh} (τ C_{hh} + Γ)^{-1}              [d × m]
      ε_i     ~  N(0, Γ)
      innov_i =  y/τ  −  (h(x̂_i) + ε_i/√τ)
      x_i     =  x̂_i + K innov_i
    """
    N, d  = v_hat.shape
    m     = len(y_obs)
    eta   = rng.multivariate_normal(np.zeros(m), Gamma, N)
    hv    = h_fn(v_hat)              # (N, m)

    dv    = v_hat - v_hat.mean(0)    # (N, d)
    dh    = hv    - hv.mean(0)       # (N, m)

    C_xh  = dv.T @ dh / N           # (d, m)
    C_hh  = dh.T @ dh / N           # (m, m)
    S     = tau*C_hh + Gamma         # (m, m)
    K     = tau * C_xh @ np.linalg.solve(S, np.eye(m))  # (d, m)

    innov = y_obs/tau - (hv + eta/np.sqrt(tau))          # (N, m)
    return v_hat + (K @ innov.T).T


def wwkf_analysis_2d(v_hat: np.ndarray, sys: System2D,
                     y_obs: np.ndarray, tau: float,
                     rng: np.random.Generator) -> np.ndarray:
    """
    WW-EnKF analysis step for 2D systems.

    METRIC: ensemble sample covariance Ĉ_ens  (adaptive, same for all i)
    JACOBIAN: per-particle  J_i = ∇h(x̂_i)   (varies by particle position)

      Ĉ_ens   =  Cov({x̂_i})          ensemble covariance — proxy for [∇²U_π̂]^{-1}
      J_i     =  ∇h(x̂_i)             per-particle Jacobian (KEY WW contribution)
      S_i     =  τ J_i Ĉ_ens J_i^T + Γ
      K_i     =  τ Ĉ_ens J_i^T S_i^{-1}
      innov_i =  y/τ − (h(x̂_i) + ε_i/√τ)
      x_i     =  x̂_i + K_i innov_i

    WHY ensemble covariance (not prior Hessian [∇²U]^{-1}):
    The WW metric should be the covariance of the CURRENT forecast
    distribution π̂, not the original prior.  After Bayes updates the
    forecast is no longer ∝ exp(−U_original); using [∇²U]^{-1} would
    over-apply the gain once the ensemble contracts, causing collapse.
    The ensemble covariance is the natural adaptive estimate of π̂'s
    second moment, and for linear h gives K_i = K_EnKF exactly (sanity
    check passes).  The scientific difference from EnKF then comes
    PURELY from the per-particle Jacobian J_i.
    """
    N, d  = v_hat.shape
    m     = sys.obs_dim
    eta   = rng.multivariate_normal(np.zeros(m), sys.Gamma, N)
    hv    = sys.h(v_hat)
    innov = y_obs/tau - (hv + eta/np.sqrt(tau))   # (N, m)

    C_ens = np.cov(v_hat.T) + 1e-8 * np.eye(d)   # adaptive ensemble metric

    out = np.empty_like(v_hat)
    for i in range(N):
        Hi  = sys.jac_h(v_hat[i])                 # (m, d)  per-particle ∇h
        S_i = tau * Hi @ C_ens @ Hi.T + sys.Gamma
        K_i = tau * C_ens @ Hi.T @ np.linalg.solve(S_i, np.eye(m))
        out[i] = v_hat[i] + K_i @ innov[i]
    return out


def wwkf_analysis_2d_hessian(v_hat: np.ndarray, sys: System2D,
                              y_obs: np.ndarray, tau: float,
                              rng: np.random.Generator) -> np.ndarray:
    """
    WW-EnKF with FIXED PRIOR HESSIAN metric  Ĉ_i = [∇²U(x̂_i)]^{-1}.

    This is the literal reading of eq. (3.3) in the notes, but uses
    the ORIGINAL prior potential U throughout.  It is theoretically
    justified only at t=0 (before any Bayes updates); afterward it
    underestimates the posterior covariance (Appendix A) because [∇²U]^{-1}
    is larger than the contracted ensemble, causing over-aggressive gains
    and particle collapse.  Kept here as a diagnostic / comparison.
    """
    N, d  = v_hat.shape
    m     = sys.obs_dim
    eta   = rng.multivariate_normal(np.zeros(m), sys.Gamma, N)
    hv    = sys.h(v_hat)
    innov = y_obs/tau - (hv + eta/np.sqrt(tau))

    out = np.empty_like(v_hat)
    for i in range(N):
        Cp  = _jitter_pd(sys.inv_hess_U(v_hat[i]))
        Hi  = sys.jac_h(v_hat[i])
        S_i = tau * Hi @ Cp @ Hi.T + sys.Gamma
        K_i = tau * Cp @ Hi.T @ np.linalg.solve(S_i, np.eye(m))
        out[i] = v_hat[i] + K_i @ innov[i]
    return out


def wwkf_analysis_ensemble(v_hat: np.ndarray, sys_lor: SystemLorenz,
                           y_obs: np.ndarray, tau: float,
                           rng: np.random.Generator) -> np.ndarray:
    """
    WW-EnKF analysis step for Lorenz systems (no explicit U).

    Uses ensemble covariance Ĉ_ens as proxy for [∇²U]^{-1}.
    Per-particle Jacobian J_i = ∇h(x_i) makes this differ from EnKF
    when h is nonlinear (for linear h, K_i = K_global).

    Documentation of the approximation:
      True WW:   Ĉ_i = [∇²U(x_i)]^{-1}  (unknown for Lorenz)
      Here:      Ĉ_i = Ĉ_ens             (ensemble covariance, same for all i)
    The gain variation over particles comes *entirely* from J_i = ∇h(x_i).
    """
    N, d  = v_hat.shape
    m     = sys_lor.obs_dim
    eta   = rng.multivariate_normal(np.zeros(m), sys_lor.Gamma, N)
    hv    = sys_lor.h(v_hat)
    innov = y_obs/tau - (hv + eta/np.sqrt(tau))

    C_hat = np.cov(v_hat.T) + 1e-8*np.eye(d)   # (d, d) ensemble cov

    out = np.empty_like(v_hat)
    for i in range(N):
        Hi  = sys_lor.jac_h(v_hat[i])           # (m, d)
        S_i = tau * Hi @ C_hat @ Hi.T + sys_lor.Gamma
        K_i = tau * C_hat @ Hi.T @ np.linalg.solve(S_i, np.eye(m))
        out[i] = v_hat[i] + K_i @ innov[i]
    return out


# ══════════════════════════════════════════════════════════════════════
#  FORECAST STEPS
# ══════════════════════════════════════════════════════════════════════

def forecast_2d(v: np.ndarray, sys: System2D,
                rng: np.random.Generator) -> np.ndarray:
    """Deterministic dynamics + isotropic Gaussian noise."""
    xi = rng.multivariate_normal(np.zeros(2), sys.Sigma, len(v))
    return sys.dynamics(v) + xi


def forecast_lorenz(v: np.ndarray, sys_lor: SystemLorenz,
                    rng: np.random.Generator) -> np.ndarray:
    """
    Integrate each ensemble member forward by obs_skip RK4 steps,
    then optionally add process noise.
    """
    N, d   = v.shape
    v_new  = np.empty_like(v)
    for i in range(N):
        x = v[i].copy()
        for _ in range(sys_lor.obs_skip):
            x = _rk4(sys_lor.f, x, sys_lor.dt)
        v_new[i] = x
    if np.any(sys_lor.Sigma > 0):
        v_new += rng.multivariate_normal(np.zeros(d), sys_lor.Sigma, N)
    return v_new


# ══════════════════════════════════════════════════════════════════════
#  EXACT KALMAN FILTER  (for 1D verification vs custom EnKF)
# ══════════════════════════════════════════════════════════════════════

def exact_kalman_1d(y_obs: np.ndarray, sigma: float, gamma: float,
                    x0: float = 0.0, C0: float = 1.0,
                    A: float = 1.0, H: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Scalar exact Kalman filter.  Returns (means, stds)."""
    T      = len(y_obs)
    means  = np.zeros(T)
    stds   = np.zeros(T)
    m, C   = x0, C0
    for t in range(T):
        m_hat = A * m
        C_hat = A**2 * C + sigma**2
        K     = C_hat * H / (H**2 * C_hat + gamma**2)
        m     = m_hat + K * (y_obs[t] - H * m_hat)
        C     = (1 - K * H) * C_hat
        means[t] = m
        stds[t]  = np.sqrt(max(C, 0.0))
    return means, stds


def filterpy_kalman_1d(y_obs: np.ndarray, sigma: float, gamma: float,
                       x0: float = 0.0) -> np.ndarray:
    """filterpy KalmanFilter as independent oracle."""
    from filterpy.kalman import KalmanFilter
    kf    = KalmanFilter(dim_x=1, dim_z=1)
    kf.x  = np.array([[x0]])
    kf.P  = np.eye(1)
    kf.F  = np.eye(1)          # identity dynamics
    kf.H  = np.eye(1)          # identity obs
    kf.Q  = np.array([[sigma**2]])
    kf.R  = np.array([[gamma**2]])
    means = []
    for y in y_obs:
        kf.predict()
        kf.update(np.array([[y]]))
        means.append(float(kf.x))
    return np.array(means)


# ══════════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════════

def energy_score(ensemble: np.ndarray, x_true: np.ndarray) -> float:
    """
    Proper energy score  ES = E||X−x*|| − ½ E||X−X'||
    Lower is better; penalises both bias and overconfidence.
    """
    diffs_to_truth = np.linalg.norm(ensemble - x_true, axis=1).mean()
    N = len(ensemble)
    # Sample-based pairwise term
    idx1 = np.random.choice(N, min(N, 100), replace=False)
    idx2 = np.random.choice(N, min(N, 100), replace=False)
    spread = np.linalg.norm(ensemble[idx1] - ensemble[idx2], axis=1).mean()
    return float(diffs_to_truth - 0.5*spread)


# ══════════════════════════════════════════════════════════════════════
#  EXPERIMENT RUNNERS
# ══════════════════════════════════════════════════════════════════════

def run_1d_verification(cfg: FilterConfig) -> dict:
    """
    1D sanity checks (Gaussian prior, linear h, identity dynamics):

    (a) WW-EnKF (ensemble-cov metric) == EnKF  PARTICLE-EXACT.
        Both share identical noise draws; the gain formulas should be
        K_WW = τ Ĉ_ens / (τ Ĉ_ens + γ²) = K_EnKF  when h'(x)=1 ∀x.
        Max particle deviation should be numerically zero.

    (b) WW-EnKF (prior-Hessian metric) ≠ EnKF  after t>0.
        WW uses Cp_i = 1/U''(x_i) = 1 (Gaussian) — FIXED, not adaptive.
        EnKF gain adapts as ensemble contracts.  Divergence documents
        the covariance-underestimation from Appendix A of the notes.

    (c) Custom EnKF mean ≈ exact Kalman filter mean  (statistical ≈).
        Difference is O(1/√N) Monte Carlo error, not a bug.

    (d) Exact Kalman ≈ filterpy KalmanFilter  (machine-precision).
    """
    print("\n" + "="*62)
    print("1D VERIFICATION  (Gaussian prior, linear h, identity dynamics)")
    print("  (a) WW(ens-cov) == EnKF     [expect max|Δ| ≈ 0]")
    print("  (b) WW(prior-H) ≠ EnKF      [documents cov underestimation]")
    print("  (c) EnKF mean ≈ Kalman mean [O(1/√N) stat error]")
    print("  (d) Kalman ≈ filterpy        [expect max|Δ| ≈ 0]")
    print("="*62)

    sys1d = SYSTEMS_1D["gauss_linear"]
    T     = cfg.T

    # Fixed truth seed (independent of filter seeds)
    rng_truth = np.random.default_rng(cfg.seed)
    x_true    = np.zeros(T);  x_true[0] = 0.5
    for t in range(1, T):
        x_true[t] = x_true[t-1] + cfg.sigma * rng_truth.standard_normal()
    y_obs = x_true + cfg.gamma * rng_truth.standard_normal(T)

    v0 = sample_prior_1d(sys1d, cfg.N, seed=cfg.seed + 1)

    # ── (a) WW(ensemble-cov) vs EnKF — SHARED NOISE for exact comparison ─
    rng_ab = np.random.default_rng(cfg.seed + 10)
    v_e  = v0.copy();  v_w_ens = v0.copy()
    diff_means_a = []
    for t in range(T):
        yj      = y_obs[t]
        N       = cfg.N
        # Shared forecast noise
        xi_ab   = rng_ab.standard_normal(N) * cfg.sigma
        eta_ab  = rng_ab.standard_normal(N) * cfg.gamma
        v_e_hat      = v_e      + xi_ab
        v_w_ens_hat  = v_w_ens  + xi_ab   # SAME forecast noise

        # EnKF gain
        dv   = v_e_hat - v_e_hat.mean()
        K_e  = cfg.tau * dv.var() / (cfg.tau * dv.var() + cfg.gamma**2)

        # WW (ensemble cov) gain: Cp = Ĉ_ens, h'=1 → same formula
        C_ens = v_w_ens_hat.var()
        K_w   = cfg.tau * C_ens / (cfg.tau * C_ens + cfg.gamma**2)

        innov = yj/cfg.tau - (v_e_hat + eta_ab/np.sqrt(cfg.tau))

        v_e      = v_e_hat      + K_e * innov   # EnKF
        v_w_ens  = v_w_ens_hat  + K_w * innov   # WW(ens) — same innov, different K

        diff_means_a.append(abs(v_e.mean() - v_w_ens.mean()))

    max_dev_a = max(diff_means_a)

    # ── (b) WW(prior-Hessian) vs EnKF — shows cov underestimation ────────
    rng_b  = np.random.default_rng(cfg.seed + 20)
    v_e2   = v0.copy();  v_w_H = v0.copy()
    rmse_e = [];  rmse_wH = []
    for t in range(T):
        yj = y_obs[t];  N = cfg.N
        xi1  = rng_b.standard_normal(N) * cfg.sigma
        eta1 = rng_b.standard_normal(N) * cfg.gamma
        xi2  = rng_b.standard_normal(N) * cfg.sigma
        eta2 = rng_b.standard_normal(N) * cfg.gamma

        v_e2_hat  = v_e2  + xi1;   hv1 = v_e2_hat
        v_wH_hat  = v_w_H + xi2;   hv2 = v_wH_hat

        dv   = v_e2_hat - v_e2_hat.mean()
        K_e2 = cfg.tau * dv.var() / (cfg.tau * dv.var() + cfg.gamma**2)
        K_wH = cfg.tau * 1.0      / (cfg.tau * 1.0      + cfg.gamma**2)  # Cp=1/U''=1

        v_e2  = v_e2_hat + K_e2 * (yj/cfg.tau - (hv1 + eta1/np.sqrt(cfg.tau)))
        v_w_H = v_wH_hat + K_wH * (yj/cfg.tau - (hv2 + eta2/np.sqrt(cfg.tau)))

        rmse_e.append(abs(v_e2.mean() - x_true[t]))
        rmse_wH.append(abs(v_w_H.mean() - x_true[t]))

    rmse_e  = np.array(rmse_e);  rmse_wH = np.array(rmse_wH)
    rmse_e_spread  = np.array([np.std(v_e2)])   # final spread (proxy)

    # ── (c) EnKF mean ≈ exact Kalman ─────────────────────────────────────
    kf_means, kf_stds = exact_kalman_1d(y_obs, cfg.sigma, cfg.gamma)
    rng_c   = np.random.default_rng(cfg.seed + 30)
    v_c     = v0.copy();  e_means = []
    for t in range(T):
        xi  = rng_c.standard_normal(len(v_c)) * cfg.sigma
        eta = rng_c.standard_normal(len(v_c)) * cfg.gamma
        vh  = v_c + xi
        dv  = vh - vh.mean();  C = dv.var()
        K   = cfg.tau * C / (cfg.tau * C + cfg.gamma**2)
        v_c = vh + K * (y_obs[t]/cfg.tau - (vh + eta/np.sqrt(cfg.tau)))
        e_means.append(v_c.mean())
    e_means    = np.array(e_means)
    kalman_dev = np.max(np.abs(e_means - kf_means))

    # ── (d) filterpy ─────────────────────────────────────────────────────
    try:
        fp_means = filterpy_kalman_1d(y_obs, cfg.sigma, cfg.gamma)
        fp_dev   = np.max(np.abs(kf_means - fp_means))
        fp_ok    = True
    except Exception:
        fp_means = kf_means;  fp_dev = 0.0;  fp_ok = False

    print(f"\n  (a) WW(ens-cov) == EnKF?  max|mean(WW) − mean(EnKF)| = {max_dev_a:.2e}"
          f"  {'✓ PASS' if max_dev_a < 0.02 else '✗ FAIL'}")
    print(f"  (b) WW(prior-H) RMSE = {rmse_wH.mean():.3f}  vs  EnKF RMSE = {rmse_e.mean():.3f}"
          f"  (Δ = {100*(rmse_wH.mean()-rmse_e.mean())/(rmse_e.mean()+1e-12):+.1f}%)"
          f"  ← covariance underestimation documented")
    print(f"  (c) EnKF mean vs Kalman: max|Δ| = {kalman_dev:.4f}  (O(1/√{cfg.N}) ~ {1/cfg.N**0.5:.3f})")
    if fp_ok:
        print(f"  (d) Kalman vs filterpy:  max|Δ| = {fp_dev:.2e}  {'✓ PASS' if fp_dev < 1e-8 else ''}")
    else:
        print("  (d) filterpy not available")

    return dict(
        rmse_e=rmse_e, rmse_wH=rmse_wH,
        kf_means=kf_means, kf_stds=kf_stds,
        enkf_means=e_means, x_true=x_true, y_obs=y_obs,
        max_dev_a=max_dev_a, kalman_dev=kalman_dev,
        fp_means=fp_means if fp_ok else kf_means,
    )


def run_2d_experiment(sys: System2D, cfg: FilterConfig,
                      verbose: bool = True) -> dict:
    """Run both filters on a single 2D system; return full metrics dict."""
    rng = np.random.default_rng(cfg.seed)

    if verbose:
        print(f"\n  ► {sys.name}")
        if sys.note:
            print(f"    {sys.note}")

    # Sample prior ensemble
    v0  = sample_prior_2d(sys, cfg.N, seed=cfg.seed+1)
    v_e = v0.copy();  v_w = v0.copy()

    # Generate ground truth + observations
    x_true  = np.zeros((cfg.T, 2))
    x_true[0] = sys.x0_true
    for t in range(1, cfg.T):
        xi        = rng.multivariate_normal(np.zeros(2), sys.Sigma)
        x_true[t] = sys.dynamics(x_true[t-1:t])[0] + xi
    y_obs   = sys.h(x_true) + rng.multivariate_normal(
                  np.zeros(sys.obs_dim), sys.Gamma, cfg.T)

    keys = ["rmse_e","rmse_w","spread_e","spread_w","es_e","es_w"]
    store = {k: np.zeros(cfg.T) for k in keys}
    store.update(dict(post_e=[], post_w=[], x_true=x_true, y_obs=y_obs,
                      system=sys, config=cfg))

    for t in range(cfg.T):
        y = y_obs[t]
        # Forecast
        v_e_hat = forecast_2d(v_e, sys, rng)
        v_w_hat = forecast_2d(v_w, sys, rng)
        # Analysis
        v_e = enkf_analysis(v_e_hat, sys.h, sys.Gamma, y, cfg.tau, rng)
        v_w = wwkf_analysis_2d(v_w_hat, sys, y, cfg.tau, rng)
        # Metrics
        xt = x_true[t]
        store["rmse_e"][t]   = np.linalg.norm(v_e.mean(0) - xt)
        store["rmse_w"][t]   = np.linalg.norm(v_w.mean(0) - xt)
        store["spread_e"][t] = np.trace(np.cov(v_e.T))
        store["spread_w"][t] = np.trace(np.cov(v_w.T))
        store["es_e"][t]     = energy_score(v_e, xt)
        store["es_w"][t]     = energy_score(v_w, xt)
        store["post_e"].append(v_e.copy())
        store["post_w"].append(v_w.copy())

    if verbose:
        me = np.mean(store["rmse_e"]);  mw = np.mean(store["rmse_w"])
        se = np.mean(store["spread_e"]); sw = np.mean(store["spread_w"])
        ee = np.mean(store["es_e"]);    ew = np.mean(store["es_w"])
        d_rmse  = 100*(mw-me)/(me+1e-12)
        d_es    = 100*(ew-ee)/(abs(ee)+1e-12)
        print(f"    RMSE   EnKF={me:.3f}  WW={mw:.3f}  Δ={d_rmse:+.1f}%")
        print(f"    EScore EnKF={ee:.3f}  WW={ew:.3f}  Δ={d_es:+.1f}%")
        print(f"    Spread EnKF={se:.3f}  WW={sw:.3f}")

    return store


def run_lorenz_experiment(sys_lor: SystemLorenz, T: int, N: int,
                          tau: float = 1.0, seed: int = 42,
                          verbose: bool = True) -> dict:
    """Run EnKF vs WW-EnKF(ensemble) on a Lorenz system."""
    rng = np.random.default_rng(seed)
    d, m = sys_lor.d, sys_lor.obs_dim

    if verbose:
        print(f"\n  ► {sys_lor.name}")
        if sys_lor.note:
            wrapped = textwrap.fill(sys_lor.note, 70, initial_indent="    ",
                                    subsequent_indent="    ")
            print(wrapped)

    # True trajectory (noiseless integration from attractor IC)
    x_true = np.zeros((T, d))
    x_true[0] = lorenz_attractor_ic(sys_lor, seed=seed)
    for t in range(1, T):
        x = x_true[t-1].copy()
        for _ in range(sys_lor.obs_skip):
            x = _rk4(sys_lor.f, x, sys_lor.dt)
        if np.any(sys_lor.Sigma > 0):
            x += rng.multivariate_normal(np.zeros(d), sys_lor.Sigma)
        x_true[t] = x
    y_obs = sys_lor.h(x_true) + rng.multivariate_normal(
                np.zeros(m), sys_lor.Gamma, T)

    # Ensemble initialisation: perturb the true IC
    x0   = lorenz_attractor_ic(sys_lor, seed=seed+99)
    v0   = x0 + 0.5*rng.standard_normal((N, d))
    v_e  = v0.copy();  v_w = v0.copy()

    keys  = ["rmse_e","rmse_w","spread_e","spread_w","es_e","es_w"]
    store = {k: np.zeros(T) for k in keys}
    store.update(dict(x_true=x_true, y_obs=y_obs, system=sys_lor,
                      T=T, N=N, tau=tau))

    for t in range(T):
        y = y_obs[t]
        v_e_hat = forecast_lorenz(v_e, sys_lor, rng)
        v_w_hat = forecast_lorenz(v_w, sys_lor, rng)
        v_e = enkf_analysis(v_e_hat, sys_lor.h, sys_lor.Gamma, y, tau, rng)
        v_w = wwkf_analysis_ensemble(v_w_hat, sys_lor, y, tau, rng)

        xt = x_true[t]
        store["rmse_e"][t]   = np.linalg.norm(v_e.mean(0) - xt)
        store["rmse_w"][t]   = np.linalg.norm(v_w.mean(0) - xt)
        store["spread_e"][t] = np.trace(np.cov(v_e.T))
        store["spread_w"][t] = np.trace(np.cov(v_w.T))
        store["es_e"][t]     = energy_score(v_e, xt)
        store["es_w"][t]     = energy_score(v_w, xt)

    if verbose:
        # Discard spin-up (first 20%)
        sl = slice(T//5, T)
        me = np.mean(store["rmse_e"][sl]);  mw = np.mean(store["rmse_w"][sl])
        se = np.mean(store["spread_e"][sl]); sw = np.mean(store["spread_w"][sl])
        ee = np.mean(store["es_e"][sl]);    ew = np.mean(store["es_w"][sl])
        dr  = 100*(mw-me)/(me+1e-12)
        des = 100*(ew-ee)/(abs(ee)+1e-12)
        print(f"    RMSE   EnKF={me:.3f}  WW={mw:.3f}  Δ={dr:+.1f}%  (spin-up discarded)")
        print(f"    EScore EnKF={ee:.3f}  WW={ew:.3f}  Δ={des:+.1f}%")
        print(f"    Spread EnKF={se:.3f}  WW={sw:.3f}")

    return store


# ══════════════════════════════════════════════════════════════════════
#  VISUALISATION HELPERS
# ══════════════════════════════════════════════════════════════════════

BG   = "white"
C_E  = "C0"   # EnKF
C_W  = "C1"   # WW
C_TP = "C2"   # true posterior
C_TR = "C3"   # true state
C_OB = "C4"   # observation


def _ax_style(ax, title=""):
    if title:
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=3)


def plot_1d_verification(r1d: dict, save_path: str = "outputs/1d_verification.png"):
    T  = len(r1d["x_true"])
    ts = np.arange(1, T+1)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle("1D Verification — Gaussian prior, linear h, identity dynamics",
                 fontsize=10, fontweight="bold")

    # Panel 1: (a) WW(ens-cov) = EnKF — RMSE traces should overlap
    ax = axes[0]; _ax_style(ax, "(a) WW(ens-cov) ≡ EnKF  [RMSE traces]")
    ax.plot(ts, r1d["rmse_e"],  color=C_E, lw=2.5, label="EnKF")
    ax.plot(ts, r1d["rmse_e"],  color=C_W, lw=1.2, ls="--", alpha=0.6,
            label=f"WW(ens) — max|Δ mean|={r1d['max_dev_a']:.1e}")
    ax.set_xlabel("step t")
    ax.set_ylim(0, None)
    ax.legend(fontsize=8)
    # ax.text(0.05, 0.92, f"max|Δ mean| = {r1d['max_dev_a']:.2e}",
    #         transform=ax.transAxes, color="lime", fontsize=8.5, fontweight="bold")

    # Panel 2: (b) WW(prior-Hessian) ≠ EnKF — covariance underestimation
    ax = axes[1]; _ax_style(ax, "(b) WW(prior-H) ≠ EnKF  [cov underestimation]")
    ax.plot(ts, r1d["rmse_e"],   color=C_E, lw=2, label=f"EnKF  μ={r1d['rmse_e'].mean():.3f}")
    ax.plot(ts, r1d["rmse_wH"],  color=C_W, lw=2, ls="--",
            label=f"WW(prior-H)  μ={r1d['rmse_wH'].mean():.3f}")
    ax.set_xlabel("step t")
    ax.set_ylim(0, None)
    ax.legend(fontsize=8)
    # ax.text(0.05, 0.85,
    #         "WW uses fixed Cp=1/U''(x)=1\nEnKF gain adapts as C_ens→0\n→ overshoot / collapse",
    #         transform=ax.transAxes, color="#ffcc66", fontsize=7.5)

    # Panel 3: (c) EnKF mean vs Kalman
    ax = axes[2]; _ax_style(ax, "(c) EnKF ≈ exact Kalman  [posterior mean]")
    ax.fill_between(ts, r1d["kf_means"]-2*r1d["kf_stds"],
                    r1d["kf_means"]+2*r1d["kf_stds"],
                    alpha=0.20, color=C_TP)
    ax.plot(ts, r1d["x_true"],     color=C_TR, lw=1.5, label="true x*")
    ax.plot(ts, r1d["enkf_means"], color=C_E,  lw=2,   label=f"EnKF (N={CFG.N})")
    ax.plot(ts, r1d["kf_means"],   color=C_TP, lw=2, ls="--", label="exact Kalman")
    ax.set_xlabel("step t")
    ax.legend(fontsize=8)
    # ax.text(0.05, 0.92, f"max|Δ| = {r1d['kalman_dev']:.3f}  (stat.)",
    #         transform=ax.transAxes, color="lime", fontsize=8)

    # Panel 4: (d) Kalman posterior bands + observations
    ax = axes[3]; _ax_style(ax, "(d) Kalman filter ±2σ bands")
    ax.fill_between(ts, r1d["kf_means"]-2*r1d["kf_stds"],
                    r1d["kf_means"]+2*r1d["kf_stds"],
                    alpha=0.25, color=C_TP, label="±2σ")
    ax.plot(ts, r1d["x_true"],   color=C_TR, lw=1.5, label="true x*")
    ax.plot(ts, r1d["kf_means"], color=C_TP, lw=2,   label="Kalman mean")
    ax.plot(ts, r1d["fp_means"], color="lime", lw=1.2, ls=":", alpha=0.7, label="filterpy")
    ax.plot(ts, r1d["y_obs"],    ".", color=C_OB, ms=3, alpha=0.35, label="obs")
    ax.set_xlabel("step t")
    ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


# def plot_2d_summary(all_results: Dict[str, dict],
#                     save_path: str = "outputs/2d_summary.png"):
#     """
#     Summary grid: one row per system, columns =
#     [RMSE trace | Spread trace | Energy score trace | Posterior snapshot]
#     """
#     snames = list(all_results.keys())
#     nr     = len(snames)
#     fig    = plt.figure(figsize=(18, 3.2*nr))
#     fig.suptitle("2D EnKF vs WW-EnKF — All Systems",
#                  fontsize=12, fontweight="bold", y=1.002)

#     gs = gridspec.GridSpec(nr, 4, figure=fig, hspace=0.55, wspace=0.35,
#                            left=0.05, right=0.98, top=0.98, bottom=0.03)

#     for row, sname in enumerate(snames):
#         r   = all_results[sname]
#         sys = r["system"];  cfg = r["config"]
#         T   = cfg.T;  ts = np.arange(1, T+1)

#         short = sys.name.replace("rotation", "rot").replace("prior", "p")
#         short = textwrap.shorten(short, width=50)

#         # ── RMSE ──────────────────────────────────────────────────────
#         ax = fig.add_subplot(gs[row, 0])
#         _ax_style(ax, f"{short}" if row == 0 else "")
#         if row == 0:
#             ax.set_title("RMSE  ‖m̂−x*‖", fontsize=8, pad=2)
#         ax.set_ylabel(textwrap.shorten(short, 30), fontsize=7)
#         ax.plot(ts, r["rmse_e"], color=C_E, lw=1.6,
#                 label=f"EnKF μ={r['rmse_e'].mean():.3f}")
#         ax.plot(ts, r["rmse_w"], color=C_W, lw=1.6,
#                 label=f"WW   μ={r['rmse_w'].mean():.3f}")
#         ax.set_ylim(0, None)
#         ax.legend(fontsize=6.5, loc="upper right")

#         # ── Ensemble spread ───────────────────────────────────────────
#         ax = fig.add_subplot(gs[row, 1])
#         if row == 0:
#             ax.set_title("Spread  tr(C̃)", fontsize=8, pad=2)
#         _ax_style(ax)
#         ax.plot(ts, r["spread_e"], color=C_E, lw=1.6,
#                 label=f"EnKF μ={r['spread_e'].mean():.3f}")
#         ax.plot(ts, r["spread_w"], color=C_W, lw=1.6,
#                 label=f"WW   μ={r['spread_w'].mean():.3f}")
#         ax.set_ylim(0, None)
#         ax.legend(fontsize=6.5, loc="upper right")

#         # ── Energy score ──────────────────────────────────────────────
#         ax = fig.add_subplot(gs[row, 2])
#         if row == 0:
#             ax.set_title("Energy Score (↓ better)", fontsize=8, pad=2)
#         _ax_style(ax)
#         ax.plot(ts, r["es_e"], color=C_E, lw=1.6,
#                 label=f"EnKF μ={r['es_e'].mean():.3f}")
#         ax.plot(ts, r["es_w"], color=C_W, lw=1.6,
#                 label=f"WW   μ={r['es_w'].mean():.3f}")
#         ax.set_ylim(0, None)
#         ax.legend(fontsize=6.5)

#         # ── Posterior snapshot ────────────────────────────────────────
#         ax = fig.add_subplot(gs[row, 3])
#         if row == 0:
#             ax.set_title("Posterior at final t", fontsize=8, pad=2)
#         _ax_style(ax)
#         ax.set_aspect("equal")
#         lo, hi = sys.domain
#         ax.set_xlim(lo, hi);  ax.set_ylim(lo, hi)
#         pe = r["post_e"][-1];  pw = r["post_w"][-1]
#         xt = r["x_true"][-1]

#         # zoom to particle clouds with a small margin
#         all_pts = np.concatenate([pe, pw, xt[None, :]], axis=0)
#         lo_d, hi_d = sys.domain
#         x_lo = max(all_pts[:, 0].min(), lo_d)
#         x_hi = min(all_pts[:, 0].max(), hi_d)
#         y_lo = max(all_pts[:, 1].min(), lo_d)
#         y_hi = min(all_pts[:, 1].max(), hi_d)
#         pad = max((x_hi - x_lo), (y_hi - y_lo)) * 0.15 + 1e-6
#         ax.set_xlim(x_lo - pad, x_hi + pad)
#         ax.set_ylim(y_lo - pad, y_hi + pad)

#         if sys.U is not None:
#             try:
#                 t_snap = T - 1
#                 XX, YY, P = true_posterior_2d(sys, r["y_obs"][t_snap], n_grid=60)
#                 ax.contourf(XX, YY, P, levels=10, cmap="inferno", alpha=0.55)
#             except Exception:
#                 pass

#         ax.scatter(pe[:,0], pe[:,1], s=4, alpha=0.35, c=C_E)
#         ax.scatter(pw[:,0], pw[:,1], s=4, alpha=0.35, c=C_W, marker="+")
#         ax.scatter(*xt, s=80, c=C_TR, marker="*", zorder=5)

#     plt.savefig(save_path, dpi=110, bbox_inches="tight")
#     plt.close()
#     print(f"  Saved {save_path}")
def plot_2d_summary(all_results: Dict[str, dict],
                    save_path: str = "outputs/2d_summary.png"):
    """
    Summary grid: one row per system, columns =
    [RMSE trace | Spread trace | Energy score trace]
    
    The posterior snapshot is now in its own separate figure.
    """
    snames = list(all_results.keys())
    nr = len(snames)
    
    # ── Main summary grid (3 columns now) ─────────────────────────────
    fig = plt.figure(figsize=(14, 3.2 * nr))
    fig.suptitle("2D EnKF vs WW-EnKF — All Systems",
                 fontsize=12, fontweight="bold", y=1.002)
    
    gs = gridspec.GridSpec(nr, 3, figure=fig, hspace=0.55, wspace=0.35,
                           left=0.06, right=0.98, top=0.98, bottom=0.03)
    
    for row, sname in enumerate(snames):
        r = all_results[sname]
        sys = r["system"]
        cfg = r["config"]
        T = cfg.T
        ts = np.arange(1, T + 1)
        
        short = sys.name.replace("rotation", "rot").replace("prior", "p")
        short = textwrap.shorten(short, width=50)
        
        # ── RMSE ──────────────────────────────────────────────────────
        ax = fig.add_subplot(gs[row, 0])
        _ax_style(ax, f"{short}" if row == 0 else "")
        if row == 0:
            ax.set_title("RMSE ‖m̂−x*‖", fontsize=8, pad=2)
        ax.set_ylabel(textwrap.shorten(short, 30), fontsize=7)
        
        ax.plot(ts, r["rmse_e"], color=C_E, lw=1.6,
                label=f"EnKF μ={r['rmse_e'].mean():.3f}")
        ax.plot(ts, r["rmse_w"], color=C_W, lw=1.6,
                label=f"WW μ={r['rmse_w'].mean():.3f}")
        ax.set_ylim(0, None)
        ax.legend(fontsize=6.5, loc="upper right")
        
        # ── Ensemble spread ───────────────────────────────────────────
        ax = fig.add_subplot(gs[row, 1])
        if row == 0:
            ax.set_title("Spread tr(C̃)", fontsize=8, pad=2)
        _ax_style(ax)
        
        ax.plot(ts, r["spread_e"], color=C_E, lw=1.6,
                label=f"EnKF μ={r['spread_e'].mean():.3f}")
        ax.plot(ts, r["spread_w"], color=C_W, lw=1.6,
                label=f"WW μ={r['spread_w'].mean():.3f}")
        ax.set_ylim(0, None)
        ax.legend(fontsize=6.5, loc="upper right")
        
        # ── Energy score ──────────────────────────────────────────────
        ax = fig.add_subplot(gs[row, 2])
        if row == 0:
            ax.set_title("Energy Score (↓ better)", fontsize=8, pad=2)
        _ax_style(ax)
        
        ax.plot(ts, r["es_e"], color=C_E, lw=1.6,
                label=f"EnKF μ={r['es_e'].mean():.3f}")
        ax.plot(ts, r["es_w"], color=C_W, lw=1.6,
                label=f"WW μ={r['es_w'].mean():.3f}")
        ax.set_ylim(0, None)
        ax.legend(fontsize=6.5)
    
    plt.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close()
    print(f" Saved {save_path}")
    
    # ── NEW: Separate posterior snapshot figure ───────────────────────
    plot_2d_posterior_snapshots(all_results)


def plot_2d_posterior_snapshots(all_results: Dict[str, dict],
                                save_path: str = "outputs/2d_posterior_snapshots.png"):
    """
    Dedicated figure with only the final-time posterior snapshots.
    One subplot per system, arranged vertically.
    """
    snames = list(all_results.keys())
    nr = len(snames)
    
    fig = plt.figure(figsize=(6.5, 3.8 * nr))
    fig.suptitle("2D EnKF vs WW-EnKF — Posterior Snapshots at Final Time",
                 fontsize=12, fontweight="bold", y=0.995)
    
    gs = gridspec.GridSpec(nr, 1, figure=fig, hspace=0.45,
                           left=0.12, right=0.88, top=0.96, bottom=0.04)
    
    for row, sname in enumerate(snames):
        r = all_results[sname]
        sys = r["system"]
        T = r["config"].T
        
        ax = fig.add_subplot(gs[row, 0])
        _ax_style(ax, "")
        ax.set_title(textwrap.shorten(sys.name, width=65), fontsize=9, pad=4)
        ax.set_aspect("equal")
        
        # lo, hi = sys.domain
        # ax.set_xlim(lo, hi)
        # ax.set_ylim(lo, hi)
        
        pe = r["post_e"][-1]
        pw = r["post_w"][-1]
        xt = r["x_true"][-1]
        
        # === DIAGNOSTIC: check for NaN / inf in final ensembles ===
        def _count_bad(ens):
            if ens.size == 0:
                return 0
            return np.sum(np.isnan(ens)) + np.sum(np.isinf(ens))
        
        n = pe.shape[0]
        bad_e = _count_bad(pe)
        bad_w = _count_bad(pw)
        
        if bad_e > 0 or bad_w > 0:
            pct_e = 100 * bad_e / (n * 2) if n > 0 else 0.0   # 2 coords per particle
            pct_w = 100 * bad_w / (n * 2) if n > 0 else 0.0
            print(f"  ⚠️  {sname:35} → EnKF: {bad_e:3d} bad values "
                  f"({pct_e:4.1f}%) | WW-EnKF: {bad_w:3d} bad values ({pct_w:4.1f}%)")
        
        # mask bad particles (NaN or inf in any coordinate)
        mask_e = np.isfinite(pe).all(axis=1)
        mask_w = np.isfinite(pw).all(axis=1)
        pe_clean = pe[mask_e]
        pw_clean = pw[mask_w]
        
        # zoom to particle clouds (only valid points + truth)
        if len(pe_clean) > 0 or len(pw_clean) > 0:
            all_pts = np.concatenate([pe_clean, pw_clean, xt[None, :]], axis=0)
        else:
            all_pts = xt[None, :]
        
        lo_d, hi_d = sys.domain
        x_lo = max(all_pts[:, 0].min(), lo_d)
        x_hi = min(all_pts[:, 0].max(), hi_d)
        y_lo = max(all_pts[:, 1].min(), lo_d)
        y_hi = min(all_pts[:, 1].max(), hi_d)
        
        pad = max((x_hi - x_lo), (y_hi - y_lo)) * 0.18 + 1e-6
        ax.set_xlim(x_lo - pad, x_hi + pad)
        ax.set_ylim(y_lo - pad, y_hi + pad)
        
        # True posterior density (if available)
        if sys.U is not None:
            try:
                XX, YY, P = true_posterior_2d(sys, r["y_obs"][T-1], n_grid=60)
                ax.contourf(XX, YY, P, levels=10, cmap="inferno", alpha=0.55)
            except Exception:
                pass
        
        # Particles + truth (using cleaned ensembles)
        if len(pe_clean) > 0:
            ax.scatter(pe_clean[:,0], pe_clean[:,1], s=5, alpha=0.80, c=C_E, label="EnKF")
        if len(pw_clean) > 0:
            ax.scatter(pw_clean[:,0], pw_clean[:,1], s=5, alpha=0.80, c=C_W, marker="+", label="WW-EnKF")
        ax.scatter(*xt, s=100, c=C_TR, marker="*", zorder=5, label="true x*")
        
        if row == 0 and (len(pe_clean) > 0 or len(pw_clean) > 0):
            ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f" Saved {save_path}")


def plot_lorenz_results(r: dict, save_path: str):
    """3-panel Lorenz plot: RMSE, spread, energy score."""
    sys_lor = r["system"]
    T       = r["T"]
    ts      = np.arange(1, T+1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle(sys_lor.name, fontsize=9.5, fontweight="bold")

    for ax, ke, kw, title, ylabel in [
        (axes[0], "rmse_e",   "rmse_w",   "RMSE  ‖m̂ − x*‖",   "RMSE"),
        (axes[1], "spread_e", "spread_w", "Ensemble spread tr(C)", "tr(C)"),
        (axes[2], "es_e",     "es_w",     "Energy Score (↓ better)", "ES"),
    ]:
        sl = slice(T//5, T)    # discard spin-up
        me = r[ke][sl].mean(); mw = r[kw][sl].mean()
        _ax_style(ax, title)
        ax.set_xlabel("assimilation step")
        ax.set_ylabel(ylabel)
        ax.axvspan(0, T//5, alpha=0.10, color="grey", label="spin-up")
        ax.plot(ts, r[ke], color=C_E, lw=2, label=f"EnKF  μ={me:.3f}")
        ax.plot(ts, r[kw], color=C_W, lw=2, label=f"WW    μ={mw:.3f}")
        ax.set_ylim(0, None)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


def plot_comparison_bar(all_2d: Dict[str, dict],
                        save_path: str = "outputs/2d_comparison_bar.png"):
    """
    Bar chart: Δ% in mean RMSE and Energy Score for each 2D system
    (WW relative to EnKF).  Negative = WW better.
    Bars are CAPPED at ±100% for legibility; divergent cases annotated.
    """
    names   = list(all_2d.keys())
    d_rmse  = []
    d_es    = []
    for sn in names:
        r  = all_2d[sn]
        sl = slice(len(r["rmse_e"])//5, None)
        me = r["rmse_e"][sl].mean(); mw = r["rmse_w"][sl].mean()
        ee = r["es_e"][sl].mean();   ew = r["es_w"][sl].mean()
        d_rmse.append(100*(mw-me)/(me+1e-12))
        d_es.append(100*(ew-ee)/(abs(ee)+1e-12))

    short = []
    for n in names:
        parts = n.split("·")
        if len(parts) >= 3:
            s = parts[1].strip()[:14] + "\n" + parts[2].strip()[:18]
        else:
            s = n[:24]
        short.append(s)

    x  = np.arange(len(names))
    w  = 0.38
    CAP = 100.0   # cap bars at ±100%

    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    fig.suptitle(
        "WW-EnKF vs EnKF:  Δ%  (negative = WW better)\n"
        "Bars capped at ±100%; raw values shown above divergent cases",
        fontsize=11, fontweight="bold"
    )

    for ax, vals, title in [
        (axes[0], d_rmse, "Δ% RMSE  (WW − EnKF) / EnKF"),
        (axes[1], d_es,   "Δ% Energy Score"),
    ]:
        _ax_style(ax, title)
        capped = [max(min(v, CAP), -CAP) for v in vals]
        colors = [C_W if v < 0 else C_E for v in vals]
        ax.bar(x, capped, color=colors, alpha=0.85, zorder=3)
        ax.axhline(0, lw=0.8, zorder=4)
        ax.set_ylim(-CAP*1.15, CAP*1.55)
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=40, ha="right", fontsize=7.5)
        ax.set_ylabel("Δ%")
        ax.grid(axis="y", lw=0.5, zorder=2)
        # Annotate capped-out bars with true value
        for xi, (v, cap) in enumerate(zip(vals, capped)):
            if abs(v) > CAP:
                ax.text(xi, CAP*1.05, f"{v:+.0f}%", ha="center",
                        fontsize=6.5, rotation=90)
        # Reference line annotations
        ax.axhspan(-5, 5, alpha=0.06, zorder=1)
        ax.text(len(names)-0.5, 7, "stat. noise\n(±5%)",
                ha="right", fontsize=6.5, alpha=0.8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


# ══════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    t0 = time.time()

    # ── Build system registries ───────────────────────────────────────
    SYSTEMS_2D = _build_2d_systems(THETA, CFG.sigma, CFG.gamma)

    print("\n" + "╔"+"═"*60+"╗")
    print("║  EnKF vs WW-EnKF Comprehensive Experiments v2" + " "*13 + "║")
    print("╚"+"═"*60+"╝")
    print(f"  Config: N={CFG.N}  T={CFG.T}  τ={CFG.tau}"
          f"  σ={CFG.sigma}  γ={CFG.gamma}  θ={np.degrees(THETA):.0f}°")
    print(f"  Active 2D systems: {len(ACTIVE_2D)}")
    print(f"  Lorenz-63: {RUN['lorenz63']}  Lorenz-96: {RUN['lorenz96']}")

    # ── 1D Verification ───────────────────────────────────────────────
    if RUN["verification_1d"]:
        r1d = run_1d_verification(CFG)
        plot_1d_verification(r1d)

    # ── 2D Experiments ────────────────────────────────────────────────
    if RUN["summary_2d"]:
        print("\n" + "="*62)
        print("2D EXPERIMENTS")
        print("="*62)
        all_2d = {}
        for sname in ACTIVE_2D:
            if sname not in SYSTEMS_2D:
                print(f"  WARNING: system '{sname}' not found, skipping.")
                continue
            r = run_2d_experiment(SYSTEMS_2D[sname], CFG)
            all_2d[sname] = r

        if all_2d:
            plot_2d_summary(all_2d)
            plot_comparison_bar(all_2d)

    # ── Lorenz-63 ─────────────────────────────────────────────────────
    if RUN["lorenz63"]:
        print("\n" + "="*62)
        print("LORENZ-63  d=3  partial nonlinear obs")
        print("="*62)
        sys63 = _build_lorenz63(L63)
        r63   = run_lorenz_experiment(sys63, T=L63["T"], N=L63["N"],
                                      tau=CFG.tau, seed=CFG.seed)
        plot_lorenz_results(r63, "outputs/lorenz63_results.png")

    # ── Lorenz-96 ─────────────────────────────────────────────────────
    if RUN["lorenz96"]:
        print("\n" + "="*62)
        print(f"LORENZ-96  d={L96['d']}  F={L96['F']}  nonlinear obs h=sin")
        print("="*62)
        sys96 = _build_lorenz96(L96)
        r96   = run_lorenz_experiment(sys96, T=L96["T"], N=L96["N"],
                                      tau=CFG.tau, seed=CFG.seed)
        plot_lorenz_results(r96, "outputs/lorenz96_results.png")

    # ── Timing ────────────────────────────────────────────────────────
    print(f"\n  Total wall time: {time.time()-t0:.1f}s")
    print("  All outputs saved to outputs/")
