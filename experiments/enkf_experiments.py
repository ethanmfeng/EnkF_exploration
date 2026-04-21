"""
EnKF vs WW-EnKF — Modular Experimental Framework
==================================================
ALL tunable parameters live in the two blocks marked
  ╔══ CHANGE ME ══╗
below. Nothing else needs to be touched to run
different experiments.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from dataclasses import dataclass
from typing import Callable, Optional
from scipy.stats import gaussian_kde


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                        CHANGE ME — PARAMETERS                        ║
# ╠══════════════════════════════════════════════════════════════════════╣
# ║  Every experiment below reads exclusively from CFG and               ║
# ║  TAU_SWEEP_TAUS. Edit here; touch nothing else.                      ║
# ╚══════════════════════════════════════════════════════════════════════╝

@dataclass
class FilterConfig:
    N:                 int   = 30     # ensemble size
    T:                 int   = 30      # assimilation steps
    tau:               float = 1.0    # WW/EnKF time-step (tau=1 → standard discrete)
    sigma:             float = 0.10   # dynamics noise std
    gamma:             float = 0.40   # observation noise std
    steps_between_obs: int   = 1      # dynamics steps between assimilations
    seed:              int   = 42

CFG = FilterConfig()          # <- edit this one object to change all experiments

TAU_SWEEP_TAUS = [0.1, 0.3, 0.5, 1.0, 2.0]   # <- taus used by tau_sweep()

THETA = np.pi / 6             # <- rotation angle for 2D orthogonal forward dynamics (radians)

# ╔══════════════════════════════════════════════════════════════════════╗
# ║                     CHANGE ME — ACTIVE SYSTEM                        ║
# ╠══════════════════════════════════════════════════════════════════════╣
# ║  Pick which preset system each stage runs.                           ║
# ║  Keys must be in SYSTEMS (defined below).                            ║
# ╚══════════════════════════════════════════════════════════════════════╝

STAGE_SYSTEMS = {
    "stage1": "gauss_linear",    # sanity check — WW must equal EnKF
    "stage2": "gauss_nonlin",    # Gaussian prior, nonlinear h
    "stage3": "quartic_nonlin",  # full WW regime
    "stage4": "quartic_tanh",    # stress: saturating h
    "sweep":  "quartic_nonlin",  # system for tau sweep
    # 2D keys — must be in SYSTEMS_2D below
    "stage_2d_sanity": "gauss_linear_2d",    # Gaussian prior, linear H  (WW=EnKF check)
    "stage_2d_full":   "quartic_nonlin_2d",  # quartic prior, nonlinear h
}


# ===================================================================
#  SYSTEM DEFINITION
# ===================================================================

@dataclass
class System1D:
    """
    A fully specified 1-D filtering problem.
      U, dU, d2U  — potential and its derivatives  (prior proportional to exp(-U))
      h, dh       — observation operator and derivative
      Psi         — forward dynamics
      log_concave — WW theory applies iff True
      domain      — x-range for grid posteriors / plots
    """
    name:        str
    U:           Callable
    dU:          Callable
    d2U:         Callable
    h:           Callable
    dh:          Callable
    Psi:         Callable
    log_concave: bool  = True
    domain:      tuple = (-3.5, 3.5)
    note:        str   = ""


def _identity(v):
    return v   # noise added by the filter loop


SYSTEMS: dict = {

    # Stage 1: Gaussian prior, linear h
    # WW == EnKF here (eq. 2.11).  Use as sanity check.
    "gauss_linear": System1D(
        name        = "Gaussian prior, linear h  [Stage 1 — WW=EnKF]",
        U           = lambda x: 0.5 * x**2,
        dU          = lambda x: x,
        d2U         = lambda x: np.ones_like(np.asarray(x, float)),
        h           = lambda x: x,
        dh          = lambda x: np.ones_like(np.asarray(x, float)),
        Psi         = _identity,
        log_concave = True,
        domain      = (-4, 4),
        note        = "WW-EnKF must exactly match EnKF here (eq. 2.11).",
    ),

    # Stage 2: Gaussian prior, nonlinear h
    # d2U=1 everywhere; only the per-particle Jacobian h'(x_i) varies.
    "gauss_nonlin": System1D(
        name        = "Gaussian prior, h=arctan(2x)  [Stage 2]",
        U           = lambda x: 0.5 * x**2,
        dU          = lambda x: x,
        d2U         = lambda x: np.ones_like(np.asarray(x, float)),
        h           = lambda x: np.arctan(2*x),
        dh          = lambda x: 2.0 / (1.0 + 4*x**2),
        Psi         = _identity,
        log_concave = True,
        domain      = (-4, 4),
        note        = "Per-particle Jacobian varies; d2U constant — cleanest WW test.",
    ),

    # Stage 3: quartic prior, nonlinear h  (full WW regime)
    # Both d2U and h'(x_i) vary per particle.
    "quartic_nonlin": System1D(
        name        = "Quartic prior, h=arctan(2x)  [Stage 3 — full regime]",
        U           = lambda x: x**4/4 + x**2/2,
        dU          = lambda x: x**3 + x,
        d2U         = lambda x: 3*x**2 + 1,          # always > 0
        h           = lambda x: np.arctan(2*x),
        dh          = lambda x: 2.0 / (1.0 + 4*x**2),
        Psi         = _identity,
        log_concave = True,
        domain      = (-3.5, 3.5),
        note        = "Primary experiment: Hessian and Jacobian vary per particle.",
    ),

    # Stage 4: quartic prior, saturating h  (stress test)
    "quartic_tanh": System1D(
        name        = "Quartic prior, h=tanh(3x)  [Stage 4 — stress]",
        U           = lambda x: x**4/4 + x**2/2,
        dU          = lambda x: x**3 + x,
        d2U         = lambda x: 3*x**2 + 1,
        h           = lambda x: np.tanh(3*x),
        dh          = lambda x: 3.0 / np.cosh(3*x)**2,
        Psi         = _identity,
        log_concave = True,
        domain      = (-3.5, 3.5),
        note        = "Saturating h; tests breakdown of EnKF global linearisation.",
    ),

    # Ethan's original cosine  (NOT globally log-concave)
    "cosine": System1D(
        name        = "Cosine U  [NOT globally log-concave — reference only]",
        U           = lambda x: np.cos(x + np.pi/2),
        dU          = lambda x: -np.sin(x + np.pi/2),
        d2U         = lambda x: -np.cos(x + np.pi/2),
        h           = lambda x: x,
        dh          = lambda x: np.ones_like(np.asarray(x, float)),
        Psi         = _identity,
        log_concave = False,
        domain      = (-np.pi, np.pi),
        note        = "WARNING: d2U = sin(x) < 0 outside (0,pi). WW theory requires "
                      "strict convexity; use quartic presets for rigorous experiments.",
    ),
}


# ===================================================================
#  2D SYSTEM DEFINITION
# ===================================================================

@dataclass
class System2D:
    """
    A fully specified 2-D filtering problem.

      U          : R^2 → R          potential  (prior ∝ exp(-U))
      grad_U     : R^2 → R^2        gradient of U
      inv_hess_U : R^2 → R^{2×2}   inverse Hessian of U per particle
                                    (used as per-particle C_p in eq. 3.3)
      h          : R^{N×2} → R^{N×m}  observation operator (batched)
      jac_h      : R^2   → R^{m×2}   Jacobian ∇h(x) at a single point
      R          : R^{2×2}            orthogonal forward dynamics matrix
      Gamma      : R^{m×m}            observation noise covariance
      log_concave: WW theory applies iff True (U strictly convex)
      domain     : (lo, hi) for each axis
      obs_dim    : m  (number of observations)

    NOTE on eq. 3.3 applicability
    ─────────────────────────────
    Eq. 3.3 in the notes is derived for:
      (a) LINEAR observations  h(x) = Hx  with constant H ∈ R^{m×d}
      (b) STRICTLY CONVEX U   so [∇²U(x)]⁻¹ is well-defined everywhere

    The wwkf_step_2d function implements eq. 3.3 EXACTLY under these
    conditions (gauss_linear_2d preset).  For nonlinear h, it uses the
    first-order local linearisation  H_i = ∇h(x_p^{(i)}) at each particle
    — an EKF-style approximation that is NOT covered by the notes' derivation.
    """
    name:        str
    U:           Callable          # scalar, vectorised over (N,2)
    grad_U:      Callable          # (2,) → (2,)
    inv_hess_U:  Callable          # (2,) → (2,2)
    h:           Callable          # (N,2) → (N,m)
    jac_h:       Callable          # (2,)  → (m,2)
    R:           np.ndarray        # (2,2) orthogonal rotation
    Gamma:       np.ndarray        # (m,m) obs noise covariance
    obs_dim:     int               = 2
    log_concave: bool              = True
    domain:      tuple             = (-3.5, 3.5)
    note:        str               = ""


def _make_systems_2d(theta: float) -> dict:
    """Build 2D system registry.  theta is the rotation angle from THETA."""

    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta),  np.cos(theta)]])

    # ── shared potentials ────────────────────────────────────────────────────
    # Quadratic U(x) = (x1^2+x2^2)/2  →  Gaussian prior
    def U_quad(x):
        return 0.5 * (x[..., 0]**2 + x[..., 1]**2)
    def grad_U_quad(x):   # x: (2,)
        return x.copy()
    def inv_hess_U_quad(x):  # → 2×2 identity
        return np.eye(2)

    # Quartic U(x) = (x1^4+x2^4)/4 + (x1^2+x2^2)/2  →  log-concave non-Gaussian
    def U_qrt(x):
        return x[..., 0]**4/4 + x[..., 1]**4/4 + (x[..., 0]**2 + x[..., 1]**2)/2
    def grad_U_qrt(x):   # x: (2,)
        return np.array([x[0]**3 + x[0], x[1]**3 + x[1]])
    def inv_hess_U_qrt(x):  # diagonal Hessian → diagonal inverse
        return np.diag([1.0 / (3*x[0]**2 + 1),
                        1.0 / (3*x[1]**2 + 1)])

    # ── shared observation operators ─────────────────────────────────────────
    # Linear  H = I  (h(x) = x)
    Gamma_id = np.eye(2) * 0.16   # gamma=0.4 → gamma^2=0.16

    def h_linear(X):    return X.copy()   # (N,2)→(N,2)
    def jac_linear(x):  return np.eye(2)  # constant Jacobian

    # Nonlinear  h(x) = [arctan(2x1),  x2]   (saturating in dim 1)
    def h_arctan(X):
        return np.stack([np.arctan(2*X[:, 0]), X[:, 1]], axis=1)
    def jac_arctan(x):
        return np.array([[2.0/(1 + 4*x[0]**2), 0.0],
                         [0.0,                  1.0]])

    # Nonlinear  h(x) = [x1^2 + x2,  x1 - x2^2]   (fully coupled nonlinearity)
    def h_quadratic(X):
        return np.stack([X[:, 0]**2 + X[:, 1],
                         X[:, 0]   - X[:, 1]**2], axis=1)
    def jac_quadratic(x):
        return np.array([[2*x[0],  1.0],
                         [1.0,    -2*x[1]]])

    return {

        # ── Sanity check: Gaussian prior, linear h  (WW must equal EnKF exactly) ──
        "gauss_linear_2d": System2D(
            name        = f"2D Gaussian prior, h=Ix  R_theta={int(np.degrees(theta))}deg  [WW=EnKF]",
            U           = U_quad,
            grad_U      = grad_U_quad,
            inv_hess_U  = inv_hess_U_quad,
            h           = h_linear,
            jac_h       = jac_linear,
            R           = R,
            Gamma       = Gamma_id,
            obs_dim     = 2,
            log_concave = True,
            domain      = (-4.0, 4.0),
            note        = "eq. 3.3 applies exactly: linear h, Gaussian (quadratic U).",
        ),

        # ── Full WW regime: quartic prior, nonlinear h  ──────────────────────────
        "quartic_nonlin_2d": System2D(
            name        = f"2D Quartic prior, h=arctan  R_theta={int(np.degrees(theta))}deg",
            U           = U_qrt,
            grad_U      = grad_U_qrt,
            inv_hess_U  = inv_hess_U_qrt,
            h           = h_arctan,
            jac_h       = jac_arctan,
            R           = R,
            Gamma       = Gamma_id,
            obs_dim     = 2,
            log_concave = True,
            domain      = (-3.5, 3.5),
            note        = "Local linearisation H_i=∇h(x_i): approximation beyond eq. 3.3.",
        ),

        # ── Stress: quartic prior, fully coupled nonlinear h  ────────────────────
        "quartic_coupled_2d": System2D(
            name        = f"2D Quartic prior, h=[x1^2+x2, x1-x2^2]  R_theta={int(np.degrees(theta))}deg",
            U           = U_qrt,
            grad_U      = grad_U_qrt,
            inv_hess_U  = inv_hess_U_qrt,
            h           = h_quadratic,
            jac_h       = jac_quadratic,
            R           = R,
            Gamma       = Gamma_id,
            obs_dim     = 2,
            log_concave = True,
            domain      = (-3.5, 3.5),
            note        = "Fully coupled nonlinear h; hardest case for global EnKF linearisation.",
        ),
    }


# Built once at import; THETA flows in from the CHANGE ME block
SYSTEMS_2D: dict = {}   # populated after THETA is defined — see bottom of file


# ===================================================================
#  LANGEVIN SAMPLER
# ===================================================================

def sample_prior_1d(sys: System1D, n: int,
                    steps: int = 8000, dt: float = 0.02) -> np.ndarray:
    """Overdamped Langevin MCMC to draw from exp(-U)."""
    x = np.random.randn(n)
    for _ in range(steps):
        x = x - dt * sys.dU(x) + np.sqrt(2*dt) * np.random.randn(n)
    return x


# ===================================================================
#  TRUE POSTERIOR  (grid reference)
# ===================================================================

def true_posterior_1d(sys: System1D, cfg: FilterConfig,
                      y_obs: float, n_grid: int = 800) -> tuple:
    """
    Returns (x_grid, normalized posterior density).
    p(x|y) proportional to exp(-U(x)) * exp(-(h(x)-y)^2 / (2*gamma^2))
    """
    lo, hi = sys.domain
    xg     = np.linspace(lo, hi, n_grid)
    dx     = xg[1] - xg[0]
    log_p  = -sys.U(xg) - 0.5*(sys.h(xg) - y_obs)**2 / cfg.gamma**2
    log_p -= log_p.max()
    p      = np.exp(log_p)
    p     /= p.sum() * dx
    return xg, p


# ===================================================================
#  FILTER UPDATE STEPS
# ===================================================================

def enkf_step_1d(v: np.ndarray, sys: System1D,
                 cfg: FilterConfig, yj: float) -> np.ndarray:
    """
    Standard EnKF with explicit tau scaling (eq. 2.11).

      Gain:       K  = tau * C_vh / (tau * C_hh + gamma^2)
      Innovation: y_j/tau - (h(v_hat) + tau^{-1/2} * eta),   eta ~ N(0, gamma^2)

    At tau=1 this is the standard discrete-time EnKF.
    """
    N   = len(v)
    xi  = np.random.normal(0, cfg.sigma, N)
    eta = np.random.normal(0, cfg.gamma, N)

    v_hat = sys.Psi(v) + xi
    hv    = sys.h(v_hat)

    dv    = v_hat - v_hat.mean()
    dh    = hv    - hv.mean()

    C_vh  = (dv @ dh) / N
    C_hh  = (dh @ dh) / N

    K     = cfg.tau * C_vh / (cfg.tau * C_hh + cfg.gamma**2)
    innov = yj / cfg.tau - (hv + eta / np.sqrt(cfg.tau))

    return v_hat + K * innov


def wwkf_step_1d(v: np.ndarray, sys: System1D,
                 cfg: FilterConfig, yj: float) -> np.ndarray:
    """
    WW-EnKF implementing eq. 3.3 (scalar, local linearisation of h).

    Per-particle gain:
      Cp_i  = 1 / U''(v_hat_i)               local prior covariance
      dh_i  = h'(v_hat_i)                     local Jacobian
      K_i   = tau*Cp_i*dh_i / (tau*dh_i^2*Cp_i + gamma^2)
      z*    = y_j / tau                        observation rate (eq. 2.11 rescaling)
      innov = z* - (h(v_hat_i) + tau^{-1/2} * eta_i)
      x_i   = v_hat_i + K_i * innov
    """
    N   = len(v)
    eps = 1e-4

    xi  = np.random.normal(0, cfg.sigma, N)
    eta = np.random.normal(0, cfg.gamma, N)

    v_hat = sys.Psi(v) + xi
    hv    = sys.h(v_hat)

    Cp_i  = 1.0 / np.maximum(sys.d2U(v_hat), eps)
    dh_i  = sys.dh(v_hat)

    K_i   = (cfg.tau * Cp_i * dh_i) / (cfg.tau * dh_i**2 * Cp_i + cfg.gamma**2)
    innov = yj / cfg.tau - (hv + eta / np.sqrt(cfg.tau))

    return v_hat + K_i * innov


# ===================================================================
#  2D LANGEVIN SAMPLER
# ===================================================================

def sample_prior_2d(sys2d: System2D, n: int,
                    steps: int = 10000, dt: float = 0.02) -> np.ndarray:
    """Overdamped Langevin MCMC to draw N particles from exp(-U) in R^2."""
    x = np.random.randn(n, 2)
    for _ in range(steps):
        g = np.stack([sys2d.grad_U(x[i]) for i in range(n)])  # (N,2)
        x = x - dt * g + np.sqrt(2*dt) * np.random.randn(n, 2)
    return x


# ===================================================================
#  2D TRUE POSTERIOR  (grid reference)
# ===================================================================

def true_posterior_2d(sys2d: System2D, z_obs: np.ndarray,
                      n_grid: int = 80) -> tuple:
    """
    Returns (XX, YY, P) where P is the normalized posterior density
    on an (n_grid x n_grid) grid.
    p(x|z) proportional to exp(-U(x)) * exp(-0.5*(h(x)-z)^T Gamma^{-1}(h(x)-z))
    """
    lo, hi = sys2d.domain
    xg     = np.linspace(lo, hi, n_grid)
    yg     = np.linspace(lo, hi, n_grid)
    XX, YY = np.meshgrid(xg, yg)
    XY     = np.stack([XX.ravel(), YY.ravel()], axis=1)  # (n_grid^2, 2)

    log_prior = -sys2d.U(XY)                              # (n_grid^2,)
    hXY       = sys2d.h(XY)                               # (n_grid^2, m)
    resid     = hXY - z_obs                               # (n_grid^2, m)
    Ginv      = np.linalg.inv(sys2d.Gamma)
    log_lik   = -0.5 * np.einsum('ni,ij,nj->n', resid, Ginv, resid)

    log_p = log_prior + log_lik
    log_p -= log_p.max()
    P     = np.exp(log_p).reshape(n_grid, n_grid)
    dA    = ((hi - lo) / (n_grid - 1))**2
    P    /= P.sum() * dA
    return XX, YY, P


# ===================================================================
#  2D FILTER UPDATE STEPS
# ===================================================================

def enkf_step_2d(v: np.ndarray, sys2d: System2D,
                 cfg: FilterConfig, z_obs: np.ndarray) -> np.ndarray:
    """
    Standard EnKF in 2D with explicit tau scaling.

    Follows the same derivation as enkf_step_1d but in matrix form:
      C_vh = (1/N) sum_i (v_i - mean_v)(h(v_i) - mean_h)^T   [d x m]
      C_hh = (1/N) sum_i (h(v_i)-mean_h)(h(v_i)-mean_h)^T    [m x m]
      K    = tau * C_vh @ inv(tau * C_hh + Gamma)              [d x m]  global gain
      innov_i = z*/tau - (h(v_hat_i) + tau^{-1/2} eta_i)

    At tau=1 this is the standard discrete-time EnKF.
    At tau=1 with linear h=Hx and Gaussian prior this equals MF-EnKF (eq. 2.11).
    """
    N, d = v.shape
    m    = sys2d.obs_dim

    xi  = np.random.multivariate_normal(np.zeros(d), cfg.sigma**2 * np.eye(d), N)
    eta = np.random.multivariate_normal(np.zeros(m), sys2d.Gamma, N)

    v_hat = (sys2d.R @ v.T).T + xi          # (N,d) — orthogonal dynamics
    hv    = sys2d.h(v_hat)                  # (N,m)

    m_v = v_hat.mean(axis=0)               # (d,)
    m_h = hv.mean(axis=0)                  # (m,)
    dv  = v_hat - m_v                      # (N,d)
    dh  = hv    - m_h                      # (N,m)

    C_vh = (dv.T @ dh) / N                 # (d,m)
    C_hh = (dh.T @ dh) / N                 # (m,m)
    C_yy = cfg.tau * C_hh + sys2d.Gamma    # (m,m)

    K     = cfg.tau * C_vh @ np.linalg.inv(C_yy)          # (d,m) global gain
    innov = z_obs / cfg.tau - (hv + eta / np.sqrt(cfg.tau))  # (N,m)
    return v_hat + (K @ innov.T).T                         # (N,d)


def wwkf_step_2d(v: np.ndarray, sys2d: System2D,
                 cfg: FilterConfig, z_obs: np.ndarray) -> np.ndarray:
    """
    WW-EnKF in 2D — eq. 3.3 from notes extended to matrix case.

    THEORY NOTE
    ───────────
    Eq. 3.3 is derived in the notes for LINEAR h(x)=Hx with strictly
    convex U.  In that case H is constant and [∇²U(x_p)]⁻¹ is exact.

    For nonlinear h this function uses the LOCAL LINEARISATION:
        H_i = ∇h(x_p^{(i)})   (Jacobian evaluated per particle)
    This is an EKF-style approximation — not covered by the notes' proof.
    The gauss_linear_2d preset is the only case where eq. 3.3 applies exactly.

    Per-particle update (d=2, m=obs_dim):
      C_i  = [∇²U(x_p^{(i)})]⁻¹           (d×d local covariance from Hessian)
      H_i  = ∇h(x_p^{(i)})                  (m×d local Jacobian)
      S_i  = tau * H_i @ C_i @ H_i^T + Gamma  (m×m innovation covariance)
      K_i  = tau * C_i @ H_i^T @ S_i^{-1}  (d×m per-particle gain)
      z*   = z_obs / tau                     (observation rate, eq. 2.11 rescaling)
      innov_i = z* - (h(x_p^{(i)}) + tau^{-1/2} eta_i)
      x_i  = x_p^{(i)} + K_i @ innov_i
    """
    N, d = v.shape
    m    = sys2d.obs_dim
    eps  = 1e-6   # Hessian floor

    xi  = np.random.multivariate_normal(np.zeros(d), cfg.sigma**2 * np.eye(d), N)
    eta = np.random.multivariate_normal(np.zeros(m), sys2d.Gamma, N)

    v_hat = (sys2d.R @ v.T).T + xi          # (N,d) prior particles after dynamics
    hv    = sys2d.h(v_hat)                  # (N,m)

    z_star = z_obs / cfg.tau                # observation rate
    innov  = z_star - (hv + eta / np.sqrt(cfg.tau))  # (N,m)

    out = np.empty_like(v_hat)
    Ginv = np.linalg.inv(sys2d.Gamma)

    for i in range(N):
        x_p = v_hat[i]                              # (d,)
        Cp  = sys2d.inv_hess_U(x_p)                # (d,d) local covariance
        # Clip eigenvalues of Cp to eps to keep it PD
        evals, evecs = np.linalg.eigh(Cp)
        Cp = evecs @ np.diag(np.maximum(evals, eps)) @ evecs.T

        Hi  = sys2d.jac_h(x_p)                     # (m,d) local Jacobian
        S_i = cfg.tau * Hi @ Cp @ Hi.T + sys2d.Gamma  # (m,m) innovation cov
        K_i = cfg.tau * Cp @ Hi.T @ np.linalg.inv(S_i)  # (d,m) per-particle gain
        out[i] = x_p + K_i @ innov[i]

    return out


# ===================================================================
#  2D EXPERIMENT RUNNER
# ===================================================================

def run_experiment_2d(sys2d: System2D, cfg: FilterConfig,
                      verbose: bool = True) -> dict:
    """Run both 2D filters; return dict with particle histories and metrics."""
    np.random.seed(cfg.seed)

    if not sys2d.log_concave:
        print(f"  WARNING '{sys2d.name}': NOT globally log-concave.")

    if verbose:
        print(f"\n{'='*62}")
        print(f"  {sys2d.name}")
        print(f"  N={cfg.N}  T={cfg.T}  tau={cfg.tau}  gamma={cfg.gamma}  "
              f"sigma={cfg.sigma}  obs_gap={cfg.steps_between_obs}")
        if sys2d.note:
            print(f"  Note: {sys2d.note}")
        print('='*62)

    print("  Sampling 2D prior ensemble via Langevin...")
    v0  = sample_prior_2d(sys2d, cfg.N)
    v_e = v0.copy();  v_w = v0.copy()

    # ground truth (identity Psi = rotation + noise already in step)
    x_true    = np.zeros((cfg.T, 2))
    x_true[0] = np.array([0.8, -0.5])
    for t in range(1, cfg.T):
        for _ in range(cfg.steps_between_obs):
            x_true[t] = sys2d.R @ x_true[t-1] + cfg.sigma * np.random.randn(2)

    Z_obs = sys2d.h(x_true) + np.random.multivariate_normal(
                np.zeros(sys2d.obs_dim), sys2d.Gamma, cfg.T)

    store = {k: [] for k in [
        "post_e", "post_w", "x_true", "Z_obs",
        "rmse_e", "rmse_w", "spread_e", "spread_w",
        "cov_trace_e", "cov_trace_w",
    ]}
    store["system"] = sys2d;  store["config"] = cfg
    store["x_true"] = x_true;  store["Z_obs"] = Z_obs

    for t in range(cfg.T):
        z = Z_obs[t]
        v_e = enkf_step_2d(v_e, sys2d, cfg, z)
        v_w = wwkf_step_2d(v_w, sys2d, cfg, z)
        store["post_e"].append(v_e.copy())
        store["post_w"].append(v_w.copy())

        xt = x_true[t]
        store["rmse_e"].append(np.linalg.norm(v_e.mean(axis=0) - xt))
        store["rmse_w"].append(np.linalg.norm(v_w.mean(axis=0) - xt))
        store["spread_e"].append(np.trace(np.cov(v_e.T)))
        store["spread_w"].append(np.trace(np.cov(v_w.T)))
        store["cov_trace_e"].append(np.trace(np.cov(v_e.T)))
        store["cov_trace_w"].append(np.trace(np.cov(v_w.T)))

    for k in ["rmse_e","rmse_w","spread_e","spread_w","cov_trace_e","cov_trace_w"]:
        store[k] = np.array(store[k])

    if verbose:
        print(f"\n  {'Metric':<22} {'EnKF':>10} {'WW-EnKF':>10}  {'Delta%':>8}")
        print(f"  {'-'*54}")
        for name, ke, kw in [
            ("Mean RMSE",     "rmse_e",      "rmse_w"),
            ("Mean spread",   "spread_e",    "spread_w"),
            ("Final cov tr.", "cov_trace_e", "cov_trace_w"),
        ]:
            me = np.nanmean(store[ke]);  mw = np.nanmean(store[kw])
            pct = 100*(mw - me) / (me + 1e-12)
            print(f"  {name:<22} {me:>10.4f} {mw:>10.4f}  "
                  f"{'down' if pct<0 else 'up '} {abs(pct):>6.1f}%")
        print()

    return store


# ===================================================================
#  2D VISUALISATION
# ===================================================================

def plot_2d_snapshot(r2d: dict, t: int, save_path: Optional[str] = None):
    """
    2D snapshot: scatter of posterior particles over true posterior contours,
    plus RMSE and spread metric traces.
    """
    sys2d = r2d["system"];  cfg = r2d["config"]
    lo, hi = sys2d.domain
    ts     = np.arange(1, cfg.T + 1)

    xt = r2d["x_true"][t]
    zt = r2d["Z_obs"][t]
    oe = r2d["post_e"][t]   # (N,2)
    ow = r2d["post_w"][t]

    XX, YY, P = true_posterior_2d(sys2d, zt, n_grid=80)

    fig = plt.figure(figsize=(15, 5), facecolor=BG)
    fig.patch.set_facecolor(BG)
    gs  = gridspec.GridSpec(1, 4, figure=fig, wspace=0.35,
                            left=0.06, right=0.97, top=0.87, bottom=0.12)

    ax_tp = fig.add_subplot(gs[0])   # true posterior
    ax_e  = fig.add_subplot(gs[1])   # EnKF particles
    ax_w  = fig.add_subplot(gs[2])   # WW particles
    ax_m  = fig.add_subplot(gs[3])   # metrics

    fig.suptitle(
        f"{sys2d.name}\n"
        f"tau={cfg.tau}  gamma={cfg.gamma}  sigma={cfg.sigma}  "
        f"N={cfg.N}  obs_gap={cfg.steps_between_obs}  t={t+1}/{cfg.T}",
        color="white", fontsize=9.5, fontweight="bold", y=0.98
    )

    for ax, title, col in [
        (ax_tp, "True posterior $p^*(x|z^*)$", C_TP),
        (ax_e,  "EnKF particles",               C_E),
        (ax_w,  "WW-EnKF particles",            C_W),
    ]:
        _ax_style(ax, title, col)
        ax.set_xlim(lo, hi);  ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$", color="#9999bb", fontsize=8)
        ax.set_ylabel("$x_2$", color="#9999bb", fontsize=8)
        ax.contourf(XX, YY, P, levels=15, cmap="inferno", alpha=0.6)

    # overlay particles
    ax_e.scatter(oe[:, 0], oe[:, 1], s=6, alpha=0.4, c=C_E, zorder=3)
    ax_w.scatter(ow[:, 0], ow[:, 1], s=6, alpha=0.4, c=C_W, zorder=3)

    # ensemble means
    for ax, pts in [(ax_e, oe), (ax_w, ow)]:
        ax.scatter(*pts.mean(axis=0), s=80, c="white", marker="*", zorder=5)

    # true state on all spatial panels
    for ax in [ax_tp, ax_e, ax_w]:
        ax.scatter(*xt, s=90, c=C_TR, marker="*", zorder=6, label="true $x^*$")
        ax.legend(fontsize=7, framealpha=0.3, labelcolor="white",
                  facecolor=BG, edgecolor="#333355")

    # metrics panel
    _ax_style(ax_m, "Metrics over time")
    ax_m.set_xlabel("step $t$", color="#9999bb", fontsize=8)
    ax_m.set_xlim(1, cfg.T)
    sl = slice(0, t+1)
    for key, col, label in [
        ("rmse_e",   C_E, f"EnKF RMSE  mu={r2d['rmse_e'][sl].mean():.3f}"),
        ("rmse_w",   C_W, f"WW   RMSE  mu={r2d['rmse_w'][sl].mean():.3f}"),
        ("spread_e", C_E, f"EnKF spread"),
        ("spread_w", C_W, f"WW   spread"),
    ]:
        ls = "-" if "rmse" in key else "--"
        ax_m.plot(ts[sl], r2d[key][sl], color=col, lw=1.8, ls=ls, label=label)
    ax_m.axvline(t+1, color="white", lw=0.8, alpha=0.4)
    ax_m.set_ylim(0, None)
    ax_m.legend(fontsize=6.5, framealpha=0.3, labelcolor="white",
                facecolor=BG, edgecolor="#333355")

    plt.savefig(save_path or f"outsputs/v2/2d_snapshot_t{t+1}.png",
                dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close()


def plot_2d_metrics(r2d: dict, save_path: Optional[str] = None):
    """Full metric traces for the 2D experiment."""
    sys2d = r2d["system"];  cfg = r2d["config"]
    ts    = np.arange(1, cfg.T + 1)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), facecolor=BG)
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        f"{sys2d.name}   tau={cfg.tau}  N={cfg.N}  T={cfg.T}",
        color="white", fontsize=9.5, fontweight="bold"
    )

    for ax, ke, kw, title, ylabel in [
        (axes[0], "rmse_e",      "rmse_w",      "RMSE  ||mean-x*||", "RMSE"),
        (axes[1], "spread_e",    "spread_w",    "Ensemble spread tr(C)", "tr(C)"),
        (axes[2], "cov_trace_e", "cov_trace_w", "Cov trace", "var"),
    ]:
        _ax_style(ax, title)
        ax.set_xlabel("step $t$", color="#9999bb")
        ax.set_ylabel(ylabel,     color="#9999bb")
        me = np.nanmean(r2d[ke]);  mw = np.nanmean(r2d[kw])
        ax.plot(ts, r2d[ke], color=C_E, lw=2, label=f"EnKF  mu={me:.3f}")
        ax.plot(ts, r2d[kw], color=C_W, lw=2, label=f"WW    mu={mw:.3f}")
        ax.set_ylim(0, max(r2d[ke].max(), r2d[kw].max()) * 1.25)
        ax.legend(fontsize=8, framealpha=0.3, labelcolor="white",
                  facecolor=BG, edgecolor="#333355")

    plt.tight_layout()
    plt.savefig(save_path or "outsputs/v2/2d_metrics.png",
                dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close()


# ===================================================================
#  2D STAGE FUNCTIONS
# ===================================================================

def stage_2d_sanity(cfg: FilterConfig) -> dict:
    """2D sanity check: Gaussian prior, linear H.  WW must equal EnKF."""
    print("\n" + "-"*62)
    print("STAGE 2D SANITY — Gaussian prior, linear H  (WW=EnKF check)")
    print("Expected: WW particles approx EnKF particles")
    print("-"*62)
    return run_experiment_2d(SYSTEMS_2D[STAGE_SYSTEMS["stage_2d_sanity"]], cfg)


def stage_2d_full(cfg: FilterConfig) -> dict:
    """2D full WW regime: quartic prior, nonlinear h, rotation dynamics."""
    print("\n" + "-"*62)
    print("STAGE 2D FULL — Quartic prior, nonlinear h, orthogonal dynamics")
    print("Expected: WW lower RMSE and better-calibrated spread")
    print("-"*62)
    return run_experiment_2d(SYSTEMS_2D[STAGE_SYSTEMS["stage_2d_full"]], cfg)



def run_experiment(sys: System1D, cfg: FilterConfig,
                   n_grid: int = 600, verbose: bool = True) -> dict:
    """Run both filters on identical observations; return metrics dict."""
    np.random.seed(cfg.seed)

    if not sys.log_concave:
        print(f"  WARNING '{sys.name}': NOT globally log-concave. {sys.note}")

    if verbose:
        print(f"\n{'='*62}")
        print(f"  {sys.name}")
        print(f"  N={cfg.N}  T={cfg.T}  tau={cfg.tau}  gamma={cfg.gamma}  "
              f"sigma={cfg.sigma}  obs_gap={cfg.steps_between_obs}")
        if sys.note:
            print(f"  Note: {sys.note}")
        print('='*62)

    v0  = sample_prior_1d(sys, cfg.N)
    v_e = v0.copy();  v_w = v0.copy()

    lo, hi = sys.domain
    xg     = np.linspace(lo, hi, n_grid)
    dx     = xg[1] - xg[0]

    x_true    = np.zeros(cfg.T)
    x_true[0] = 0.5
    for t in range(1, cfg.T):
        for _ in range(cfg.steps_between_obs):
            x_true[t] = sys.Psi(x_true[t-1]) + cfg.sigma * np.random.randn()
    Y = sys.h(x_true) + cfg.gamma * np.random.randn(cfg.T)

    store = {k: [] for k in [
        "prior_e", "prior_w", "post_e", "post_w", "true_post",
        "rmse_e", "rmse_w", "spread_e", "spread_w",
        "cov_trace_e", "cov_trace_w", "kdel2_e", "kdel2_w",
    ]}
    store.update({"xgrid": xg, "x_true": x_true, "Y": Y,
                  "system": sys, "config": cfg})

    def _kde_l2(pts, ref):
        std = np.std(pts)
        if std < 1e-8:
            return np.nan
        bw = max(std * len(pts)**(-0.2), 0.03)
        q  = gaussian_kde(pts, bw_method=bw/std)(xg)
        return np.sqrt(np.sum((q - ref)**2) * dx)

    for t in range(cfg.T):
        yj = Y[t];  xt = x_true[t]
        _, tp = true_posterior_1d(sys, cfg, yj, n_grid)
        store["true_post"].append(tp)

        store["prior_e"].append((sys.Psi(v_e) + cfg.sigma*np.random.randn(cfg.N)).copy())
        store["prior_w"].append((sys.Psi(v_w) + cfg.sigma*np.random.randn(cfg.N)).copy())

        v_e = enkf_step_1d(v_e, sys, cfg, yj)
        v_w = wwkf_step_1d(v_w, sys, cfg, yj)
        store["post_e"].append(v_e.copy())
        store["post_w"].append(v_w.copy())

        store["rmse_e"].append(abs(v_e.mean() - xt))
        store["rmse_w"].append(abs(v_w.mean() - xt))
        store["spread_e"].append(v_e.std())
        store["spread_w"].append(v_w.std())
        store["cov_trace_e"].append(np.var(v_e))
        store["cov_trace_w"].append(np.var(v_w))
        store["kdel2_e"].append(_kde_l2(v_e, tp))
        store["kdel2_w"].append(_kde_l2(v_w, tp))

    for k in ["rmse_e","rmse_w","spread_e","spread_w",
              "cov_trace_e","cov_trace_w","kdel2_e","kdel2_w"]:
        store[k] = np.array(store[k])

    if verbose:
        _print_summary(store)
    return store


def _print_summary(r: dict):
    print(f"\n  {'Metric':<22} {'EnKF':>10} {'WW-EnKF':>10}  {'Delta%':>8}")
    print(f"  {'-'*54}")
    for name, ke, kw in [
        ("Mean RMSE",     "rmse_e",      "rmse_w"),
        ("Mean KDE L2",   "kdel2_e",     "kdel2_w"),
        ("Mean spread",   "spread_e",    "spread_w"),
        ("Final cov tr.", "cov_trace_e", "cov_trace_w"),
    ]:
        me = np.nanmean(r[ke]);  mw = np.nanmean(r[kw])
        pct = 100*(mw - me) / (me + 1e-12)
        print(f"  {name:<22} {me:>10.4f} {mw:>10.4f}  "
              f"{'down' if pct<0 else 'up '} {abs(pct):>6.1f}%")
    print()


# ===================================================================
#  STAGED EXPERIMENTS  (no defaults — all parameters from CFG)
# ===================================================================

def stage1_sanity_check(cfg: FilterConfig) -> dict:
    """Gaussian prior, linear h.  WW must match EnKF exactly at any tau."""
    print("\n" + "-"*62)
    print("STAGE 1 — Sanity check: Gaussian prior, linear h")
    print("Expected: WW-EnKF approx EnKF  (theoretically identical at any tau)")
    print("-"*62)
    return run_experiment(SYSTEMS[STAGE_SYSTEMS["stage1"]], cfg)


def stage2_nonlinear_h_gauss_prior(cfg: FilterConfig) -> dict:
    """Gaussian prior, nonlinear h.  Per-particle Jacobian is the key difference."""
    print("\n" + "-"*62)
    print("STAGE 2 — Gaussian prior, nonlinear h")
    print("Expected: WW better KDE L2; similar RMSE")
    print("-"*62)
    return run_experiment(SYSTEMS[STAGE_SYSTEMS["stage2"]], cfg)


def stage3_full_regime(cfg: FilterConfig) -> dict:
    """Quartic prior + nonlinear h.  Full WW theory regime."""
    print("\n" + "-"*62)
    print("STAGE 3 — Quartic prior, nonlinear h  (full WW regime)")
    print("Expected: WW better in KDE L2; better-calibrated spread")
    print("-"*62)
    return run_experiment(SYSTEMS[STAGE_SYSTEMS["stage3"]], cfg)


def stage4_stress_test(cfg: FilterConfig) -> dict:
    """Quartic prior + saturating h=tanh(3x).  Find WW breakdown."""
    print("\n" + "-"*62)
    print("STAGE 4 — Stress test: quartic prior, h=tanh(3x)")
    print("Expected: largest EnKF linearisation error")
    print("-"*62)
    return run_experiment(SYSTEMS[STAGE_SYSTEMS["stage4"]], cfg)


def tau_sweep(cfg: FilterConfig, taus: list = None) -> list:
    """
    Run the sweep system at each tau in TAU_SWEEP_TAUS,
    keeping all other parameters from cfg unchanged.
    """
    taus = taus or TAU_SWEEP_TAUS
    sys  = SYSTEMS[STAGE_SYSTEMS["sweep"]]
    print(f"\n{'-'*62}")
    print(f"TAU SWEEP — {sys.name}")
    print(f"N={cfg.N}  T={cfg.T}  gamma={cfg.gamma}  sigma={cfg.sigma}  "
          f"obs_gap={cfg.steps_between_obs}")
    print(f"{'-'*62}")

    results = []
    for tau in taus:
        tau_cfg = FilterConfig(
            N=cfg.N, T=cfg.T, tau=tau,
            sigma=cfg.sigma, gamma=cfg.gamma,
            steps_between_obs=cfg.steps_between_obs,
            seed=cfg.seed,
        )
        r = run_experiment(sys, tau_cfg, verbose=False)
        results.append(r)
        me = np.nanmean(r["kdel2_e"]);  mw = np.nanmean(r["kdel2_w"])
        print(f"  tau={tau:.3f}  KDE L2  EnKF={me:.4f}  WW={mw:.4f}  "
              f"EnKF/WW={me/(mw+1e-9):.2f}")

    return results


# ===================================================================
#  VISUALISATION
# ===================================================================

BG  = "#0d0d1a"
C_E = "#e05c5c";  C_W = "#4ec9b0";  C_TP = "#f0c040"
C_PR= "#666688";  C_OB= "#ffaa00";  C_TR = "#cc88ff"


def _ax_style(ax, title, col="white", xlim=None, ylim=None):
    ax.set_facecolor("#111122")
    for sp in ax.spines.values(): sp.set_color("#2a2a4a")
    ax.tick_params(colors="#9999bb", labelsize=8)
    ax.set_title(title, color=col, fontsize=9.5, fontweight="bold", pad=4)
    if xlim: ax.set_xlim(*xlim)
    if ylim: ax.set_ylim(*ylim)


def _kde_eval(pts, xg):
    std = np.std(pts)
    if std < 1e-8: return np.zeros_like(xg)
    bw = max(std * len(pts)**(-0.2), 0.03)
    return gaussian_kde(pts, bw_method=bw/std)(xg)


def plot_snapshot(r: dict, t: int, save_path: Optional[str] = None):
    sys = r["system"];  cfg = r["config"]
    xg  = r["xgrid"];   lo, hi = sys.domain
    ts  = np.arange(1, cfg.T + 1)
    tp  = r["true_post"][t]

    fig = plt.figure(figsize=(15, 8), facecolor=BG)
    fig.patch.set_facecolor(BG)
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.32,
                            left=0.07, right=0.97, top=0.88, bottom=0.09)
    axes_top = [fig.add_subplot(gs[0, i]) for i in range(3)]
    axes_bot = [fig.add_subplot(gs[1, i]) for i in range(3)]

    fig.suptitle(
        f"{sys.name}\n"
        f"tau={cfg.tau}  gamma={cfg.gamma}  sigma={cfg.sigma}  "
        f"N={cfg.N}  obs_gap={cfg.steps_between_obs}  t={t+1}/{cfg.T}",
        color="white", fontsize=10, fontweight="bold", y=0.975
    )

    xt = r["x_true"][t];  yj = r["Y"][t]

    for ax, pts, col, title in [
        (axes_top[0], r["prior_e"][t], C_PR, "Prior  (both filters)"),
        (axes_top[1], r["post_e"][t],  C_E,  "EnKF posterior"),
        (axes_top[2], r["post_w"][t],  C_W,  "WW-EnKF posterior"),
    ]:
        _ax_style(ax, title, col, xlim=(lo, hi))
        ax.set_xlabel("x", color="#9999bb", fontsize=8)
        ax.set_ylabel("density", color="#9999bb", fontsize=8)
        ax.fill_between(xg, tp, alpha=0.20, color=C_TP)
        ax.plot(xg, tp,               color=C_TP, lw=1.8, ls="--", label="true p*")
        ax.plot(xg, _kde_eval(pts,xg),color=col,  lw=2.2,           label="KDE")
        ax.axvline(xt, color=C_TR, lw=1.6, ls=":", label="true x*")
        ax.axvline(yj, color=C_OB, lw=1.4, ls="--", alpha=0.7, label="obs y")
        ax.legend(fontsize=6.5, framealpha=0.3, labelcolor="white",
                  facecolor=BG, edgecolor="#333355", loc="upper right")

    for ax, ke, kw, title, ylabel in [
        (axes_bot[0], "rmse_e",   "rmse_w",   "RMSE", "RMSE"),
        (axes_bot[1], "spread_e", "spread_w", "Ensemble spread", "std"),
        (axes_bot[2], "kdel2_e",  "kdel2_w",  "KDE L2 error", "L2"),
    ]:
        de = r[ke];  dw = r[kw]
        _ax_style(ax, title)
        ax.set_xlabel("step t", color="#9999bb", fontsize=8)
        ax.set_ylabel(ylabel,   color="#9999bb", fontsize=8)
        ax.set_xlim(1, cfg.T)
        ax.set_ylim(0, max(np.nanmax(de), np.nanmax(dw)) * 1.25)
        sl = slice(0, t+1)
        ax.plot(ts[sl], de[sl], color=C_E, lw=2,
                label=f"EnKF mu={np.nanmean(de[sl]):.3f}")
        ax.plot(ts[sl], dw[sl], color=C_W, lw=2,
                label=f"WW   mu={np.nanmean(dw[sl]):.3f}")
        ax.axvline(t+1, color="white", lw=0.8, alpha=0.4)
        ax.legend(fontsize=7, framealpha=0.3, labelcolor="white",
                  facecolor=BG, edgecolor="#333355")

    plt.savefig(save_path or f"outsputs/v2/snapshot_t{t+1}.png",
                dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close()


def plot_full_metrics(r: dict, save_path: Optional[str] = None):
    sys = r["system"];  cfg = r["config"]
    ts  = np.arange(1, cfg.T + 1)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4), facecolor=BG)
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        f"{sys.name}   tau={cfg.tau}  gamma={cfg.gamma}  N={cfg.N}  T={cfg.T}",
        color="white", fontsize=10, fontweight="bold"
    )

    for ax, ke, kw, title, ylabel in [
        (axes[0], "rmse_e",      "rmse_w",      "RMSE",       "RMSE"),
        (axes[1], "spread_e",    "spread_w",    "Spread",     "std"),
        (axes[2], "kdel2_e",     "kdel2_w",     "KDE L2",     "L2"),
        (axes[3], "cov_trace_e", "cov_trace_w", "Cov trace",  "var"),
    ]:
        de = r[ke];  dw = r[kw]
        _ax_style(ax, title)
        ax.set_xlabel("step t", color="#9999bb")
        ax.set_ylabel(ylabel,   color="#9999bb")
        ax.set_ylim(0, max(np.nanmax(de), np.nanmax(dw)) * 1.25)
        ax.plot(ts, de, color=C_E, lw=2, label=f"EnKF  mu={np.nanmean(de):.3f}")
        ax.plot(ts, dw, color=C_W, lw=2, label=f"WW    mu={np.nanmean(dw):.3f}")
        ax.legend(fontsize=8, framealpha=0.3, labelcolor="white",
                  facecolor=BG, edgecolor="#333355")

    plt.tight_layout()
    plt.savefig(save_path or "outsputs/v2/full_metrics.png",
                dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close()


def plot_tau_sweep(all_res: list, save_path: Optional[str] = None):
    taus    = [r["config"].tau for r in all_res]
    kdel2_e = [np.nanmean(r["kdel2_e"]) for r in all_res]
    kdel2_w = [np.nanmean(r["kdel2_w"]) for r in all_res]

    fig, ax = plt.subplots(figsize=(7, 5), facecolor=BG)
    fig.patch.set_facecolor(BG)
    _ax_style(ax, "Mean KDE L2 vs tau")
    ax.set_xlabel("tau",    color="#9999bb")
    ax.set_ylabel("KDE L2", color="#9999bb")
    ax.loglog(taus, kdel2_e, "o-", color=C_E, lw=2, ms=7, label="EnKF")
    ax.loglog(taus, kdel2_w, "o-", color=C_W, lw=2, ms=7, label="WW-EnKF")
    ref = np.array(taus) * (kdel2_w[0] / taus[0])
    ax.loglog(taus, ref, "--", color="white", alpha=0.35, lw=1.4, label="O(tau)")
    ax.legend(fontsize=9, framealpha=0.3, labelcolor="white",
              facecolor=BG, edgecolor="#333355")
    plt.tight_layout()
    plt.savefig(save_path or "outsputs/v2/tau_sweep.png",
                dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close()


# ===================================================================
#  MAIN  — reads CFG and TAU_SWEEP_TAUS only
# ===================================================================

if __name__ == "__main__":
    import os
    os.makedirs("outsputs/v1/", exist_ok=True)

    # Initialise 2D systems here so THETA is already defined
    SYSTEMS_2D.update(_make_systems_2d(THETA))

    # ── 1D stages ─────────────────────────────────────────────────────────────
    r1 = stage1_sanity_check(CFG)
    plot_full_metrics(r1, "outsputs/v1/stage1_metrics.png")
    plot_snapshot(r1, t=CFG.T-1, save_path="outsputs/v2/stage1_snapshot.png")

    r2 = stage2_nonlinear_h_gauss_prior(CFG)
    plot_full_metrics(r2, "outsputs/v1/stage2_metrics.png")
    plot_snapshot(r2, t=CFG.T-1, save_path="outsputs/v1/stage2_snapshot.png")

    r3 = stage3_full_regime(CFG)
    plot_full_metrics(r3, "outsputs/v1/stage3_metrics.png")
    plot_snapshot(r3, t=CFG.T-1, save_path="outsputs/v1/stage3_snapshot.png")

    r4 = stage4_stress_test(CFG)
    plot_full_metrics(r4, "outsputs/v1/stage4_metrics.png")
    plot_snapshot(r4, t=CFG.T-1, save_path="outsputs/v1/stage4_snapshot.png")

    sweep_res = tau_sweep(CFG, taus=TAU_SWEEP_TAUS)
    plot_tau_sweep(sweep_res, "outsputs/v1/tau_sweep.png")

    # ── 2D stages ─────────────────────────────────────────────────────────────
    r2d_s = stage_2d_sanity(CFG)
    plot_2d_metrics(r2d_s,  "outsputs/v1/2d_sanity_metrics.png")
    plot_2d_snapshot(r2d_s, t=CFG.T-1, save_path="outsputs/v1/2d_sanity_snapshot.png")

    r2d_f = stage_2d_full(CFG)
    plot_2d_metrics(r2d_f,  "outsputs/v1/2d_full_metrics.png")
    plot_2d_snapshot(r2d_f, t=CFG.T-1, save_path="outsputs/v1/2d_full_snapshot.png")

    print("\nAll experiments complete. outsputs in outsputs/v1/")