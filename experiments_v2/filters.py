"""
filters.py
==========
All filter analysis and forecast steps.

THREE FILTERS
─────────────
EnKF        Standard Ensemble Kalman Filter (global cross-covariance gain).
WW-EnKF     Wasserstein-Weighted EnKF (per-particle Jacobian, 1 gradient step).
PC-WW-EnKF  Predictor-Corrector WW-EnKF (n_inner iterated gradient steps).

FILTER EQUATIONS  (all at τ=1)
─────────────────────────────────────────────────────────────────
EnKF
    Ĉ_xh = (1/(N-1)) Σᵢ (x̂ᵢ−x̄)(h(x̂ᵢ)−h̄)ᵀ       [d×m] cross-covariance
    Ĉ_hh = (1/(N-1)) Σᵢ (h(x̂ᵢ)−h̄)(h(x̂ᵢ)−h̄)ᵀ    [m×m]
    K     = Ĉ_xh (Ĉ_hh + Γ)⁻¹                      [d×m] global gain
    xᵢ   ← x̂ᵢ + K(y† − h(x̂ᵢ) − ηᵢ),  ηᵢ ~ N(0,Γ)

WW-EnKF
    Ĉ = Cov({x̂ᵢ}) + εI                             [d×d] ensemble covariance
    Jᵢ = ∇h(x̂ᵢ)                                     [m×d] per-particle Jacobian
    Sᵢ = Jᵢ Ĉ Jᵢᵀ + Γ                               [m×m]
    Kᵢ = Ĉ Jᵢᵀ Sᵢ⁻¹                                 [d×m] per-particle gain
    xᵢ ← x̂ᵢ + Kᵢ(y† − h(x̂ᵢ) − ηᵢ)

PC-WW-EnKF  (n_inner sub-steps, step size α = 1/n_inner)
    Draw ỹᵢ = y† − ηᵢ, ηᵢ ~ N(0,Γ)  once; fix throughout.
    For k = 0, ..., n_inner−1:
        Ĉ^(k) = Cov({xᵢ^(k)})
        Kᵢ^(k) = α Ĉ^(k) Jᵢ^(k)ᵀ (α Jᵢ^(k) Ĉ^(k) Jᵢ^(k)ᵀ + Γ)⁻¹
        xᵢ^(k+1) = xᵢ^(k) + Kᵢ^(k)(ỹᵢ − h(xᵢ^(k)))

RELATIONSHIP BETWEEN FILTERS
─────────────────────────────
  Linear h → K = Kᵢ for all i → WW ≡ EnKF.
  PC with n_inner=1, α=1 → identical to WW-EnKF.
  PC, n_inner→∞ → continuous Wasserstein gradient flow → exact Bayes posterior
    (under log-concavity of h(·) + prior; Lemma 2.1 of notes).
"""

import numpy as np
from typing import Callable
from systems import System2D, SystemLorenz, rk4_step


# ══════════════════════════════════════════════════════════════════════
#  ANALYSIS STEPS
# ══════════════════════════════════════════════════════════════════════

def enkf_analysis(v_hat:  np.ndarray,
                  h_fn:   Callable,
                  Gamma:  np.ndarray,
                  y_obs:  np.ndarray,
                  rng:    np.random.Generator) -> np.ndarray:
    """
    Standard EnKF analysis step (τ=1).

    The global cross-covariance Ĉ_xh encodes the ensemble-average
    relationship between state deviations and observation deviations.
    For nonlinear h this is an implicit linearisation averaged over
    the full ensemble — exact for linear h + Gaussian forecast.

    Complexity: O(N·(d·m + m³))
    """
    N, d = v_hat.shape
    m    = len(y_obs)
    eta  = rng.multivariate_normal(np.zeros(m), Gamma, N)  # (N,m)
    hv   = h_fn(v_hat)                                     # (N,m)

    x_bar = v_hat.mean(0);  h_bar = hv.mean(0)
    dv    = v_hat - x_bar;  dh    = hv - h_bar

    C_xh = dv.T @ dh / (N - 1)                            # (d,m)
    C_hh = dh.T @ dh / (N - 1)                            # (m,m)
    K    = C_xh @ np.linalg.solve(C_hh + Gamma, np.eye(m))  # (d,m)

    return v_hat + (K @ (y_obs - hv - eta).T).T


def wwkf_analysis(v_hat:    np.ndarray,
                  h_fn:     Callable,
                  jac_h_fn: Callable,
                  Gamma:    np.ndarray,
                  y_obs:    np.ndarray,
                  rng:      np.random.Generator) -> np.ndarray:
    """
    WW-EnKF analysis step (τ=1, n_inner=1).

    Uses the ensemble covariance Ĉ as proxy for [∇²Û]⁻¹ (Brascamp-Lieb,
    notes eq. 3.1). The per-particle Jacobian Jᵢ = ∇h(x̂ᵢ) means the
    gain Kᵢ varies across the ensemble whenever h is nonlinear.

    Scientific distinction from EnKF: EnKF computes C_xh once from ensemble
    statistics (average over all particles); WW evaluates ∇h exactly at each
    particle's current position, giving locally accurate update directions.

    Complexity: O(N·(d·m·d + m³)) — N solves of m×m linear systems.
    """
    N, d = v_hat.shape
    m    = len(y_obs)
    eta  = rng.multivariate_normal(np.zeros(m), Gamma, N)   # (N,m)
    hv   = h_fn(v_hat)                                      # (N,m)
    Ĉ    = np.cov(v_hat.T) + 1e-8*np.eye(d)               # (d,d)
    innov = y_obs - hv - eta                                # (N,m)

    out = np.empty_like(v_hat)
    for i in range(N):
        Ji    = jac_h_fn(v_hat[i])                          # (m,d)
        Si    = Ji @ Ĉ @ Ji.T + Gamma                       # (m,m)
        Ki    = Ĉ @ Ji.T @ np.linalg.solve(Si, np.eye(m))  # (d,m)
        out[i] = v_hat[i] + Ki @ innov[i]
    return out


def pc_ww_analysis(v_hat:    np.ndarray,
                   h_fn:     Callable,
                   jac_h_fn: Callable,
                   Gamma:    np.ndarray,
                   y_obs:    np.ndarray,
                   rng:      np.random.Generator,
                   n_inner:  int = 5) -> np.ndarray:
    """
    Predictor-Corrector WW-EnKF (τ=1).

    Iterates n_inner preconditioned gradient descent sub-steps on the
    per-particle cost  F_i(x) = ½‖h(x) − ỹᵢ‖²_Γ,  where ỹᵢ = y† − ηᵢ.

    Each sub-step:
        1. Recompute ensemble metric  Ĉ^(k) = Cov({xᵢ^(k)})
        2. Recompute local Jacobian   Jᵢ^(k) = ∇h(xᵢ^(k))
        3. Form step-size-scaled gain Kᵢ^(k) = α Ĉ^(k) Jᵢ^(k)ᵀ Sᵢ^(k)⁻¹
                                      Sᵢ^(k) = α Jᵢ Ĉ Jᵢᵀ + Γ
        4. Update  xᵢ^(k+1) = xᵢ^(k) + Kᵢ^(k)(ỹᵢ − h(xᵢ^(k)))

    The Woodbury form of Kᵢ^(k) is exact for linear h at any α,
    and reduces to the standard WW gain when n_inner=1.

    Why PC compensates for WW underestimation (Appendix A, notes):
      Single-step WW: transport map is O(τ) in continuous-time sense.
      For large h-nonlinearity, residual (ỹᵢ − h(xᵢ^(1))) is non-zero.
      Each subsequent sub-step reduces this residual, approaching
      argmin_x F_i(x) = approximate Bayes posterior mode per particle.

    Complexity: n_inner × O(N·m³)  (scales linearly in n_inner).
    """
    N, d   = v_hat.shape
    m      = len(y_obs)
    alpha  = 1.0 / n_inner

    # Perturbed observation targets — drawn once, fixed throughout
    eta   = rng.multivariate_normal(np.zeros(m), Gamma, N)  # (N,m)
    y_tgt = y_obs[None, :] - eta                            # (N,m)

    v = v_hat.copy()
    for _ in range(n_inner):
        Ĉ  = np.cov(v.T) + 1e-8*np.eye(d)                 # (d,d) recomputed
        hv = h_fn(v)                                        # (N,m)
        out = np.empty_like(v)
        for i in range(N):
            Ji    = jac_h_fn(v[i])                          # (m,d)
            Si    = alpha * Ji @ Ĉ @ Ji.T + Gamma           # (m,m)
            Ki    = alpha * Ĉ @ Ji.T @ np.linalg.solve(Si, np.eye(m))
            out[i] = v[i] + Ki @ (y_tgt[i] - hv[i])
        v = out
    return v


# ══════════════════════════════════════════════════════════════════════
#  FORECAST STEPS
# ══════════════════════════════════════════════════════════════════════

def forecast_2d(v:   np.ndarray,
                sys: System2D,
                rng: np.random.Generator) -> np.ndarray:
    """
    2D forecast: integrate dynamics then add process noise once.
        x̂ᵢ = Φ(xᵢ) + ξᵢ,   ξᵢ ~ N(0, Σ)

    When sys.f_ode is set, Φ is computed by running sys.obs_skip RK4 steps
    of size sys.dt_int (observation interval = obs_skip × dt_int).
    Otherwise falls back to one application of sys.dynamics (discrete map).
    Process noise is added once after all sub-steps in both cases.
    """
    xi = rng.multivariate_normal(np.zeros(2), sys.Sigma, len(v))
    if sys.f_ode is not None:
        out = np.empty_like(v)
        for i in range(len(v)):
            x = v[i].copy()
            for _ in range(sys.obs_skip):
                x = rk4_step(sys.f_ode, x, sys.dt_int)
            out[i] = x
        return out + xi
    return sys.dynamics(v) + xi


def forecast_lorenz(v:       np.ndarray,
                    sys_lor: SystemLorenz,
                    rng:     np.random.Generator) -> np.ndarray:
    """
    Lorenz forecast: integrate each particle for obs_skip RK4 steps,
    then add additive process noise.
        x̂ᵢ = Φ_{dt×skip}(xᵢ) + ξᵢ,   ξᵢ ~ N(0, Σ)
    RK4 integration is exact to O(dt⁴); obs_skip controls the
    observation interval (larger → more nonlinear growth → harder filtering).
    """
    N, d = v.shape
    out  = np.empty_like(v)
    for i in range(N):
        xi = v[i].copy()
        for _ in range(sys_lor.obs_skip):
            xi = rk4_step(sys_lor.f, xi, sys_lor.dt)
        out[i] = xi
    if np.any(sys_lor.Sigma > 0):
        out += rng.multivariate_normal(np.zeros(d), sys_lor.Sigma, N)
    return out
