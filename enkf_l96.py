"""
enkf_lorenz96.py
================
Standard EnKF and Localised (Gaspari-Cohn) EnKF on the Lorenz '96 model.

Data generation follows the AD-EnKF paper (Chen, Sanz-Alonso et al.) exactly:
  - torch Module for L96 dynamics (matching Lorenz96_dict_param with true_coeff)
  - torchdiffeq odeint with rk4, step_size=0.05 warmup / 0.01 data
  - Full observation (H = I), Gaussian noise σ_obs = 1

Filter:
  - Standard EnKF        M = C_hat  (global empirical covariance)
  - Localised EnKF       M = L ∘ C_hat  (Gaspari-Cohn Schur product)

Kalman gain uses explicit matrix inversion:
    K = C @ H.T @ inv(H @ C @ H.T + Gamma)

Analysis step is deterministic (no perturbed observations):
    x_i  ←  x_i  +  K @ (y - H @ x_i)
"""

import numpy as np
import torch
from torchdiffeq import odeint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings("ignore")


# =============================================================================
# 1.  LORENZ '96 DYNAMICS  (torch Module — matches AD-EnKF paper)
# =============================================================================

class Lorenz96(torch.nn.Module):
    """
    Standard Lorenz '96 ODE:
        dx_k/dt = (x_{k+1} - x_{k-2}) * x_{k-1}  -  x_k  +  F

    Implemented as a torch.nn.Module so it can be passed directly to
    torchdiffeq.odeint, matching the interface of Lorenz96_dict_param
    from the AD-EnKF paper (true_coeff = [8,0,0,-1,0,...,-1,...,1,...]).

    Periodic boundary conditions handled by torch.roll.
    Works for both (x_dim,) and batched (..., x_dim) inputs.
    """
    def __init__(self, F: float = 8.0):
        super().__init__()
        self.F = F

    def forward(self, t, x):
        return (torch.roll(x, -1, dims=-1) - torch.roll(x, 2, dims=-1)) \
               * torch.roll(x, 1, dims=-1) \
               - x + self.F


# =============================================================================
# 2.  DATA GENERATION  (replicates generate_data.generate from AD-EnKF paper)
# =============================================================================

def generate_data(seed: int = 40,
                  x_dim: int = 40,
                  n_obs: int = 300,
                  t_obs_step: float = 0.05,
                  sigma_obs: float = 1.0,
                  warmup_time: float = 120.0,
                  warmup_step: float = 0.05,
                  ode_step: float = 0.01,
                  device: torch.device = torch.device("cpu")):
    """
    Generate reference trajectory and noisy observations from Lorenz '96.

    Follows the AD-EnKF demo (l96_EnKF_demo.py) step-by-step:

      1. Draw x0_warmup ~ N(0, 50 I)                 (paper line: x0_warmup ~ MVN)
      2. Integrate [0, warmup_time] with step=0.05   (paper line: t_warmup=[0,120])
         → x0 on the L96 attractor
      3. For each observation time t_obs[j]:
           integrate from t_cur to t_obs[j] with step=0.01   (rk4)
           y[j] = H @ x[j]  +  N(0, sigma_obs^2 * I)         (full obs, H=I)

    Args:
        seed:       random seed (paper uses 40)
        x_dim:      state dimension (paper uses 40)
        n_obs:      number of observation times (paper uses 300)
        t_obs_step: spacing between observations (paper uses 0.05)
        sigma_obs:  observation noise std (paper uses 1.0)
        warmup_time: integration time for spin-up (paper uses 120.0)
        warmup_step: RK4 step size during warmup (paper uses 0.05)
        ode_step:    RK4 step size during data generation (paper uses 0.01)
        device:      torch device

    Returns:
        x_truth: np.ndarray (n_obs, x_dim)  reference states
        y_obs:   np.ndarray (n_obs, x_dim)  noisy observations
        H:       np.ndarray (x_dim, x_dim)  observation matrix (identity here)
        Gamma:   np.ndarray (x_dim, x_dim)  obs noise covariance
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    ode_func = Lorenz96(F=8.0).to(device)
    t_obs = t_obs_step * torch.arange(1, n_obs + 1, device=device)

    # ── Step 1 & 2: warmup to attractor ─────────────────────────────────────
    x0_warmup = torch.distributions.MultivariateNormal(
        torch.zeros(x_dim, device=device),
        covariance_matrix=50. * torch.eye(x_dim, device=device)
    ).sample()

    t_warmup = torch.tensor([0., warmup_time], device=device)
    with torch.no_grad():
        x0 = odeint(
            ode_func, x0_warmup, t_warmup,
            method='rk4', options=dict(step_size=warmup_step)
        )[1]  # shape (x_dim,)

    # ── Step 3: integrate step-by-step and collect observations ─────────────
    x_truth_list, y_obs_list = [], []
    x      = x0.clone()
    t_cur  = 0.

    with torch.no_grad():
        for j in range(n_obs):
            t_span = torch.tensor([t_cur, t_obs[j].item()], device=device)
            _, x   = odeint(
                ode_func, x, t_span,
                method='rk4', options=dict(step_size=ode_step)
            )
            t_cur = t_obs[j].item()

            x_truth_list.append(x.clone())
            y_obs_list.append(x + sigma_obs * torch.randn(x_dim, device=device))

    x_truth = torch.stack(x_truth_list).cpu().numpy()   # (n_obs, x_dim)
    y_obs   = torch.stack(y_obs_list).cpu().numpy()     # (n_obs, x_dim)

    # Observation operator and noise covariance (full obs, H = I)
    H     = np.eye(x_dim)
    Gamma = sigma_obs**2 * np.eye(x_dim)

    return x_truth, y_obs, H, Gamma


# =============================================================================
# 3.  GASPARI-COHN LOCALISATION
# =============================================================================

def gaspari_cohn(z):
    """
    Compactly supported correlation taper (Gaspari & Cohn 1999).
    z = |distance| / radius.  Returns values in [0, 1].
    """
    z   = np.abs(z)
    out = np.zeros_like(z)

    m1 = z <= 1
    s  = z[m1]
    out[m1] = 1 - (5/3)*s**2 + (5/8)*s**3 + s**4/2 - s**5/4

    m2 = (z > 1) & (z <= 2)
    s  = z[m2]
    out[m2] = 4 - 5*s + (5/3)*s**2 + (5/8)*s**3 - s**4/2 + s**5/12 - 2/(3*s)

    return out


def gc_localisation_matrix(d: int, radius: float) -> np.ndarray:
    """
    d×d Gaspari-Cohn tapering matrix for a periodic 1-D grid.

        L[i,j] = GC( min(|i-j|, d-|i-j|) / radius )

    The Schur (element-wise) product  P = L ∘ C  suppresses spurious
    long-range correlations from finite ensemble sampling.

    Args:
        d:      state dimension
        radius: localisation radius in grid-point units

    Returns:
        L: (d, d) symmetric positive-definite matrix, entries in [0, 1]
    """
    idx  = np.arange(d)
    dist = np.minimum(
        np.abs(idx[:, None] - idx[None, :]),
        d - np.abs(idx[:, None] - idx[None, :])
    ).astype(float)
    return gaspari_cohn(dist / radius)


# =============================================================================
# 4.  KALMAN GAIN AND ANALYSIS STEPS
# =============================================================================

def kalman_gain(C: np.ndarray, H: np.ndarray, Gamma: np.ndarray) -> np.ndarray:
    """
    Kalman gain via explicit matrix inversion:

        K  =  C Hᵀ (H C Hᵀ + Γ)⁻¹

    Args:
        C:     (d, d) forecast covariance (or localised variant)
        H:     (p, d) observation operator
        Gamma: (p, p) observation noise covariance

    Returns:
        K: (d, p) Kalman gain
    """
    S = H @ C @ H.T + Gamma          # (p, p)  innovation covariance
    return C @ H.T @ np.linalg.inv(S)


def multiplicative_inflation(X: np.ndarray, rho: float) -> np.ndarray:
    """
    Inflate ensemble spread around the mean by factor (1 + rho):
        X_i  ←  x̄  +  (1 + rho) * (X_i - x̄)

    Counteracts covariance underestimation from repeated Kalman updates.
    """
    mean = X.mean(axis=1, keepdims=True)
    return mean + (1. + rho) * (X - mean)


def enkf_analysis(X: np.ndarray, y: np.ndarray,
                  H: np.ndarray, Gamma: np.ndarray) -> np.ndarray:
    """
    Standard EnKF analysis step  (M = C_hat).

    Deterministic update — no perturbed observations:
        K   =  C_hat Hᵀ (H C_hat Hᵀ + Γ)⁻¹
        X_i  ←  X_i  +  K (y - H X_i)

    Using M = C^p in the W_{2,M} variational problem recovers the
    mean-field EnKF (notes eq. 2.11 / SURF proposal eq. 6).

    Args:
        X:     (d, N) forecast ensemble
        y:     (p,)   observation vector
        H:     (p, d) observation operator
        Gamma: (p, p) observation noise covariance

    Returns:
        X_analysis: (d, N) updated ensemble
    """
    d, N = X.shape
    C    = np.cov(X) + 1e-6 * np.eye(d)   # empirical covariance, ridge for safety
    K    = kalman_gain(C, H, Gamma)        # (d, p)
    # Perturbed observations: η ~ N(0, Γ) per particle (notes eq. 2.11)
    eta  = np.random.multivariate_normal(np.zeros(H.shape[0]), Gamma, size=N).T  # (p, N)
    return X + K @ (y[:, None] - H @ X + eta)


def localised_enkf_analysis(X: np.ndarray, y: np.ndarray,
                             H: np.ndarray, Gamma: np.ndarray,
                             L: np.ndarray) -> np.ndarray:
    """
    Localised EnKF analysis step  (M = L ∘ C_hat).

    Replaces the raw empirical covariance with its Schur-localised version:
        P_hat  =  L ∘ C_hat
        K      =  P_hat Hᵀ (H P_hat Hᵀ + Γ)⁻¹
        X_i    ←  X_i  +  K (y - H X_i)

    GC localisation is a tractable spatial proxy for the ideal Hessian
    weight [∇²U^p(xᵢ)]⁻¹ from eq. 3.3 of notes_for_Ethan, motivated by
    the Brascamp-Lieb bound:  [E ∇²U^p]⁻¹ ≤ C^p.

    Args:
        X:     (d, N) forecast ensemble
        y:     (p,)   observation vector
        H:     (p, d) observation operator
        Gamma: (p, p) observation noise covariance
        L:     (d, d) Gaspari-Cohn localisation matrix

    Returns:
        X_analysis: (d, N) updated ensemble
    """
    d, N = X.shape
    P    = L * np.cov(X) + 1e-6 * np.eye(d)  # Schur product + ridge
    K    = kalman_gain(P, H, Gamma)            # (d, p)
    # Perturbed observations: η ~ N(0, Γ) per particle (notes eq. 2.11)
    eta  = np.random.multivariate_normal(np.zeros(H.shape[0]), Gamma, size=N).T  # (p, N)
    return X + K @ (y[:, None] - H @ X + eta)


# =============================================================================
# 5.  FILTER RUNNER
# =============================================================================

def run_filter(x_truth: np.ndarray,
               y_obs:   np.ndarray,
               H:       np.ndarray,
               Gamma:   np.ndarray,
               ensemble_seed: int,
               mode:     str   = 'enkf',
               L:        np.ndarray = None,
               N:        int   = 50,
               inflation: float = 0.10) -> tuple:
    """
    Full assimilation cycle (forecast  →  inflate  →  analyse) for T steps.

    Forecast uses the *numpy* RK4 integrator (dt = t_obs_step = 0.05)
    to match the observation spacing from the paper.

    Args:
        x_truth:       (T, d)  reference trajectory (from generate_data)
        y_obs:         (T, d)  observations
        H, Gamma:      observation operator and noise covariance
        ensemble_seed: seed for ensemble initialisation
        mode:          'enkf' | 'loc'
        L:             GC matrix (required if mode='loc')
        N:             ensemble size
        inflation:     multiplicative inflation coefficient ρ

    Returns:
        rmse:   (T,) RMSE of ensemble mean vs truth
        spread: (T,) RMS ensemble spread
    """
    T, d = x_truth.shape
    np.random.seed(ensemble_seed)

    # Initialise ensemble: N(0, 50 I) around the first true state
    # (matches init_C_param = AddGaussian(x_dim, 50*I) in the demo)
    X = x_truth[0, :, None] + np.random.multivariate_normal(
        np.zeros(d), 50. * np.eye(d), size=N
    ).T  # (d, N)

    rmse   = np.full(T, np.nan)
    spread = np.full(T, np.nan)

    for t in range(T):
        # ── FORECAST: advance each particle one obs-step with numpy RK4 ──
        X = _rk4_ensemble(X, dt=0.05)

        # ── INFLATION ────────────────────────────────────────────────────
        X = multiplicative_inflation(X, inflation)

        # ── ANALYSIS ─────────────────────────────────────────────────────
        y = y_obs[t]
        if np.isfinite(X).all() and np.max(np.abs(X)) < 1e5:
            if mode == 'enkf':
                X = enkf_analysis(X, y, H, Gamma)
            else:
                X = localised_enkf_analysis(X, y, H, Gamma, L)

        # ── DIAGNOSTICS ──────────────────────────────────────────────────
        if np.isfinite(X).all():
            err       = X.mean(axis=1) - x_truth[t]
            rmse[t]   = np.sqrt((err**2).mean())
            spread[t] = np.sqrt(np.var(X, axis=1).mean())

    return rmse, spread


def _rk4_ensemble(X: np.ndarray, dt: float = 0.05, F: float = 8.0) -> np.ndarray:
    """RK4 step for the full (d, N) ensemble using numpy L96 RHS."""
    def rhs(V):
        return (np.roll(V, -1, 0) - np.roll(V, 2, 0)) * np.roll(V, 1, 0) - V + F
    k1 = rhs(X)
    k2 = rhs(X + 0.5*dt*k1)
    k3 = rhs(X + 0.5*dt*k2)
    k4 = rhs(X +     dt*k3)
    return X + (dt/6.) * (k1 + 2*k2 + 2*k3 + k4)


# =============================================================================
# 6.  MAIN EXPERIMENT
# =============================================================================

def main():
    DEVICE   = torch.device("cpu")
    SEED     = 40          # matches the AD-EnKF paper demo
    X_DIM    = 40
    N_OBS    = 300         # matches paper (n_obs = 300)
    N        = 50          # ensemble size (matches paper N_ensem = 50)
    GC_R     = 5.0         # localisation radius (matches paper localization_radius=5)
    SPINUP   = N_OBS // 5  # burn-in (matches paper burn_in = n_obs // 5)
    RHO_ENKF = 0.10
    RHO_LOC  = 0.05

    print("=" * 60)
    print("  Lorenz '96  –  AD-EnKF paper data generation")
    print(f"  x_dim={X_DIM}, N={N}, n_obs={N_OBS}, GC_r={GC_R}")
    print("=" * 60)

    # ── Generate data exactly as in l96_EnKF_demo.py ────────────────────────
    print("Generating data (warmup + torchdiffeq rk4) …")
    x_truth, y_obs, H, Gamma = generate_data(
        seed=SEED, x_dim=X_DIM, n_obs=N_OBS, device=DEVICE
    )
    print(f"  x_truth shape: {x_truth.shape}")
    print(f"  y_obs   shape: {y_obs.shape}")

    # ── Build GC matrix ─────────────────────────────────────────────────────
    L = gc_localisation_matrix(X_DIM, GC_R)

    # ── Run filters ─────────────────────────────────────────────────────────
    print("Running Standard EnKF …")
    rmse_e, spr_e = run_filter(
        x_truth, y_obs, H, Gamma,
        ensemble_seed=SEED + 1,
        mode='enkf', N=N, inflation=RHO_ENKF
    )

    print("Running Localised EnKF …")
    rmse_l, spr_l = run_filter(
        x_truth, y_obs, H, Gamma,
        ensemble_seed=SEED + 1,
        mode='loc', L=L, N=N, inflation=RHO_LOC
    )

    # ── Print summary (matches paper's burn_in reporting) ───────────────────
    rmse_e_mean = np.nanmean(rmse_e[SPINUP:])
    rmse_l_mean = np.nanmean(rmse_l[SPINUP:])
    print()
    print(f"Filter accuracy (RMSE after burn-in={SPINUP}):")
    print(f"  Standard EnKF    {rmse_e_mean:.4f}")
    print(f"  Localised EnKF   {rmse_l_mean:.4f}")
    print(f"  Improvement:     {100*(rmse_e_mean - rmse_l_mean)/rmse_e_mean:.1f}%")

    # ── Localisation radius sweep ────────────────────────────────────────────
    radii = [2, 4, 5, 6, 8, 12]
    print("\nLocalisation radius sweep …")
    sweep = {}
    for r in radii:
        Lr    = gc_localisation_matrix(X_DIM, r)
        rm, _ = run_filter(x_truth, y_obs, H, Gamma, ensemble_seed=SEED+1,
                           mode='loc', L=Lr, N=N, inflation=RHO_LOC)
        sweep[r] = np.nanmean(rm[SPINUP:])
        print(f"  r={r:2d}   RMSE = {sweep[r]:.4f}")

    # ── Figure ───────────────────────────────────────────────────────────────
    def smooth(arr, w=20):
        out = np.full_like(arr, np.nan)
        for i in range(w - 1, len(arr)):
            c = arr[i - w + 1: i + 1]
            if np.isfinite(c).any():
                out[i] = np.nanmean(c)
        return out

    CE = '#E15759'
    CL = '#4E79A7'

    fig = plt.figure(figsize=(15, 11))
    gs  = GridSpec(3, 2, figure=fig, hspace=0.48, wspace=0.35)

    # A — RMSE time series
    ax = fig.add_subplot(gs[0, :])
    ax.plot(rmse_e, alpha=0.18, color=CE, lw=0.7)
    ax.plot(smooth(rmse_e), color=CE, lw=2.4,
            label=f'Standard EnKF  (ρ={RHO_ENKF})')
    ax.plot(rmse_l, alpha=0.18, color=CL, lw=0.7)
    ax.plot(smooth(rmse_l), color=CL, lw=2.4,
            label=f'Localised EnKF, r={GC_R:.0f}  (ρ={RHO_LOC})')
    ax.axvline(SPINUP, ls='--', color='k', lw=1, alpha=0.5,
               label=f'burn-in end (step {SPINUP})')
    ax.set(xlabel='Assimilation step', ylabel='RMSE',
           title=r"Lorenz '96 – Filter RMSE"
                 f"\n(AD-EnKF data: seed={SEED}, $N$={N}, $d$={X_DIM}, "
                 r"$\sigma_\mathrm{obs}=1$, full obs, deterministic analysis)")
    ax.legend(fontsize=11); ax.grid(alpha=0.3); ax.set_ylim(bottom=0)

    # B — Spread vs RMSE
    ax = fig.add_subplot(gs[1, :])
    for r_arr, s_arr, col, lbl in [
        (rmse_e, spr_e, CE, 'EnKF'),
        (rmse_l, spr_l, CL, f'Loc-EnKF r={GC_R:.0f}')
    ]:
        ax.plot(smooth(s_arr), color=col, lw=2.4, ls='-',
                label=f'{lbl} spread')
        ax.plot(smooth(r_arr), color=col, lw=2.4, ls='--',
                label=f'{lbl} RMSE', alpha=0.75)
    ax.axvline(SPINUP, ls='--', color='k', lw=1, alpha=0.5)
    ax.set(xlabel='Assimilation step', ylabel='Value',
           title='Ensemble spread (solid) vs RMSE (dashed)'
                 '  —  match indicates a well-calibrated filter')
    ax.legend(fontsize=10, ncol=2); ax.grid(alpha=0.3)

    # C — Radius sweep
    ax = fig.add_subplot(gs[2, 0])
    ax.plot(radii, [sweep[r] for r in radii],
            'o-', color=CL, lw=2, ms=9, label='Loc-EnKF')
    base = rmse_e_mean
    ax.axhline(base, ls='--', color=CE, lw=2, label='Standard EnKF')
    ax.fill_between([1, 13], [0, 0], [base, base], alpha=0.07, color=CE)
    best_r = min(sweep, key=sweep.get)
    ax.annotate(f'  best r={best_r}',
                xy=(best_r, sweep[best_r]),
                xytext=(best_r + 1.5, sweep[best_r] + 0.01),
                arrowprops=dict(arrowstyle='->', color='k'), fontsize=10)
    ax.set(xlabel='Localisation radius  r  (grid points)',
           ylabel='Mean RMSE (after burn-in)',
           title='RMSE vs Gaspari-Cohn localisation radius',
           xlim=(1, 13))
    ax.legend(fontsize=11); ax.grid(alpha=0.3)

    # D — RMSE histogram comparison
    ax = fig.add_subplot(gs[2, 1])
    vp = ax.violinplot(
        [rmse_e[SPINUP:][np.isfinite(rmse_e[SPINUP:])],
         rmse_l[SPINUP:][np.isfinite(rmse_l[SPINUP:])]],
        positions=[0, 1], showmedians=True, showextrema=True
    )
    vp['bodies'][0].set_facecolor(CE); vp['bodies'][0].set_alpha(0.75)
    vp['bodies'][1].set_facecolor(CL); vp['bodies'][1].set_alpha(0.75)
    vp['cmedians'].set_color('black'); vp['cmedians'].set_linewidth(2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Standard EnKF', f'Localised EnKF\n(r={GC_R:.0f})'],
                       fontsize=11)
    ax.set(ylabel='RMSE distribution (after burn-in)',
           title=f'RMSE distribution  (N={N}, d={X_DIM})')
    ax.grid(axis='y', alpha=0.3)

    fig.text(
        0.5, 0.005,
        r"Kalman gain: $K = C H^\top (H C H^\top + \Gamma)^{-1}$   "
        r"Perturbed update: $x_i \leftarrow x_i + K(y - Hx_i + \eta_i)$,  $\eta_i \sim \mathcal{N}(0,\Gamma)$"
        r"   (notes eq. 2.11)",
        ha='center', fontsize=10,
        bbox=dict(boxstyle='round,pad=0.4', fc='#EFF5FB', ec='#4E79A7', alpha=0.92)
    )

    out = 'enkf_lorenz96_results.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\nFigure saved → {out}")


if __name__ == '__main__':
    main()