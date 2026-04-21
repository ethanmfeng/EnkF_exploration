"""
utils.py
========
Logging setup, metrics, exact Kalman (1D verification), and all
visualisation helpers.
"""

import logging
import os
import textwrap
from typing import Dict, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from systems import System2D, true_posterior_2d


# ══════════════════════════════════════════════════════════════════════
#  LOGGING
# ══════════════════════════════════════════════════════════════════════

def setup_logger(log_file: str = "outputs/experiment.log",
                 also_stdout: bool = False) -> logging.Logger:
    """
    Configure a module-level logger that writes to a file.

    Parameters
    ----------
    log_file   : path to the log file (created/overwritten on each run)
    also_stdout: if True, also echo output to the terminal
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger("enkf")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()            # reset if called more than once

    fmt = logging.Formatter("%(message)s")

    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    if also_stdout:
        import sys
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

    return logger


def get_logger() -> logging.Logger:
    """Return the shared logger (must call setup_logger first)."""
    return logging.getLogger("enkf")


# ══════════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════════

def energy_score(ensemble: np.ndarray, x_true: np.ndarray) -> float:
    """
    Proper energy score:  ES(F, x*) = E‖X−x*‖ − ½E‖X−X'‖

    Lower is better. Penalises both bias (first term) and ensemble
    overconfidence/overdispersion (second term). A perfectly calibrated
    ensemble achieves ES = 0 in the limit N→∞.

    The pairwise term is computed via a random subsample of size ≤120
    to keep cost O(N) rather than O(N²).
    """
    t1  = float(np.linalg.norm(ensemble - x_true, axis=1).mean())
    N   = len(ensemble)
    idx = np.random.choice(N, min(N, 120), replace=False)
    t2  = float(np.linalg.norm(
        ensemble[idx[:, None]] - ensemble[None, idx], axis=-1).mean())
    return t1 - 0.5*t2


# ══════════════════════════════════════════════════════════════════════
#  EXACT KALMAN FILTER  (1D verification oracle)
# ══════════════════════════════════════════════════════════════════════

def exact_kalman_1d(y_obs:  np.ndarray,
                    sigma:  float,
                    gamma:  float,
                    x0:     float = 0.,
                    C0:     float = 1.,
                    A:      float = 1.,
                    H:      float = 1.) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scalar linear Kalman filter (no external libraries).

    Predict:  m̂ = A m,       Ĉ = A²C + σ²
    Update:   K = Ĉ H / (H²Ĉ + γ²)
              m ← m̂ + K(y − H m̂)
              C ← (1 − KH) Ĉ

    Returns (means, stds) — posterior mean and std at each step.
    """
    T = len(y_obs)
    ms = np.zeros(T);  ss = np.zeros(T)
    m, C = x0, C0
    for t in range(T):
        mp = A*m;  Cp = A**2*C + sigma**2
        K  = Cp*H / (H**2*Cp + gamma**2)
        m  = mp + K*(y_obs[t] - H*mp)
        C  = (1 - K*H)*Cp
        ms[t] = m;  ss[t] = np.sqrt(max(C, 0.))
    return ms, ss


# ══════════════════════════════════════════════════════════════════════
#  PLOT STYLING
# ══════════════════════════════════════════════════════════════════════

C_E = "C0"   # EnKF  — blue
C_W = "C1"   # WW    — orange
C_P = "C2"   # PC-WW — green


def _ax_style(ax: plt.Axes, title: str = "") -> None:
    if title:
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=3)


# ══════════════════════════════════════════════════════════════════════
#  1D VERIFICATION PLOT
# ══════════════════════════════════════════════════════════════════════

def plot_1d_verification(r: dict, N: int,
                         save: str = "outputs/1d_verification.png") -> None:
    T  = len(r["x_true"]);  ts = np.arange(1, T+1)
    fig, axes = plt.subplots(1, 3, figsize=(8, 8))
    fig.suptitle("1D Verification (τ=1, A=H=1, Gaussian prior, h=x)",
                 fontsize=10, fontweight="bold")

    # Panel (a)+(b): mean deviations — WW≡EnKF, PC≈WW for linear h
    ax = axes[0]
    _ax_style(ax, f"(a) WW≡EnKF  max|Δ|={r['max_dev_a']:.1e}\n"
                  f"(b) PC-WW≈WW  max|Δ|={r['max_dev_b']:.1e}  [extra MC noise]")
    ax.axhline(0, c="grey", lw=0.8, ls="--")
    ax.text(T*0.5, r["max_dev_a"]*1.3, f"WW−EnKF max={r['max_dev_a']:.1e}",
            fontsize=7, color=C_W)
    ax.text(T*0.5, r["max_dev_b"]*1.3, f"PC−WW  max={r['max_dev_b']:.1e}",
            fontsize=7, color=C_P)
    ax.set_ylim(-0.01, max(r["max_dev_a"], r["max_dev_b"])*3)
    ax.set_xlabel("step")
    ax.set_ylabel("|Δ mean|")

    # Panel (c): EnKF vs Kalman
    ax = axes[1]
    _ax_style(ax, f"(c) EnKF ≈ exact Kalman  [O(1/√N)={1/N**.5:.3f}]\n"
                  f"    max|Δ mean|={r['kalman_dev']:.4f}")
    ax.fill_between(ts, r["kf_means"]-2*r["kf_stds"],
                    r["kf_means"]+2*r["kf_stds"],
                    alpha=0.18, color="C2", label="Kalman ±2σ")
    ax.plot(ts, r["x_true"],     "k", lw=0.9, alpha=0.5, label="true x*")
    ax.plot(ts, r["enkf_means"], C_E, lw=2,              label=f"EnKF (N={N})")
    ax.plot(ts, r["kf_means"],   "C2", lw=2, ls="--",    label="exact Kalman")
    ax.set_xlabel("step");  ax.legend(fontsize=7)

    # Panel (d): Kalman bands + observations
    ax = axes[2]
    _ax_style(ax, "(d) Kalman ±2σ + filterpy sanity")
    ax.fill_between(ts, r["kf_means"]-2*r["kf_stds"],
                    r["kf_means"]+2*r["kf_stds"],
                    alpha=0.22, color="C2", label="±2σ")
    ax.plot(ts, r["x_true"],   "k",  lw=0.9, alpha=0.5, label="true")
    ax.plot(ts, r["kf_means"], "C2", lw=2,               label="Kalman")
    ax.plot(ts, r["fp_means"], "C3", lw=1.2, ls=":",    label="filterpy")
    ax.plot(ts, r["y_obs"],    ".", c="C4", ms=2, alpha=0.4, label="obs")
    ax.set_xlabel("step");  ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(save, dpi=130, bbox_inches="tight")
    plt.close()


# ══════════════════════════════════════════════════════════════════════
#  2D SUMMARY GRID
# ══════════════════════════════════════════════════════════════════════

def plot_2d_summary(all_results: Dict[str, dict],
                    save: str = "outputs/2d_summary.png") -> None:
    """
    One row per system, four columns:
      RMSE trace | Spread tr(C) | Energy score | Final posterior snapshot
    """
    snames = list(all_results.keys());  nr = len(snames)
    fig = plt.figure(figsize=(16, 3.0*nr))
    fig.suptitle("2D: EnKF (blue) vs WW-EnKF (orange) vs PC-WW-EnKF (green)",
                 fontsize=11, fontweight="bold", y=1.001)
    gs = gridspec.GridSpec(nr, 4, figure=fig, hspace=0.55, wspace=0.32,
                           left=0.05, right=0.98, top=0.98, bottom=0.03)

    for row, sname in enumerate(snames):
        r   = all_results[sname]
        sys = r["system"];  cfg = r["config"]
        T   = cfg.T;  ts = np.arange(1, T+1)
        sl  = slice(T//5, None)
        short = textwrap.shorten(sys.name, 45)

        for col, (ke, kw, kp, col_title) in enumerate([
            ("rmse_e",   "rmse_w",   "rmse_p",   "RMSE ‖m̂−x*‖"),
            ("spread_e", "spread_w", "spread_p",  "Spread tr(Ĉ)"),
            ("es_e",     "es_w",     "es_p",      "Energy Score ↓"),
        ]):
            ax = fig.add_subplot(gs[row, col])
            if row == 0: _ax_style(ax, col_title)
            if col == 0: ax.set_ylabel(textwrap.shorten(short, 28), fontsize=7)
            me = r[ke][sl].mean(); mw = r[kw][sl].mean(); mp = r[kp][sl].mean()
            ax.plot(ts, r[ke], C_E, lw=1.5, label=f"EK {me:.3f}")
            ax.plot(ts, r[kw], C_W, lw=1.5, label=f"WW {mw:.3f}")
            ax.plot(ts, r[kp], C_P, lw=1.5, label=f"PC {mp:.3f}")
            ax.set_ylim(0, None);  ax.legend(fontsize=5.5, loc="upper right")

        # Posterior snapshot
        ax = fig.add_subplot(gs[row, 3])
        if row == 0: _ax_style(ax, "Final posterior  ★=truth")
        lo, hi = sys.domain;  ax.set_xlim(lo, hi);  ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        if sys.U is not None:
            try:
                XX, YY, P = true_posterior_2d(sys, r["y_obs"][-1], n_grid=50)
                ax.contourf(XX, YY, P, levels=10, cmap="inferno", alpha=0.50)
            except Exception:
                pass
        for plist, col, mk in [(r["post_e"], C_E, "o"),
                                (r["post_w"], C_W, "+"),
                                (r["post_p"], C_P, "x")]:
            pe = plist[-1]
            ax.scatter(pe[:,0], pe[:,1], s=4, alpha=0.4, c=col, marker=mk)
        ax.scatter(*r["x_true"][-1], s=100, c="red", marker="*", zorder=5)

    plt.savefig(save, dpi=110, bbox_inches="tight")
    plt.close()


# ══════════════════════════════════════════════════════════════════════
#  COMPARISON BAR CHART
# ══════════════════════════════════════════════════════════════════════

def plot_comparison_bar(all_2d: Dict[str, dict], pc_inner: int,
                        save: str = "outputs/2d_comparison_bar.png") -> None:
    """Δ% RMSE and Δ% Energy Score for WW and PC vs EnKF baseline."""
    names = list(all_2d.keys())
    d_rmse_w=[]; d_rmse_p=[]; d_es_w=[]; d_es_p=[]
    for sn in names:
        r = all_2d[sn];  sl = slice(r["config"].T//5, None)
        me = r["rmse_e"][sl].mean(); mw = r["rmse_w"][sl].mean(); mp = r["rmse_p"][sl].mean()
        ee = r["es_e"][sl].mean();   ew = r["es_w"][sl].mean();   ep = r["es_p"][sl].mean()
        d_rmse_w.append(100*(mw-me)/(me+1e-9))
        d_rmse_p.append(100*(mp-me)/(me+1e-9))
        d_es_w.append(100*(ew-ee)/(abs(ee)+1e-9))
        d_es_p.append(100*(ep-ee)/(abs(ee)+1e-9))

    short = [textwrap.shorten(all_2d[n]["system"].name, 28) for n in names]
    x = np.arange(len(names));  w = 0.35;  CAP = 80.

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"Δ% vs EnKF baseline  (negative = better than EnKF)\n"
        f"WW=orange, PC=green  |  PC inner steps = {pc_inner}",
        fontsize=11, fontweight="bold")

    for ax, (dw, dp, title) in zip(axes, [
        (d_rmse_w, d_rmse_p, "Δ% RMSE"),
        (d_es_w,   d_es_p,   "Δ% Energy Score"),
    ]):
        _ax_style(ax, title)
        cw = [max(min(v,CAP),-CAP) for v in dw]
        cp = [max(min(v,CAP),-CAP) for v in dp]
        ax.bar(x-w/2, cw, w, color=[C_W if v<0 else C_E for v in dw], alpha=.85, label="WW")
        ax.bar(x+w/2, cp, w, color=[C_P if v<0 else "salmon" for v in dp], alpha=.85, label="PC")
        ax.axhline(0, lw=0.8);  ax.axhspan(-5, 5, alpha=.06)
        ax.set_ylim(-CAP*1.1, CAP*1.55);  ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("Δ%");  ax.legend(fontsize=9);  ax.grid(axis="y", lw=.4)
        for xi, (vw, vp) in enumerate(zip(dw, dp)):
            if abs(vw) > CAP:
                ax.text(xi-w/2, CAP*1.05, f"{vw:+.0f}%", ha="center", fontsize=6, rotation=90)
            if abs(vp) > CAP:
                ax.text(xi+w/2, CAP*1.05, f"{vp:+.0f}%", ha="center", fontsize=6, rotation=90)

    plt.tight_layout()
    plt.savefig(save, dpi=130, bbox_inches="tight")
    plt.close()


# ══════════════════════════════════════════════════════════════════════
#  LORENZ PLOT
# ══════════════════════════════════════════════════════════════════════

def plot_lorenz_results(r: dict, save: str) -> None:
    """Three-panel metric trace: RMSE, spread, energy score."""
    sys_lor = r["system"];  T = r["T"];  ts = np.arange(1, T+1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle(sys_lor.name, fontsize=9.5, fontweight="bold")

    for ax, (ke, kw, kp, title, ylabel) in zip(axes, [
        ("rmse_e",   "rmse_w",   "rmse_p",   "RMSE ‖m̂−x*‖",    "RMSE"),
        ("spread_e", "spread_w", "spread_p",  "Spread tr(Ĉ)",    "tr(Ĉ)"),
        ("es_e",     "es_w",     "es_p",      "Energy Score ↓",  "ES"),
    ]):
        sl = slice(T//5, T)
        me, mw, mp = r[ke][sl].mean(), r[kw][sl].mean(), r[kp][sl].mean()
        _ax_style(ax, title)
        ax.set_xlabel("assimilation step");  ax.set_ylabel(ylabel)
        ax.axvspan(0, T//5, alpha=.08, color="grey", label="spin-up")
        ax.plot(ts, r[ke], C_E, lw=2, label=f"EnKF {me:.3f}")
        ax.plot(ts, r[kw], C_W, lw=2, label=f"WW   {mw:.3f}")
        ax.plot(ts, r[kp], C_P, lw=2, label=f"PC   {mp:.3f}")
        ax.set_ylim(0, None);  ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save, dpi=130, bbox_inches="tight")
    plt.close()
