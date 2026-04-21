#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 11:29:35 2026

@author: ethanfeng

Animation: Standard EnKF vs Weighted-Wasserstein EnKF (eq. 3.3 from notes)

Setting
-------
  Potential  : U(x) = (x^2 - 1)^2 / 4   (double-well, non-log-concave globally)
  Prior      : pi_p  prop exp(-U(x))         (bimodal, modes at ±1)
  Dynamics   : Psi(x) = x  (identity, so we isolate the Bayes-update step)
  Observation: h(x) = x,  noise std = Gamma

Standard EnKF update
  K      = C_vh / (C_hh + Gamma^2)
  v_p1   = v_hat + K * (yj - y_hat)

WW-EnKF update  (notes eq. 3.3, tau=1, H=1)
  For each particle x_i, local covariance  Cp_i = 1 / max(U''(x_i), eps)
  K_i    = Cp_i / (Cp_i + Gamma^2)
  x_i'   = x_i + K_i * (yj - (x_i + eta_i))     eta_i ~ N(0, Gamma^2)

Key insight: in non-convex regions (|x| < 1/sqrt(3)), U'' < 0, so the
standard EnKF (which uses the *global* covariance) is poorly calibrated.
WW-EnKF adapts the gain locally but clips negative curvatures.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.stats import gaussian_kde

# ── reproducibility ───────────────────────────────────────────────────────────
np.random.seed(0)

# ── hyperparameters ───────────────────────────────────────────────────────────
N      = 300          # ensemble size
T      = 25           # number of assimilation steps
GAMMA  = 0.6          # observation noise std
EPS    = 0.05         # Hessian regularisation for WW-EnKF
SIGMA  = 0.05         # small dynamics noise std (near-identity dynamics)

# ── double-well potential ─────────────────────────────────────────────────────
def U(x):       return (x**2 - 1)**2 / 4
def dU(x):      return x * (x**2 - 1)
def d2U(x):     return 3*x**2 - 1          # U''(x) — negative near x=0

def true_density(x):
    """Unnormalised exp(-U(x)), normalised for plotting."""
    p = np.exp(-U(x))
    return p / (p.sum() * (x[1] - x[0]))

# ── sample from the double-well prior via MCMC (Langevin) ────────────────────
def sample_double_well(n, steps=5000, dt=0.02):
    x = np.random.randn(n)
    for _ in range(steps):
        x = x - dt * dU(x) + np.sqrt(2*dt) * np.random.randn(n)
    return x

# ── generate ground truth + synthetic observations ────────────────────────────
# True state slowly drifts; starts near one mode
x_grid  = np.linspace(-3, 3, 1000)
density = true_density(x_grid)

# True latent states: slow diffusion on the double-well landscape
x_true = np.zeros(T)
x_true[0] = 1.0
for t in range(1, T):
    # one step of over-damped Langevin — stays on the landscape
    x_true[t] = x_true[t-1] - 0.05*dU(x_true[t-1]) + 0.08*np.random.randn()

Y = x_true + GAMMA * np.random.randn(T)    # noisy observations

# ── initialise both ensembles from the double-well prior ─────────────────────
v_enkf = sample_double_well(N)
v_wwkf = v_enkf.copy()

# ── one-step update functions ──────────────────────────────────────────────────

def enkf_step(v, yj):
    """Standard EnKF with identity h(x)=x."""
    xi    = np.random.normal(0, SIGMA, N)
    eta   = np.random.normal(0, GAMMA, N)
    v_hat = v + xi
    y_hat = v_hat + eta

    m_hat = np.mean(v_hat)
    h_hat = np.mean(v_hat)       # h=identity so h(v_hat)=v_hat

    dv    = v_hat - m_hat
    dh    = v_hat - h_hat        
    C_vh  = (dv @ dh) / N
    C_hh  = (dh @ dh) / N
    C_yy  = C_hh + GAMMA**2

    K     = C_vh / C_yy
    return v_hat + K * (yj - y_hat)


def wwkf_step(v, yj):
    """
    WW-EnKF: per-particle Kalman gain using local Hessian (eq. 3.3).
    Cp_i = 1 / max(U''(v_i), eps)  — clips non-convex curvature.
    """
    xi    = np.random.normal(0, SIGMA, N)
    eta   = np.random.normal(0, GAMMA, N)
    v_hat = v + xi
    y_hat = v_hat + eta

    # local covariance per particle
    hess      = d2U(v_hat)                           # U''  shape (N,)
    hess_clip = np.maximum(hess, EPS)                # regularise
    Cp_i      = 1.0 / hess_clip                      # local cov

    # per-particle Kalman gain  K_i = Cp_i / (Cp_i + Gamma^2)
    K_i   = Cp_i / (Cp_i + GAMMA**2)
    return v_hat + K_i * (yj - y_hat)


# ── pre-compute all steps so animation is smooth ─────────────────────────────
states_enkf  = [v_enkf.copy()]
states_wwkf  = [v_wwkf.copy()]
prior_enkf   = []
prior_wwkf   = []

v_e = v_enkf.copy()
v_w = v_wwkf.copy()

for t in range(T):
    yj = Y[t]
    # prior (after dynamics, before update)
    xi_e = np.random.normal(0, SIGMA, N)
    xi_w = np.random.normal(0, SIGMA, N)
    vp_e = v_e + xi_e
    vp_w = v_w + xi_w
    prior_enkf.append(vp_e.copy())
    prior_wwkf.append(vp_w.copy())

    v_e = enkf_step(v_e, yj)
    v_w = wwkf_step(v_w, yj)
    states_enkf.append(v_e.copy())
    states_wwkf.append(v_w.copy())

# ── colour palette ────────────────────────────────────────────────────────────
C_TRUE   = "#2c7bb6"    # blue  — true density
C_PRIOR  = "#d7191c"    # red   — prior ensemble
C_POST   = "#1a9641"    # green — posterior ensemble
C_OBS    = "#ff7f00"    # orange — observation
C_TRUTH  = "#7b2d8b"    # purple — true state

# ── figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 9), facecolor="#0f0f1a")
fig.patch.set_facecolor("#0f0f1a")

gs_outer = gridspec.GridSpec(2, 1, figure=fig,
                             height_ratios=[0.08, 1], hspace=0.04)
gs_top   = gs_outer[0]
gs_main  = gridspec.GridSpecFromSubplotSpec(
               2, 2, subplot_spec=gs_outer[1],
               hspace=0.38, wspace=0.30)

ax_title = fig.add_subplot(gs_top)
ax_title.set_axis_off()
title_txt = ax_title.text(
    0.5, 0.5,
    "Standard EnKF  vs  WW-EnKF   |   Double-well prior  $U(x)=(x^2-1)^2/4$",
    ha="center", va="center", fontsize=13, fontweight="bold",
    color="white", transform=ax_title.transAxes)

# top-left: EnKF  prior
ax_ep = fig.add_subplot(gs_main[0, 0])
# top-right: WW-EnKF prior
ax_wp = fig.add_subplot(gs_main[0, 1])
# bottom-left: EnKF posterior
ax_eo = fig.add_subplot(gs_main[1, 0])
# bottom-right: WW-EnKF posterior
ax_wo = fig.add_subplot(gs_main[1, 1])

axes = [ax_ep, ax_wp, ax_eo, ax_wo]

def _style(ax, title, ylabel="Density"):
    ax.set_facecolor("#13131f")
    for sp in ax.spines.values():
        sp.set_color("#333355")
    ax.tick_params(colors="#aaaacc", labelsize=8)
    ax.set_xlabel("$x$", color="#aaaacc", fontsize=9)
    ax.set_ylabel(ylabel, color="#aaaacc", fontsize=9)
    ax.set_title(title, color="white", fontsize=10, pad=6)
    ax.set_xlim(-3, 3)
    ax.set_ylim(0, 2.2)

_style(ax_ep, "EnKF — prior $\\hat{v}$")
_style(ax_wp, "WW-EnKF — prior $\\hat{v}$")
_style(ax_eo, "EnKF — posterior $v^{j+1}$")
_style(ax_wo, "WW-EnKF — posterior $v^{j+1}$")

# static: true density on every panel
for ax in axes:
    ax.fill_between(x_grid, density, alpha=0.18, color=C_TRUE)
    ax.plot(x_grid, density, color=C_TRUE, lw=1.4, label="$e^{-U}$ (true density)")

# Hessian shading — highlight non-convex region (U''<0)
ncv_mask = d2U(x_grid) < 0
for ax in axes:
    ax.axvspan(x_grid[ncv_mask][0], x_grid[ncv_mask][-1],
               alpha=0.07, color="#ff4444", label="non-convex $U''<0$")

# dynamic elements
def make_kde_line(ax, color, lw=2.0, alpha=0.9, label=""):
    line, = ax.plot([], [], color=color, lw=lw, alpha=alpha, label=label)
    return line

kde_ep, = ax_ep.plot([], [], color=C_PRIOR, lw=2, label="prior KDE")
kde_wp, = ax_wp.plot([], [], color=C_PRIOR, lw=2, label="prior KDE")
kde_eo, = ax_eo.plot([], [], color=C_POST,  lw=2, label="posterior KDE")
kde_wo, = ax_wo.plot([], [], color=C_POST,  lw=2, label="posterior KDE")

# scatter strips at bottom of each plot
scat_ep = ax_ep.scatter([], [], c=C_PRIOR, alpha=0.25, s=6, zorder=3)
scat_wp = ax_wp.scatter([], [], c=C_PRIOR, alpha=0.25, s=6, zorder=3)
scat_eo = ax_eo.scatter([], [], c=C_POST,  alpha=0.25, s=6, zorder=3)
scat_wo = ax_wo.scatter([], [], c=C_POST,  alpha=0.25, s=6, zorder=3)

# observation lines
obs_lines = []
for ax in axes:
    l = ax.axvline(np.nan, color=C_OBS, lw=1.8, ls="--", alpha=0.9, label="observation $y_j$")
    obs_lines.append(l)

# true state lines
truth_lines = []
for ax in axes:
    l = ax.axvline(np.nan, color=C_TRUTH, lw=1.8, ls=":", alpha=0.9, label="true $x^*$")
    truth_lines.append(l)

# step counter text
step_txt = fig.text(0.5, 0.02, "", ha="center", va="bottom",
                    color="#aaaacc", fontsize=10)

# legends (only draw once per panel)
for ax in [ax_ep, ax_wp, ax_eo, ax_wo]:
    leg = ax.legend(loc="upper right", fontsize=6.5, framealpha=0.25,
                    labelcolor="white", facecolor="#1a1a2e", edgecolor="#333355")

def _safe_kde(pts, x_eval):
    """KDE that gracefully handles collapsed ensembles."""
    std = np.std(pts)
    if std < 1e-6:
        return np.zeros_like(x_eval)
    bw = max(std * N**(-0.2), 0.05)
    kde = gaussian_kde(pts, bw_method=bw / std)
    return kde(x_eval)

def _scatter_y(n):
    return np.full(n, 0.05)

def update(frame):
    t = frame % T
    yj   = Y[t]
    xt   = x_true[t]

    # prior ensembles (after dynamics, before update)
    pe = prior_enkf[t]
    pw = prior_wwkf[t]
    # posterior ensembles
    oe = states_enkf[t + 1]
    ow = states_wwkf[t + 1]

    # KDEs
    kde_ep.set_data(x_grid, _safe_kde(pe, x_grid))
    kde_wp.set_data(x_grid, _safe_kde(pw, x_grid))
    kde_eo.set_data(x_grid, _safe_kde(oe, x_grid))
    kde_wo.set_data(x_grid, _safe_kde(ow, x_grid))

    # scatter strips
    scat_ep.set_offsets(np.c_[pe, _scatter_y(N)])
    scat_wp.set_offsets(np.c_[pw, _scatter_y(N)])
    scat_eo.set_offsets(np.c_[oe, _scatter_y(N)])
    scat_wo.set_offsets(np.c_[ow, _scatter_y(N)])

    # observation & truth verticals
    for l in obs_lines:    l.set_xdata([yj, yj])
    for l in truth_lines:  l.set_xdata([xt, xt])

    step_txt.set_text(f"Assimilation step  t = {t+1} / {T}"
                      f"     |     obs $y_j$ = {yj:.3f}"
                      f"     true $x^*$ = {xt:.3f}")
    return [kde_ep, kde_wp, kde_eo, kde_wo,
            scat_ep, scat_wp, scat_eo, scat_wo,
            *obs_lines, *truth_lines, step_txt]

ani = FuncAnimation(fig, update, frames=T, interval=600, blit=True)

out = "figures/enkf_vs_wwkf.gif"
ani.save(out, writer=PillowWriter(fps=1.5), dpi=110)
print(f"Saved → {out}")
plt.close()