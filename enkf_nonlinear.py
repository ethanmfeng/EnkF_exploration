#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 12:13:08 2026

@author: ethanfeng
"""

"""
EnKF  vs  WW-EnKF  —  nonlinear observations, globally log-concave prior
=========================================================================

Setting (chosen to maximise visible differences)
-------------------------------------------------
  Potential  : U(x) = x^4/4 + x^2/2    =>  U''(x) = 3x^2+1 > 0  (always log-concave)
  Prior      : pi_p ∝ exp(-U(x))        (non-Gaussian: leptokurtic, single mode at 0)
  Dynamics   : identity + small noise   (isolates the Bayes-update comparison)
  Observation: h(x) = arctan(2x)        (nonlinear, saturates for |x| > 1)
               h'(x) = 2/(1+4x^2)      (varies from ~2 near 0 to ~0 for large |x|)

Standard EnKF update  (empirical, one global gain K)
  K    = C_vh / (C_hh + Gamma^2)
  C_vh = (1/N) sum_i (v_i - mean_v)(h(v_i) - mean_h)
  C_hh = (1/N) sum_i (h(v_i) - mean_h)^2

WW-EnKF update  (notes eq. 3.3,  tau=1,  scalar case)
  Per particle x_i:
    Cp_i  = 1 / U''(x_i)  =  1 / (3 x_i^2 + 1)      [local prior covariance]
    dh_i  = h'(x_i)       =  2 / (1 + 4 x_i^2)       [local obs Jacobian]
    K_i   = Cp_i * dh_i / (dh_i^2 * Cp_i + Gamma^2)  [per-particle gain]
    x_i' = x_i + K_i * (y* - (h(x_i) + eta_i))

True posterior (grid-based reference for accuracy metrics)
  p(x|y) ∝ exp(-U(x)) * exp(-(h(x)-y)^2 / (2 Gamma^2))

Accuracy metrics plotted over time
  1. RMSE of ensemble mean vs true latent state
  2. KDE error: L2 distance between ensemble KDE and true posterior grid
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.stats import gaussian_kde

np.random.seed(7)

# ── problem parameters ────────────────────────────────────────────────────────
N      = 400      # ensemble size
T      = 30       # assimilation steps
GAMMA  = 0.4      # observation noise std
SIGMA  = 0.05     # dynamics noise std
TAU    = 1.0      # time-step (scaling factor in eq. 3.3)

x_grid = np.linspace(-3.5, 3.5, 800)
dx     = x_grid[1] - x_grid[0]

# ── potential and observation ─────────────────────────────────────────────────
def U(x):       return x**4 / 4 + x**2 / 2          # log-concave globally
def d2U(x):     return 3*x**2 + 1                    # U'' > 0 always

def h(x):       return np.arctan(2*x)                # nonlinear, saturating
def dh(x):      return 2.0 / (1.0 + 4*x**2)         # h'(x)

# ── unnormalised true density and posterior ───────────────────────────────────
def log_prior(x):
    return -U(x)

def true_posterior_grid(y_obs):
    """Normalised posterior on x_grid: p(x|y) ∝ exp(-U(x)) * N(h(x); y, Gamma^2)."""
    log_p = log_prior(x_grid) - 0.5*((h(x_grid) - y_obs)**2) / GAMMA**2
    log_p -= log_p.max()
    p = np.exp(log_p)
    return p / (p.sum() * dx)

# normalised prior for plotting
log_p0 = log_prior(x_grid); log_p0 -= log_p0.max()
prior_density = np.exp(log_p0); prior_density /= prior_density.sum()*dx

# ── sample from the prior via Langevin MCMC ──────────────────────────────────
def sample_prior(n, steps=8000, dt=0.03):
    x = np.random.randn(n)
    for _ in range(steps):
        grad = x**3 + x                             # dU/dx
        x   = x - dt*grad + np.sqrt(2*dt)*np.random.randn(n)
    return x

# ── generate true latent states + noisy observations ─────────────────────────
x_true    = np.zeros(T)
x_true[0] = 0.6
for t in range(1, T):
    x_true[t] = x_true[t-1] - 0.04*(x_true[t-1]**3 + x_true[t-1]) \
                + 0.1*np.random.randn()
Y = h(x_true) + GAMMA*np.random.randn(T)

# ── one-step update functions ──────────────────────────────────────────────────

def enkf_step(v, yj):
    """Standard EnKF with nonlinear h — uses empirical covariances."""
    xi    = np.random.normal(0, SIGMA, N)
    eta   = np.random.normal(0, GAMMA, N)
    v_hat = v + xi
    y_hat = h(v_hat) + eta

    hv    = h(v_hat)
    m_v   = np.mean(v_hat);  m_h = np.mean(hv)
    dv    = v_hat - m_v;     dhv = hv - m_h
    C_vh  = (dv @ dhv) / N
    C_hh  = (dhv @ dhv) / N
    K     = C_vh / (C_hh + GAMMA**2)          # one global gain
    return v_hat + K*(yj - y_hat)


def wwkf_step(v, yj):
    """
    WW-EnKF  (eq. 3.3 from notes, tau=1, scalar).
    Per-particle gain using local Hessian of U and local Jacobian of h.
    """
    xi    = np.random.normal(0, SIGMA, N)
    eta   = np.random.normal(0, GAMMA, N)
    v_hat = v + xi
    y_hat = h(v_hat) + eta

    Cp_i  = TAU / d2U(v_hat)                   # local prior cov  1/U''
    dh_i  = dh(v_hat)                           # local h'(x_i)
    K_i   = Cp_i * dh_i / (dh_i**2 * Cp_i + GAMMA**2)   # per-particle gain
    return v_hat + K_i*(yj - y_hat)


# ── pre-compute all steps ────────────────────────────────────────────────────
print("Sampling initial ensemble from prior...")
v0 = sample_prior(N)

v_e = v0.copy();  v_w = v0.copy()
prior_e_all  = [];  prior_w_all  = []
post_e_all   = [];  post_w_all   = []
true_post_all = []

rmse_e = [];  rmse_w = []
kdeerr_e = []; kdeerr_w = []

for t in range(T):
    yj  = Y[t]
    tp  = true_posterior_grid(yj)
    true_post_all.append(tp)

    # prior (after dynamics noise, before update)
    xi_e = np.random.normal(0, SIGMA, N)
    xi_w = np.random.normal(0, SIGMA, N)
    pe = v_e + xi_e;  pw = v_w + xi_w
    prior_e_all.append(pe.copy())
    prior_w_all.append(pw.copy())

    v_e = enkf_step(v_e, yj)
    v_w = wwkf_step(v_w, yj)
    post_e_all.append(v_e.copy())
    post_w_all.append(v_w.copy())

    # RMSE of ensemble mean vs true state
    rmse_e.append(abs(np.mean(v_e) - x_true[t]))
    rmse_w.append(abs(np.mean(v_w) - x_true[t]))

    # KDE L2 error vs true posterior
    def _kde_err(pts, ref):
        std = np.std(pts)
        if std < 1e-8: return np.inf
        bw  = max(std * N**(-0.2), 0.04)
        kde = gaussian_kde(pts, bw_method=bw/std)
        q   = kde(x_grid)
        return np.sqrt(np.sum((q - ref)**2) * dx)

    kdeerr_e.append(_kde_err(v_e, tp))
    kdeerr_w.append(_kde_err(v_w, tp))

rmse_e = np.array(rmse_e);  rmse_w = np.array(rmse_w)
kdeerr_e = np.array(kdeerr_e); kdeerr_w = np.array(kdeerr_w)
print(f"Mean abs error  EnKF: {rmse_e.mean():.4f}   WW-EnKF: {rmse_w.mean():.4f}")
print(f"Mean KDE error  EnKF: {kdeerr_e.mean():.4f}   WW-EnKF: {kdeerr_w.mean():.4f}")

# ── colour palette ────────────────────────────────────────────────────────────
BG      = "#0d0d1a"
COL_E   = "#e05c5c"    # standard EnKF — red
COL_W   = "#4ec9b0"    # WW-EnKF       — teal
COL_PRI = "#888899"    # prior
COL_TP  = "#f0c040"    # true posterior — gold
COL_OBS = "#ff9900"    # observation
COL_TRU = "#cc88ff"    # true state

# ── figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(15, 10), facecolor=BG)
fig.patch.set_facecolor(BG)

gs = gridspec.GridSpec(
    3, 2, figure=fig,
    height_ratios=[1, 1, 0.75],
    hspace=0.52, wspace=0.32,
    left=0.07, right=0.97, top=0.91, bottom=0.08
)

ax_ep = fig.add_subplot(gs[0, 0])   # EnKF   prior
ax_eo = fig.add_subplot(gs[1, 0])   # EnKF   posterior
ax_wp = fig.add_subplot(gs[0, 1])   # WW     prior
ax_wo = fig.add_subplot(gs[1, 1])   # WW     posterior
ax_rm = fig.add_subplot(gs[2, 0])   # RMSE   over time
ax_kd = fig.add_subplot(gs[2, 1])   # KDE L2 over time

def _style_density(ax, title, col):
    ax.set_facecolor("#111122")
    for sp in ax.spines.values(): sp.set_color("#2a2a4a")
    ax.tick_params(colors="#9999bb", labelsize=8)
    ax.set_xlabel("$x$", color="#9999bb", fontsize=9)
    ax.set_ylabel("density", color="#9999bb", fontsize=9)
    ax.set_title(title, color=col, fontsize=10.5, fontweight="bold", pad=5)
    ax.set_xlim(-3.5, 3.5);  ax.set_ylim(0, 2.6)

def _style_metric(ax, title, ylabel):
    ax.set_facecolor("#111122")
    for sp in ax.spines.values(): sp.set_color("#2a2a4a")
    ax.tick_params(colors="#9999bb", labelsize=8)
    ax.set_xlabel("step $t$", color="#9999bb", fontsize=9)
    ax.set_ylabel(ylabel, color="#9999bb", fontsize=9)
    ax.set_title(title, color="white", fontsize=10, fontweight="bold", pad=5)
    ax.set_xlim(0, T);  ax.set_ylim(0, None)

_style_density(ax_ep, "Standard EnKF — prior  $\\hat{v}$",         COL_E)
_style_density(ax_eo, "Standard EnKF — posterior  $v^{j+1}$",      COL_E)
_style_density(ax_wp, "WW-EnKF — prior  $\\hat{v}$",               COL_W)
_style_density(ax_wo, "WW-EnKF — posterior  $v^{j+1}$",            COL_W)
_style_metric (ax_rm, "Ensemble mean error  |$\\bar{v} - x^*$|",   "|error|")
_style_metric (ax_kd, "Posterior KDE error  $\\|q_N - p^*\\|_{L^2}$", "$L^2$ dist")

fig.suptitle(
    "Standard EnKF  vs  WW-EnKF   |   "
    "$U(x)=x^4/4+x^2/2$ (log-concave)   "
    "$h(x)=\\arctan(2x)$ (nonlinear)",
    color="white", fontsize=12, fontweight="bold", y=0.965
)

# ── static elements on density panels ────────────────────────────────────────
for ax in [ax_ep, ax_eo, ax_wp, ax_wo]:
    ax.fill_between(x_grid, prior_density, alpha=0.12, color=COL_PRI)
    ax.plot(x_grid, prior_density, color=COL_PRI, lw=1.0, ls=":", alpha=0.6,
            label="prior $e^{-U}$")

# ── dynamic density lines ─────────────────────────────────────────────────────
def _line(ax, col, lw=2.0, ls="-", alpha=1.0, label=""):
    l, = ax.plot([], [], color=col, lw=lw, ls=ls, alpha=alpha, label=label)
    return l

kde_ep = _line(ax_ep, COL_PRI, lw=1.8, label="prior KDE")
kde_wp = _line(ax_wp, COL_PRI, lw=1.8, label="prior KDE")
kde_eo = _line(ax_eo, COL_E,   lw=2.2, label="EnKF posterior KDE")
kde_wo = _line(ax_wo, COL_W,   lw=2.2, label="WW posterior KDE")
tp_eo  = _line(ax_eo, COL_TP,  lw=1.8, ls="--", alpha=0.9, label="true posterior $p^*$")
tp_wo  = _line(ax_wo, COL_TP,  lw=1.8, ls="--", alpha=0.9, label="true posterior $p^*$")

# observation + true-state verticals on density panels
obs_lines = []
tru_lines = []
for ax in [ax_ep, ax_eo, ax_wp, ax_wo]:
    obs_lines.append(ax.axvline(np.nan, color=COL_OBS, lw=1.6, ls="--",
                                alpha=0.85, label="obs $y_j$"))
    tru_lines.append(ax.axvline(np.nan, color=COL_TRU, lw=1.6, ls=":",
                                alpha=0.85, label="true $x^*$"))

# ── metric lines (growing over time) ─────────────────────────────────────────
steps_so_far = np.arange(T)

rm_e_line, = ax_rm.plot([], [], color=COL_E, lw=2.0, label="EnKF")
rm_w_line, = ax_rm.plot([], [], color=COL_W, lw=2.0, label="WW-EnKF")
kd_e_line, = ax_kd.plot([], [], color=COL_E, lw=2.0, label="EnKF")
kd_w_line, = ax_kd.plot([], [], color=COL_W, lw=2.0, label="WW-EnKF")

# cumulative mean annotation texts
ann_rm = ax_rm.text(0.97, 0.88, "", transform=ax_rm.transAxes,
                    ha="right", va="top", fontsize=8, color="white",
                    bbox=dict(facecolor="#1a1a33", edgecolor="#333366", alpha=0.8))
ann_kd = ax_kd.text(0.97, 0.88, "", transform=ax_kd.transAxes,
                    ha="right", va="top", fontsize=8, color="white",
                    bbox=dict(facecolor="#1a1a33", edgecolor="#333366", alpha=0.8))

# set metric y-limits from pre-computed data
ax_rm.set_ylim(0, max(rmse_e.max(), rmse_w.max())*1.25)
ax_kd.set_ylim(0, max(kdeerr_e.max(), kdeerr_w.max())*1.25)

# legends
for ax in [ax_ep, ax_eo, ax_wp, ax_wo]:
    ax.legend(loc="upper right", fontsize=7, framealpha=0.3,
              labelcolor="white", facecolor="#1a1a2e", edgecolor="#2a2a4a")
for ax in [ax_rm, ax_kd]:
    ax.legend(loc="upper left", fontsize=8, framealpha=0.3,
              labelcolor="white", facecolor="#1a1a2e", edgecolor="#2a2a4a")

# step text
step_txt = fig.text(0.5, 0.005, "", ha="center", va="bottom",
                    color="#9999bb", fontsize=9.5)

# ── KDE helper ────────────────────────────────────────────────────────────────
def _kde(pts):
    std = np.std(pts)
    if std < 1e-8:
        return np.zeros_like(x_grid)
    bw = max(std * N**(-0.2), 0.04)
    return gaussian_kde(pts, bw_method=bw/std)(x_grid)

# ── animation update ──────────────────────────────────────────────────────────
def update(frame):
    t   = frame
    yj  = Y[t]
    xt  = x_true[t]

    pe  = prior_e_all[t];  pw = prior_w_all[t]
    oe  = post_e_all[t];   ow = post_w_all[t]
    tp  = true_post_all[t]

    # density panels
    kde_ep.set_data(x_grid, _kde(pe))
    kde_wp.set_data(x_grid, _kde(pw))
    kde_eo.set_data(x_grid, _kde(oe))
    kde_wo.set_data(x_grid, _kde(ow))
    tp_eo.set_data(x_grid, tp)
    tp_wo.set_data(x_grid, tp)

    for l in obs_lines: l.set_xdata([yj, yj])
    for l in tru_lines: l.set_xdata([xt, xt])

    # metric panels (show history up to current step)
    ts = np.arange(1, t+2)
    rm_e_line.set_data(ts, rmse_e[:t+1])
    rm_w_line.set_data(ts, rmse_w[:t+1])
    kd_e_line.set_data(ts, kdeerr_e[:t+1])
    kd_w_line.set_data(ts, kdeerr_w[:t+1])

    # running mean annotation
    me = rmse_e[:t+1].mean(); mw = rmse_w[:t+1].mean()
    ann_rm.set_text(f"mean |err|\nEnKF    {me:.3f}\nWW-EnKF {mw:.3f}")
    ke = kdeerr_e[:t+1].mean(); kw = kdeerr_w[:t+1].mean()
    ann_kd.set_text(f"mean $L^2$\nEnKF    {ke:.3f}\nWW-EnKF {kw:.3f}")

    step_txt.set_text(
        f"step  t = {t+1:02d}/{T}   |   "
        f"obs  $y_j$ = {yj:.3f}   |   "
        f"true $x^* $ = {xt:.3f}   |   "
        f"h($x^*$) = {h(xt):.3f}"
    )

    return [kde_ep, kde_wp, kde_eo, kde_wo, tp_eo, tp_wo,
            *obs_lines, *tru_lines,
            rm_e_line, rm_w_line, kd_e_line, kd_w_line,
            ann_rm, ann_kd, step_txt]

ani = FuncAnimation(fig, update, frames=T, interval=700, blit=True)

out = "figures/enkf_vs_wwkf_nonlinear.gif"
ani.save(out, writer=PillowWriter(fps=1.4), dpi=115)
print(f"\nSaved → {out}")
plt.close()