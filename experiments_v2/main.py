"""
main.py
=======
Configuration, experiment runners, and entry point.

All tunable parameters are in the CHANGE ME blocks below.

USAGE
─────
    python main.py                        # run all experiments
    python main.py 2>&1 | tail -5         # check final summary only
    cat outputs/experiment.log            # view full log after run
"""

import os, time
import numpy as np
import textwrap
from dataclasses import dataclass
from typing import Dict

# Local imports
from systems import (
    SYSTEMS_1D, build_2d_systems, build_lorenz63, build_lorenz63_linear,
    build_lorenz96, sample_prior_1d, sample_prior_2d, lorenz_attractor_ic,
    rk4_step
)
from filters import (
    enkf_analysis, wwkf_analysis, pc_ww_analysis,
    forecast_2d, forecast_lorenz
)
from utils import (
    setup_logger, get_logger, energy_score, exact_kalman_1d,
    plot_1d_verification, plot_2d_summary, plot_comparison_bar,
    plot_lorenz_results
)

os.makedirs("outputs", exist_ok=True)


# ══════════════════════════════════════════════════════════════════════
#  CHANGE ME — CONFIG
# ══════════════════════════════════════════════════════════════════════

@dataclass
class FilterConfig:
    N:           int   = 100    # ensemble size
    T:           int   = 100    # assimilation steps
    tau:         float = 1.0    # must be 1.0 to match exact Kalman comparison
    sigma:       float = 0.10   # dynamics noise std  (Σ = σ²I)
    gamma:       float = 0.40   # obs noise std        (Γ = γ²I per obs dim)
    pc_inner:    int   = 5      # PC-WW: number of inner gradient sub-steps
    seed:        int   = 42
    obs_skip_2d: int   = 5      # RK4 steps per 2D observation interval
    dt_int_2d:   float = 0.02   # 2D integration timestep (T_obs = obs_skip × dt_int)


@dataclass
class LorenzConfig:
    N:         int   = 200
    T:         int   = 150
    pc_inner:  int   = 5
    seed:      int   = 42


CFG     = FilterConfig()
L63_CFG = LorenzConfig()
L96_CFG = LorenzConfig()

THETA = np.pi / 6   # rotation angle for 2D rotation-based dynamics

# Lorenz-63 physical parameters
L63 = dict(sig_dyn=10., rho=28., beta=8./3.,
           dt=0.01, obs_skip=10,
           sigma_proc=0.10, gamma_obs=1.0)

# Lorenz-96 physical parameters
L96 = dict(d=10, F=8.,
           dt=0.05, obs_skip=4,
           sigma_proc=0.10, gamma_obs=0.5)

# ══════════════════════════════════════════════════════════════════════
#  CHANGE ME — EXPERIMENT SWITCHES
# ══════════════════════════════════════════════════════════════════════

RUN = dict(
    verification_1d = True,
    summary_2d      = True,
    lorenz63        = True,
    lorenz96        = True,
)

ACTIVE_2D = [
    "gauss_linear_rot",          # all filters must agree (sanity)
    "gauss_arctan_rot",          # nonlinear h, Gaussian prior (J_i only)
    "quartic_arctan_rot",        # full WW: metric + J_i
    "quartic_coupled_rot",       # coupled quadratic h
    "quartic_bilinear_rot",      # bilinear h (hardest for per-particle update)
    "quartic_partial_rot",       # partial observation
    "quartic_arctan_stable",     # ρ=0.80 contraction
    "quartic_arctan_unstable",   # λ=1.08 expanding mode
    "quartic_arctan_nonlin_dyn", # nonlinear sinusoidal dynamics
    "quartic_arctan_vdp",        # Van der Pol oscillator dynamics
    "gauss_lin_vdp",             # linear h on VdP (dynamics-only test)
    "quartic_bilinear_vdp",      # bilinear h + VdP (hardest case)
]


# ══════════════════════════════════════════════════════════════════════
#  EXPERIMENT RUNNERS
# ══════════════════════════════════════════════════════════════════════

def run_1d_verification(cfg: FilterConfig) -> dict:
    """
    1D sanity checks (Gaussian prior, h=x, A=H=1, τ=1):

    (a) WW ≡ EnKF  with shared noise — max|Δmean| should be ≈ 0 (machine prec).
        When h'(x)=1 everywhere and Ĉ = Var ensemble, K_WW = K_EnKF exactly.

    (b) PC-WW ≈ WW  for linear h — first sub-step is already exact Kalman;
        additional sub-steps add only Monte Carlo noise from recomputing Ĉ^(k).

    (c) EnKF mean ≈ exact Kalman mean — O(1/√N) statistical error, not a bug.

    (d) exact_kalman_1d ≈ filterpy — machine precision.
    """
    log = get_logger()
    log.info("\n" + "="*62)
    log.info("1D VERIFICATION  (Gaussian prior, h=x, τ=1)")
    log.info("  (a) WW ≡ EnKF       [shared noise, max|Δ| ≈ 0]")
    log.info("  (b) PC-WW ≈ WW      [linear h, extra steps ~ MC noise]")
    log.info("  (c) EnKF ≈ Kalman   [O(1/√N) stat error]")
    log.info("  (d) Kalman ≈ filterpy [machine precision]")
    log.info("="*62)

    sys1d   = SYSTEMS_1D["gauss_linear"]
    T, N, σ, γ = cfg.T, cfg.N, cfg.sigma, cfg.gamma

    rng_t = np.random.default_rng(cfg.seed)
    x_true = np.zeros(T);  x_true[0] = 0.5
    for t in range(1, T):
        x_true[t] = x_true[t-1] + σ*rng_t.standard_normal()
    y_obs = x_true + γ*rng_t.standard_normal(T)

    v0 = sample_prior_1d(sys1d, N, seed=cfg.seed+1)

    # ── (a) & (b): shared noise, compare means step-by-step ──────────
    rng_s = np.random.default_rng(cfg.seed+10)
    v_e = v0.copy();  v_w = v0.copy();  v_p = v0.copy()
    dm_a = [];  dm_b = []
    for t in range(T):
        yj  = y_obs[t]
        xi  = rng_s.standard_normal(N)*σ
        eta = rng_s.standard_normal(N)*γ

        # EnKF
        ve_hat = v_e + xi
        dv = ve_hat - ve_hat.mean()
        K_e = dv.var()/(dv.var()+γ**2)
        v_e = ve_hat + K_e*(yj - ve_hat - eta)

        # WW (h'=1 → K_WW = K_EnKF when Ĉ=Var)
        vw_hat = v_w + xi
        Cw = vw_hat.var() + 1e-8
        K_w = Cw/(Cw+γ**2)
        v_w = vw_hat + K_w*(yj - vw_hat - eta)

        # PC-WW (n_inner sub-steps; same initial ỹ = yj - eta)
        vp_hat  = v_p + xi
        y_tgt_p = yj - eta
        vp = vp_hat.copy()
        alpha = 1./cfg.pc_inner
        for _ in range(cfg.pc_inner):
            Cp = vp.var() + 1e-8
            Kp = alpha*Cp/(alpha*Cp+γ**2)
            vp = vp + Kp*(y_tgt_p - vp)
        v_p = vp

        dm_a.append(abs(v_e.mean() - v_w.mean()))
        dm_b.append(abs(v_w.mean() - v_p.mean()))

    # ── (c): EnKF vs exact Kalman (independent noise) ────────────────
    kf_means, kf_stds = exact_kalman_1d(y_obs, σ, γ)
    rng_c = np.random.default_rng(cfg.seed+20)
    v_c = v0.copy();  e_means = []
    for t in range(T):
        xi  = rng_c.standard_normal(N)*σ
        eta = rng_c.standard_normal(N)*γ
        vh  = v_c + xi;  C = vh.var()
        K   = C/(C+γ**2)
        v_c = vh + K*(y_obs[t] - vh - eta)
        e_means.append(v_c.mean())
    e_means    = np.array(e_means)
    kalman_dev = float(np.max(np.abs(e_means - kf_means)))

    # ── (d): filterpy oracle ─────────────────────────────────────────
    try:
        from filterpy.kalman import KalmanFilter
        kf = KalmanFilter(dim_x=1, dim_z=1)
        kf.x=np.array([[0.]]); kf.P=np.eye(1); kf.F=np.eye(1); kf.H=np.eye(1)
        kf.Q=np.array([[σ**2]]); kf.R=np.array([[γ**2]])
        fp_means = []
        for y in y_obs:
            kf.predict(); kf.update(np.array([[y]])); fp_means.append(float(kf.x))
        fp_means = np.array(fp_means)
        fp_dev   = float(np.max(np.abs(kf_means - fp_means)));  fp_ok = True
    except Exception:
        fp_ok = False;  fp_dev = 0.;  fp_means = kf_means

    ma = max(dm_a);  mb = max(dm_b)
    log.info(f"\n  (a) WW≡EnKF:      max|Δmean|={ma:.2e}  {'✓' if ma<0.02 else '✗'}")
    log.info(f"  (b) PC-WW≈WW:     max|Δmean|={mb:.2e}  {'✓' if mb<0.20 else '✗'}  "
             f"(MC noise from recomputing Ĉ^(k))")
    log.info(f"  (c) EnKF≈Kalman:  max|Δmean|={kalman_dev:.4f}  "
             f"(O(1/√{N})={1/N**.5:.3f})")
    if fp_ok:
        log.info(f"  (d) Kalman≈filterpy: max|Δ|={fp_dev:.2e}  "
                 f"{'✓' if fp_dev<1e-8 else '~'}")
    else:
        log.info("  (d) filterpy not installed — skipped")

    return dict(kf_means=kf_means, kf_stds=kf_stds, enkf_means=e_means,
                x_true=x_true, y_obs=y_obs, fp_means=fp_means,
                max_dev_a=ma, max_dev_b=mb, kalman_dev=kalman_dev)


def run_2d_experiment(sys, cfg: FilterConfig, verbose: bool = True) -> dict:
    """Run all three filters on a single 2D system."""
    log = get_logger()
    if verbose:
        log.info(f"\n  ► {sys.name}")
        if sys.note:
            log.info(f"    {sys.note}")

    v0  = sample_prior_2d(sys, cfg.N, seed=cfg.seed+1)
    v_e = v0.copy();  v_w = v0.copy();  v_p = v0.copy()

    rng = np.random.default_rng(cfg.seed)
    x_true = np.zeros((cfg.T, 2));  x_true[0] = sys.x0_true
    for t in range(1, cfg.T):
        xi = rng.multivariate_normal(np.zeros(2), sys.Sigma)
        if sys.f_ode is not None:
            xt = x_true[t-1].copy()
            for _ in range(sys.obs_skip):
                xt = rk4_step(sys.f_ode, xt, sys.dt_int)
            x_true[t] = xt + xi
        else:
            x_true[t] = sys.dynamics(x_true[t-1:t])[0] + xi
    y_obs = sys.h(x_true) + rng.multivariate_normal(
                np.zeros(sys.obs_dim), sys.Gamma, cfg.T)

    keys  = ["rmse_e","rmse_w","rmse_p","spread_e","spread_w","spread_p",
             "es_e","es_w","es_p"]
    store = {k: np.zeros(cfg.T) for k in keys}
    store.update(dict(post_e=[], post_w=[], post_p=[],
                      x_true=x_true, y_obs=y_obs, system=sys, config=cfg))

    for t in range(cfg.T):
        y = y_obs[t]
        ve_hat = forecast_2d(v_e, sys, rng)
        vw_hat = forecast_2d(v_w, sys, rng)
        vp_hat = forecast_2d(v_p, sys, rng)

        v_e = enkf_analysis(ve_hat, sys.h, sys.Gamma, y, rng)
        v_w = wwkf_analysis(vw_hat, sys.h, sys.jac_h, sys.Gamma, y, rng)
        v_p = pc_ww_analysis(vp_hat, sys.h, sys.jac_h, sys.Gamma, y, rng,
                              n_inner=cfg.pc_inner)

        xt = x_true[t]
        for v_f, s in [(v_e,"_e"),(v_w,"_w"),(v_p,"_p")]:
            store["rmse"  +s][t] = np.linalg.norm(v_f.mean(0) - xt)
            store["spread"+s][t] = float(np.trace(np.cov(v_f.T)))
            store["es"    +s][t] = energy_score(v_f, xt)

        store["post_e"].append(v_e.copy())
        store["post_w"].append(v_w.copy())
        store["post_p"].append(v_p.copy())

    if verbose:
        sl = slice(cfg.T//5, None)
        me, mw, mp = [store["rmse_"+s][sl].mean() for s in "ewp"]
        ee, ew, ep = [store["es_"  +s][sl].mean() for s in "ewp"]
        log.info(f"    RMSE  EK={me:.3f}  WW={mw:.3f}  PC={mp:.3f}  "
                 f"(ΔWW={100*(mw-me)/(me+1e-9):+.1f}%  ΔPC={100*(mp-me)/(me+1e-9):+.1f}%)")
        log.info(f"    ES    EK={ee:.3f}  WW={ew:.3f}  PC={ep:.3f}")
    return store


def run_lorenz_experiment(sys_lor, T: int, N: int,
                           pc_inner: int = 5, seed: int = 42,
                           verbose: bool = True) -> dict:
    """Run all three filters on a Lorenz system."""
    log = get_logger()
    if verbose:
        log.info(f"\n  ► {sys_lor.name}")
        if sys_lor.note:
            log.info(f"    {textwrap.fill(sys_lor.note, 70)}")

    rng = np.random.default_rng(seed)
    d, m = sys_lor.d, sys_lor.obs_dim

    x_true = np.zeros((T, d))
    x_true[0] = lorenz_attractor_ic(sys_lor, seed=seed)
    for t in range(1, T):
        x = x_true[t-1].copy()
        for _ in range(sys_lor.obs_skip):
            x = rk4_step(sys_lor.f, x, sys_lor.dt)
        if np.any(sys_lor.Sigma > 0):
            x += rng.multivariate_normal(np.zeros(d), sys_lor.Sigma)
        x_true[t] = x
    y_obs = sys_lor.h(x_true) + rng.multivariate_normal(
                np.zeros(m), sys_lor.Gamma, T)

    x0 = lorenz_attractor_ic(sys_lor, seed=seed+99)
    v0 = x0 + 0.5*rng.standard_normal((N, d))
    v_e = v0.copy();  v_w = v0.copy();  v_p = v0.copy()

    keys  = ["rmse_e","rmse_w","rmse_p","spread_e","spread_w","spread_p",
             "es_e","es_w","es_p"]
    store = {k: np.zeros(T) for k in keys}
    store.update(dict(x_true=x_true, y_obs=y_obs, system=sys_lor, T=T, N=N))

    for t in range(T):
        y = y_obs[t]
        ve_hat = forecast_lorenz(v_e, sys_lor, rng)
        vw_hat = forecast_lorenz(v_w, sys_lor, rng)
        vp_hat = forecast_lorenz(v_p, sys_lor, rng)

        v_e = enkf_analysis(ve_hat, sys_lor.h, sys_lor.Gamma, y, rng)
        v_w = wwkf_analysis(vw_hat, sys_lor.h, sys_lor.jac_h, sys_lor.Gamma, y, rng)
        v_p = pc_ww_analysis(vp_hat, sys_lor.h, sys_lor.jac_h, sys_lor.Gamma, y, rng,
                              n_inner=pc_inner)

        xt = x_true[t]
        for v_f, s in [(v_e,"_e"),(v_w,"_w"),(v_p,"_p")]:
            store["rmse"  +s][t] = np.linalg.norm(v_f.mean(0) - xt)
            store["spread"+s][t] = float(np.trace(np.cov(v_f.T)))
            store["es"    +s][t] = energy_score(v_f, xt)

    if verbose:
        sl = slice(T//5, T)
        me, mw, mp = [store["rmse_"+s][sl].mean() for s in "ewp"]
        ee, ew, ep = [store["es_"  +s][sl].mean() for s in "ewp"]
        log.info(f"    RMSE  EK={me:.3f}  WW={mw:.3f}  PC={mp:.3f}  "
                 f"ΔWW={100*(mw-me)/(me+1e-9):+.1f}%  ΔPC={100*(mp-me)/(me+1e-9):+.1f}%")
        log.info(f"    ES    EK={ee:.3f}  WW={ew:.3f}  PC={ep:.3f}")
    return store


def log_summary_table(all_2d: dict, all_lor: dict) -> None:
    """Write a formatted summary table to the log."""
    log = get_logger()
    W = 94
    log.info("\n" + "═"*W)
    log.info(f"{'SUMMARY TABLE (post spin-up mean metrics)':^{W}}")
    log.info("═"*W)
    hdr = (f"  {'System':<44} {'EK-RMSE':>8} {'WW-RMSE':>8} {'PC-RMSE':>8}"
           f"  {'ΔWW%':>6} {'ΔPC%':>6}  {'Best':>4}")
    sep = "─"*W

    def _row(name, r):
        is_lor = "T" in r and "config" not in r
        T_r = r["T"] if is_lor else r["config"].T
        sl     = slice(T_r//5, None)
        me, mw, mp = [r["rmse_"+s][sl].mean() for s in "ewp"]
        dw = 100*(mw-me)/(me+1e-9);  dp = 100*(mp-me)/(me+1e-9)
        if dp < dw-1:   tag = "PC"
        elif dw < -1:   tag = "WW"
        elif min(dw,dp) > 1: tag = "EK"
        else:            tag = " ≈"
        return (f"  {name:<44} {me:>8.3f} {mw:>8.3f} {mp:>8.3f}"
                f"  {dw:>+6.1f}% {dp:>+6.1f}%  {tag}")

    if all_2d:
        log.info("\n  2D SYSTEMS")
        log.info(sep);  log.info(hdr);  log.info(sep)
        for sn, r in all_2d.items():
            log.info(_row(r["system"].name[:44], r))
        log.info(sep)

    if all_lor:
        log.info("\n  LORENZ SYSTEMS")
        log.info(sep);  log.info(hdr);  log.info(sep)
        for sn, r in all_lor.items():
            log.info(_row(r["system"].name[:44], r))
        log.info(sep)

    log.info("\n  Best: PC=PC-WW best  WW=WW best  EK=EnKF best  ≈=statistical tie")
    log.info("═"*W + "\n")


# ══════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    t0  = time.time()
    log = setup_logger("outputs/experiment.log", also_stdout=True)

    SYSTEMS_2D = build_2d_systems(THETA, CFG.sigma, CFG.gamma,
                                  obs_skip=CFG.obs_skip_2d, dt_int=CFG.dt_int_2d)

    log.info("\n╔" + "═"*64 + "╗")
    log.info(f"║  EnKF vs WW-EnKF vs PC-WW-EnKF"
             f"  (τ={CFG.tau}, PC inner={CFG.pc_inner})" + " "*14 + "║")
    log.info("╚" + "═"*64 + "╝")
    log.info(f"  N={CFG.N}  T={CFG.T}  σ={CFG.sigma}  γ={CFG.gamma}"
             f"  θ={np.degrees(THETA):.0f}°")
    log.info(f"  2D integration: obs_skip={CFG.obs_skip_2d}  dt_int={CFG.dt_int_2d}"
             f"  T_obs={CFG.obs_skip_2d*CFG.dt_int_2d:.3f}")
    log.info(f"  Active 2D systems: {len(ACTIVE_2D)}")
    log.info(f"  Log file: outputs/experiment.log\n")

    all_2d  = {}
    all_lor = {}

    # ── 1D Verification ───────────────────────────────────────────────
    if RUN["verification_1d"]:
        r1d = run_1d_verification(CFG)
        plot_1d_verification(r1d, CFG.N, save="outputs/1d_verification.png")
        log.info("  Plot saved: outputs/1d_verification.png")

    # ── 2D Experiments ────────────────────────────────────────────────
    if RUN["summary_2d"]:
        log.info("\n" + "="*64 + "\n2D EXPERIMENTS\n" + "="*64)
        for sname in ACTIVE_2D:
            if sname not in SYSTEMS_2D:
                log.info(f"  WARNING: '{sname}' not in registry, skipping.")
                continue
            all_2d[sname] = run_2d_experiment(SYSTEMS_2D[sname], CFG)
        if all_2d:
            plot_2d_summary(all_2d, save="outputs/2d_summary.png")
            plot_comparison_bar(all_2d, CFG.pc_inner,
                                save="outputs/2d_comparison_bar.png")
            log.info("  Plots saved: outputs/2d_summary.png, 2d_comparison_bar.png")

    # ── Lorenz-63 ─────────────────────────────────────────────────────
    if RUN["lorenz63"]:
        log.info("\n" + "="*64 + "\nLORENZ-63\n" + "="*64)

        # Nonlinear tanh partial obs
        sys63 = build_lorenz63(L63)
        all_lor["l63"] = run_lorenz_experiment(
            sys63, T=L63_CFG.T, N=L63_CFG.N,
            pc_inner=L63_CFG.pc_inner, seed=L63_CFG.seed)
        plot_lorenz_results(all_lor["l63"], "outputs/lorenz63_results.png")

        # Linear full obs (WW≡EnKF sanity)
        sys63l = build_lorenz63_linear(L63)
        all_lor["l63_lin"] = run_lorenz_experiment(
            sys63l, T=80, N=L63_CFG.N,
            pc_inner=L63_CFG.pc_inner, seed=L63_CFG.seed)
        plot_lorenz_results(all_lor["l63_lin"], "outputs/lorenz63_lin_results.png")
        log.info("  Plots saved: outputs/lorenz63_*.png")

    # ── Lorenz-96 ─────────────────────────────────────────────────────
    if RUN["lorenz96"]:
        log.info("\n" + "="*64 + f"\nLORENZ-96  d={L96['d']}\n" + "="*64)
        sys96 = build_lorenz96(L96)
        all_lor["l96"] = run_lorenz_experiment(
            sys96, T=L96_CFG.T, N=L96_CFG.N,
            pc_inner=L96_CFG.pc_inner, seed=L96_CFG.seed)
        plot_lorenz_results(all_lor["l96"], "outputs/lorenz96_results.png")
        log.info("  Plot saved: outputs/lorenz96_results.png")

    # ── Summary ───────────────────────────────────────────────────────
    log_summary_table(all_2d, all_lor)
    log.info(f"  Total wall time: {time.time()-t0:.1f}s")
    log.info("  All outputs in outputs/")
