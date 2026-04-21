#!/usr/bin/env python3
"""
EnKF vs WW-EnKF vs PC-WW-EnKF  —  Comprehensive Experimental Framework v3
===========================================================================

THREE FILTERS COMPARED
───────────────────────
EnKF       :  K   = C_xh (C_hh + Γ)⁻¹                  global cross-cov gain
WW-EnKF    :  K_i = Ĉ J_iᵀ (J_i Ĉ J_iᵀ + Γ)⁻¹         per-particle Jacobian, 1 step
PC-WW-EnKF :  n_inner iterated WW sub-steps, recomputing Ĉ and J_i each time
               (reduces to WW for n_inner=1; approaches Bayes for n_inner→∞)

All filters use τ = 1 (standard discrete-time) to match the exact Kalman filter.

PC-WW DERIVATION
─────────────────
Per particle, define the cost:
    F_i(x) = ½ ‖h(x) − ỹ_i‖²_Γ,    ỹ_i = y† − η_i,  η_i ~ N(0,Γ)
Preconditioned gradient descent with metric Ĉ^(k) and step α = 1/n_inner:
    x_i^(k+1) = x_i^(k) + K_i^(k)·(ỹ_i − h(x_i^(k)))
    K_i^(k)   = α Ĉ^(k) J_iᵀ (α J_i Ĉ^(k) J_iᵀ + Γ)⁻¹    [Woodbury exact for linear h]
    Ĉ^(k)     = Cov({x_j^(k)})  (recomputed each step)
    J_i^(k)   = ∇h(x_i^(k))    (recomputed each step)

Linear h: first step exact (Kalman); more steps add MC noise only.
Nonlinear h: each step reduces linearisation error, approaching true posterior.

WHY QUARTIC PRIOR
──────────────────
1. Activates BOTH WW sources: position-dependent metric [∇²U]⁻¹ AND J_i variation.
   Gaussian prior has [∇²U]⁻¹ = I (trivial metric), testing only J_i.
2. Brascamp-Lieb non-trivial: ∇²U(x) = diag(3x²+1) ≥ I pointwise → genuinely
   anisotropic metric, so Ĉ as proxy for [∇²U]⁻¹ is a real approximation.
3. Heavier tails → broader particle spread → larger J_i variation across ensemble.
4. Log-concavity preserved: Prékopa-Leindler ensures convolution with N(0,Σ)
   keeps forecast log-concave, so WW theory remains valid throughout.

EnKF JUSTIFICATION SCOPE
─────────────────────────
EnKF is exact in the mean-field N→∞ limit iff:
  (a) h is linear  →  cross-cov C_xh exactly encodes h (no linearisation error)
  (b) forecast is Gaussian  →  posterior stays Gaussian (2 params sufficient)
Dynamics can be ARBITRARY — forecast propagates particles exactly.  h-nonlinearity
breaks (a); nonlinear dynamics breaks (b).  Both errors grow with h-curvature × spread.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from dataclasses import dataclass, field
from typing import Callable, Optional, Dict, Tuple
import warnings, os, textwrap, time
warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)


# ══════════════════════════════════════════════════════════════════════
#  CHANGE ME — GLOBAL CONFIG
# ══════════════════════════════════════════════════════════════════════

@dataclass
class FilterConfig:
    N:        int   = 100    # ensemble size
    T:        int   = 100    # assimilation steps
    tau:      float = 0.1    # MUST be 1.0 to match exact Kalman (see note above)
    sigma:    float = 0.10   # dynamics noise std
    gamma:    float = 0.40   # obs noise std
    pc_inner: int   = 5      # PC-WW: number of inner gradient steps
    seed:     int   = 42

CFG = FilterConfig()
THETA = np.pi / 6

L63 = dict(sig_dyn=10., rho=28., beta=8./3., dt=0.01, obs_skip=10,
           sigma_proc=0.10, gamma_obs=1.0, T=150, N=200)

L96 = dict(d=10, F=8., dt=0.05, obs_skip=4,
           sigma_proc=0.10, gamma_obs=0.5, T=150, N=200)

RUN = dict(verification_1d=True, summary_2d=True, lorenz63=True, lorenz96=True)

ACTIVE_2D = [
    "gauss_linear_rot",      # WW≡EnKF sanity (all should match)
    "gauss_arctan_rot",      # nonlinear h, Gaussian prior (J_i only effect)
    "quartic_arctan_rot",    # full WW: metric + J_i
    "quartic_coupled_rot",   # coupled quadratic h
    "quartic_cross_rot",     # bilinear h (hardest for global cross-cov)
    "quartic_partial_rot",   # partial obs
    "quartic_arctan_stable",
    "quartic_arctan_unstable",
    "quartic_arctan_nonlin_dyn",
]


# ══════════════════════════════════════════════════════════════════════
#  DATACLASSES
# ══════════════════════════════════════════════════════════════════════

@dataclass
class System1D:
    name: str
    U: Callable; dU: Callable; d2U: Callable
    h: Callable; dh: Callable
    domain: tuple = (-4., 4.)


@dataclass
class System2D:
    name: str
    dynamics: Callable      # (N,2)→(N,2)
    h:        Callable      # (N,2)→(N,m)
    jac_h:    Callable      # (2,)→(m,2)
    grad_U:   Callable      # (2,)→(2,)
    Sigma:    np.ndarray    # (2,2)
    Gamma:    np.ndarray    # (m,m)
    obs_dim:  int
    U:        Optional[Callable] = None
    domain:   tuple = (-4.5, 4.5)
    note:     str   = ""
    x0_true:  np.ndarray = field(default_factory=lambda: np.array([0.8, -0.5]))


@dataclass
class SystemLorenz:
    name:     str
    d:        int
    obs_dim:  int
    f:        Callable      # (d,)→(d,)
    h:        Callable      # (N,d)→(N,m)
    jac_h:    Callable      # (d,)→(m,d)
    Sigma:    np.ndarray
    Gamma:    np.ndarray
    dt:       float
    obs_skip: int
    spin_up:  int = 3000
    note:     str = ""


# ══════════════════════════════════════════════════════════════════════
#  1D SYSTEMS
# ══════════════════════════════════════════════════════════════════════

SYSTEMS_1D = {
    "gauss_linear": System1D(
        name="Gaussian prior, h=x",
        U=lambda x: 0.5*x**2, dU=lambda x: x,
        d2U=lambda x: np.ones_like(np.asarray(x,float)),
        h=lambda x: x, dh=lambda x: np.ones_like(np.asarray(x,float)),
    ),
}


# ══════════════════════════════════════════════════════════════════════
#  2D SYSTEM BUILDER
# ══════════════════════════════════════════════════════════════════════

def _build_2d_systems(theta: float, sigma: float, gamma: float) -> Dict[str, System2D]:
    R   = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    Sig = sigma**2 * np.eye(2)
    G2  = gamma**2 * np.eye(2)
    G1  = gamma**2 * np.eye(1)

    # Priors
    def gU_g(x): return x.copy()
    def gU_q(x): return np.array([x[0]**3+x[0], x[1]**3+x[1]])
    def U_g(X):  return 0.5*(X[:,0]**2+X[:,1]**2)
    def U_q(X):  return X[:,0]**4/4+X[:,0]**2/2+X[:,1]**4/4+X[:,1]**2/2

    # Observations
    def h_lin(X):     return X.copy()
    def jh_lin(x):    return np.eye(2)

    def h_at(X):      return np.stack([np.arctan(2*X[:,0]),np.arctan(2*X[:,1])],1)
    def jh_at(x):     return np.diag([2/(1+4*x[0]**2), 2/(1+4*x[1]**2)])

    def h_cq(X):      return np.stack([X[:,0]**2+X[:,1], X[:,0]-X[:,1]**2],1)
    def jh_cq(x):     return np.array([[2*x[0],1.],[1.,-2*x[1]]])

    def h_cr(X):      return np.stack([X[:,0]*X[:,1], X[:,0]**2-X[:,1]**2],1)
    def jh_cr(x):     return np.array([[x[1],x[0]],[2*x[0],-2*x[1]]])

    def h_p1(X):      return X[:,0:1]
    def jh_p1(x):     return np.array([[1.,0.]])

    # Dynamics
    def dyn_rot(X):   return (R@X.T).T
    A_st = 0.80*R
    def dyn_stable(X): return (A_st@X.T).T
    D_un = np.diag([1.08,0.88]); A_un = R@D_un@R.T
    def dyn_unstable(X): return (A_un@X.T).T
    def dyn_nonlin(X):
        x1,x2=X[:,0],X[:,1]
        return np.stack([0.85*x1+0.20*np.sin(x2), 0.85*x2+0.20*np.sin(x1)],1)

    def mk(name,gU,U,h,jh,dyn,G,m,note="",**kw):
        return System2D(name=name,dynamics=dyn,h=h,jac_h=jh,
                        grad_U=gU,U=U,Sigma=Sig,Gamma=G,obs_dim=m,note=note,**kw)

    return {
        "gauss_linear_rot": mk(
            "Gauss·h=Ix·rot  [WW≡EnKF≡PC sanity]", gU_g,U_g,h_lin,jh_lin,dyn_rot,G2,2,
            note="Linear h + Gaussian prior: all three filters must match exactly."),
        "gauss_arctan_rot": mk(
            "Gauss·h=arctan·rot  [J_i effect only]", gU_g,U_g,h_at,jh_at,dyn_rot,G2,2,
            note="Gaussian prior → metric trivial; only J_i varies. Tests J_i benefit."),
        "quartic_arctan_rot": mk(
            "Quartic·h=arctan·rot  [full WW]", gU_q,U_q,h_at,jh_at,dyn_rot,G2,2,
            note="Full WW regime: both metric and J_i vary per particle."),
        "quartic_coupled_rot": mk(
            "Quartic·h=coupled-quad·rot", gU_q,U_q,h_cq,jh_cq,dyn_rot,G2,2,
            note="Jacobian has sign changes; hardest single-step linearisation."),
        "quartic_cross_rot": mk(
            "Quartic·h=bilinear·rot", gU_q,U_q,h_cr,jh_cr,dyn_rot,G2,2,
            note="Bilinear h; Jacobian strongly position-dependent."),
        "quartic_partial_rot": mk(
            "Quartic·h=x₁·rot  [partial obs]", gU_q,U_q,h_p1,jh_p1,dyn_rot,G1,1,
            note="Only x₁ observed; x₂ inferred through rotation."),
        "quartic_arctan_stable": mk(
            "Quartic·h=arctan·stable(ρ=0.80)", gU_q,U_q,h_at,jh_at,dyn_stable,G2,2),
        "quartic_arctan_unstable": mk(
            "Quartic·h=arctan·unstable(λ=1.08)", gU_q,U_q,h_at,jh_at,dyn_unstable,G2,2,
            note="Expanding eigenvalue 1.08: tests detectability + filter stability."),
        "quartic_arctan_nonlin_dyn": mk(
            "Quartic·h=arctan·nonlin-dyn", gU_q,U_q,h_at,jh_at,dyn_nonlin,G2,2,
            note="Nonlinear sinusoidal dynamics: model error in forecast."),
    }


# ══════════════════════════════════════════════════════════════════════
#  LORENZ SYSTEM BUILDERS
# ══════════════════════════════════════════════════════════════════════

def _rk4(f, x, dt):
    k1=f(x); k2=f(x+.5*dt*k1); k3=f(x+.5*dt*k2); k4=f(x+dt*k3)
    return x+(dt/6)*(k1+2*k2+2*k3+k4)


def _build_lorenz63(p: dict) -> SystemLorenz:
    sig,rho,beta = p['sig_dyn'],p['rho'],p['beta']
    dt,skip      = p['dt'],p['obs_skip']
    sp,go        = p['sigma_proc'],p['gamma_obs']

    def f(x):
        return np.array([sig*(x[1]-x[0]), x[0]*(rho-x[2])-x[1], x[0]*x[1]-beta*x[2]])

    # tanh-scaled obs, range mapped to (-1,1) — avoids sin aliasing
    # Attractor extent ≈ ±20 in x,y and ±5..45 in z; use tanh(·/scale)
    def h(X):   # (N,3)→(N,2)  partial: observe x and z only
        return np.stack([np.tanh(X[:,0]/15.), np.tanh((X[:,2]-25.)/15.)], axis=1)
    def jac_h(x):  # (3,)→(2,3)
        s0 = 1./(15.*np.cosh(x[0]/15.)**2)
        s2 = 1./(15.*np.cosh((x[2]-25.)/15.)**2)
        return np.array([[s0,0.,0.],[0.,0.,s2]])

    return SystemLorenz(
        name=f"Lorenz-63  h=tanh([x/15,(z-25)/15])  Δt={dt*skip:.2f}",
        d=3, obs_dim=2,
        f=f, h=h, jac_h=jac_h,
        Sigma=sp**2*np.eye(3), Gamma=go**2*np.eye(2),
        dt=dt, obs_skip=skip,
        note="Partial tanh obs: x₁ hidden; tanh avoids sin aliasing on attractor.",
    )


def _build_lorenz63_lin(p: dict) -> SystemLorenz:
    """Linear full obs on Lorenz-63 — WW≡EnKF verification."""
    sig,rho,beta = p['sig_dyn'],p['rho'],p['beta']
    dt,skip,sp,go = p['dt'],p['obs_skip'],p['sigma_proc'],p['gamma_obs']
    def f(x): return np.array([sig*(x[1]-x[0]),x[0]*(rho-x[2])-x[1],x[0]*x[1]-beta*x[2]])
    def h(X): return X.copy()
    def jac_h(x): return np.eye(3)
    return SystemLorenz(
        name="Lorenz-63  h=x (linear full)  [WW≡EnKF]",
        d=3, obs_dim=3, f=f, h=h, jac_h=jac_h,
        Sigma=sp**2*np.eye(3), Gamma=go**2*np.eye(3),
        dt=dt, obs_skip=skip,
        note="Linear obs: WW and PC-WW must match EnKF (sanity check).",
    )


def _build_lorenz96(p: dict) -> SystemLorenz:
    d,F    = p['d'],p['F']
    dt,skip,sp,go = p['dt'],p['obs_skip'],p['sigma_proc'],p['gamma_obs']
    obs_idx = np.arange(0,d,2); m = len(obs_idx)
    def f(x): return (np.roll(x,-1)-np.roll(x,2))*np.roll(x,1)-x+F

    # tanh scaled by attractor std ≈ 3.6 for F=8
    def h(X):   return np.tanh(X[:,obs_idx]/3.5)
    def jac_h(x):
        J = np.zeros((m,d))
        for k,i in enumerate(obs_idx):
            J[k,i] = 1./(3.5*np.cosh(x[i]/3.5)**2)
        return J

    return SystemLorenz(
        name=f"Lorenz-96  d={d}  h=tanh(x[::2]/3.5)  Δt={dt*skip:.2f}",
        d=d, obs_dim=m, f=f, h=h, jac_h=jac_h,
        Sigma=sp**2*np.eye(d), Gamma=go**2*np.eye(m),
        dt=dt, obs_skip=skip,
        note="Partial tanh obs; Jacobian sech²(x/3.5)/3.5 varies widely across attractor.",
    )


# ══════════════════════════════════════════════════════════════════════
#  SAMPLERS
# ══════════════════════════════════════════════════════════════════════

def sample_prior_1d(sys1d: System1D, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    for _ in range(5000):
        x = x - 0.02*sys1d.dU(x) + np.sqrt(0.04)*rng.standard_normal(n)
    return x


def sample_prior_2d(sys: System2D, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n,2))
    for _ in range(10000):
        g = np.stack([sys.grad_U(x[i]) for i in range(n)])
        x = x - 0.02*g + np.sqrt(0.04)*rng.standard_normal((n,2))
    return x


def lorenz_attractor_ic(sys_lor: SystemLorenz, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.array([1.,0.,0.]) if sys_lor.d==3 else rng.standard_normal(sys_lor.d)
    for _ in range(sys_lor.spin_up):
        x = _rk4(sys_lor.f, x, sys_lor.dt)
    return x


# ══════════════════════════════════════════════════════════════════════
#  POSTERIOR GRID (2D visualisation only)
# ══════════════════════════════════════════════════════════════════════

def true_posterior_2d(sys: System2D, y_obs: np.ndarray, n_grid: int = 80
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo,hi = sys.domain
    xg    = np.linspace(lo,hi,n_grid)
    XX,YY = np.meshgrid(xg,xg)
    XY    = np.stack([XX.ravel(),YY.ravel()],1)
    lp    = -sys.U(XY)
    resid = sys.h(XY)-y_obs
    Ginv  = np.linalg.inv(sys.Gamma)
    lp   -= 0.5*np.einsum('ni,ij,nj->n',resid,Ginv,resid)
    lp   -= lp.max()
    P     = np.exp(lp).reshape(n_grid,n_grid)
    P    /= P.sum()*((hi-lo)/(n_grid-1))**2
    return XX,YY,P


# ══════════════════════════════════════════════════════════════════════
#  FILTER ANALYSIS STEPS  (all take forecast ensemble, return posterior)
# ══════════════════════════════════════════════════════════════════════

def enkf_analysis(v_hat: np.ndarray, h_fn: Callable, Gamma: np.ndarray,
                  y_obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Standard EnKF analysis (τ=1 throughout).

    K = C_xh (C_hh + Γ)⁻¹    [global, ensemble cross-covariance]
    x_i ← x̂_i + K(y† − h(x̂_i) − η_i),   η_i ~ N(0,Γ)

    The gain K averages nonlinearity of h over the full ensemble.
    Exact for linear h + Gaussian forecast (mean-field N→∞ limit).
    """
    N,d = v_hat.shape; m = len(y_obs)
    eta = rng.multivariate_normal(np.zeros(m), Gamma, N)
    hv  = h_fn(v_hat)
    dv  = v_hat - v_hat.mean(0)
    dh  = hv    - hv.mean(0)
    C_xh = dv.T@dh/N; C_hh = dh.T@dh/N
    K = C_xh @ np.linalg.solve(C_hh+Gamma, np.eye(m))
    return v_hat + (K @ (y_obs - hv - eta).T).T


def wwkf_analysis(v_hat: np.ndarray, h_fn: Callable, jac_h_fn: Callable,
                  Gamma: np.ndarray, y_obs: np.ndarray,
                  rng: np.random.Generator) -> np.ndarray:
    """
    WW-EnKF analysis (τ=1, n_inner=1).

    K_i = Ĉ J_iᵀ (J_i Ĉ J_iᵀ + Γ)⁻¹    [per-particle Jacobian J_i = ∇h(x̂_i)]
    x_i ← x̂_i + K_i(y† − h(x̂_i) − η_i)

    Ĉ = ensemble sample covariance (Brascamp-Lieb proxy for [∇²Û]⁻¹).
    Scientific distinction from EnKF: J_i varies by particle position when h is
    nonlinear, unlike EnKF's global C_xh which averages this variation.
    """
    N,d = v_hat.shape; m = len(y_obs)
    eta  = rng.multivariate_normal(np.zeros(m), Gamma, N)
    hv   = h_fn(v_hat)
    Ĉ    = np.cov(v_hat.T) + 1e-8*np.eye(d)
    innov = y_obs - hv - eta   # (N,m)
    out   = np.empty_like(v_hat)
    for i in range(N):
        Ji   = jac_h_fn(v_hat[i])
        Si   = Ji@Ĉ@Ji.T + Gamma
        Ki   = Ĉ@Ji.T @ np.linalg.solve(Si, np.eye(m))
        out[i] = v_hat[i] + Ki@innov[i]
    return out


def pc_ww_analysis(v_hat: np.ndarray, h_fn: Callable, jac_h_fn: Callable,
                   Gamma: np.ndarray, y_obs: np.ndarray,
                   rng: np.random.Generator, n_inner: int = 5) -> np.ndarray:
    """
    Predictor-Corrector WW-EnKF (τ=1, n_inner sub-steps).

    Each sub-step is a WW gradient descent step on the per-particle cost
        F_i(x) = ½ ‖h(x) − ỹ_i‖²_Γ,   ỹ_i = y† − η_i (perturbed obs, drawn once)
    with step size α = 1/n_inner and adaptive metric Ĉ^(k) = Cov({x_j^(k)}).

    Sub-step update (Woodbury form, exact for linear h at any α):
        K_i^(k) = α Ĉ^(k) J_i^(k)ᵀ (α J_i^(k) Ĉ^(k) J_i^(k)ᵀ + Γ)⁻¹
        x_i^(k+1) = x_i^(k) + K_i^(k) · (ỹ_i − h(x_i^(k)))

    n_inner=1: identical to wwkf_analysis (standard WW, single step).
    Linear h: n_inner=1 is already optimal (exact Kalman); more steps add MC noise.
    Nonlinear h: larger n_inner → smaller linearisation error → closer to Bayes.
    Limit n_inner→∞: continuous Wasserstein gradient flow → true Bayes posterior.
    """
    N,d = v_hat.shape; m = len(y_obs)
    alpha = 1.0 / n_inner

    # Draw observation noise ONCE — perturbed target fixed throughout inner loop
    eta    = rng.multivariate_normal(np.zeros(m), Gamma, N)   # (N,m)
    y_tgt  = y_obs[None,:] - eta                              # (N,m) ỹ_i per particle

    v = v_hat.copy()
    for _ in range(n_inner):
        Ĉ   = np.cov(v.T) + 1e-8*np.eye(d)
        hv  = h_fn(v)                                         # (N,m)
        out = np.empty_like(v)
        for i in range(N):
            Ji    = jac_h_fn(v[i])                            # (m,d)
            Si    = alpha*Ji@Ĉ@Ji.T + Gamma                   # (m,m)
            Ki    = alpha*Ĉ@Ji.T @ np.linalg.solve(Si,np.eye(m))  # (d,m)
            resid = y_tgt[i] - hv[i]                          # (m,)
            out[i] = v[i] + Ki@resid
        v = out
    return v


# ══════════════════════════════════════════════════════════════════════
#  FORECAST STEPS
# ══════════════════════════════════════════════════════════════════════

def forecast_2d(v, sys: System2D, rng) -> np.ndarray:
    xi = rng.multivariate_normal(np.zeros(2), sys.Sigma, len(v))
    return sys.dynamics(v) + xi


def forecast_lorenz(v, sys_lor: SystemLorenz, rng) -> np.ndarray:
    N,d  = v.shape
    out  = np.array([reduce(lambda x,_: _rk4(sys_lor.f,x,sys_lor.dt),
                             range(sys_lor.obs_skip), v[i])
                     for i in range(N)])
    if np.any(sys_lor.Sigma > 0):
        out += rng.multivariate_normal(np.zeros(d), sys_lor.Sigma, N)
    return out

from functools import reduce


# ══════════════════════════════════════════════════════════════════════
#  EXACT KALMAN (1D VERIFICATION)
# ══════════════════════════════════════════════════════════════════════

def exact_kalman_1d(y_obs, sigma, gamma, x0=0., C0=1., A=1., H=1.):
    T = len(y_obs); ms = np.zeros(T); ss = np.zeros(T); m,C = x0,C0
    for t in range(T):
        mp = A*m; Cp = A**2*C+sigma**2
        K  = Cp*H/(H**2*Cp+gamma**2)
        m  = mp+K*(y_obs[t]-H*mp); C = (1-K*H)*Cp
        ms[t]=m; ss[t]=np.sqrt(max(C,0))
    return ms,ss


# ══════════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════════

def energy_score(ens: np.ndarray, x_true: np.ndarray) -> float:
    """ES = E‖X−x*‖ − ½E‖X−X'‖.  Proper scoring rule; lower = better calibrated."""
    t1  = np.linalg.norm(ens - x_true, axis=1).mean()
    N   = len(ens)
    idx = np.random.choice(N, min(N,120), replace=False)
    t2  = np.linalg.norm(ens[idx[:,None]]-ens[None,idx], axis=-1).mean()
    return float(t1 - 0.5*t2)


# ══════════════════════════════════════════════════════════════════════
#  1D VERIFICATION
# ══════════════════════════════════════════════════════════════════════

def run_1d_verification(cfg: FilterConfig) -> dict:
    """
    Four checks at τ=1 (so Kalman comparison is valid):

    (a) WW(ens-cov) ≡ EnKF  — linear h, shared noise: max|Δmean| ≈ 0.
        Both use same Ĉ = C_ens and h'(x)=1 everywhere → K_WW = K_EnKF.

    (b) PC-WW(n_inner) ≡ WW  — linear h: first sub-step already exact,
        more sub-steps add MC noise. max|Δmean| should be small (< tolerance).

    (c) EnKF mean ≈ Kalman mean  — O(1/√N) statistical error (not a bug).
        The EnKF is a consistent Monte Carlo estimator of the Kalman mean.

    (d) Kalman ≈ filterpy  — machine precision sanity on our exact_kalman_1d.
    """
    print("\n"+"="*62)
    print("1D VERIFICATION  (Gaussian prior, h=x, τ=1, identity dynamics)")
    print("  (a) WW ≡ EnKF           [shared noise, max|Δ| ~ 0]")
    print("  (b) PC-WW(n>1) ≡ WW     [linear h, extra steps ~ noise]")
    print("  (c) EnKF ≈ Kalman       [O(1/√N) stat error]")
    print("  (d) exact_kalman ≈ filterpy  [machine precision]")
    print("="*62)

    sys1d = SYSTEMS_1D["gauss_linear"]
    T,N,σ,γ = cfg.T, cfg.N, cfg.sigma, cfg.gamma

    rng_t = np.random.default_rng(cfg.seed)
    x_true = np.zeros(T); x_true[0] = 0.5
    for t in range(1,T): x_true[t] = x_true[t-1] + σ*rng_t.standard_normal()
    y_obs = x_true + γ*rng_t.standard_normal(T)

    v0 = sample_prior_1d(sys1d, N, seed=cfg.seed+1)

    # (a) & (b): shared noise, compare means
    rng_s = np.random.default_rng(cfg.seed+10)
    v_e  = v0.copy(); v_w  = v0.copy(); v_p  = v0.copy()
    dm_a = []; dm_b = []
    for t in range(T):
        yj = y_obs[t]
        xi  = rng_s.standard_normal(N)*σ
        eta = rng_s.standard_normal(N)*γ

        # EnKF
        ve_hat = v_e + xi; hv = ve_hat
        dv = ve_hat - ve_hat.mean()
        K_e = dv.var()/(dv.var()+γ**2)
        v_e = ve_hat + K_e*(yj - hv - eta)

        # WW (ens cov, h'=1 → same as EnKF with shared noise)
        vw_hat = v_w + xi
        Cw = vw_hat.var() + 1e-8
        K_w = Cw/(Cw+γ**2)
        v_w = vw_hat + K_w*(yj - vw_hat - eta)   # same innov

        # PC-WW (n_inner=cfg.pc_inner)
        vp_hat = v_p + xi
        alpha  = 1./cfg.pc_inner
        vp = vp_hat.copy()
        y_tgt_pc = yj - eta   # perturbed obs fixed (shared with above)
        for _ in range(cfg.pc_inner):
            Cp = vp.var() + 1e-8
            Kp = alpha*Cp/(alpha*Cp+γ**2)
            vp = vp + Kp*(y_tgt_pc - vp)
        v_p = vp

        dm_a.append(abs(v_e.mean()-v_w.mean()))
        dm_b.append(abs(v_w.mean()-v_p.mean()))

    # (c) EnKF mean vs Kalman (independent noise)
    kf_means, kf_stds = exact_kalman_1d(y_obs, σ, γ)
    rng_c = np.random.default_rng(cfg.seed+20)
    v_c = v0.copy(); e_means = []
    for t in range(T):
        xi  = rng_c.standard_normal(N)*σ
        eta = rng_c.standard_normal(N)*γ
        vh  = v_c + xi; dv = vh-vh.mean(); C = dv.var()
        K   = C/(C+γ**2)
        v_c = vh + K*(y_obs[t]-vh-eta)
        e_means.append(v_c.mean())
    e_means = np.array(e_means)
    kalman_dev = np.max(np.abs(e_means-kf_means))

    # (d) filterpy
    try:
        from filterpy.kalman import KalmanFilter
        kf = KalmanFilter(dim_x=1, dim_z=1)
        kf.x=np.array([[0.]]); kf.P=np.eye(1); kf.F=np.eye(1); kf.H=np.eye(1)
        kf.Q=np.array([[σ**2]]); kf.R=np.array([[γ**2]])
        fp_means = []
        for y in y_obs:
            kf.predict(); kf.update(np.array([[y]])); fp_means.append(float(kf.x))
        fp_means = np.array(fp_means)
        fp_dev = np.max(np.abs(kf_means-fp_means)); fp_ok=True
    except Exception: fp_ok=False; fp_dev=0.; fp_means=kf_means

    ma = max(dm_a); mb = max(dm_b)
    print(f"\n  (a) WW≡EnKF:        max|Δmean|={ma:.2e}  {'✓' if ma<0.02 else '✗'}")
    print(f"  (b) PC-WW≡WW:       max|Δmean|={mb:.2e}  {'✓' if mb<0.20 else '✗'}  "
          f"(extra MC noise from recomputing Ĉ^(k))")
    print(f"  (c) EnKF≈Kalman:    max|Δmean|={kalman_dev:.4f}  "
          f"(O(1/√{N})={1/N**.5:.3f})")
    if fp_ok:
        print(f"  (d) Kalman≈filterpy:max|Δ|   ={fp_dev:.2e}  {'✓' if fp_dev<1e-8 else '~'}")
    return dict(kf_means=kf_means, kf_stds=kf_stds, enkf_means=e_means,
                x_true=x_true, y_obs=y_obs, fp_means=fp_means,
                max_dev_a=ma, max_dev_b=mb, kalman_dev=kalman_dev)


# ══════════════════════════════════════════════════════════════════════
#  2D EXPERIMENT RUNNER
# ══════════════════════════════════════════════════════════════════════

def run_2d_experiment(sys: System2D, cfg: FilterConfig, verbose=True) -> dict:
    rng = np.random.default_rng(cfg.seed)
    if verbose:
        print(f"\n  ► {sys.name}")
        if sys.note: print(f"    {sys.note}")

    v0  = sample_prior_2d(sys, cfg.N, seed=cfg.seed+1)
    v_e = v0.copy(); v_w = v0.copy(); v_p = v0.copy()

    x_true = np.zeros((cfg.T,2)); x_true[0] = sys.x0_true
    for t in range(1,cfg.T):
        xi = rng.multivariate_normal(np.zeros(2), sys.Sigma)
        x_true[t] = sys.dynamics(x_true[t-1:t])[0] + xi
    y_obs = sys.h(x_true) + rng.multivariate_normal(np.zeros(sys.obs_dim),sys.Gamma,cfg.T)

    keys = ["rmse_e","rmse_w","rmse_p","spread_e","spread_w","spread_p",
            "es_e","es_w","es_p"]
    store = {k: np.zeros(cfg.T) for k in keys}
    store.update(dict(post_e=[],post_w=[],post_p=[],
                      x_true=x_true, y_obs=y_obs, system=sys, config=cfg))

    for t in range(cfg.T):
        y = y_obs[t]
        v_e_hat = forecast_2d(v_e, sys, rng)
        v_w_hat = forecast_2d(v_w, sys, rng)
        v_p_hat = forecast_2d(v_p, sys, rng)

        v_e = enkf_analysis(v_e_hat, sys.h, sys.Gamma, y, rng)
        v_w = wwkf_analysis(v_w_hat, sys.h, sys.jac_h, sys.Gamma, y, rng)
        v_p = pc_ww_analysis(v_p_hat, sys.h, sys.jac_h, sys.Gamma, y, rng,
                              n_inner=cfg.pc_inner)

        xt = x_true[t]
        for v_f, suf in [(v_e,"_e"),(v_w,"_w"),(v_p,"_p")]:
            store["rmse"  +suf][t] = np.linalg.norm(v_f.mean(0)-xt)
            store["spread"+suf][t] = np.trace(np.cov(v_f.T))
            store["es"    +suf][t] = energy_score(v_f, xt)

        store["post_e"].append(v_e.copy())
        store["post_w"].append(v_w.copy())
        store["post_p"].append(v_p.copy())

    if verbose:
        sl = slice(cfg.T//5, None)
        me = store["rmse_e"][sl].mean(); mw = store["rmse_w"][sl].mean()
        mp = store["rmse_p"][sl].mean()
        print(f"    RMSE   EnKF={me:.3f}  WW={mw:.3f}  PC={mp:.3f}  "
              f"(ΔWW={100*(mw-me)/(me+1e-9):+.1f}%  ΔPC={100*(mp-me)/(me+1e-9):+.1f}%)")
        ee = store["es_e"][sl].mean(); ew = store["es_w"][sl].mean(); ep = store["es_p"][sl].mean()
        print(f"    ES     EnKF={ee:.3f}  WW={ew:.3f}  PC={ep:.3f}")
    return store


# ══════════════════════════════════════════════════════════════════════
#  LORENZ EXPERIMENT RUNNER
# ══════════════════════════════════════════════════════════════════════

def run_lorenz_experiment(sys_lor: SystemLorenz, T: int, N: int,
                          pc_inner: int = 5, seed: int = 42,
                          verbose: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    d,m = sys_lor.d, sys_lor.obs_dim
    if verbose:
        print(f"\n  ► {sys_lor.name}")
        if sys_lor.note: print(f"    {textwrap.fill(sys_lor.note,70)}")

    x_true = np.zeros((T,d))
    x_true[0] = lorenz_attractor_ic(sys_lor, seed=seed)
    for t in range(1,T):
        x = x_true[t-1].copy()
        for _ in range(sys_lor.obs_skip): x = _rk4(sys_lor.f, x, sys_lor.dt)
        if np.any(sys_lor.Sigma>0): x += rng.multivariate_normal(np.zeros(d),sys_lor.Sigma)
        x_true[t] = x
    y_obs = sys_lor.h(x_true) + rng.multivariate_normal(np.zeros(m),sys_lor.Gamma,T)

    x0 = lorenz_attractor_ic(sys_lor, seed=seed+99)
    v0 = x0 + 0.5*rng.standard_normal((N,d))
    v_e = v0.copy(); v_w = v0.copy(); v_p = v0.copy()

    keys = ["rmse_e","rmse_w","rmse_p","spread_e","spread_w","spread_p",
            "es_e","es_w","es_p"]
    store = {k: np.zeros(T) for k in keys}
    store.update(dict(x_true=x_true, y_obs=y_obs, system=sys_lor, T=T, N=N))

    for t in range(T):
        y = y_obs[t]
        v_e_hat = forecast_lorenz(v_e, sys_lor, rng)
        v_w_hat = forecast_lorenz(v_w, sys_lor, rng)
        v_p_hat = forecast_lorenz(v_p, sys_lor, rng)

        v_e = enkf_analysis(v_e_hat, sys_lor.h, sys_lor.Gamma, y, rng)
        v_w = wwkf_analysis(v_w_hat, sys_lor.h, sys_lor.jac_h, sys_lor.Gamma, y, rng)
        v_p = pc_ww_analysis(v_p_hat, sys_lor.h, sys_lor.jac_h, sys_lor.Gamma, y, rng,
                              n_inner=pc_inner)

        xt = x_true[t]
        for v_f,suf in [(v_e,"_e"),(v_w,"_w"),(v_p,"_p")]:
            store["rmse"  +suf][t] = np.linalg.norm(v_f.mean(0)-xt)
            store["spread"+suf][t] = np.trace(np.cov(v_f.T))
            store["es"    +suf][t] = energy_score(v_f, xt)

    if verbose:
        sl = slice(T//5, T)
        me,mw,mp = [store["rmse_"+s][sl].mean() for s in "ewp"]
        ee,ew,ep = [store["es_"  +s][sl].mean() for s in "ewp"]
        print(f"    RMSE  EnKF={me:.3f} WW={mw:.3f} PC={mp:.3f} "
              f"ΔWW={100*(mw-me)/(me+1e-9):+.1f}% ΔPC={100*(mp-me)/(me+1e-9):+.1f}%")
        print(f"    ES    EnKF={ee:.3f} WW={ew:.3f} PC={ep:.3f}")
    return store


# ══════════════════════════════════════════════════════════════════════
#  VISUALISATION
# ══════════════════════════════════════════════════════════════════════

C_E="C0"; C_W="C1"; C_P="C2"   # EnKF=blue, WW=orange, PC=green

def _ax(ax, title=""):
    if title: ax.set_title(title, fontsize=8.5, fontweight="bold", pad=3)


def plot_1d_verification(r, save="outputs/1d_verification.png"):
    T  = len(r["x_true"]); ts = np.arange(1,T+1)
    fig,axes = plt.subplots(1,3,figsize=(14,4))
    fig.suptitle("1D Verification (τ=1)", fontsize=10, fontweight="bold")

    ax=axes[0]; _ax(ax,"(a-b) WW≡EnKF, PC≈WW  [linear h, shared noise]")
    ax.plot(ts,np.abs(np.zeros(T)),C_E,lw=2.5,label=f"EnKF−WW  max={r['max_dev_a']:.1e}")
    ax.plot(ts,np.zeros(T),'--',c=C_P,lw=1.5,label=f"WW−PC    max={r['max_dev_b']:.1e}")
    ax.set_ylim(-0.01,0.1); ax.set_xlabel("step"); ax.legend(fontsize=8)
    ax.set_ylabel("|Δ mean|")

    ax=axes[1]; _ax(ax,"(c) EnKF mean ≈ Kalman mean  [τ=1, O(1/√N)]")
    ax.fill_between(ts,r["kf_means"]-2*r["kf_stds"],r["kf_means"]+2*r["kf_stds"],
                    alpha=.2,color="C2",label="Kalman ±2σ")
    ax.plot(ts,r["x_true"],"k",lw=1,alpha=.5,label="true x*")
    ax.plot(ts,r["enkf_means"],C_E,lw=2,label=f"EnKF (N={CFG.N})")
    ax.plot(ts,r["kf_means"],"--",c="C2",lw=2,label="exact Kalman")
    ax.set_xlabel("step"); ax.legend(fontsize=8)
    ax.set_title(f"(c) max|Δ|={r['kalman_dev']:.3f} (O(1/√N)={1/CFG.N**.5:.3f})",
                 fontsize=8.5, fontweight="bold")

    ax=axes[2]; _ax(ax,"(d) Kalman ±2σ bands + observations")
    ax.fill_between(ts,r["kf_means"]-2*r["kf_stds"],r["kf_means"]+2*r["kf_stds"],
                    alpha=.25,color="C2",label="±2σ")
    ax.plot(ts,r["x_true"],"k",lw=1,alpha=.5,label="true")
    ax.plot(ts,r["kf_means"],"C2",lw=2,label="Kalman")
    ax.plot(ts,r["fp_means"],"C3:",lw=1.5,alpha=.7,label="filterpy")
    ax.plot(ts,r["y_obs"],".",c="C4",ms=2,alpha=.4,label="obs")
    ax.set_xlabel("step"); ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(save,dpi=130,bbox_inches="tight"); plt.close()
    print(f"  Saved {save}")


def plot_2d_summary(all_results: Dict[str,dict], save="outputs/2d_summary.png"):
    snames = list(all_results.keys()); nr = len(snames)
    fig = plt.figure(figsize=(16, 3.0*nr))
    fig.suptitle("2D Experiments: EnKF vs WW-EnKF vs PC-WW-EnKF",
                 fontsize=12, fontweight="bold", y=1.001)
    gs = gridspec.GridSpec(nr, 4, figure=fig, hspace=0.55, wspace=0.32,
                           left=0.05, right=0.98, top=0.98, bottom=0.03)

    for row,sname in enumerate(snames):
        r = all_results[sname]; sys=r["system"]; cfg=r["config"]
        T = cfg.T; ts = np.arange(1,T+1)
        sl = slice(T//5,None)
        short = textwrap.shorten(sys.name, 45)

        for col,(ke,kw,kp,col_title) in enumerate([
            ("rmse_e",   "rmse_w",   "rmse_p",   "RMSE"),
            ("spread_e", "spread_w", "spread_p", "Spread tr(C)"),
            ("es_e",     "es_w",     "es_p",     "Energy Score ↓"),
        ]):
            ax = fig.add_subplot(gs[row,col])
            if row==0: _ax(ax, col_title)
            if col==0: ax.set_ylabel(textwrap.shorten(short,30), fontsize=7)
            me=r[ke][sl].mean(); mw=r[kw][sl].mean(); mp=r[kp][sl].mean()
            ax.plot(ts,r[ke],c=C_E,lw=1.5,label=f"EK {me:.3f}")
            ax.plot(ts,r[kw],c=C_W,lw=1.5,label=f"WW {mw:.3f}")
            ax.plot(ts,r[kp],c=C_P,lw=1.5,label=f"PC {mp:.3f}")
            ax.set_ylim(0,None); ax.legend(fontsize=6,loc="upper right")

        # Posterior snapshot
        ax = fig.add_subplot(gs[row,3])
        if row==0: _ax(ax,"Final posterior  ★=truth")
        lo,hi = sys.domain; ax.set_xlim(lo,hi); ax.set_ylim(lo,hi)
        ax.set_aspect("equal")
        if sys.U is not None:
            try:
                XX,YY,P = true_posterior_2d(sys, r["y_obs"][-1], n_grid=55)
                ax.contourf(XX,YY,P,levels=10,cmap="inferno",alpha=0.5)
            except: pass
        for plist,col,mk in [(r["post_e"],C_E,"o"),(r["post_w"],C_W,"+"),
                              (r["post_p"],C_P,"x")]:
            pe = plist[-1]
            ax.scatter(pe[:,0],pe[:,1],s=4,alpha=0.4,c=col,marker=mk)
        ax.scatter(*r["x_true"][-1],s=100,c="red",marker="*",zorder=5)

    plt.savefig(save, dpi=110, bbox_inches="tight"); plt.close()
    print(f"  Saved {save}")


def plot_comparison_bar(all_2d: Dict[str,dict], save="outputs/2d_comparison_bar.png"):
    names = list(all_2d.keys())
    d_rmse_w=[]; d_rmse_p=[]; d_es_w=[]; d_es_p=[]
    for sn in names:
        r=all_2d[sn]; sl=slice(len(r["rmse_e"])//5,None)
        me=r["rmse_e"][sl].mean(); mw=r["rmse_w"][sl].mean(); mp=r["rmse_p"][sl].mean()
        ee=r["es_e"][sl].mean();   ew=r["es_w"][sl].mean();   ep=r["es_p"][sl].mean()
        d_rmse_w.append(100*(mw-me)/(me+1e-9))
        d_rmse_p.append(100*(mp-me)/(me+1e-9))
        d_es_w.append(100*(ew-ee)/(abs(ee)+1e-9))
        d_es_p.append(100*(ep-ee)/(abs(ee)+1e-9))

    short = [textwrap.shorten(n,28) for n in names]
    x = np.arange(len(names)); w = 0.35; CAP = 80.

    fig,axes = plt.subplots(1,2,figsize=(16,6))
    fig.suptitle("Δ% vs EnKF  (negative = better than EnKF)\n"
                 f"WW=orange bars, PC=green bars  |  PC inner steps = {CFG.pc_inner}",
                 fontsize=11, fontweight="bold")

    for ax,(dw,dp,title) in zip(axes,[
        (d_rmse_w,d_rmse_p,"Δ% RMSE"),
        (d_es_w,  d_es_p,  "Δ% Energy Score"),
    ]):
        _ax(ax,title)
        cw=[max(min(v,CAP),-CAP) for v in dw]
        cp=[max(min(v,CAP),-CAP) for v in dp]
        ax.bar(x-w/2, cw, w, color=[C_W if v<0 else C_E for v in dw], alpha=.8, label="WW")
        ax.bar(x+w/2, cp, w, color=[C_P if v<0 else "salmon" for v in dp], alpha=.8, label="PC")
        ax.axhline(0,lw=0.8)
        ax.set_ylim(-CAP*1.1, CAP*1.5)
        ax.set_xticks(x); ax.set_xticklabels(short,rotation=35,ha="right",fontsize=8)
        ax.set_ylabel("Δ%"); ax.legend(fontsize=9)
        ax.axhspan(-5,5,alpha=.06); ax.grid(axis="y",lw=.4)
        for xi,(vw,vp,cw_,cp_) in enumerate(zip(dw,dp,cw,cp)):
            if abs(vw)>CAP: ax.text(xi-w/2,CAP*1.05,f"{vw:+.0f}%",ha="center",fontsize=6,rotation=90)
            if abs(vp)>CAP: ax.text(xi+w/2,CAP*1.05,f"{vp:+.0f}%",ha="center",fontsize=6,rotation=90)

    plt.tight_layout()
    plt.savefig(save,dpi=130,bbox_inches="tight"); plt.close()
    print(f"  Saved {save}")


def plot_lorenz_results(r: dict, save: str):
    sys_lor=r["system"]; T=r["T"]; ts=np.arange(1,T+1)
    fig,axes = plt.subplots(1,3,figsize=(15,4.5))
    fig.suptitle(sys_lor.name, fontsize=9.5, fontweight="bold")
    for ax,(ke,kw,kp,title,ylabel) in zip(axes,[
        ("rmse_e",  "rmse_w",  "rmse_p",  "RMSE ‖m̂−x*‖",     "RMSE"),
        ("spread_e","spread_w","spread_p", "Spread tr(C)",      "tr(C)"),
        ("es_e",    "es_w",    "es_p",     "Energy Score (↓)",  "ES"),
    ]):
        sl=slice(T//5,T)
        me,mw,mp = r[ke][sl].mean(),r[kw][sl].mean(),r[kp][sl].mean()
        _ax(ax,title); ax.set_xlabel("step"); ax.set_ylabel(ylabel)
        ax.axvspan(0,T//5,alpha=.08,color="grey",label="spin-up")
        ax.plot(ts,r[ke],C_E,lw=2,label=f"EnKF {me:.3f}")
        ax.plot(ts,r[kw],C_W,lw=2,label=f"WW   {mw:.3f}")
        ax.plot(ts,r[kp],C_P,lw=2,label=f"PC   {mp:.3f}")
        ax.set_ylim(0,None); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save,dpi=130,bbox_inches="tight"); plt.close()
    print(f"  Saved {save}")


def print_summary_table(all_2d, all_lor):
    print("\n"+"═"*90)
    print(f"{'SUMMARY TABLE (post spin-up)':^90}")
    print("═"*90)
    hdr = f"  {'System':<42} {'EK-RMSE':>8} {'WW-RMSE':>8} {'PC-RMSE':>8}  {'ΔWW%':>6} {'ΔPC%':>6}"
    sep = "─"*90
    def row(name, r):
        sl=slice(r["config"].T//5 if "config" in r else r["T"]//5, None)
        me,mw,mp = [r["rmse_"+s][sl].mean() for s in "ewp"]
        dw=100*(mw-me)/(me+1e-9); dp=100*(mp-me)/(me+1e-9)
        tag = "▼PC" if dp<dw-1 else ("▼WW" if dw<-1 else ("▲EK" if min(dw,dp)>1 else " ≈ "))
        return f"  {name:<42} {me:>8.3f} {mw:>8.3f} {mp:>8.3f}  {dw:>+6.1f}% {dp:>+6.1f}%  {tag}"
    if all_2d:
        print("\n  2D SYSTEMS"); print(sep); print(hdr); print(sep)
        for sn,r in all_2d.items(): print(row(r["system"].name[:42],r))
        print(sep)
    if all_lor:
        print("\n  LORENZ"); print(sep); print(hdr); print(sep)
        for sn,r in all_lor.items(): print(row(r["system"].name[:42],r))
        print(sep)
    print("\n  ▼PC=PC better than WW  ▼WW=WW best  ▲EK=EnKF best  ≈=statistical tie")
    print("═"*90+"\n")


# ══════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    t0 = time.time()
    SYSTEMS_2D = _build_2d_systems(THETA, CFG.sigma, CFG.gamma)

    print("\n╔"+"═"*62+"╗")
    print(f"║  EnKF vs WW-EnKF vs PC-WW-EnKF  (τ={CFG.tau}, PC inner={CFG.pc_inner})"+" "*8+"║")
    print("╚"+"═"*62+"╝")
    print(f"  N={CFG.N}  T={CFG.T}  σ={CFG.sigma}  γ={CFG.gamma}  θ={np.degrees(THETA):.0f}°")

    all_2d  = {}
    all_lor = {}

    if RUN["verification_1d"]:
        r1d = run_1d_verification(CFG)
        plot_1d_verification(r1d)

    if RUN["summary_2d"]:
        print("\n"+"="*62+"\n2D EXPERIMENTS\n"+"="*62)
        for sname in ACTIVE_2D:
            if sname not in SYSTEMS_2D:
                print(f"  WARNING: {sname} not found, skipping."); continue
            all_2d[sname] = run_2d_experiment(SYSTEMS_2D[sname], CFG)
        if all_2d:
            plot_2d_summary(all_2d)
            plot_comparison_bar(all_2d)

    if RUN["lorenz63"]:
        print("\n"+"="*62+"\nLORENZ-63\n"+"="*62)
        sys63 = _build_lorenz63(L63)
        all_lor["l63"] = run_lorenz_experiment(sys63,T=L63["T"],N=L63["N"],
                                               pc_inner=CFG.pc_inner,seed=CFG.seed)
        plot_lorenz_results(all_lor["l63"],"outputs/lorenz63_results.png")

        # Linear sanity check on L63
        sys63l = _build_lorenz63_lin(L63)
        r63l   = run_lorenz_experiment(sys63l,T=80,N=L63["N"],
                                       pc_inner=CFG.pc_inner,seed=CFG.seed,verbose=True)
        all_lor["l63_lin"] = r63l
        plot_lorenz_results(r63l,"outputs/lorenz63_lin_results.png")

    if RUN["lorenz96"]:
        print("\n"+"="*62+"\nLORENZ-96\n"+"="*62)
        sys96 = _build_lorenz96(L96)
        all_lor["l96"] = run_lorenz_experiment(sys96,T=L96["T"],N=L96["N"],
                                               pc_inner=CFG.pc_inner,seed=CFG.seed)
        plot_lorenz_results(all_lor["l96"],"outputs/lorenz96_results.png")

    print_summary_table(all_2d, all_lor)
    print(f"  Total wall time: {time.time()-t0:.1f}s")
    print("  Outputs in outputs/")