"""
Deriving and correcting wwkf_step_1d from eq. 3.3
===================================================

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 1 — The variational problem  (notes eq. 3.2)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The WW-EnKF minimises:

    π̃_τ = argmin_μ   W²_{2,[∇²U]⁻¹}(μ|π_p)
                      ─────────────────────── + ½ ∫ |h(x) + τ^{-½}η - z*|²_Γ dμ
                              2τ

The key change from standard EnKF is:
  • Replace W_{2,C_p}  (global covariance as metric weight)
  • with   W_{2,[∇²U]⁻¹}  (local Hessian as metric weight, position-dependent)

The observation is perturbed by τ^{-½}η, η ~ N(0,Γ), for the same reason as
in the standard EnKF perturbed-observations trick: prevent ensemble collapse.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 2 — Euler-Lagrange equation  (Lemma 1.1 + eq. 1.7)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

For the position-dependent weight M(y) = [∇²U(y)]⁻¹, Lemma 1.1 / eq. 1.7
gives the EL equation for the OT map T^{π_p}_{π̃_τ} that maps FROM posterior
particles x ~ π̃_τ TO prior particles y ~ π_p:

    T^{π_p}_{π̃_τ}(x) - x
    ───────────────────── = M(T^{π_p}_{π̃_τ}(x)) · ∇V(x)
             τ

where V(x) = ½|Hx - z̃*|²_Γ  (with z̃* = z* - τ^{-½}η the perturbed obs)
and M evaluated at the IMAGE point (the prior particle y = T^{π_p}_{π̃_τ}(x)).

Setting y = T^{π_p}_{π̃_τ}(x) (the prior particle), ∇V(x) = H^T Γ⁻¹(Hx - z̃*):

    y - x
    ─────  =  [∇²U(y)]⁻¹ H^T Γ⁻¹ (Hx - z̃*)               ... (EL)
      τ

So the backward map is:  y = x + τ [∇²U(y)]⁻¹ H^T Γ⁻¹ (Hx - z̃*)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 3 — Invert (EL) to get the FORWARD update rule
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

We KNOW prior particles x_p ~ π_p.  We want posterior particles x ~ π̃_τ.
The backward map gives: x_p = x + τ [∇²U(x_p)]⁻¹ H^T Γ⁻¹ (Hx - z̃*)

        (Note: Hessian evaluated at x_p, the PRIOR particle — this is key)

Let C_i = [∇²U(x_p^{(i)})]⁻¹ (per-particle, known from prior).  Rearrange:

    x_p = x + τ C_i H^T Γ⁻¹ H x  -  τ C_i H^T Γ⁻¹ z̃*
    x_p = (I + τ C_i H^T Γ⁻¹ H) x  -  τ C_i H^T Γ⁻¹ z̃*

Solve for x (the posterior particle):

    (I + τ C_i H^T Γ⁻¹ H) x = x_p + τ C_i H^T Γ⁻¹ z̃*

Apply Woodbury  (I + τ C_i H^T Γ⁻¹ H)⁻¹ = I - τ C_i H^T (τ H C_i H^T + Γ)⁻¹ H
and the identity  Γ⁻¹ - τ(τHC_iH^T + Γ)⁻¹ HC_iH^T Γ⁻¹ = (τHC_iH^T + Γ)⁻¹
(notes eq. 2.9):

    x = x_p  +  τ C_i H^T (τ H C_i H^T + Γ)⁻¹ (z̃* - H x_p)

Substituting back z̃* = z* - τ^{-½} η :

┌─────────────────────────────────────────────────────────────────────┐
│  x = x_p + τ C_i H^T (τ H C_i H^T + Γ)⁻¹ (z* - (H x_p + τ^{-½}η))  │
│                                                              (eq. 3.3)│
└─────────────────────────────────────────────────────────────────────┘

where  C_i = [∇²U(x_p^{(i)})]⁻¹,   η ~ N(0, Γ)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 4 — Scalar 1D specialisation
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

In 1D with LINEAR observation h(x) = x (so H=1):

  C_i = 1/U''(x_p^{(i)}),   Γ = γ²,   η ~ N(0, γ²)

  K_i = τ C_i / (τ C_i + γ²) = τ/U''  / (τ/U'' + γ²)

  x_i = x_p^{(i)} + K_i · (z* - (x_p^{(i)} + τ^{-½} η_i))

For NONLINEAR h, the notes give only the general EL equation, not a
closed-form forward map.  We approximate by local linearisation:
  replace H → h'(x_p^{(i)}) at each particle.

This gives the extended form:

  K_i  = τ C_i h'(x_p^{(i)}) / (τ h'(x_p^{(i)})² C_i  +  γ²)
  x_i  = x_p^{(i)} + K_i · (z* - (h(x_p^{(i)}) + τ^{-½} η_i))

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 5 — What is  z*  in terms of discrete observations?
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The notes (section 2.1) connect their z* to the discrete observation y_n via:

    z* = y_n / τ            (rescaling: H→τH, Γ→τΓ, y_n→τz*)

Because observations are generated as  y_n = h(x*) + γ ε  (noise std γ),
while z* = h(x*) + τ^{-½} η  has noise std  γ/√τ.

So in code, using discrete y_j with fixed noise std γ and general τ:
    z* should be  y_j / τ  (not y_j directly)

The full innovation in terms of y_j is:

    z* - (h(x_p) + τ^{-½} η)  =  y_j/τ - h(x_p) - η/√τ
                                =  (y_j - τ h(x_p) - √τ η) / τ

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 6 — Converting eq. 3.3 to code, line by line
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Math symbol          →  Code

x_p^{(i)}           →  v_hat[i]          (prior particle i, after dynamics)
C_i = 1/U''(x_p^{(i)}) →  Cp_i = 1.0 / max(d2U(v_hat), eps)
h'(x_p^{(i)})       →  dh_i = sys.dh(v_hat)
H (linearised)       →  dh_i              (local Jacobian per particle)
Γ (obs cov)          →  cfg.gamma**2      (variance, since std=gamma)
η ~ N(0, Γ)          →  eta = normal(0, cfg.gamma, N)   [variance γ²  ✓]
τ^{-½} η             →  eta * sqrt(tau)   [NOT eta/sqrt(tau) — see bug below]
z* (from y_j)        →  y_j / cfg.tau
K_i gain formula:
  τ C_i h'_i / (τ h'_i² C_i + Γ) → tau*Cp_i*dh_i / (tau*dh_i**2*Cp_i + gamma**2)
update:
  v_hat + K_i * (z* - (h(v_hat) + τ^{-½} η))

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 7 — TWO BUGS in the original code
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

BUG 1 — z* not rescaled:  uses yj directly instead of yj/tau
────────────────────────────────────────────────────────────
Original:  innov = yj         - (hv + eta / sqrt(tau))
Fixed:     innov = yj/tau     - (hv + eta / sqrt(tau))
        or innov = (yj - tau*hv - sqrt(tau)*eta) / tau    # equivalent

When tau=1 these are identical; when tau<1 the original over-estimates
the observation strength because it uses y_j (noise std γ) as if it were
z* (which has noise std γ/√τ).

BUG 2 — EnKF and WW-EnKF use inconsistent tau
──────────────────────────────────────────────
EnKF gain (original):  C_vh / (C_hh + gamma²)          # implicitly tau=1
WW   gain (original):  tau*Cp_i*dh_i / (tau*dh_i²*Cp_i + gamma²)  # uses tau

For a fair comparison, EnKF should also use tau:
  K_enkf = tau * C_vh / (tau * C_hh + gamma²)
  innov  = yj/tau - (hv + eta/sqrt(tau))

At tau=1 this is exactly the original EnKF.  At tau<1 both filters take
smaller, more conservative steps consistently.

Numerical check (tau=0.3, gamma=0.4, d2U=2, dh=0.8):
  EnKF gain (tau=1 implicit):  0.8333
  WW   gain (tau=0.3):         0.4687   ← 56% of EnKF step — unfair!
  WW   innovation noise std:   0.7303   ← 1.83x EnKF's 0.4000

This means at tau=0.3, WW takes a smaller step toward the obs AND adds
more noise, biasing the posterior toward the prior with inflated variance.
"""

import numpy as np


def enkf_step_1d_corrected(v: np.ndarray, sys, cfg, yj: float) -> np.ndarray:
    """
    Standard EnKF — corrected to use explicit tau.

    Gain:      K = τ C_vh / (τ C_hh + γ²)
    Innovation: y_j/τ - (h(v̂) + τ^{-½} η)    η ~ N(0,γ²)

    At τ=1 this is identical to the original enkf_step_1d.
    """
    N   = len(v)
    xi  = np.random.normal(0, cfg.sigma, N)
    eta = np.random.normal(0, cfg.gamma, N)   # η ~ N(0, γ²)

    v_hat = sys.Psi(v) + xi
    hv    = sys.h(v_hat)

    m_v   = v_hat.mean();  m_h = hv.mean()
    dv    = v_hat - m_v;   dh  = hv - m_h

    C_vh  = (dv @ dh) / N
    C_hh  = (dh @ dh) / N

    # τ-scaled gain  (eq. 2.11)
    K     = cfg.tau * C_vh / (cfg.tau * C_hh + cfg.gamma**2)

    # innovation: z* - (h(v̂) + τ^{-½}η)  where z* = y_j/τ
    innov = yj / cfg.tau - (hv + eta / np.sqrt(cfg.tau))

    return v_hat + K * innov


def wwkf_step_1d_corrected(v: np.ndarray, sys, cfg, yj: float) -> np.ndarray:
    """
    WW-EnKF — corrected implementation of eq. 3.3.

    Derivation summary:
      • Variational problem (3.2): replace W_{2,C_p} with W_{2,[∇²U]⁻¹}
      • EL equation (Lemma 1.1 / eq. 1.7): backward map from posterior→prior
            (y - x)/τ = [∇²U(y)]⁻¹ H^T Γ⁻¹ (Hx - z̃*)     where y=T(x)=prior
      • Invert via Woodbury to get forward map (prior→posterior):
            x_i = x_p + τ C_i H_i^T (τ H_i C_i H_i^T + Γ)⁻¹ (z* - (H_i x_p + τ^{-½}η))
        where C_i = [∇²U(x_p^{(i)})]⁻¹,  H_i = h'(x_p^{(i)}) (local Jacobian)

    Scalar 1D, nonlinear h (local linearisation: H_i → h'(v̂_i)):

      Cp_i  =  1 / U''(v̂_i)
      dh_i  =  h'(v̂_i)
      K_i   =  τ Cp_i dh_i / (τ dh_i² Cp_i + γ²)         ← per-particle gain
      z*    =  y_j / τ                                      ← FIX 1 (was yj)
      innov =  z* - (h(v̂_i) + τ^{-½} η_i)
            =  y_j/τ - h(v̂_i) - η_i/√τ
      x_i   =  v̂_i + K_i · innov
    """
    N   = len(v)
    eps = 1e-4   # Hessian floor (keep C_i bounded)

    xi  = np.random.normal(0, cfg.sigma, N)
    eta = np.random.normal(0, cfg.gamma, N)   # η ~ N(0, γ²)

    v_hat = sys.Psi(v) + xi          # x_p^{(i)}: prior particles after dynamics
    hv    = sys.h(v_hat)             # h(x_p^{(i)})

    # ── per-particle local covariance  C_i = [∇²U(x_p)]⁻¹ ──────────────────
    hess  = sys.d2U(v_hat)           # U''(x_p^{(i)}),  shape (N,)
    Cp_i  = 1.0 / np.maximum(hess, eps)

    # ── per-particle local Jacobian  H_i = h'(x_p^{(i)}) ────────────────────
    dh_i  = sys.dh(v_hat)            # h'(x_p^{(i)}),  shape (N,)

    # ── per-particle Kalman gain  (eq. 3.3 scalar) ───────────────────────────
    #   K_i = τ C_i H_i / (τ H_i² C_i + Γ)
    K_i   = (cfg.tau * Cp_i * dh_i) / (cfg.tau * dh_i**2 * Cp_i + cfg.gamma**2)

    # ── innovation  z* - (h(x_p) + τ^{-½} η) ────────────────────────────────
    #   z* = y_j / τ   (discrete obs rescaled to notes' observation rate)
    #
    #   ORIGINAL BUG: used  yj - (hv + eta/sqrt(tau))
    #                 i.e. treated y_j as z* directly (wrong for τ≠1)
    #   CORRECTED:    yj/tau - (hv + eta/sqrt(tau))
    #
    innov = yj / cfg.tau - (hv + eta / np.sqrt(cfg.tau))

    return v_hat + K_i * innov


# ── verify the two fixes restore the τ=1 equivalence with standard EnKF ──────

def _verify_tau1_equivalence():
    """
    At τ=1 and Gaussian prior (d2U = const = 1/Cp):
      • WW gain  = Cp * dh / (dh² * Cp + γ²)
      • EnKF gain = C_vh / (C_hh + γ²)
    For a Gaussian prior C_vh = Cp*dh, C_hh = dh²*Cp (exactly), so they match.

    Also at τ=1: innov = yj - hv - eta  (no scaling) — matches standard EnKF.
    """
    import sys as _sys
    from dataclasses import dataclass

    np.random.seed(0)

    @dataclass
    class DummyCfg:
        tau: float = 1.0
        sigma: float = 0.1
        gamma: float = 0.4
        N: int = 500

    class DummySys:
        # Gaussian prior U=x²/2, d2U=1, linear h=x
        Psi  = staticmethod(lambda x: x)
        U    = staticmethod(lambda x: 0.5*x**2)
        dU   = staticmethod(lambda x: x)
        d2U  = staticmethod(lambda x: np.ones_like(np.asarray(x, float)))
        h    = staticmethod(lambda x: x)
        dh   = staticmethod(lambda x: np.ones_like(np.asarray(x, float)))

    cfg = DummyCfg()
    sys = DummySys()
    N   = cfg.N

    # Initial ensemble from N(0,1)
    v   = np.random.randn(N)
    yj  = 0.8   # scalar observation

    np.random.seed(1)
    v_enkf = enkf_step_1d_corrected(v.copy(), sys, cfg, yj)

    np.random.seed(1)
    v_ww   = wwkf_step_1d_corrected(v.copy(), sys, cfg, yj)

    print(f"τ=1 equivalence check  (Gaussian prior, linear h)")
    print(f"  EnKF posterior mean  : {v_enkf.mean():.6f}")
    print(f"  WW   posterior mean  : {v_ww.mean():.6f}")
    print(f"  EnKF posterior std   : {v_enkf.std():.6f}")
    print(f"  WW   posterior std   : {v_ww.std():.6f}")
    print(f"  |Δmean| = {abs(v_enkf.mean()-v_ww.mean()):.6f}  (should be ~0)")
    print(f"  |Δstd|  = {abs(v_enkf.std() -v_ww.std() ):.6f}  (should be ~0)")


if __name__ == "__main__":
    _verify_tau1_equivalence()

    print()
    print("Gain and noise comparison at tau=0.3:")
    tau = 0.3; gamma = 0.4; d2U = 2.0; dh = 0.8
    Cp = 1.0/d2U
    K_old_ww  = (tau*Cp*dh) / (tau*dh**2*Cp + gamma**2)
    K_new_ww  = (tau*Cp*dh) / (tau*dh**2*Cp + gamma**2)  # gain unchanged
    K_enkf    = (Cp*dh) / (dh**2*Cp + gamma**2)           # tau=1 EnKF
    K_enkf_t  = (tau*Cp*dh) / (tau*dh**2*Cp + gamma**2)  # tau-scaled EnKF
    print(f"  Old EnKF gain (tau=1 implicit) : {K_enkf:.4f}")
    print(f"  New EnKF gain (tau-scaled)     : {K_enkf_t:.4f}")
    print(f"  WW   gain                      : {K_new_ww:.4f}  ← same as tau-EnKF now")
    print(f"")
    print(f"  Old WW innov noise std  = gamma/sqrt(tau)  = {gamma/np.sqrt(tau):.4f}")
    print(f"  New WW innov: z*=yj/tau, so obs contribution = yj/tau vs yj (larger signal)")
    print(f"  Net: innovation signal/noise ratio is now consistent with EnKF")