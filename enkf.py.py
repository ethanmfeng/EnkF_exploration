#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr  3 12:09:29 2026

@author: ethanfeng
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from numpy import random

mu, sigma = 0, 0.1
s = random.normal(mu, sigma, 1000)
print(s.size)
count, bins, ignored = plt.hist(s, 30, density=True)
plt.plot(bins, 1/(sigma * np.sqrt(2 * np.pi)) *
               np.exp( - (bins - mu)**2 / (2 * sigma**2) ),
         linewidth=2, color='r')
plt.show()

# TODO
# code up standard EnKF
# figure out how the convex function U is connected to the filtering problem 

def enkf(Psi, Sigma, Gamma, N, h, m0, Y):
    """
    Parameters
    ----------
    Psi : Forward dynamics
    Sigma : Dynamics variance/noise
    Gamma : Observation noise
    N : number of particles
    h : observation operator
    m0 : particles
    Y : observations/data 

    Returns
    -------
    v: final posterior distr. of particles

    """
    def _enkf_iteration(vj, yj):
        # predict
        xi    = random.normal(0, Sigma, N)   # dynamics noise,     shape (N,)
        eta   = random.normal(0, Gamma, N)   # observation noise,  shape (N,)
 
        v_hat = Psi(vj) + xi                    # propagated ensemble, shape (N,)
        y_hat = h(v_hat) + eta                  # perturbed obs,       shape (N,)
 
        # ensemble means 
        m_hat = np.mean(v_hat)                  # scalar
        h_hat = np.mean(h(v_hat))               # scalar
 
        # empirical covariances 
        dv   = v_hat - m_hat                    # deviations, shape (N,)
        dh   = h(v_hat) - h_hat                 # deviations, shape (N,)
        C_vh = (dv @ dh) / N                    # cross-covariance,   scalar
        C_hh = (dh @ dh) / N                    # obs-space variance, scalar
        C_yy = C_hh + Gamma**2                  # add obs noise variance
 
        # Kalman gain & update
        K    = C_vh / C_yy                      # scalar gain
        v_p1 = v_hat + K * (yj - y_hat)        # updated ensemble, shape (N,)
 
        return v_p1
    
    v = random.normal(m0, Gamma)
    for yj in Y:
        v = _enkf_iteration(v, yj)
    
    return v


# test our implementation of EnKF against filterpy's

import unittest
from filterpy.kalman import EnsembleKalmanFilter
 
 
def make_linear_system(F=1.0, H=1.0, Q=0.1, R=0.5, T=30, seed=0):
    """Generate ground truth + noisy observations for a 1-D linear system."""
    rng = np.random.default_rng(seed)
    x = np.zeros(T)
    y = np.zeros(T)
    x[0] = 0.0
    for t in range(1, T):
        x[t] = F * x[t-1] + rng.normal(0, Q)
    y = H * x + rng.normal(0, R, T)
    return x, y
 
 
class TestEnKF(unittest.TestCase):
 
    def setUp(self):
        np.random.seed(42)
        self.F   = 1.0    # dynamics multiplier
        self.H   = 1.0    # observation multiplier
        self.Q   = 0.1    # dynamics noise std
        self.R   = 0.5    # observation noise std
        self.N   = 200    # ensemble size
        self.T   = 50
        self.x_true, self.Y = make_linear_system(
            self.F, self.H, self.Q, self.R, self.T, seed=0
        )
 
    # ------------------------------------------------------------------
    # Helper: run FilterPy EnKF and return the mean estimate at each step
    # ------------------------------------------------------------------
    def _run_filterpy(self):
        def hx(x):  return np.array([self.H * x[0]])
        def fx(x, dt): return np.array([self.F * x[0]])
 
        fkf = EnsembleKalmanFilter(x=np.array([0.0]), P=np.eye(1),
                                   dim_z=1, dt=1.0,
                                   N=self.N, hx=hx, fx=fx)
        fkf.Q = np.array([[self.Q**2]])
        fkf.R = np.array([[self.R**2]])
 
        means = []
        for yj in self.Y:
            fkf.predict()
            fkf.update(np.array([yj]))
            means.append(fkf.x[0])
        return np.array(means)
 
    # ------------------------------------------------------------------
    # Helper: run our EnKF and return the ensemble mean at each step
    # ------------------------------------------------------------------
    def _run_our_enkf_stepwise(self):
        Psi = lambda v: self.F * v
        h   = lambda v: self.H * v
 
        v = np.random.normal(0.0, self.Q, self.N)
        means = []
        for yj in self.Y:
            xi    = np.random.normal(0, self.Q, self.N)
            eta   = np.random.normal(0, self.R, self.N)
            v_hat = Psi(v) + xi
            y_hat = h(v_hat) + eta
            dv    = v_hat - np.mean(v_hat)
            dh    = h(v_hat) - np.mean(h(v_hat))
            C_vh  = (dv @ dh) / self.N
            C_hh  = (dh @ dh) / self.N
            C_yy  = C_hh + self.R**2
            K     = C_vh / C_yy
            v     = v_hat + K * (yj - y_hat)
            means.append(np.mean(v))
        return np.array(means)
 
    # ── Test 1: final ensemble mean is close to the final true state ──
    def test_final_mean_close_to_truth(self):
        Psi = lambda v: self.F * v
        h   = lambda v: self.H * v
        v_final = enkf(Psi, self.Q, self.R, self.N, h, 0.0, self.Y)
        err = abs(np.mean(v_final) - self.x_true[-1])
        print(f"\n[test_final_mean_close_to_truth] error = {err:.4f}")
        self.assertLess(err, 1.0,
            "Final ensemble mean should be within 1.0 of true state")
 
    # ── Test 2: RMSE of our filter vs FilterPy must be similar ──────
    def test_rmse_comparable_to_filterpy(self):
        np.random.seed(42)
        our_means  = self._run_our_enkf_stepwise()
        fp_means   = self._run_filterpy()
 
        our_rmse = np.sqrt(np.mean((our_means - self.x_true)**2))
        fp_rmse  = np.sqrt(np.mean((fp_means  - self.x_true)**2))
        ratio    = our_rmse / (fp_rmse + 1e-9)
 
        print(f"\n[test_rmse_comparable_to_filterpy]"
              f" our={our_rmse:.4f}  filterpy={fp_rmse:.4f}  ratio={ratio:.2f}")
        self.assertLess(ratio, 3.0,
            "Our RMSE should be within 3× of FilterPy's RMSE")
 
    # ── Test 3: ensemble spread (std) should be non-trivial ─────────
    def test_ensemble_spread(self):
        Psi = lambda v: self.F * v
        h   = lambda v: self.H * v
        v_final = enkf(Psi, self.Q, self.R, self.N, h, 0.0, self.Y)
        spread = np.std(v_final)
        print(f"\n[test_ensemble_spread] std = {spread:.4f}")
        self.assertGreater(spread, 1e-6,
            "Ensemble should not collapse to a single point")
        self.assertLess(spread, 5.0,
            "Ensemble should not explode")
 
    # ── Test 4: filter with zero obs noise → very tight posterior ───
    def test_low_obs_noise_tight_posterior(self):
        Psi = lambda v: self.F * v
        h   = lambda v: self.H * v
        # near-perfect observations
        _, Y_clean = make_linear_system(self.F, self.H, self.Q, 1e-3, self.T, seed=1)
        v_final = enkf(Psi, self.Q, 1e-3, self.N, h, 0.0, Y_clean)
        spread = np.std(v_final)
        print(f"\n[test_low_obs_noise_tight_posterior] spread = {spread:.6f}")
        self.assertLess(spread, 0.1,
            "With near-perfect obs the posterior should be very concentrated")
 
    # ── Test 5: constant signal → filter should track it ────────────
    def test_constant_signal(self):
        Psi = lambda v: v           # identity dynamics
        h   = lambda v: v
        Y_const = np.full(self.T, 5.0) + np.random.normal(0, 0.1, self.T)
        v_final = enkf(Psi, 0.01, 0.1, self.N, h, 0.0, Y_const)
        mean_est = np.mean(v_final)
        print(f"\n[test_constant_signal] mean estimate = {mean_est:.4f}")
        self.assertAlmostEqual(mean_est, 5.0, delta=0.5,
            msg="Filter should track a constant signal to within 0.5")
    
unittest.main(verbosity=2)
    


    
#%%
# Code up modified EnKF scheme

# reproducibility
np.random.seed(0)

# hyperparameters 
N      = 300          # ensemble size
T      = 25           # number of assimilation steps
GAMMA  = 0.6          # observation noise std
EPS    = 0.05         # Hessian regularisation for WW-EnKF
SIGMA  = 0.05         # small dynamics noise std (near-identity dynamics)

# strictly convex U
def U(x):       return  np.cos(x + np.pi/2) # x in [0, pi]
def dU(x):      return -np.sin(x + np.pi/2)
def d2U(x):     return -np.cos(x + np.pi/2)

def true_density(x):
    """Unnormalised exp(-U(x)), normalised for plotting."""
    p = np.exp(-U(x))
    return p / (p.sum() * (x[1] - x[0]))

def wwkf_step(v, tau, yj):
    """
    Algorithm for (3.3)
    
    Assumptions : 
        - Strictly convex U in C^2
        - Covar matrix satisfies Brascamp-Lieb and Cramer-Rao    
    """
    
    xi = np.random.normal(0, SIGMA, N)
    eta = np.random.normal(0, GAMMA, N)
    hess = d2U(v)
    hess_clip = np.maximum(hess, EPS)
    Cp_i = 1.0 / hess_clip
    
    