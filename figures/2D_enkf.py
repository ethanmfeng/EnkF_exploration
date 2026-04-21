#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 16:16:28 2026

@author: ethanfeng
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.stats import gaussian_kde

np.random.seed(42)

# Problem Parameters
N                = 300       # ensemble size
T                = 25        # number of assimilation steps
TAU              = 0.3       # time-step (small → theory regime)
STEPS_BETWEEN_OBS = 3        # dynamics steps between each observation
THETA            = np.pi/6   # rotation angle (30°)
SIGMA            = 0.15      # dynamics noise std
GAMMA_STD        = 0.4       # observation noise std
ALPHA            = 0.5       # weight

# Rotation matrix (orthognal forward dynamics)
def rotation_matrix(theta):
    return np.array([[np.cos(theta), -np.sin(theta)],
                     [np.sin(theta),  np.cos(theta)]])

R = rotation_matrix(THETA)
GAMMA = GAMMA_STD**2 * np.eye(2)

# potential U
def U(x):
    return ALPHA*(x[..., 0]**4 + x[..., 1]**4) / 4 + (x[..., 0]**2 + x[..., 1]**2)/2

# gradient U
def grad_U(x):
    return np.array([ALPHA*x[..., 0]**3 + x[..., 0]], ALPHA*x[..., 1]**3 + x[..., 1])

# non-linear observation
def h(x):
    return np.stack([x[...,0]**2 + x[...,1],  x[...,0] - x[...,1]**2], axis=-1)

# jacobian of h
def jac_h(x):
    return np.array([[2*x[0],    1.0 ],[1.0,    -2*x[1]]])

def propogate(v, steps):
    for _ in range(steps):
        xi = np.random.normal(0, SIGMA_XI, v.shape)
        v = v @ R.T + xi
    return v


def enkf_step(v, z_obs):
    """Standard EnKF"""
    hv = h(v)
    m_v = v.mean(axis=0)
    m_h = hv.mean(axis=0)
    dv = v - m_v
    dh = hv - m_h
    
    C_vh = (dv.T @ dh) / N
    C_hh = (dh.T @ dh) / N
    C_yy = C_hh + GAMMA**2
    
    K = C_vh @ np.linalg.inv(C_yy)
    eta    = np.random.multivariate_normal(np.zeros(2), GAMMA, N)
    
    z_dag = z_obs - (hv + eta)
    
    return v + (K @ z_dag.T).T 
    
def wwkf_step(v, z_obs):
    pritn()
    
    
    
    