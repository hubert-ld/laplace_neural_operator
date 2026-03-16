"""
numeric.py — 1D Driven Pendulum
=================================
Solveur Crank-Nicolson (FEM P1 en temps) pour :
    θ̈ + c·θ̇ + sin(θ) = f(t)
    θ(0) = 0,  θ̇(0) = 0
"""

import numpy as np


def solve_pendulum(f_values, t, c=0.5, theta0=0.0, omega0=0.0,
                   max_iter=50, tol=1e-10):
    """
    Paramètres
    ----------
    f_values      : array (N+1,)
    t             : array (N+1,)
    c             : float  amortissement
    theta0, omega0: float  CI

    Retourne
    --------
    Theta : array (N+1,)
    Omega : array (N+1,)
    """
    N = len(t) - 1
    Theta = np.zeros(N + 1)
    Omega = np.zeros(N + 1)
    Theta[0], Omega[0] = theta0, omega0

    for n in range(N):
        dt    = t[n+1] - t[n]
        f_mid = 0.5 * (f_values[n] + f_values[n+1])
        tn, on = Theta[n], Omega[n]

        # Prédicteur
        tp = tn + dt * on
        op = on + dt * (f_values[n] - c*on - np.sin(tn))

        # Picard
        for _ in range(50):
            to, oo = tp, op
            tm = 0.5*(tn + tp);  om = 0.5*(on + op)
            tp = tn + dt * om
            op = on + dt * (f_mid - c*om - np.sin(tm))
            if abs(tp-to) + abs(op-oo) < tol:
                break

        Theta[n+1], Omega[n+1] = tp, op

    return Theta, Omega