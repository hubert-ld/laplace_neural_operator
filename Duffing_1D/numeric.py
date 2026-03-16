"""
numeric.py — 1D Duffing Oscillator
=====================================
Solveur Crank-Nicolson (FEM P1 en temps) pour :
    ẍ + c·ẋ + x + x³ = f(t)
    x(0) = 0,  ẋ(0) = 0

Réformulation en système du 1er ordre :
    ẋ = v
    v̇ = f(t) - c·v - x - x³
"""

import numpy as np


def solve_duffing(f_values, t, c=0.5, x0=0.0, v0=0.0,
                  max_iter=50, tol=1e-10):
    """
    Paramètres
    ----------
    f_values : array (N+1,)   forçage aux nœuds
    t        : array (N+1,)   grille temporelle
    c        : float          amortissement
    x0, v0   : float          conditions initiales

    Retourne
    --------
    X : array (N+1,)   déplacement
    V : array (N+1,)   vitesse
    """
    N  = len(t) - 1
    X  = np.zeros(N + 1)
    V  = np.zeros(N + 1)
    X[0], V[0] = x0, v0

    for n in range(N):
        dt   = t[n+1] - t[n]
        f_mid = 0.5 * (f_values[n] + f_values[n+1])
        xn, vn = X[n], V[n]

        # Prédicteur Euler explicite
        xp = xn + dt * vn
        vp = vn + dt * (f_values[n] - c*vn - xn - xn**3)

        # Itérations de Picard (CN implicite)
        for _ in range(max_iter):
            xo, vo = xp, vp
            xm = 0.5*(xn + xp);  vm = 0.5*(vn + vp)
            xp = xn + dt * vm
            vp = vn + dt * (f_mid - c*vm - xm - xm**3)
            if abs(xp-xo) + abs(vp-vo) < tol:
                break

        X[n+1], V[n+1] = xp, vp

    return X, V