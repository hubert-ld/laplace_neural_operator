"""
numeric.py — Forced Lorenz System
====================================
Solveur Crank-Nicolson (schéma de point milieu implicite via itérations
de Picard) pour le système de Lorenz forcé :

    ẋ = σ(y - x)
    ẏ = x(ρ - z) - y
    ż = xy - βz - f(t)        ← forçage sur z (Cao2023 Eq. 22)

Conditions initiales (Cao2023) : x(0)=1, y(0)=0, z(0)=0

Schéma :
    À chaque pas n → n+1, on résout le système implicite au point milieu :
        x_{n+1} = x_n + Δt · [σ(ȳ - x̄)]
        y_{n+1} = y_n + Δt · [ρ·x̄ - x̄·z̄ - ȳ]
        z_{n+1} = z_n + Δt · [x̄·ȳ - β·z̄ - f_mid]
    où x̄ = (x_n + x_{n+1})/2, etc., et f_mid = (f_n + f_{n+1})/2.
    On initialise avec un pas Euler explicite et on itère (Picard).
"""

import numpy as np


def solve_lorenz(f_values, t, sigma=10.0, rho=5.0, beta=8/3,
                 x0=1.0, y0=0.0, z0=0.0,
                 max_iter=50, tol=1e-10):
    """
    Paramètres
    ----------
    f_values : array (N+1,)   forçage aux nœuds temporels (appliqué sur ż)
    t        : array (N+1,)   grille temporelle
    sigma, rho, beta : paramètres de Lorenz
                       Cao2023 : σ=10, β=8/3, ρ∈{5, 10}
    x0, y0, z0 : conditions initiales (Cao2023 : 1, 0, 0)
    max_iter : int    nombre max d'itérations de Picard
    tol      : float  critère de convergence Picard

    Retourne
    --------
    X, Y, Z : arrays (N+1,)
              Retourne nan à partir du premier pas divergent.
    """
    N = len(t) - 1
    X = np.zeros(N + 1);  X[0] = x0
    Y = np.zeros(N + 1);  Y[0] = y0
    Z = np.zeros(N + 1);  Z[0] = z0

    for n in range(N):
        dt    = t[n+1] - t[n]
        f_mid = 0.5 * (f_values[n] + f_values[n+1])
        xn, yn, zn = X[n], Y[n], Z[n]

        # ── Prédicteur : Euler explicite ──────────────────────────────────
        xp = xn + dt * (sigma*(yn - xn))
        yp = yn + dt * (rho*xn - xn*zn - yn)
        zp = zn + dt * (xn*yn - beta*zn - f_values[n])

        # ── Correcteur : Picard au point milieu ───────────────────────────
        for _ in range(max_iter):
            xo, yo, zo = xp, yp, zp
            xm = 0.5*(xn + xp)
            ym = 0.5*(yn + yp)
            zm = 0.5*(zn + zp)
            xp = xn + dt * (sigma*(ym - xm))
            yp = yn + dt * (rho*xm - xm*zm - ym)
            zp = zn + dt * (xm*ym - beta*zm - f_mid)

            # Détection divergence
            if not (np.isfinite(xp) and np.isfinite(yp) and np.isfinite(zp)):
                xp, yp, zp = np.nan, np.nan, np.nan
                break

            if abs(xp-xo) + abs(yp-yo) + abs(zp-zo) < tol:
                break

        X[n+1], Y[n+1], Z[n+1] = xp, yp, zp

        if not np.isfinite(xp):
            X[n+1:] = np.nan
            Y[n+1:] = np.nan
            Z[n+1:] = np.nan
            break

    return X, Y, Z