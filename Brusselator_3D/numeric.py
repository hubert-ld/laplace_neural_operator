# numeric.py — Brusselator 2D
# ============================
# Solveur FDM + RK45 (scipy) pour :
#   ∂_t u = D_u·Δu + A - (B+1)·u + u²·v + f(t)
#   ∂_t v = D_v·Δv + B·u - u²·v
#   u = A, v = B/A aux bords (Dirichlet)
#   u(x,y,0) = A + ε,  v(x,y,0) = B/A + ε
#
# Paramètres : A=1, B=3, D_u=0.01, D_v=0.1

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags, kron, eye
from scipy.sparse.linalg import spsolve


# ─────────────────────────────────────────────────────────────
# 1. Paramètres physiques
# ─────────────────────────────────────────────────────────────

A_PARAM = 1.0
B_PARAM = 3.0
D_U     = 0.01
D_V     = 0.1
U_SS    = A_PARAM            # état stationnaire u* = A
V_SS    = B_PARAM / A_PARAM  # état stationnaire v* = B/A


# ─────────────────────────────────────────────────────────────
# 2. Laplacien FDM 2D avec Dirichlet homogène (u=u_ss, v=v_ss)
# ─────────────────────────────────────────────────────────────

def laplacian_2d(n, h):
    """
    Laplacien FDM 2D sur grille n×n intérieure, pas h.
    Retourne matrice sparse (n², n²).
    """
    diag_1d = diags([-2*np.ones(n), np.ones(n-1), np.ones(n-1)],
                    [0, 1, -1]) / h**2
    I_n = eye(n)
    L = kron(I_n, diag_1d) + kron(diag_1d, I_n)
    return L


def dirichlet_correction(n, h, u_bc, v_bc):
    """
    Vecteur de correction pour les conditions de Dirichlet sur le bord.
    On suppose u=u_bc, v=v_bc sur tous les bords.
    Retourne b_u, b_v de shape (n²,).
    """
    b = np.zeros(n * n)
    # Nœuds sur les bords (i=0, i=n-1, j=0, j=n-1 dans la grille intérieure)
    # La correction est -u_bc/h² pour chaque voisin sur le bord
    for i in range(n):
        for j in range(n):
            idx = i * n + j
            if i == 0:
                b[idx] -= u_bc / h**2
            if i == n - 1:
                b[idx] -= u_bc / h**2
            if j == 0:
                b[idx] -= u_bc / h**2
            if j == n - 1:
                b[idx] -= u_bc / h**2
    return b


def make_rhs(n, L, h, A=A_PARAM, B=B_PARAM,
             Du=D_U, Dv=D_V,
             u_bc=U_SS, v_bc=V_SS):
    """
    Retourne une fonction rhs(t, y, f_interp) pour solve_ivp.
    y = [u_flat, v_flat] de shape (2·n²,)
    """
    b_u = dirichlet_correction(n, h, u_bc, v_bc)
    b_v = dirichlet_correction(n, h, v_bc, v_bc)
    L_csr = L.tocsr()

    def rhs(t, y, f_interp):
        u = y[:n*n]
        v = y[n*n:]
        uv2 = u**2 * v
        du = Du * (L_csr @ u + b_u) + A - (B + 1)*u + uv2 + f_interp(t)
        dv = Dv * (L_csr @ v + b_v) + B*u - uv2
        return np.concatenate([du, dv])

    return rhs


# ─────────────────────────────────────────────────────────────
# 3. Solveur principal
# ─────────────────────────────────────────────────────────────

def solve_brusselator(f_t, t, n=28, L_domain=1.0,
                      A=A_PARAM, B=B_PARAM,
                      Du=D_U, Dv=D_V,
                      seed=None):
    """
    Résout le Brusselator 2D.

    Paramètres
    ----------
    f_t  : array (N_t,)   forçage temporel (interpolé en temps)
    t    : array (N_t,)   instants de sortie
    n    : int            nombre de nœuds intérieurs par dimension
    seed : int ou None    graine pour le bruit initial

    Retourne
    --------
    U : array (N_t, n, n)  déflexion u aux instants t
    """
    from scipy.interpolate import interp1d

    rng = np.random.default_rng(seed)
    h   = L_domain / (n + 1)
    L   = laplacian_2d(n, h)

    # CI : point fixe + petit bruit
    eps = 0.01
    u0  = U_SS + eps * rng.standard_normal(n * n)
    v0  = V_SS + eps * rng.standard_normal(n * n)
    y0  = np.concatenate([u0, v0])

    f_interp = interp1d(t, f_t, kind='linear',
                        fill_value='extrapolate')
    rhs = make_rhs(n, L, h, A=A, B=B, Du=Du, Dv=Dv,
                   u_bc=U_SS, v_bc=V_SS)

    sol = solve_ivp(
        lambda t_val, y: rhs(t_val, y, f_interp),
        [t[0], t[-1]], y0,
        t_eval=t,
        method='RK45',
        rtol=1e-5, atol=1e-7,
        dense_output=False
    )

    U = sol.y[:n*n, :].T.reshape(len(t), n, n)
    return U.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# 4. Grilles
# ─────────────────────────────────────────────────────────────

def make_grids(N_t=39, T_end=19.0, n=28):
    """
    Retourne t (N_t,), x (n,), y (n,).
    Convention Cao2023 : T=linspace(0,19,39), X=Y=linspace(0,1,28).
    """
    t = np.linspace(0.0, T_end, N_t)
    x = np.linspace(0.0, 1.0,  n)
    y = np.linspace(0.0, 1.0,  n)
    return t, x, y
