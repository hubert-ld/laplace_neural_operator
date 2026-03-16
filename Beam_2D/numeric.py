# numeric.py — Euler-Bernoulli Beam
# ====================================
# Solveur modal en espace + intégration scipy en temps pour :
#     EI·u_xxxx + ρA·u_tt = f(x,t)
#     u(0,t) = u(L,t) = 0  (appui simple)
#     u(x,0) = 0, u_t(x,0) = 0
#
# Paramètres Cao2023 : grille 51×17, EI=1, ρA=1

import numpy as np
from scipy.linalg import eigh, solve
from scipy.integrate import solve_ivp


def fem_matrices_beam(n_elem=16, L=1.0, EI=1.0, rhoA=1.0):
    """
    Matrices FEM Hermite cubiques (C1).
    Retourne K, M (DDL libres), x (positions des n_elem+1 nœuds).
    Appui simple : déflexion bloquée aux deux extrémités, rotation libre.
    """
    n_nodes = n_elem + 1
    n_dof   = 2 * n_nodes
    h       = L / n_elem

    k_e = EI / h**3 * np.array([
        [ 12,   6*h,  -12,   6*h],
        [  6*h, 4*h**2, -6*h, 2*h**2],
        [-12,  -6*h,   12,  -6*h],
        [  6*h, 2*h**2, -6*h, 4*h**2]
    ])

    m_e = rhoA * h / 420 * np.array([
        [ 156,   22*h,   54,  -13*h],
        [  22*h,  4*h**2,  13*h,  -3*h**2],
        [  54,   13*h,  156,  -22*h],
        [-13*h,  -3*h**2, -22*h,  4*h**2]
    ])

    K_full = np.zeros((n_dof, n_dof))
    M_full = np.zeros((n_dof, n_dof))
    for e in range(n_elem):
        idx = [2*e, 2*e+1, 2*e+2, 2*e+3]
        for i, di in enumerate(idx):
            for j, dj in enumerate(idx):
                K_full[di, dj] += k_e[i, j]
                M_full[di, dj] += m_e[i, j]

    fixed = [0, 2*n_elem]
    free  = [i for i in range(n_dof) if i not in fixed]
    K = K_full[np.ix_(free, free)]
    M = M_full[np.ix_(free, free)]
    x = np.linspace(0, L, n_nodes)

    return K, M, x, free, n_dof


def solve_beam(f_xt, t, n_elem=16, L=1.0, EI=1.0, rhoA=1.0,
               n_modes=10):
    """
    Résout EI·u_xxxx + ρA·u_tt = f par superposition modale + solve_ivp.

    Paramètres
    ----------
    f_xt   : array (N_t+1, n_elem+1)  forçage aux nœuds
    t      : array (N_t+1,)
    n_modes: int   nombre de modes retenus (10 suffisent pour Cao2023)

    Retourne
    --------
    W : array (N_t+1, n_elem+1)  déflexion à tous les nœuds
                                  (0 aux extrémités par construction)
    """
    from scipy.interpolate import interp1d

    K, M, x, free, n_dof = fem_matrices_beam(n_elem, L, EI, rhoA)
    n_nodes = n_elem + 1

    # ── Décomposition modale ─────────────────────────────────────────────────
    # Résout K·φ = ω²·M·φ  (problème généralisé)
    n_modes = min(n_modes, K.shape[0])
    omega2, Phi = eigh(K, M, subset_by_index=[0, n_modes - 1])
    omega_n = np.sqrt(np.abs(omega2))   # pulsations propres

    # Normalisation : Phi^T M Phi = I
    # (eigh avec M garantit déjà la M-orthonormalité)

    # ── Projection du forçage sur les modes ──────────────────────────────────
    # f_xt : (N_t+1, n_nodes) → F_free : (N_t+1, n_free)
    h = L / n_elem
    n_free = len(free)
    n_dof_full = n_dof

    def assemble_force(f_nodes):
        """f_nodes : (n_nodes,) → F_full : (n_dof,)"""
        F = np.zeros(n_dof_full)
        for e in range(n_elem):
            f_e = 0.5 * (f_nodes[e] + f_nodes[e+1])
            fe  = f_e * h * np.array([0.5, h/12, 0.5, -h/12])
            for i, d in enumerate([2*e, 2*e+1, 2*e+2, 2*e+3]):
                F[d] += fe[i]
        return F[free]

    F_free = np.array([assemble_force(f_xt[k]) for k in range(len(t))])
    # Coordonnées modales du forçage : Q(t) = Phi^T · F_free(t)
    Q = F_free @ Phi   # (N_t+1, n_modes)

    # Interpolation du forçage modal pour solve_ivp
    Q_interp = [interp1d(t, Q[:, r], kind='linear',
                         fill_value='extrapolate') for r in range(n_modes)]

    # ── Intégration modale découplée ─────────────────────────────────────────
    # Pour chaque mode r : q̈_r + ω_r²·q_r = Q_r(t),  q_r(0)=0, q̇_r(0)=0
    def modal_rhs(t_val, y):
        """y = [q_0,...,q_{n-1}, dq_0,...,dq_{n-1}]"""
        q  = y[:n_modes]
        dq = y[n_modes:]
        Qr = np.array([Q_interp[r](t_val) for r in range(n_modes)])
        ddq = -omega2 * q + Qr
        return np.concatenate([dq, ddq])

    y0  = np.zeros(2 * n_modes)
    sol = solve_ivp(modal_rhs, [t[0], t[-1]], y0,
                    t_eval=t, method='RK45',
                    rtol=1e-6, atol=1e-8,
                    dense_output=False)

    q = sol.y[:n_modes, :].T    # (N_t+1, n_modes)

    # ── Reconstruction physique ───────────────────────────────────────────────
    # u_free(t) = Phi · q(t)
    U_free = q @ Phi.T          # (N_t+1, n_free)

    # Remettre dans le vecteur complet (avec les DDL bloqués = 0)
    U_full = np.zeros((len(t), n_dof_full))
    U_full[:, free] = U_free

    # Extraire la déflexion aux n_nodes nœuds (DDL pairs : 0, 2, 4, ...)
    defl_dofs = [2*i for i in range(n_nodes)]
    W = U_full[:, defl_dofs]    # (N_t+1, n_nodes)

    return W
