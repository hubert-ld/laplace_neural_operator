# utils.py — Euler-Bernoulli Beam
# =================================
# Génération du dataset pour la poutre forcée.
# Opérateur appris : f(x,t) ∈ R^{N_t+1 × m} → u(x,t) ∈ R^{N_t+1 × m}
#
# Paramètres Cao2023 :
#   - grille 51×17 : N_t=50, m=16, Δt=0.02, Δx=0.1
#   - Train : 200 samples, Vali : 50 samples, Test : 130 samples
#   - f(x,t) = A·sin(ω_t·t)·sin(ω_x·x)  (train)
#   - f(x,t) = A·e^{-0.05t}·sin(ω_t·t)·sin(ω_x·x)  (test)
#
# Amplitudes choisies pour rester dans le régime petites déformations
# (déflexion max < L/10) compatible avec le solveur FEM P1 + Newmark-β.

import numpy as np
import torch
from torch.utils.data import TensorDataset
from numeric import solve_beam, fem_matrices_beam
import time

OMEGA_T  = 5.0
OMEGA_X  = np.pi
ALPHA    = 0.05
U_MAX    = 0.1   # seuil physique petites déformations (L/10 avec L=1)


def forcing_train(x, t, A, omega_t=OMEGA_T, omega_x=OMEGA_X):
    """f(x,t) = A·sin(ω_t·t)·sin(ω_x·x) — shape (N_t+1, m)"""
    return A * np.outer(np.sin(omega_t * t), np.sin(omega_x * x))


def forcing_test(x, t, A, omega_t=OMEGA_T, omega_x=OMEGA_X, alpha=ALPHA):
    """f(x,t) = A·e^{-α·t}·sin(ω_t·t)·sin(ω_x·x) — shape (N_t+1, m)"""
    return A * np.outer(np.exp(-alpha * t) * np.sin(omega_t * t),
                        np.sin(omega_x * x))


def _build(A_values, forcing_fn, x, t, m, L, EI, rhoA,
           omega_t, omega_x, u_max, label):
    """
    Génère les paires (f, u) en filtrant les trajectoires divergentes.
    Un échantillon est rejeté si :
      - u contient des inf/nan
      - max(|u|) > u_max  (sortie du régime petites déformations)
    """
    F_list, U_list = [], []
    n_skipped = 0
    for A in A_values:
        f = forcing_fn(x, t, A, omega_t, omega_x)
        u = solve_beam(f, t, n_elem=m, L=L, EI=EI, rhoA=rhoA)
        if not np.isfinite(u).all() or np.abs(u).max() > u_max:
            n_skipped += 1
            continue
        F_list.append(f)
        U_list.append(u)

    if n_skipped > 0:
        print(f"  [utils/{label}] {n_skipped}/{len(A_values)} "
              f"échantillons filtrés (divergence ou |u|>{u_max:.2f})")
    assert len(F_list) > 0, (
        f"[utils/{label}] Tous les échantillons ont divergé — "
        f"réduis A_max ou augmente u_max.")

    F = np.array(F_list, dtype=np.float32)
    U = np.array(U_list, dtype=np.float32)
    print(f"  [utils/{label}] n={len(F_list)}  "
          f"U_max={np.abs(U).max():.3e}  F_max={np.abs(F).max():.3e}")
    return TensorDataset(torch.tensor(F), torch.tensor(U))


def generate_dataset(N_t=50, m=16, L=1.0, T=1.0,
                     A_train=None, A_vali=None, A_test=None,
                     omega_t=OMEGA_T, omega_x=OMEGA_X,
                     EI=1.0, rhoA=1.0,
                     u_max=U_MAX):
    """
    Génère les datasets train / vali / test.

    Paramètres
    ----------
    N_t    : int    nombre de pas de temps (N_t+1 nœuds)
    m      : int    nœuds intérieurs en espace
    L      : float  longueur de la poutre
    T      : float  temps final
    A_train, A_vali, A_test : arrays d'amplitudes (optionnels)
    u_max  : float  seuil de filtrage (défaut L/10 = 0.1)

    Retourne
    --------
    ds_train, ds_vali, ds_test : TensorDataset (F, U)
                                 F, U de shape (n_samples, N_t+1, m)
    t : array (N_t+1,)
    x : array (m,)
    """
    t = np.linspace(0.0, T, N_t + 1)
    _, _, x, _, _ = fem_matrices_beam(m, L, EI, rhoA)

    if A_train is None:
        A_train = np.linspace(0.01, 0.5, 200)
    if A_vali is None:
        A_vali  = np.linspace(0.01, 0.5,  50)
    if A_test is None:
        A_test  = np.linspace(0.05, 0.6, 130)

    kwargs = dict(x=x, t=t, m=m, L=L, EI=EI, rhoA=rhoA,
                  omega_t=omega_t, omega_x=omega_x, u_max=u_max)

    ds_train = _build(A_train, forcing_train, label="train", **kwargs)
    ds_vali  = _build(A_vali,  forcing_train, label="vali",  **kwargs)
    ds_test  = _build(A_test,  forcing_test,  label="test",  **kwargs)

    return ds_train, ds_vali, ds_test, t, x

def compute_stats(pred, gt):
    """pred, gt : (n_test, N_t+1, m)"""
    err  = np.abs(pred - gt)
    flat     = err.reshape(len(pred), -1)
    flat_gt  = np.abs(gt).reshape(len(gt), -1)
    linf = flat.max(axis=1) / flat_gt.max(axis=1)
    l2   = np.sqrt((flat**2).mean(axis=1)) / np.sqrt((flat_gt**2).mean(axis=1))
    l1   = flat.mean(axis=1) / flat_gt.mean(axis=1)
    return {
        'L_inf': {'mean': linf.mean(), 'std': linf.std()},
        'L2':    {'mean': l2.mean(),   'std': l2.std()},
        'L1':    {'mean': l1.mean(),   'std': l1.std()},
    }

def inference_time(predict_fn, model, F_test, extra_args=(), n_batch=32):
    x_batch = F_test[:n_batch]
    t0 = time.time()
    predict_fn(model, x_batch, *extra_args)
    return time.time() - t0