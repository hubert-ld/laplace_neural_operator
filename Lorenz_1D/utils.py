# utils.py — Forced Lorenz System
# ==================================
# Paramètres inspirés de Cao2023 :
#   - T = 20s, N = 2047 (2048 points), Δt = 0.01
#   - ω = 5 rad/s
#   - A ∈ [0.05 : 0.05 : 10]  →  200 samples
#   - Train : f(t) = A·sin(5t)
#   - Test  : f(t) = A·e^{-0.05t}·sin(5t)
#   - CI    : x(0)=1, y(0)=0, z(0)=0
#
# Opérateur appris : f(t) ∈ R^{N+1} → z(t) ∈ R^{N+1}

import numpy as np
import torch
from torch.utils.data import TensorDataset
from pathlib import Path
from numeric import solve_lorenz
import time

OMEGA = 5.0
ALPHA = 0.05


def forcing_train(t, A, omega=OMEGA):
    return A * np.sin(omega * t)


def forcing_test(t, A, omega=OMEGA, alpha=ALPHA):
    return A * np.exp(-alpha * t) * np.sin(omega * t)


def generate_dataset(N=2047,
                     T=20.0,
                     A_values=None,
                     omega=OMEGA,
                     rho=5.0,
                     sigma=10.0,
                     beta=8/3,
                     mode="train",
                     save_path=None):
    """
    Génère le dataset de paires (f, z) pour le système de Lorenz forcé.

    Paramètres
    ----------
    N        : int    nombre de pas de temps (N+1 nœuds)
    T        : float  temps final
    A_values : array  amplitudes (défaut : linspace(0.05, 10, 200))
    omega    : float  fréquence du forçage
    rho      : float  paramètre ρ de Lorenz (5 ou 10 selon Cao2023)
    sigma    : float  paramètre σ de Lorenz (défaut 10)
    beta     : float  paramètre β de Lorenz (défaut 8/3)
    mode     : str    'train' ou 'test'
    save_path: str    chemin .npz pour sauvegarde (None = pas de sauvegarde)

    Retourne
    --------
    dataset : TensorDataset  (F, Z) chacun de shape (n_samples, N+1)
    t       : array (N+1,)
    """
    if A_values is None:
        A_values = np.linspace(0.05, 10.0, 200)

    t = np.linspace(0.0, T, N + 1)

    if mode == "train":
        forcing_fn = forcing_train
    elif mode == "test":
        forcing_fn = forcing_test
    else:
        raise ValueError("mode doit être 'train' ou 'test'")

    F_list, Z_list = [], []
    for A in A_values:
        f = forcing_fn(t, A, omega)
        _, _, z = solve_lorenz(f, t, sigma=sigma, rho=rho, beta=beta)

        # On écarte les trajectoires divergentes
        if not np.all(np.isfinite(z)):
            continue

        F_list.append(f)
        Z_list.append(z)

    F = np.array(F_list, dtype=np.float32)
    Z = np.array(Z_list, dtype=np.float32)

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_path,
                 F=F, Z=Z, t=t,
                 A_values=A_values,
                 rho=rho, sigma=sigma, beta=beta, omega=omega)
        print(f"Dataset sauvegardé : {save_path}.npz")

    return TensorDataset(torch.tensor(F), torch.tensor(Z)), t


def load_dataset(path):
    """Charge un dataset sauvegardé et retourne un TensorDataset (F, Z) et t."""
    data = np.load(path if path.endswith(".npz") else f"{path}.npz")
    return TensorDataset(torch.tensor(data["F"]), torch.tensor(data["Z"])), data["t"]

def compute_stats(pred, gt):
    """pred, gt : (n_test, N_t, s, s)"""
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

def fmt(stats, key):
    m_val, s = stats[key]['mean'], stats[key]['std']
    return f'{m_val:.4e} +/- {s:.4e}'
