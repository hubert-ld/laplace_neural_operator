"""
utils.py — 1D Duffing Oscillator
==================================
Paramètres exacts de Cao2023 :
    - T = 20s, N = 2047 (2048 points), Δt = 0.01
    - ω = 5 rad/s
    - A ∈ [0.05 : 0.05 : 10]  →  N_train = 200
    - Train : f(t) = A·sin(5t)
    - Test  : f(t) = A·e^{-0.05t}·sin(5t)
    - CI    : x(0) = 0, ẋ(0) = 0
"""

import numpy as np
import torch
from torch.utils.data import TensorDataset
from pathlib import Path
from numeric import solve_duffing
import time


OMEGA = 5.0   # fréquence du papier Cao2023


def forcing_train(t, A, omega=OMEGA):
    return A * np.sin(omega * t)


def forcing_test(t, A, omega=OMEGA):
    return A * np.exp(-0.05 * t) * np.sin(omega * t)


def generate_dataset(N=2047, T=20.0, A_values=None, omega=OMEGA,
                     c=0.5, mode="train", save_path=None):
    """
    Génère le dataset de paires (f, x) pour l'oscillateur de Duffing.

    Paramètres
    ----------
    N          : int    nombre de pas de temps (N+1 nœuds), défaut 2047 → Δt=0.01
    T          : float  temps final (défaut 20s)
    A_values   : array  amplitudes (défaut [0.05:0.05:10], 200 samples)
    omega      : float  fréquence (défaut 5 rad/s, Cao2023)
    c          : float  amortissement (0 ou 0.5)
    mode       : str    'train' ou 'test'
    save_path  : str    chemin .npz pour sauvegarde (None = pas de sauvegarde)

    Retourne
    --------
    dataset : TensorDataset  (F, X) chaque de shape (n_samples, N+1)
    t       : array (N+1,)
    """
    if A_values is None:
        A_values = np.linspace(0.05, 10., 1000)  # 500 valeurs

    t          = np.linspace(0, T, N + 1)
    forcing_fn = forcing_train if mode == "train" else forcing_test

    F_list, X_list = [], []
    for A in A_values:
        f    = forcing_fn(t, A, omega)
        X, _ = solve_duffing(f, t, c=c)
        F_list.append(f)
        X_list.append(X)

    F = np.array(F_list, dtype=np.float32)
    X = np.array(X_list, dtype=np.float32)

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_path, F=F, X=X, t=t, A_values=A_values)
        print(f"Dataset sauvegardé : {save_path}.npz")

    F_t = torch.tensor(F)
    X_t = torch.tensor(X)
    return TensorDataset(F_t, X_t), t


def load_dataset(path):
    """Charge un dataset sauvegardé et retourne un TensorDataset."""
    data = np.load(path if path.endswith(".npz") else f"{path}.npz")
    F_t = torch.tensor(data["F"])
    X_t = torch.tensor(data["X"])
    return TensorDataset(F_t, X_t), data["t"]

def compute_stats(pred, gt):
    """pred, gt : (n_test, N+1)"""
    err  = np.abs(pred - gt)
    print(err.min())
    linf = err.max(axis=1) / np.abs(gt).max(axis=1)
    l2   = np.sqrt((err**2).mean(axis=1)) / np.sqrt((gt**2).mean(axis=1))
    l1   = err.mean(axis=1) / np.abs(gt).mean(axis=1)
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