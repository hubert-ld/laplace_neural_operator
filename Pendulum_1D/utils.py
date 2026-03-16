# utils.py — 1D Driven Pendulum
# ==================================
# Paramètres inspirés de Cao2023 (LNO pendulum) :
#   - T : horizon temporel (par ex. 20s ou 40s)
#   - N : nombre de pas de temps (N+1 points)
#   - Train : f(t) = A·sin(ω t) ou autre forcing choisi
#   - Test  : f(t) = A·e^{-α t}·sin(ω t) ou autre forcing
#   - CI    : θ(0) = 0, θ̇(0) = 0
#
# Opérateur appris : f(t) ∈ R^{N+1} → réponse θ(t) ∈ R^{N+1}

import numpy as np
import torch
from torch.utils.data import TensorDataset
from pathlib import Path
from numeric import solve_pendulum
import time


# Fréquence de forçage (à ajuster si tu veux coller strictement au papier)
OMEGA = 5.0   # ex. 5 rad/s, comme Duffing, à modifier si besoin
ALPHA = 0.05  # taux de décroissance pour le test (si on veut un test amorti)


def forcing_train(t, A, omega=OMEGA):
    """Forçage pour l'ensemble d'entraînement."""
    return A * np.sin(omega * t)


def forcing_test(t, A, omega=OMEGA, alpha=ALPHA):
    """Forçage pour l'ensemble de test (par ex. exponentiellement amorti)."""
    return A * np.exp(-alpha * t) * np.sin(omega * t)


def generate_dataset(N=2047,
                     T=20.0,
                     A_values=None,
                     omega=OMEGA,
                     c=0.0,
                     mode="train",
                     save_path=None,
                     theta0=0.0,
                     omega0=0.0):
    """
    Génère le dataset de paires (f, θ) pour le pendule entraîné.

    Paramètres
    ----------
    N        : int
        Nombre de pas de temps (N+1 nœuds).
    T        : float
        Temps final.
    A_values : array-like
        Amplitudes des forçages (par défaut : linspace).
    omega    : float
        Fréquence du forçage.
    c        : float
        Amortissement dans l'équation θ̈ + c θ̇ + sin(θ) = f(t).
    mode     : str
        'train' ou 'test' (choix du forçage).
    save_path: str ou None
        Chemin .npz pour sauvegarde (None = pas de sauvegarde).
    theta0   : float
        Condition initiale θ(0).
    omega0   : float
        Condition initiale θ̇(0).

    Retourne
    --------
    dataset : TensorDataset
        (F, Theta) chacun de shape (n_samples, N+1).
    t       : array (N+1,)
        Grille temporelle.
    """
    if A_values is None:
        # même style que Duffing, à ajuster selon ton protocole
        A_values = np.linspace(0.05, 10.0, 200)

    t = np.linspace(0.0, T, N + 1)

    if mode == "train":
        forcing_fn = forcing_train
    elif mode == "test":
        forcing_fn = forcing_test
    else:
        raise ValueError("mode doit être 'train' ou 'test'")

    F_list, Theta_list = [], []
    for A in A_values:
        f = forcing_fn(t, A, omega)
        theta, _ = solve_pendulum(f, t, c=c, theta0=theta0, omega0=omega0)
        F_list.append(f)
        Theta_list.append(theta)

    F = np.array(F_list, dtype=np.float32)       # (n_samples, N+1)
    Theta = np.array(Theta_list, dtype=np.float32)

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_path,
                 F=F,
                 Theta=Theta,
                 t=t,
                 A_values=A_values,
                 c=c,
                 omega=omega)
        print(f"Dataset sauvegardé : {save_path}.npz")

    F_t = torch.tensor(F)
    Theta_t = torch.tensor(Theta)
    return TensorDataset(F_t, Theta_t), t


def load_dataset(path):
    """
    Charge un dataset sauvegardé et retourne un TensorDataset (F, Theta) et t.
    """
    data = np.load(path if path.endswith(".npz") else f"{path}.npz")
    F_t = torch.tensor(data["F"])
    Theta_t = torch.tensor(data["Theta"])
    return TensorDataset(F_t, Theta_t), data["t"]

def compute_stats(pred, gt):
    """
    pred, gt : (n_test, N+1)
    Toutes les erreurs sont relatives : normalisees par la norme de gt.
    """
    err       = np.abs(pred - gt)                              # (n, N+1)
    gt_norm   = np.abs(gt).max(axis=1, keepdims=True) + 1e-8  # L_inf de gt
    gt_l2     = np.sqrt((gt**2).mean(axis=1, keepdims=True)) + 1e-8
    gt_l1     = np.abs(gt).mean(axis=1, keepdims=True) + 1e-8

    linf_rel  = err.max(axis=1)   / gt_norm.squeeze()
    l2_rel    = np.sqrt((err**2).mean(axis=1)) / gt_l2.squeeze()
    l1_rel    = err.mean(axis=1)  / gt_l1.squeeze()

    return {
        'L_inf': {'mean': linf_rel.mean(), 'std': linf_rel.std()},
        'L2':    {'mean': l2_rel.mean(),   'std': l2_rel.std()},
        'L1':    {'mean': l1_rel.mean(),   'std': l1_rel.std()},
    }

def inference_time(predict_fn, model, F_test, extra_args=(), n_batch=32):
    x_batch = F_test[:n_batch]
    t0 = time.time()
    predict_fn(model, x_batch, *extra_args)
    return time.time() - t0

def fmt(stats, key):
    m_val, s = stats[key]['mean'], stats[key]['std']
    return f'{m_val:.4e} +/- {s:.4e}'
