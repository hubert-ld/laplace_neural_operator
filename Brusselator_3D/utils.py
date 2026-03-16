# utils.py — Brusselator 2D
# ==========================
# Génération du dataset + normalisation RangeNormalizer.
#
# Opérateur appris : f(t) ∈ R^{N_t} → u(t,x,y) ∈ R^{N_t × s × s}
# Convention Cao2023 :
#   - grille originale 28×28, subsampling r=2 → s=14
#   - N_t=39, T_end=19
#   - Train : 200 samples, Test : 50 samples
#   - f_train(t) = A·sin(ω·t)
#   - f_test(t)  = A·e^{-α·t}·sin(ω·t)

import numpy as np
import torch
from torch.utils.data import TensorDataset
from numeric import solve_brusselator, make_grids
import time 

OMEGA = 1.0
ALPHA = 0.1
N_ORIG = 28
R_SUB  = 2
S      = int(((N_ORIG - 1) / R_SUB) + 1)   # = 14
NT     = 39
T_END  = 19.0


# ─────────────────────────────────────────────────────────────
# 1. RangeNormalizer
# ─────────────────────────────────────────────────────────────

class RangeNormalizer:
    """Normalise dans [-1, 1] par min/max global calculé sur le train set."""

    def __init__(self, x, low=-1.0, high=1.0):
        if isinstance(x, torch.Tensor):
            x = x.numpy()
        self.xmin  = float(x.min())
        self.xmax  = float(x.max())
        self.low   = low
        self.high  = high

    def encode(self, x):
        is_tensor = isinstance(x, torch.Tensor)
        if is_tensor:
            x = x.numpy()
        x_norm = (x - self.xmin) / (self.xmax - self.xmin + 1e-8)
        x_norm = x_norm * (self.high - self.low) + self.low
        return torch.tensor(x_norm, dtype=torch.float32) if is_tensor \
               else x_norm.astype(np.float32)

    def decode(self, x):
        is_tensor = isinstance(x, torch.Tensor)
        if is_tensor:
            x = x.detach().cpu().numpy()
        x_dec = (x - self.low) / (self.high - self.low + 1e-8)
        x_dec = x_dec * (self.xmax - self.xmin) + self.xmin
        return torch.tensor(x_dec, dtype=torch.float32) if is_tensor \
               else x_dec.astype(np.float32)

    def cuda(self):
        return self   # compatibilité avec le code Cao2023


# ─────────────────────────────────────────────────────────────
# 2. Forçages
# ─────────────────────────────────────────────────────────────

def forcing_train(t, A, omega=OMEGA):
    """f(t) = A·sin(ω·t) — shape (N_t,)"""
    return A * np.sin(omega * t)


def forcing_test(t, A, omega=OMEGA, alpha=ALPHA):
    """f(t) = A·e^{-α·t}·sin(ω·t) — shape (N_t,)"""
    return A * np.exp(-alpha * t) * np.sin(omega * t)


# ─────────────────────────────────────────────────────────────
# 3. Construction du dataset
# ─────────────────────────────────────────────────────────────

def _build(A_values, forcing_fn, t, n_orig, r, s, label):
    F_list, U_list = [], []
    n_skipped = 0
    for k, A in enumerate(A_values):
        f = forcing_fn(t, A).astype(np.float32)         # (N_t,)
        u = solve_brusselator(f, t, n=n_orig, seed=k)   # (N_t, n, n)

        if not np.isfinite(u).all():
            n_skipped += 1
            continue

        # Subsampling spatial r=2
        u_sub = u[:, ::r, ::r][:, :s, :s]               # (N_t, s, s)
        F_list.append(f)
        U_list.append(u_sub)

    if n_skipped > 0:
        print(f"  [utils/{label}] {n_skipped}/{len(A_values)} "
              f"échantillons filtrés (divergence)")
    assert len(F_list) > 0, f"[utils/{label}] Tous les échantillons ont divergé."

    F = np.array(F_list, dtype=np.float32)   # (n, N_t)
    U = np.array(U_list, dtype=np.float32)   # (n, N_t, s, s)
    print(f"  [utils/{label}] n={len(F_list)}  "
          f"U_max={np.abs(U).max():.3e}  F_max={np.abs(F).max():.3e}")
    return F, U


def generate_dataset(N_t=NT, T_end=T_END, n_orig=N_ORIG, r=R_SUB, s=S,
                     A_train=None, A_test=None,
                     omega=OMEGA, normalize=True):
    """
    Génère les datasets train / test.

    Retourne
    --------
    ds_train, ds_test : TensorDataset
        x : (n, N_t, s, s, 4)  — (f_tiled, grid_t, grid_x, grid_y)
        y : (n, N_t, s, s, 1)
    t, x_grid, y_grid : arrays
    f_normalizer, u_normalizer : RangeNormalizer
    """
    t, x_g, y_g = make_grids(N_t, T_end, n_orig)

    if A_train is None:
        A_train = np.linspace(0.1, 2.0, 200)
    if A_test is None:
        A_test  = np.linspace(0.05, 2.5,  50)

    F_train, U_train = _build(A_train, forcing_train,
                              t, n_orig, r, s, "train")
    F_test,  U_test  = _build(A_test,  forcing_test,
                              t, n_orig, r, s, "test")

    # ── Normalisation ─────────────────────────────────────────────────────
    f_norm = RangeNormalizer(F_train)
    u_norm = RangeNormalizer(U_train)

    if normalize:
        F_train = f_norm.encode(F_train)
        F_test  = f_norm.encode(F_test)
        U_train = u_norm.encode(U_train)
        # U_test n'est PAS encodé (décoder la prédiction pour l'erreur)

    # ── Grilles ───────────────────────────────────────────────────────────
    x_sub = x_g[::r][:s]
    y_sub = y_g[::r][:s]
    tt, xx, yy = np.meshgrid(
        np.linspace(0, 1, N_t),
        np.linspace(0, 1, s),
        np.linspace(0, 1, s),
        indexing='ij'
    )   # chacun (N_t, s, s)

    def make_input(F, n_samples):
        """
        F : (n_samples, N_t)
        → x_in : (n_samples, N_t, s, s, 4)
        """
        # Tiler f sur la grille spatiale
        f_tiled = np.tile(F[:, :, None, None],
                          (1, 1, s, s))                  # (n, N_t, s, s)
        grid_t  = np.tile(tt[None], (n_samples, 1, 1, 1))
        grid_x  = np.tile(xx[None], (n_samples, 1, 1, 1))
        grid_y  = np.tile(yy[None], (n_samples, 1, 1, 1))

        x_in = np.stack([f_tiled, grid_t, grid_x, grid_y],
                        axis=-1).astype(np.float32)      # (n, N_t, s, s, 4)
        return x_in

    X_train = make_input(F_train, len(F_train))
    X_test  = make_input(F_test,  len(F_test))

    Y_train = U_train[:, :, :, :, None]                  # (n, N_t, s, s, 1)
    Y_test  = U_test[:,  :, :, :, None]

    ds_train = TensorDataset(torch.tensor(X_train),
                             torch.tensor(Y_train))
    ds_test  = TensorDataset(torch.tensor(X_test),
                             torch.tensor(Y_test))

    return ds_train, ds_test, t, x_sub, y_sub, f_norm, u_norm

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

def inference_time(predict_fn, model, X_test, extra_args=(), n_batch=32):
    x_batch = X_test[:n_batch]
    t0 = time.time()
    predict_fn(model, x_batch, *extra_args)
    return time.time() - t0
