# viz.py — Visualization utilities for 1D Driven Pendulum
# =========================================================

import numpy as np
import torch
from matplotlib import pyplot as plt


# ─────────────────────────────────────────────────────────────
# 1. Utilitaires
# ─────────────────────────────────────────────────────────────

def rl2(pred, true):
    """Erreur relative L² par échantillon. (n_samples,)"""
    return np.linalg.norm(pred - true, axis=1) / np.linalg.norm(true, axis=1)


# ─────────────────────────────────────────────────────────────
# 2. Courbe de loss
# ─────────────────────────────────────────────────────────────

def plot_loss(losses, title="Training loss"):
    plt.figure(figsize=(8, 3))
    plt.semilogy(losses)
    plt.title(title)
    plt.xlabel("Epoch / iter")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────
# 3. Calcul des prédictions
# ─────────────────────────────────────────────────────────────

def compute_predictions(models_dict, predict_fn, t):
    """
    Calcule les prédictions et erreurs L² relatives pour c=0.0 et c=0.5.

    Paramètres
    ----------
    models_dict : dict {c_val: (model, ds_test, ...)}
    predict_fn  : callable(model, F, t) → array (n_samples, N+1)
    t           : array (N+1,)

    Retourne
    --------
    dict {c_val: (Theta_true, Theta_pred, err)}
        Theta_true : array (n_samples, N+1)
        Theta_pred : array (n_samples, N+1)
        err        : array (n_samples,)  erreurs L² relatives
    """
    results = {}
    for c_val in [0.0, 0.5]:
        model, ds_test, *_ = models_dict[c_val]
        F          = ds_test.tensors[0].numpy()
        Theta_true = ds_test.tensors[1].numpy()
        Theta_pred = predict_fn(model, F, t)
        results[c_val] = (Theta_true, Theta_pred, rl2(Theta_pred, Theta_true))
    return results


# ─────────────────────────────────────────────────────────────
# 4. Tracé principal θ(t) true vs prédit
# ─────────────────────────────────────────────────────────────

def plot_pendulum(results, name, t, A_values_test=None, A_idx=24):
    """
    Visualise les prédictions vs ground truth pour c=0.0 et c=0.5.

    Paramètres
    ----------
    results       : dict {c_val: (Theta_true, Theta_pred, err)}
    name          : str   nom du modèle pour la légende
    t             : array (N+1,)
    A_values_test : array amplitudes du set de test (None → valeur par défaut)
    A_idx         : int   index de l'échantillon à afficher
    """
    if A_values_test is None:
        A_values_test = np.arange(0.14, 9.14, 0.05)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, c_val in zip(axes, [0.0, 0.5]):
        Theta_true, Theta_pred, err = results[c_val]

        ax.plot(t, Theta_true[A_idx], lw=2,   color="k",        label="Ground truth")
        ax.plot(t, Theta_pred[A_idx], lw=1.5, color="tab:blue", ls="-.",
                label=f"{name}  {err.mean():.3f}±{err.std():.3f}")

        ax.set_title(f"Pendulum c={c_val} | A={A_values_test[A_idx]:.2f}")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("θ(t)")
        ax.legend(title="Modèle (L² rel. mean±std)")
        ax.grid(True)

    plt.suptitle(f"Pendulum — Test set : {name} vs Ground truth",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────
# 5. Comparaison FEM vs RK45
# ─────────────────────────────────────────────────────────────

def plot_fem_vs_rk45(t, Theta_tr, Theta_te, sol_tr, sol_te, c, T, N):
    """
    Compare le solveur FEM CN (solve_pendulum) avec une référence RK45.

    Paramètres
    ----------
    t        : array (N+1,)
    Theta_tr : array (N+1,)  solution FEM sur le forçage train
    Theta_te : array (N+1,)  solution FEM sur le forçage test
    sol_tr   : OdeResult     sortie scipy.integrate.solve_ivp sur le forçage train
    sol_te   : OdeResult     sortie scipy.integrate.solve_ivp sur le forçage test
    c        : float         amortissement
    T        : float         temps final
    N        : int           nombre de pas
    """
    err_tr = np.max(np.abs(Theta_tr - sol_tr.y[0]))
    err_te = np.max(np.abs(Theta_te - sol_te.y[0]))

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].plot(t, sol_tr.y[0], lw=2,            label="RK45 (référence)")
    axes[0].plot(t, Theta_tr,    lw=1.5, ls="--", label="FEM (notre solveur)")
    axes[0].set_title(f"Train — c={c}  |  err max={err_tr:.2e}")
    axes[0].set_xlabel("t (s)")
    axes[0].set_ylabel("θ(t)")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(t, sol_te.y[0], lw=2,            label="RK45 (référence)")
    axes[1].plot(t, Theta_te,    lw=1.5, ls="--", label="FEM (notre solveur)")
    axes[1].set_title(f"Test  — c={c}  |  err max={err_te:.2e}")
    axes[1].set_xlabel("t (s)")
    axes[1].set_ylabel("θ(t)")
    axes[1].legend()
    axes[1].grid(True)

    plt.suptitle(f"Pendulum — FEM vs RK45  (N={N}, Δt={T/N:.4f}s)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────
# 6. Distribution des erreurs L²
# ─────────────────────────────────────────────────────────────

def plot_error_distribution(results, name):
    """
    Histogramme des erreurs L² relatives pour c=0.0 et c=0.5.

    Paramètres
    ----------
    results : dict {c_val: (Theta_true, Theta_pred, err)}
    name    : str  nom du modèle
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, c_val in zip(axes, [0.0, 0.5]):
        _, _, err = results[c_val]
        ax.hist(err, bins=30, color="tab:blue", edgecolor="white", alpha=0.85)
        ax.axvline(err.mean(), color="k", ls="--",
                   label=f"mean={err.mean():.3f}")
        ax.set_title(f"{name} — c={c_val}  |  std={err.std():.3f}")
        ax.set_xlabel("Erreur L² relative")
        ax.set_ylabel("Nombre d'échantillons")
        ax.legend()
        ax.grid(True)

    plt.suptitle(f"Distribution des erreurs L² — {name}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()

def plot_ground_truth_vs_pred(t, preds, c=0.5, A_idx=24):
    p = preds[c]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, p['gt'][A_idx],
            label='Ground truth', color='black',      linewidth=2)
    ax.plot(t, p['fno'][A_idx],
            label='FNO',          color='tab:green',  linestyle='--')
    ax.plot(t, p['lno'][A_idx],
            label='LNO',          color='tab:orange', linestyle='--')
    ax.plot(t, p['gru'][A_idx],
            label='GRU',          color='tab:blue',   linestyle='--')

    ax.set_xlabel('t')
    ax.set_ylabel('theta(t)')
    ax.set_title(f'Ground truth vs predictions -- c={c}, sample #{A_idx}')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'plots/ground_truth_vs_pred_c{str(c).replace(".","")}.png', dpi=150)
    plt.show()
