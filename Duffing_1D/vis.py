#############################################################################################
# Visualization utilities for Duffing Oscillator Solvers
#############################################################################################

import numpy as np
import torch
from matplotlib import pyplot as plt


def rl2(pred, true):
    """Erreur relative L² par échantillon."""
    return np.linalg.norm(pred - true, axis=1) / np.linalg.norm(true, axis=1)


def plot_loss(losses, title="Training loss"):
    plt.figure(figsize=(8, 3))
    plt.semilogy(losses)
    plt.title(title)
    plt.xlabel('Epoch'); plt.ylabel('L² relative'); plt.grid(True)
    plt.tight_layout(); plt.show()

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
    dict {c_val: (X_true, X_pred, err)}
        X_true : array (n_samples, N+1)
        X_pred : array (n_samples, N+1)
        err    : array (n_samples,)   erreurs L² relatives
    """
    results = {}
    for c_val in [0.0, 0.5]:
        model, ds_test, _ = models_dict[c_val]
        F      = ds_test.tensors[0].numpy()
        X_true = ds_test.tensors[1].numpy()
        X_pred = predict_fn(model, F, t)
        results[c_val] = (X_true, X_pred, rl2(X_pred, X_true))
    return results


def plot_duffing(results, name, t, A_values_test=None, A_idx=24):
    """
    Visualise les prédictions vs ground truth pour c=0.0 et c=0.5.

    Paramètres
    ----------
    results      : dict {c_val: (X_true, X_pred, err)}  — sortie de compute_predictions
    name         : str   nom du modèle pour la légende
    t            : array (N+1,) grille temporelle
    A_values_test: array amplitudes du set de test
    A_idx        : int   index de l'échantillon à afficher
    """
    if A_values_test is None:
        A_values_test = np.arange(0.14, 9.14, 0.05)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, c_val in zip(axes, [0.0, 0.5]):
        X_true, X_pred, err = results[c_val]

        ax.plot(t, X_true[A_idx],  lw=2,   color='k',        label='Ground truth')
        ax.plot(t, X_pred[A_idx],  lw=1.5, color='tab:blue', ls='-.',
                label=f'{name}  {err.mean():.3f}±{err.std():.3f}')

        ax.set_title(f'Duffing c={c_val} | A={A_values_test[A_idx]:.2f}')
        ax.set_xlabel('t (s)'); ax.set_ylabel('x(t)')
        ax.legend(title='Modèle (L² rel. mean±std)'); ax.grid(True)

    plt.suptitle(f'Duffing — Test set : {name} vs Ground truth',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(); plt.show()

def plot_fem_vs_rk45(t, X_tr, X_te, sol_tr, sol_te, c, T, N):
    err_tr = np.max(np.abs(X_tr - sol_tr.y[0]))
    err_te = np.max(np.abs(X_te - sol_te.y[0]))

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(t, sol_tr.y[0], lw=2,            label='RK45 (référence)')
    axes[0].plot(t, X_tr,        lw=1.5, ls='--', label='FEM (notre solveur)')
    axes[0].set_title(f'Train — c={c}  |  err max={err_tr:.2e}')
    axes[0].set_xlabel('t (s)'); axes[0].legend(); axes[0].grid(True)

    axes[1].plot(t, sol_te.y[0], lw=2,            label='RK45 (référence)')
    axes[1].plot(t, X_te,        lw=1.5, ls='--', label='FEM (notre solveur)')
    axes[1].set_title(f'Test  — c={c}  |  err max={err_te:.2e}')
    axes[1].set_xlabel('t (s)'); axes[1].legend(); axes[1].grid(True)

    plt.suptitle(f'Duffing — FEM vs RK45  (N={N}, Δt={T/N:.4f}s)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout(); plt.show()

def plot_ground_truth_vs_pred(t, preds, c=0.5, A_idx=24):
    """
    Trace x(t) pour l'echantillon A_idx, amortissement c :
      - ground truth
      - predictions FNO, LNO, GRU
    """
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
    ax.set_ylabel('x(t)')
    ax.set_title(f'Ground truth vs predictions -- c={c}, sample #{A_idx}')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'plots/ground_truth_vs_pred_c{str(c).replace(".","")}.png', dpi=150)
    plt.show()
