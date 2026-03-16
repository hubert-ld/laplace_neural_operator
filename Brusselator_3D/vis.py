# vis.py — Visualization for Brusselator 2D
# ==========================================

import numpy as np
import matplotlib.pyplot as plt


def rl2(pred, true):
    """Erreur relative L² par échantillon. (n_samples,)"""
    B = pred.shape[0]
    return (np.linalg.norm(pred.reshape(B, -1) - true.reshape(B, -1), axis=1) /
            (np.linalg.norm(true.reshape(B, -1), axis=1) + 1e-8))


def plot_loss(losses, title="Training loss"):
    plt.figure(figsize=(8, 3))
    plt.semilogy(losses)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_brusselator(U_true, U_pred, t_idx=-1, sample_idx=0, name="Model"):
    """
    Heatmap 2D (x,y) à un instant t_idx.
    U_true, U_pred : (n_samples, N_t, s, s)
    """
    err = rl2(U_pred, U_true)
    vmin = min(U_true[sample_idx, t_idx].min(),
               U_pred[sample_idx, t_idx].min())
    vmax = max(U_true[sample_idx, t_idx].max(),
               U_pred[sample_idx, t_idx].max())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    im0 = axes[0].imshow(U_true[sample_idx, t_idx],
                         origin='lower', vmin=vmin, vmax=vmax, cmap='RdBu_r')
    axes[0].set_title("Ground truth")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(U_pred[sample_idx, t_idx],
                         origin='lower', vmin=vmin, vmax=vmax, cmap='RdBu_r')
    axes[1].set_title(f"{name}  (L²={err[sample_idx]:.3f})")
    plt.colorbar(im1, ax=axes[1])

    im2 = axes[2].imshow(
        np.abs(U_true[sample_idx, t_idx] - U_pred[sample_idx, t_idx]),
        origin='lower', cmap='Reds')
    axes[2].set_title(f"|error|  (mean={err.mean():.3f}±{err.std():.3f})")
    plt.colorbar(im2, ax=axes[2])

    plt.suptitle(f"Brusselator — {name}  (sample {sample_idx}, "
                 f"t_idx={t_idx})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_time_series(U_true, U_pred, x_idx=7, y_idx=7,
                     sample_idx=0, name="Model"):
    """Série temporelle en un point (x_idx, y_idx)."""
    err = rl2(U_pred, U_true)
    plt.figure(figsize=(8, 4))
    plt.plot(U_true[sample_idx, :, x_idx, y_idx],
             lw=2, color='k', label='Ground truth')
    plt.plot(U_pred[sample_idx, :, x_idx, y_idx],
             lw=1.5, ls='-.', color='tab:blue',
             label=f'{name}  L²={err[sample_idx]:.3f}')
    plt.title(f"Brusselator — point ({x_idx},{y_idx}), sample {sample_idx}")
    plt.xlabel("t index")
    plt.ylabel("u(x,y,t)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_error_distribution(U_true, U_pred, name):
    err = rl2(U_pred, U_true)
    plt.figure(figsize=(7, 4))
    plt.hist(err, bins=20, color='tab:blue',
             edgecolor='white', alpha=0.85)
    plt.axvline(err.mean(), color='k', ls='--',
                label=f"mean={err.mean():.3f}  std={err.std():.3f}")
    plt.title(f"Distribution des erreurs L² — {name}")
    plt.xlabel("Erreur L² relative")
    plt.ylabel("Nombre d'échantillons")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_ground_truth_vs_pred(t, gt, pred_fno, pred_lno,
                               A_idx=24, xi=7, yi=7):
    """
    Trace u(xi, yi, t) pour l'echantillon A_idx :
      - ground truth
      - predictions FNO, LNO
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, gt[A_idx, :, xi, yi],
            label='Ground truth', color='black',      linewidth=2)
    ax.plot(t, pred_fno[A_idx, :, xi, yi],
            label='FNO',          color='tab:green',  linestyle='--')
    ax.plot(t, pred_lno[A_idx, :, xi, yi],
            label='LNO',          color='tab:orange', linestyle='--')

    ax.set_xlabel('t')
    ax.set_ylabel(f'u(x={xi}, y={yi}, t)')
    ax.set_title(f'Ground truth vs predictions -- sample #{A_idx}, '
                 f'noeud ({xi},{yi})')
    ax.legend()
    plt.tight_layout()
    plt.savefig('plots/ground_truth_vs_pred.png', dpi=150)
    plt.show()

