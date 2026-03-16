# vis.py — Visualization utilities for Euler-Bernoulli Beam
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────
# 1. Utilitaires
# ─────────────────────────────────────────────────────────────

def rl2(pred, true):
    """Erreur relative L² par échantillon. (n_samples,)"""
    B = pred.shape[0]
    return (np.linalg.norm(pred.reshape(B, -1) - true.reshape(B, -1), axis=1) /
            np.linalg.norm(true.reshape(B, -1), axis=1))


# ─────────────────────────────────────────────────────────────
# 2. Courbe de loss
# ─────────────────────────────────────────────────────────────

def plot_loss(losses, title="Training loss"):
    plt.figure(figsize=(8, 3))
    plt.semilogy(losses)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────
# 3. Prédiction 2D : heatmap true vs prédit
# ─────────────────────────────────────────────────────────────

def plot_beam(U_true, U_pred, t, x, name, sample_idx=0):
    """
    Visualise la réponse ground truth vs prédite pour un échantillon.

    U_true, U_pred : arrays (n_samples, N_t+1, m)
    t              : array (N_t+1,)
    x              : array (m,)
    """
    err  = rl2(U_pred, U_true)
    vmin = min(U_true[sample_idx].min(), U_pred[sample_idx].min())
    vmax = max(U_true[sample_idx].max(), U_pred[sample_idx].max())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    im0 = axes[0].imshow(U_true[sample_idx].T, origin='lower', aspect='auto',
                         extent=[t[0], t[-1], x[0], x[-1]],
                         vmin=vmin, vmax=vmax, cmap='RdBu_r')
    axes[0].set_title("Ground truth")
    axes[0].set_xlabel("t (s)")
    axes[0].set_ylabel("x (m)")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(U_pred[sample_idx].T, origin='lower', aspect='auto',
                         extent=[t[0], t[-1], x[0], x[-1]],
                         vmin=vmin, vmax=vmax, cmap='RdBu_r')
    axes[1].set_title(f"{name}  (L² rel. = {err[sample_idx]:.3f})")
    axes[1].set_xlabel("t (s)")
    axes[1].set_ylabel("x (m)")
    plt.colorbar(im1, ax=axes[1])

    im2 = axes[2].imshow(np.abs(U_true[sample_idx] - U_pred[sample_idx]).T,
                         origin='lower', aspect='auto',
                         extent=[t[0], t[-1], x[0], x[-1]],
                         cmap='Reds')
    axes[2].set_title(f"|error|  (mean L² = {err.mean():.3f}±{err.std():.3f})")
    axes[2].set_xlabel("t (s)")
    axes[2].set_ylabel("x (m)")
    plt.colorbar(im2, ax=axes[2])

    plt.suptitle(f"Beam — {name} vs Ground truth  (sample {sample_idx})",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────
# 4. Profil spatial à t fixé
# ─────────────────────────────────────────────────────────────

def plot_beam_profile(U_true, U_pred, t, x, name, sample_idx=0, t_idx=-1):
    """Coupe spatiale à un instant donné."""
    err = rl2(U_pred, U_true)
    plt.figure(figsize=(7, 4))
    plt.plot(x, U_true[sample_idx, t_idx], lw=2,   color="k",
             label="Ground truth")
    plt.plot(x, U_pred[sample_idx, t_idx], lw=1.5, color="tab:blue",
             ls="-.", label=f"{name}  L²={err[sample_idx]:.3f}")
    plt.title(f"Beam profile at t={t[t_idx]:.3f} s — sample {sample_idx}")
    plt.xlabel("x (m)")
    plt.ylabel("u(x,t)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────
# 5. Distribution des erreurs L²
# ─────────────────────────────────────────────────────────────

def plot_error_distribution(U_true, U_pred, name):
    err = rl2(U_pred, U_true)
    plt.figure(figsize=(7, 4))
    plt.hist(err, bins=30, color="tab:blue", edgecolor="white", alpha=0.85)
    plt.axvline(err.mean(), color="k", ls="--",
                label=f"mean={err.mean():.3f}  std={err.std():.3f}")
    plt.title(f"Distribution des erreurs L² — {name}")
    plt.xlabel("Erreur L² relative")
    plt.ylabel("Nombre d'échantillons")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_ground_truth_vs_pred(t, x, gt, pred_fno, pred_lno,
                               A_idx=24, x_idx=8):
    """
    Trace u(x[x_idx], t) pour l'échantillon A_idx du test set.
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, gt[A_idx, :, x_idx],
            label='Ground truth', color='black',     linewidth=2)
    ax.plot(t, pred_fno[A_idx, :, x_idx],
            label='FNO',          color='tab:green', linestyle='--')
    ax.plot(t, pred_lno[A_idx, :, x_idx],
            label='LNO',          color='tab:orange',linestyle='--')

    ax.set_xlabel('t')
    ax.set_ylabel(f'u(x={x[x_idx]:.2f}, t)')
    ax.set_title(
        f'Ground truth vs prédictions — sample #{A_idx}, '
        f'noeud x={x[x_idx]:.2f}'
    )
    ax.legend()
    plt.tight_layout()
    plt.savefig('plots/ground_truth_vs_pred_all.png', dpi=150)
    plt.show()

