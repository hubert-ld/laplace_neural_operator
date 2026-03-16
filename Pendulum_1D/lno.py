"""
lno.py — LNO solver for 1D Driven Pendulum
===================================================
Architecture Cao2023 :
    - 1 couche Laplace PR  (width=4, modes=16)
    - lr=0.002, batch=20, epochs=1000
    - scheduler StepLR (step=100, gamma=0.5)

Opérateur appris : f(t) ∈ R^{N+1} → réponse θ(t)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────
# 1. Loss relative L²
# ─────────────────────────────────────────────────────────────

class LpLoss(nn.Module):
    def __init__(self, p=2, size_average=True):
        super().__init__()
        self.p = p
        self.size_average = size_average

    def forward(self, pred, target):
        diff = torch.norm(pred - target, p=self.p, dim=-1)
        norm = torch.norm(target,      p=self.p, dim=-1) + 1e-8
        loss = diff / norm
        return loss.mean() if self.size_average else loss.sum()


# ─────────────────────────────────────────────────────────────
# 2. Architecture PR + LNO
# ─────────────────────────────────────────────────────────────

class PR(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (in_channels * out_channels)
        self.weights_pole = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes,
                               dtype=torch.cfloat)
        )
        self.weights_residue = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes,
                               dtype=torch.cfloat)
        )

    def forward(self, x, t):
        """
        x : (B, C, N)
        t : (N+1,) ou (N,) (grille temporelle)
        """
        B, C, N = x.shape
        dt = (t[1] - t[0]).item()

        alpha   = torch.fft.fft(x, dim=-1)
        lambda1 = (torch.fft.fftfreq(N, dt) * 2 * np.pi * 1j).to(x.device)
        lambda1 = lambda1.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

        Hw = self.weights_residue * torch.div(1, torch.sub(lambda1, self.weights_pole))

        output_residue1 = torch.einsum("bix, xiok -> box", alpha, Hw)
        output_residue2 = torch.einsum("bix, xiok -> bok", alpha, -Hw)

        x1 = torch.fft.ifft(output_residue1, n=N, dim=-1)
        x1 = torch.real(x1)

        t_c   = t.to(x.device).type(torch.complex64)
        term1 = torch.einsum("iox, z -> ioxz", self.weights_pole, t_c)
        term2 = torch.exp(term1)
        x2    = torch.einsum("bix, ioxz -> boz", output_residue2, term2)
        x2    = torch.real(x2) / N

        return x1 + x2


class LNO1dPendulum(nn.Module):
    def __init__(self, width=4, modes=16):
        super().__init__()
        self.fc0   = nn.Linear(1, width)
        self.conv0 = PR(width, width, modes)
        self.w0    = nn.Conv1d(width, width, kernel_size=1)
        self.fc1   = nn.Linear(width, 128)
        self.fc2   = nn.Linear(128, 1)

    def forward(self, x, t):
        """x : (batch, N+1, 1), t : (N+1,) → out : (batch, N+1) (θ(t))"""
        x = self.fc0(x).permute(0, 2, 1)   # (B, width, N+1)
        x = self.conv0(x, t) + self.w0(x)
        x = x.permute(0, 2, 1)
        x = torch.sin(self.fc1(x))
        return self.fc2(x).squeeze(-1)


# ─────────────────────────────────────────────────────────────
# 3. Entraînement
# ─────────────────────────────────────────────────────────────

def build_model(width=4, modes=16, lr=2e-3, device=None):
    """
    Instancie le modèle, l'optimiseur et le scheduler.

    Retourne
    --------
    model     : LNO1dPendulum
    optimizer : Adam
    scheduler : StepLR
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model     = LNO1dPendulum(width=width, modes=modes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                step_size=250,
                                                gamma=0.5)

    print(f"  Device     : {device}")
    print(f"  Paramètres : {sum(p.numel() for p in model.parameters())}")
    return model, optimizer, scheduler


def train_epoch(model, optimizer, loader, t):
    """
    Effectue une seule epoch d'entraînement.

    Paramètres
    ----------
    model     : LNO1dPendulum
    optimizer : torch.optim
    loader    : DataLoader  — batches (F, Theta)
    t         : tensor (N+1,) — grille temporelle

    Retourne
    --------
    loss_mean : float  — loss L² relative moyenne sur l'epoch
    """
    device    = next(model.parameters()).device
    criterion = LpLoss(size_average=True)
    model.train()
    total_loss = 0.0

    for f_batch, y_batch in loader:
        f_batch = f_batch.unsqueeze(-1) if f_batch.dim() == 2 else f_batch
        f_batch, y_batch = f_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        loss = criterion(model(f_batch, t), y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def train(model, optimizer, scheduler, loader, t, epochs=1000, verbose=True):
    """
    Boucle d'entraînement complète.

    Paramètres
    ----------
    model     : LNO1dPendulum
    optimizer : torch.optim
    scheduler : torch.optim.lr_scheduler
    loader    : DataLoader  — batches (F, Theta)
    t         : array ou tensor (N+1,) — grille temporelle
    epochs    : int
    verbose   : bool

    Retourne
    --------
    losses : list[float]  — historique de la loss L² relative par epoch
    """
    if not isinstance(t, torch.Tensor):
        t = torch.tensor(t, dtype=torch.float32)
    t = t.to(next(model.parameters()).device)

    losses = []
    for ep in range(epochs):
        loss = train_epoch(model, optimizer, loader, t)
        scheduler.step()
        losses.append(loss)
        if verbose and (ep + 1) % 100 == 0:
            print(f"  epoch {ep+1:>4d}/{epochs} — loss = {loss:.4e}")

    return losses


# ─────────────────────────────────────────────────────────────
# 4. Prédiction
# ─────────────────────────────────────────────────────────────

def predict(model, F, t, device=None):
    """
    F : array ou tensor (n_samples, N+1)
    t : array ou tensor (N+1,)
    Retourne Y_pred : array (n_samples, N+1) (θ(t))
    """
    if device is None:
        device = next(model.parameters()).device
    if not isinstance(t, torch.Tensor):
        t = torch.tensor(t, dtype=torch.float32)
    if not isinstance(F, torch.Tensor):
        F = torch.tensor(F, dtype=torch.float32)
    t = t.to(device)
    model.eval()
    with torch.no_grad():
        return model(F.unsqueeze(-1).to(device), t).cpu().numpy()


# ─────────────────────────────────────────────────────────────
# 5. Sauvegarde / chargement
# ─────────────────────────────────────────────

def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f"  Modèle sauvegardé : {path}")


def load_model(path, width=4, modes=16, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LNO1dPendulum(width=width, modes=modes).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
