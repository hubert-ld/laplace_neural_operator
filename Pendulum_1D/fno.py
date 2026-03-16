"""
fno_pendulum.py — FNO solver for 1D Driven Pendulum
====================================================
Architecture Li2021 / Cao2023 :
    - 4 couches Fourier  (width=32, modes=16)
    - lr=0.001, batch=20, epochs=1000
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
# 2. Architecture
# ─────────────────────────────────────────────────────────────

class FNO1dPendulum(nn.Module):
    def __init__(self, width=32, modes=16, layers_count=4):
        super().__init__()
        self.modes        = modes
        self.layers_count = layers_count

        # entrée : (f, t_normalisé)
        self.fc0 = nn.Linear(2, width)

        scale = 1.0 / (width * width)
        self.fourier_weights = nn.ParameterList([
            nn.Parameter(scale * torch.rand(width, width, modes,
                                            dtype=torch.cfloat))
            for _ in range(layers_count)
        ])
        self.linear_layers = nn.ModuleList([
            nn.Conv1d(width, width, kernel_size=1)
            for _ in range(layers_count)
        ])

        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x, t_grid):
        """
        x      : (B, N, 1)  — signal de forçage
        t_grid : (N,)       — grille temporelle normalisée [0, 1]
        → out  : (B, N)     — angle θ(t)
        """
        B, N, _ = x.shape
        t = t_grid.to(x.device).reshape(1, N, 1).expand(B, N, 1)
        x = torch.cat([x, t], dim=-1)      # (B, N, 2)

        x = self.fc0(x)                    # (B, N, width)
        x = x.permute(0, 2, 1)             # (B, width, N)

        for weights, lin in zip(self.fourier_weights, self.linear_layers):
            # couche Fourier
            x_ft   = torch.fft.rfft(x, dim=-1)
            out_ft = torch.zeros(B, x.shape[1], x_ft.size(-1),
                                 dtype=torch.cfloat, device=x.device)
            n_modes = min(self.modes, x_ft.size(-1))
            out_ft[:, :, :n_modes] = torch.einsum(
                "bix, iox -> box", x_ft[:, :, :n_modes], weights[:, :, :n_modes]
            )
            x1 = torch.fft.irfft(out_ft, n=N, dim=-1)

            # branche linéaire
            x2 = lin(x)
            x  = F.gelu(x1 + x2)

        x = x.permute(0, 2, 1)            # (B, N, width)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)                   # (B, N, 1)
        return x.squeeze(-1)              # (B, N)


# ─────────────────────────────────────────────────────────────
# 3. Entraînement
# ─────────────────────────────────────────────────────────────

def build_model(width=32, modes=16, layers_count=4, lr=1e-3, device=None):
    """
    Instancie le modèle, l'optimiseur et le scheduler.

    Retourne
    --------
    model     : FNO1dPendulum
    optimizer : Adam
    scheduler : StepLR
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model     = FNO1dPendulum(width=width,
                              modes=modes,
                              layers_count=layers_count).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                step_size=100,
                                                gamma=0.5)

    print(f"  Device     : {device}")
    print(f"  Paramètres : {sum(p.numel() for p in model.parameters())}")
    return model, optimizer, scheduler


def train_epoch(model, optimizer, loader, t_norm, clip_grad=1.0):
    device    = next(model.parameters()).device
    criterion = LpLoss(size_average=True)
    model.train()
    total_loss = 0.0

    for f_batch, y_batch in loader:
        f_batch = f_batch.unsqueeze(-1) if f_batch.dim() == 2 else f_batch
        f_batch, y_batch = f_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        loss = criterion(model(f_batch, t_norm), y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def train(model, optimizer, scheduler, loader, t_norm,
          epochs=500, verbose=True, clip_grad=1.0):
    losses = []
    for ep in range(epochs):
        loss = train_epoch(model, optimizer, loader, t_norm,
                          clip_grad=clip_grad)
        scheduler.step()
        losses.append(loss)
        if verbose and (ep + 1) % 100 == 0:
            lr_now = scheduler.get_last_lr()[0]
            print(f"  epoch {ep+1:>4d}/{epochs} — loss={loss:.4e}  lr={lr_now:.2e}")
    return losses


# ─────────────────────────────────────────────────────────────
# 4. Évaluation
# ─────────────────────────────────────────────────────────────

def eval(model, loader, t, criterion=None):
    if criterion is None:
        criterion = LpLoss(size_average=True)
    if not isinstance(t, torch.Tensor):
        t = torch.tensor(t, dtype=torch.float32)
    t_norm = (t - t.min()) / (t.max() - t.min())
    t_norm = t_norm.to(next(model.parameters()).device)

    model.eval()
    idx = 0
    loss_sum = 0.0
    with torch.no_grad():
        for inp, out in loader:
            inp = inp.unsqueeze(-1) if inp.dim() == 2 else inp
            inp, out = inp.to(next(model.parameters()).device), out.to(next(model.parameters()).device)
            loss_sum += criterion(model(inp, t_norm), out).item() * inp.shape[0]
            idx += inp.shape[0]
    return loss_sum / idx


# ─────────────────────────────────────────────────────────────
# 5. Prédiction
# ─────────────────────────────────────────────────────────────

def predict(model, F, t, device=None):
    """
    F : array ou tensor (n_samples, N+1)
    t : array ou tensor (N+1,)
    → Y_pred : array (n_samples, N+1)  (θ(t))
    """
    if device is None:
        device = next(model.parameters()).device
    if not isinstance(t, torch.Tensor):
        t = torch.tensor(t, dtype=torch.float32)
    t_norm = (t - t.min()) / (t.max() - t.min())
    if not isinstance(F, torch.Tensor):
        F = torch.tensor(F, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        return model(F.unsqueeze(-1).to(device),
                     t_norm.to(device)).cpu().numpy()


# ─────────────────────────────────────────────────────────────
# 6. Sauvegarde / chargement
# ─────────────────────────────────────────────────────────────

def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f"  Modèle sauvegardé : {path}")


def load_model(path, width=32, modes=16, layers_count=4, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FNO1dPendulum(width=width,
                          modes=modes,
                          layers_count=layers_count).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
