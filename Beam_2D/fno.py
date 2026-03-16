# fno.py — FNO2d for Euler-Bernoulli Beam
# =========================================
# Architecture Li2021 adaptée 2D :
#     - 4 couches Fourier 2D  (width=16, modes1=4, modes2=4)
#     - entrée : (f, grid_x, grid_t) → 3 canaux
#     - lr=5e-4, batch=50, epochs=1000
#     - scheduler StepLR (step=100, gamma=0.5)
#     - weight_decay=1e-6
#
# Opérateur appris : f(x,t) ∈ R^{N_t+1 × m} → u(x,t)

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
        B = pred.shape[0]
        diff = torch.norm(pred.reshape(B, -1) - target.reshape(B, -1),
                          p=self.p, dim=-1)
        norm = torch.norm(target.reshape(B, -1), p=self.p, dim=-1) + 1e-8
        loss = diff / norm
        return loss.mean() if self.size_average else loss.sum()


# ─────────────────────────────────────────────────────────────
# 2. Architecture
# ─────────────────────────────────────────────────────────────

class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels,
                               modes1, modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels,
                               modes1, modes2, dtype=torch.cfloat))

    def compl_mul2d(self, a, b):
        return torch.einsum("bixy,ioxy->boxy", a, b)

    def forward(self, x):
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")

        m1 = min(self.modes1, H // 2)
        m2 = min(self.modes2, W // 2 + 1)

        out_ft = torch.zeros(B, self.weights1.shape[1],
                             H, W // 2 + 1,
                             dtype=torch.cfloat, device=x.device)

        out_ft[:, :,  :m1, :m2] = self.compl_mul2d(
            x_ft[:, :,  :m1, :m2], self.weights1[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = self.compl_mul2d(
            x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2])

        return torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")


class FNO2dBeam(nn.Module):
    def __init__(self, width=16, modes1=4, modes2=4, layers_count=4):
        super().__init__()
        self.fc0 = nn.Linear(3, width)   # (f, grid_x, grid_t)

        self.convs = nn.ModuleList([
            SpectralConv2d(width, width, modes1, modes2)
            for _ in range(layers_count)
        ])
        self.lins = nn.ModuleList([
            nn.Conv2d(width, width, kernel_size=1)
            for _ in range(layers_count)
        ])

        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)

    def get_grid(self, shape, device):
        B, H, W = shape
        gx = torch.linspace(0, 1, W, device=device).reshape(1, 1, W, 1).expand(B, H, W, 1)
        gt = torch.linspace(0, 1, H, device=device).reshape(1, H, 1, 1).expand(B, H, W, 1)
        return torch.cat([gx, gt], dim=-1)

    def forward(self, x):
        """x : (B, N_t+1, m, 1) → out : (B, N_t+1, m)"""
        B, H, W, _ = x.shape
        grid = self.get_grid((B, H, W), x.device)
        x = torch.cat([x, grid], dim=-1)       # (B, H, W, 3)
        x = self.fc0(x)                         # (B, H, W, width)
        x = x.permute(0, 3, 1, 2)              # (B, width, H, W)

        for conv, lin in zip(self.convs, self.lins):
            x = F.gelu(conv(x) + lin(x))

        x = x.permute(0, 2, 3, 1)              # (B, H, W, width)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)                         # (B, H, W, 1)
        return x.squeeze(-1)                    # (B, H, W)


# ─────────────────────────────────────────────────────────────
# 3. Entraînement
# ─────────────────────────────────────────────────────────────

def build_model(width=16, modes1=4, modes2=4, layers_count=4,
                lr=5e-4, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model     = FNO2dBeam(width=width, modes1=modes1,
                          modes2=modes2, layers_count=layers_count).to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=lr, weight_decay=1e-6, eps=1e-8)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                step_size=100, gamma=0.5)
    print(f"  Device     : {device}")
    print(f"  Paramètres : {sum(p.numel() for p in model.parameters())}")
    return model, optimizer, scheduler


def train_epoch(model, optimizer, loader, clip_grad=1.0):
    device    = next(model.parameters()).device
    criterion = LpLoss(size_average=True)
    model.train()
    total_loss = 0.0

    for f_batch, u_batch in loader:
        f_batch = f_batch.unsqueeze(-1) if f_batch.dim() == 3 else f_batch
        f_batch, u_batch = f_batch.to(device), u_batch.to(device)

        optimizer.zero_grad()
        out  = model(f_batch)
        loss = criterion(out, u_batch)
        if torch.isnan(loss):
            print("  [Warning] NaN loss detected — skipping batch")
            continue
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


def train(model, optimizer, scheduler, loader,
          epochs=1000, verbose=True, clip_grad=1.0):
    losses = []
    for ep in range(epochs):
        loss = train_epoch(model, optimizer, loader, clip_grad)
        scheduler.step()
        losses.append(loss)
        if verbose and (ep + 1) % 100 == 0:
            print(f"  epoch {ep+1:>4d}/{epochs} — loss={loss:.4e}"
                  f"  lr={scheduler.get_last_lr()[0]:.2e}")
    return losses


# ─────────────────────────────────────────────────────────────
# 4. Prédiction
# ─────────────────────────────────────────────────────────────

def predict(model, F, device=None):
    """
    F : array ou tensor (n_samples, N_t+1, m)
    → U_pred : array (n_samples, N_t+1, m)
    """
    if device is None:
        device = next(model.parameters()).device
    if not isinstance(F, torch.Tensor):
        F = torch.tensor(F, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        return model(F.unsqueeze(-1).to(device)).cpu().numpy()


# ─────────────────────────────────────────────────────────────
# 5. Évaluation
# ─────────────────────────────────────────────────────────────

def eval_model(model, loader):
    device    = next(model.parameters()).device
    criterion = LpLoss(size_average=True)
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for f_batch, u_batch in loader:
            f_batch = f_batch.unsqueeze(-1) if f_batch.dim() == 3 else f_batch
            f_batch, u_batch = f_batch.to(device), u_batch.to(device)
            total += criterion(model(f_batch), u_batch).item() * f_batch.shape[0]
            n     += f_batch.shape[0]
    return total / n
