# fno.py — FNO3d for Brusselator 2D
# ====================================
# Architecture Li2021 adaptée 3D (t, x, y) :
#   - 4 couches SpectralConv3d (width=8, modes=4×4×4)
#   - entrée : (f_tiled, grid_t, grid_x, grid_y) → 4 canaux
#   - lr=5e-4, batch=50, epochs=300
#   - scheduler StepLR (step=100, gamma=0.5)
#   - weight_decay=1e-6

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

class SpectralConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        scale = 1.0 / (in_channels * out_channels)
        self.w1 = nn.Parameter(scale * torch.rand(
            in_channels, out_channels, modes1, modes2, modes3,
            dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.rand(
            in_channels, out_channels, modes1, modes2, modes3,
            dtype=torch.cfloat))
        self.w3 = nn.Parameter(scale * torch.rand(
            in_channels, out_channels, modes1, modes2, modes3,
            dtype=torch.cfloat))
        self.w4 = nn.Parameter(scale * torch.rand(
            in_channels, out_channels, modes1, modes2, modes3,
            dtype=torch.cfloat))

    def cmul3d(self, a, b):
        return torch.einsum("bixyz,ioxyz->boxyz", a, b)

    def forward(self, x):
        B, C, T, X, Y = x.shape
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1], norm="ortho")

        m1 = min(self.modes1, T // 2)
        m2 = min(self.modes2, X // 2)
        m3 = min(self.modes3, Y // 2 + 1)

        out_ft = torch.zeros(B, self.w1.shape[1], T, X, Y // 2 + 1,
                             dtype=torch.cfloat, device=x.device)

        out_ft[:, :,  :m1,  :m2, :m3] = self.cmul3d(
            x_ft[:, :, :m1,  :m2, :m3], self.w1[:, :, :m1, :m2, :m3])
        out_ft[:, :, -m1:,  :m2, :m3] = self.cmul3d(
            x_ft[:, :, -m1:, :m2, :m3], self.w2[:, :, :m1, :m2, :m3])
        out_ft[:, :,  :m1, -m2:, :m3] = self.cmul3d(
            x_ft[:, :, :m1, -m2:, :m3], self.w3[:, :, :m1, :m2, :m3])
        out_ft[:, :, -m1:, -m2:, :m3] = self.cmul3d(
            x_ft[:, :, -m1:,-m2:, :m3], self.w4[:, :, :m1, :m2, :m3])

        return torch.fft.irfftn(out_ft, s=(T, X, Y), norm="ortho")


class FNO3dBruss(nn.Module):
    def __init__(self, width=8, modes1=4, modes2=4, modes3=4,
                 layers_count=4):
        super().__init__()
        self.fc0 = nn.Linear(4, width)

        self.convs = nn.ModuleList([
            SpectralConv3d(width, width, modes1, modes2, modes3)
            for _ in range(layers_count)
        ])
        self.lins = nn.ModuleList([
            nn.Conv3d(width, width, kernel_size=1)
            for _ in range(layers_count)
        ])

        self.fc1 = nn.Linear(width, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        """x : (B, T, X, Y, 4) → out : (B, T, X, Y, 1)"""
        x = self.fc0(x)                          # (B, T, X, Y, width)
        x = x.permute(0, 4, 1, 2, 3)            # (B, width, T, X, Y)

        for conv, lin in zip(self.convs, self.lins):
            x = F.gelu(conv(x) + lin(x))

        x = x.permute(0, 2, 3, 4, 1)            # (B, T, X, Y, width)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)                          # (B, T, X, Y, 1)
        return x


# ─────────────────────────────────────────────────────────────
# 3. Entraînement
# ─────────────────────────────────────────────────────────────

def build_model(width=8, modes1=4, modes2=4, modes3=4,
                layers_count=4, lr=5e-4, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model     = FNO3dBruss(width=width, modes1=modes1, modes2=modes2,
                           modes3=modes3, layers_count=layers_count).to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=lr, weight_decay=1e-6, eps=1e-8)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                step_size=100, gamma=0.5)
    print(f"  Device     : {device}")
    print(f"  Paramètres : {sum(p.numel() for p in model.parameters())}")
    return model, optimizer, scheduler


def train_epoch(model, optimizer, loader, u_norm, clip_grad=1.0):
    device    = next(model.parameters()).device
    criterion = LpLoss(size_average=True)
    model.train()
    total_loss, n_batches = 0.0, 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        out  = model(x_batch)                    # (B, T, X, Y, 1)

        # Décoder pour la loss en espace physique
        out_dec = torch.tensor(
            u_norm.decode(out.cpu().detach().numpy()),
            device=device)
        y_dec   = torch.tensor(
            u_norm.decode(y_batch.cpu().numpy()),
            device=device)

        loss = criterion(out_dec.reshape(out_dec.shape[0], -1),
                         y_dec.reshape(y_dec.shape[0],   -1))
        if torch.isnan(loss):
            print("  [Warning] NaN loss — skipping batch")
            continue
        # Backprop sur la loss normalisée
        loss_norm = criterion(out.reshape(out.shape[0], -1),
                              y_batch.reshape(y_batch.shape[0], -1))
        loss_norm.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


def train(model, optimizer, scheduler, loader, u_norm,
          epochs=300, verbose=True, clip_grad=1.0):
    losses = []
    for ep in range(epochs):
        loss = train_epoch(model, optimizer, loader, u_norm, clip_grad)
        scheduler.step()
        losses.append(loss)
        if verbose and (ep + 1) % 50 == 0:
            print(f"  epoch {ep+1:>3d}/{epochs} — loss={loss:.4e}"
                  f"  lr={scheduler.get_last_lr()[0]:.2e}")
    return losses


# ─────────────────────────────────────────────────────────────
# 4. Prédiction & Évaluation
# ─────────────────────────────────────────────────────────────

def predict(model, X, u_norm, device=None):
    """
    X      : tensor (n, T, s, s, 4)
    → U_pred : array (n, T, s, s) en espace physique
    """
    if device is None:
        device = next(model.parameters()).device
    if not isinstance(X, torch.Tensor):
        X = torch.tensor(X, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        out = model(X.to(device)).cpu().numpy()          # (n, T, s, s, 1)
    return u_norm.decode(out[:, :, :, :, 0])


def eval_model(model, loader, u_norm):
    device    = next(model.parameters()).device
    criterion = LpLoss(size_average=True)
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            out = model(x_batch).cpu().numpy()
            out_dec = u_norm.decode(out[:, :, :, :, 0])
            y_dec   = y_batch.numpy()[:, :, :, :, 0]
            B = out_dec.shape[0]
            out_t = torch.tensor(out_dec)
            y_t   = torch.tensor(y_dec)
            total += criterion(out_t.reshape(B, -1),
                               y_t.reshape(B, -1)).item() * B
            n     += B
    return total / n
