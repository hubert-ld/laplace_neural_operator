# lno.py — LNO2d for Euler-Bernoulli Beam
# =========================================
# Architecture Cao2023 (Example 7) :
#     - 1 couche PR2d  (width=16, modes1=4, modes2=4)
#     - entrée : (f, grid_x, grid_t) → 3 canaux
#     - lr=2e-3, batch=50, epochs=1000
#     - scheduler StepLR (step=100, gamma=0.5)
#     - weight_decay=1e-4
#
# Opérateur appris : f(x,t) ∈ R^{N_t+1 × n_nodes} → u(x,t)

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
# 2. Couche Pole-Residue 2D
# ─────────────────────────────────────────────────────────────

class PR2d(nn.Module):
    """
    Couche Laplace 2D : décompose la réponse en partie
    steady-state (iFFT2) + partie transiente (pole-residue 2D séparable).
    x : (B, C_in, H, W) → (B, C_out, H, W)
    """
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        self.poles1   = nn.Parameter(
            scale * torch.rand(out_channels, modes1, dtype=torch.cfloat))
        self.poles2   = nn.Parameter(
            scale * torch.rand(out_channels, modes2, dtype=torch.cfloat))
        self.residues = nn.Parameter(
            scale * torch.rand(in_channels, out_channels,
                               modes1, modes2, dtype=torch.cfloat))

    def forward(self, x, t_grid, x_grid):
        """
        x      : (B, C_in, H, W)
        t_grid : (H,)
        x_grid : (W,)
        """
        B, C, H, W = x.shape
        device = x.device
        m1 = min(self.modes1, H)
        m2 = min(self.modes2, W)

        # ── FFT2 ──────────────────────────────────────────────────────────
        alpha = torch.fft.fft2(x, dim=[-2, -1])         # (B, C, H, W)

        # ── Fréquences ────────────────────────────────────────────────────
        dt = (t_grid[1] - t_grid[0]).item()
        dx = (x_grid[1] - x_grid[0]).item()
        omega_t = torch.fft.fftfreq(H, dt).to(device) * 2 * np.pi  # (H,)
        omega_x = torch.fft.fftfreq(W, dx).to(device) * 2 * np.pi  # (W,)

        jw1 = (1j * omega_t[:m1]).to(torch.cfloat)      # (m1,)
        jw2 = (1j * omega_x[:m2]).to(torch.cfloat)      # (m2,)

        # ── Pôles stabilisés ──────────────────────────────────────────────
        p1 = self.poles1[:, :m1]                         # (C_out, m1)
        p2 = self.poles2[:, :m2]                         # (C_out, m2)
        p1 = p1.real.clamp(max=0) + 1j * p1.imag
        p2 = p2.real.clamp(max=0) + 1j * p2.imag

        # ── Fonction de transfert H[i,o,p,q] ──────────────────────────────
        denom1 = jw1.unsqueeze(0) - p1                   # (C_out, m1)
        denom2 = jw2.unsqueeze(0) - p2                   # (C_out, m2)
        denom  = torch.einsum("op,oq->opq",
                              denom1, denom2)             # (C_out, m1, m2)
        denom  = (denom.abs().clamp(min=1e-6)
                  * torch.exp(1j * denom.angle()))

        R    = self.residues[:, :, :m1, :m2]             # (C_in, C_out, m1, m2)
        H_tf = R / denom.unsqueeze(0)                    # (C_in, C_out, m1, m2)

        alpha_trunc = alpha[:, :, :m1, :m2]              # (B, C_in, m1, m2)

        # ── Steady-state ──────────────────────────────────────────────────
        out1_ft = torch.einsum("bipq,iopq->bopq",
                               alpha_trunc, H_tf)         # (B, C_out, m1, m2)
        out1_full = torch.zeros(B, self.out_channels, H, W,
                                dtype=torch.cfloat, device=device)
        out1_full[:, :, :m1, :m2] = out1_ft
        x_ss = torch.real(torch.fft.ifft2(out1_full, s=(H, W)))

        # ── Transient ─────────────────────────────────────────────────────
        C_tr = torch.einsum("bipq,iopq->bopq",
                            alpha_trunc, -H_tf)           # (B, C_out, m1, m2)

        t_c = t_grid.to(device).to(torch.cfloat)         # (H,)
        x_c = x_grid.to(device).to(torch.cfloat)         # (W,)

        exp_t = torch.exp(
            torch.einsum("op,h->oph", p1, t_c))          # (C_out, m1, H)
        exp_x = torch.exp(
            torch.einsum("oq,w->oqw", p2, x_c))          # (C_out, m2, W)

        x_tr = torch.einsum("bopq,oph,oqw->bohw",
                             C_tr, exp_t, exp_x)
        x_tr = torch.real(x_tr) / (H * W)

        return x_ss + x_tr


# ─────────────────────────────────────────────────────────────
# 3. Architecture LNO2d
# ─────────────────────────────────────────────────────────────

class LNO2dBeam(nn.Module):
    def __init__(self, width=16, modes1=4, modes2=4):
        super().__init__()
        self.fc0   = nn.Linear(3, width)
        self.conv0 = PR2d(width, width, modes1, modes2)
        self.w0    = nn.Conv2d(width, width, kernel_size=1)
        self.norm  = nn.InstanceNorm2d(width)
        self.fc1   = nn.Linear(width, 128)
        self.fc2   = nn.Linear(128, 1)

    def get_grid(self, shape, device):
        B, H, W = shape
        gx = (torch.linspace(0, 1, W, device=device)
              .reshape(1, 1, W, 1).expand(B, H, W, 1))
        gt = (torch.linspace(0, 1, H, device=device)
              .reshape(1, H, 1, 1).expand(B, H, W, 1))
        return torch.cat([gx, gt], dim=-1)

    def forward(self, x, t_grid, x_grid):
        """x : (B, H, W, 1) → out : (B, H, W)"""
        B, H, W, _ = x.shape
        grid = self.get_grid((B, H, W), x.device)
        x = torch.cat([x, grid], dim=-1)         # (B, H, W, 3)
        x = self.fc0(x).permute(0, 3, 1, 2)     # (B, width, H, W)

        x1 = self.norm(self.conv0(self.norm(x), t_grid, x_grid))
        x2 = self.w0(x)
        x  = x1 + x2

        x = x.permute(0, 2, 3, 1)               # (B, H, W, width)
        x = torch.sin(self.fc1(x))
        x = self.fc2(x).squeeze(-1)              # (B, H, W)
        return x


# ─────────────────────────────────────────────────────────────
# 4. Entraînement
# ─────────────────────────────────────────────────────────────

def build_model(width=16, modes1=4, modes2=4, lr=2e-3, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model     = LNO2dBeam(width=width, modes1=modes1,
                          modes2=modes2).to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                step_size=100, gamma=0.5)
    print(f"  Device     : {device}")
    print(f"  Paramètres : {sum(p.numel() for p in model.parameters())}")
    return model, optimizer, scheduler


def train_epoch(model, optimizer, loader, t_grid, x_grid):
    device    = next(model.parameters()).device
    criterion = LpLoss(size_average=True)
    model.train()
    total_loss, n_batches = 0.0, 0
    t_grid = t_grid.to(device)
    x_grid = x_grid.to(device)

    for f_batch, u_batch in loader:
        f_batch = f_batch.unsqueeze(-1) if f_batch.dim() == 3 else f_batch
        f_batch, u_batch = f_batch.to(device), u_batch.to(device)

        optimizer.zero_grad()
        out  = model(f_batch, t_grid, x_grid)
        loss = criterion(out, u_batch)
        if torch.isnan(loss):
            print("  [Warning] NaN loss — skipping batch")
            continue
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


def train(model, optimizer, scheduler, loader, t_grid, x_grid,
          epochs=1000, verbose=True):
    if not isinstance(t_grid, torch.Tensor):
        t_grid = torch.tensor(t_grid, dtype=torch.float32)
    if not isinstance(x_grid, torch.Tensor):
        x_grid = torch.tensor(x_grid, dtype=torch.float32)

    losses = []
    for ep in range(epochs):
        loss = train_epoch(model, optimizer, loader, t_grid, x_grid)
        scheduler.step()
        losses.append(loss)
        if verbose and (ep + 1) % 100 == 0:
            print(f"  epoch {ep+1:>4d}/{epochs} — loss={loss:.4e}"
                  f"  lr={scheduler.get_last_lr()[0]:.2e}")
    return losses


# ─────────────────────────────────────────────────────────────
# 5. Prédiction & Évaluation
# ─────────────────────────────────────────────────────────────

def predict(model, F, t_grid, x_grid, device=None):
    """F : (n_samples, H, W) → U_pred : (n_samples, H, W)"""
    if device is None:
        device = next(model.parameters()).device
    if not isinstance(F, torch.Tensor):
        F = torch.tensor(F, dtype=torch.float32)
    if not isinstance(t_grid, torch.Tensor):
        t_grid = torch.tensor(t_grid, dtype=torch.float32)
    if not isinstance(x_grid, torch.Tensor):
        x_grid = torch.tensor(x_grid, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        return model(F.unsqueeze(-1).to(device),
                     t_grid.to(device),
                     x_grid.to(device)).cpu().numpy()


def eval_model(model, loader, t_grid, x_grid):
    device    = next(model.parameters()).device
    criterion = LpLoss(size_average=True)
    if not isinstance(t_grid, torch.Tensor):
        t_grid = torch.tensor(t_grid, dtype=torch.float32)
    if not isinstance(x_grid, torch.Tensor):
        x_grid = torch.tensor(x_grid, dtype=torch.float32)
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for f_batch, u_batch in loader:
            f_batch = f_batch.unsqueeze(-1) if f_batch.dim() == 3 else f_batch
            f_batch, u_batch = f_batch.to(device), u_batch.to(device)
            total += criterion(
                model(f_batch, t_grid.to(device), x_grid.to(device)),
                u_batch).item() * f_batch.shape[0]
            n += f_batch.shape[0]
    return total / n
