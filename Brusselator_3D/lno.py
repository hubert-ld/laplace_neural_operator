# lno.py — LNO3d for Brusselator 2D
# ====================================
# Architecture Cao2023 (Example 10) :
#   - 1 couche PR3d (width=8, modes=4×4×4)
#   - entrée : (f_tiled, grid_t, grid_x, grid_y) → 4 canaux
#   - lr=5e-3, batch=50, epochs=300
#   - scheduler StepLR (step=100, gamma=0.5)
#   - weight_decay=1e-4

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
# 2. Couche PR3d
# ─────────────────────────────────────────────────────────────

class PR3d(nn.Module):
    """
    Couche Laplace 3D : pole-residue séparable sur (t, x, y).
    x : (B, C_in, T, X, Y) → (B, C_out, T, X, Y)
    """
    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super().__init__()
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        scale = 1.0 / (in_channels * out_channels)
        self.poles1   = nn.Parameter(
            scale * torch.rand(out_channels, modes1, dtype=torch.cfloat))
        self.poles2   = nn.Parameter(
            scale * torch.rand(out_channels, modes2, dtype=torch.cfloat))
        self.poles3   = nn.Parameter(
            scale * torch.rand(out_channels, modes3, dtype=torch.cfloat))
        self.residues = nn.Parameter(
            scale * torch.rand(in_channels, out_channels,
                               modes1, modes2, modes3, dtype=torch.cfloat))

    def forward(self, x, t_grid, x_grid, y_grid):
        """
        x      : (B, C_in, T, X, Y)
        t_grid : (T,)
        x_grid : (X,)  — ici s=14
        y_grid : (Y,)
        """
        B, C, T, X, Y = x.shape
        device = x.device
        m1 = min(self.modes1, T)
        m2 = min(self.modes2, X)
        m3 = min(self.modes3, Y)

        # ── FFT3d ─────────────────────────────────────────────────────────
        alpha = torch.fft.fftn(x, dim=[-3, -2, -1])     # (B, C, T, X, Y)

        # ── Fréquences ────────────────────────────────────────────────────
        dt = (t_grid[1] - t_grid[0]).item()
        dx = (x_grid[1] - x_grid[0]).item()
        dy = (y_grid[1] - y_grid[0]).item()
        jw1 = (1j * torch.fft.fftfreq(T, dt).to(device)
               * 2 * np.pi).to(torch.cfloat)[:m1]       # (m1,)
        jw2 = (1j * torch.fft.fftfreq(X, dx).to(device)
               * 2 * np.pi).to(torch.cfloat)[:m2]       # (m2,)
        jw3 = (1j * torch.fft.fftfreq(Y, dy).to(device)
               * 2 * np.pi).to(torch.cfloat)[:m3]       # (m3,)

        # ── Pôles stabilisés ──────────────────────────────────────────────
        p1 = self.poles1[:, :m1]
        p2 = self.poles2[:, :m2]
        p3 = self.poles3[:, :m3]
        p1 = p1.real.clamp(max=0) + 1j * p1.imag
        p2 = p2.real.clamp(max=0) + 1j * p2.imag
        p3 = p3.real.clamp(max=0) + 1j * p3.imag

        # ── Fonction de transfert ─────────────────────────────────────────
        d1 = jw1.unsqueeze(0) - p1                       # (C_out, m1)
        d2 = jw2.unsqueeze(0) - p2                       # (C_out, m2)
        d3 = jw3.unsqueeze(0) - p3                       # (C_out, m3)
        # denom[o,p,q,r] = d1[o,p]*d2[o,q]*d3[o,r]
        denom = torch.einsum("op,oq,or->opqr", d1, d2, d3)
        denom = denom.abs().clamp(min=1e-6) * torch.exp(1j * denom.angle())

        R    = self.residues[:, :, :m1, :m2, :m3]        # (C_in,C_out,m1,m2,m3)
        H_tf = R / denom.unsqueeze(0)                    # (C_in,C_out,m1,m2,m3)

        alpha_t = alpha[:, :, :m1, :m2, :m3]            # (B,C_in,m1,m2,m3)

        # ── Steady-state ──────────────────────────────────────────────────
        out_ft = torch.einsum("bipqr,iopqr->bopqr",
                              alpha_t, H_tf)
        out_full = torch.zeros(B, self.out_channels, T, X, Y,
                               dtype=torch.cfloat, device=device)
        out_full[:, :, :m1, :m2, :m3] = out_ft
        x_ss = torch.real(torch.fft.ifftn(out_full, s=(T, X, Y)))

        # ── Transient ─────────────────────────────────────────────────────
        C_tr = torch.einsum("bipqr,iopqr->bopqr",
                            alpha_t, -H_tf)               # (B,C_out,m1,m2,m3)

        t_c = t_grid.to(device).to(torch.cfloat)
        x_c = x_grid.to(device).to(torch.cfloat)
        y_c = y_grid.to(device).to(torch.cfloat)

        exp_t = torch.exp(torch.einsum("op,z->opz", p1, t_c))   # (C_out,m1,T)
        exp_x = torch.exp(torch.einsum("oq,x->oqx", p2, x_c))  # (C_out,m2,X)
        exp_y = torch.exp(torch.einsum("or,y->ory", p3, y_c))  # (C_out,m3,Y)

        x_tr = torch.einsum("bopqr,opz,oqx,ory->bozxy",
                             C_tr, exp_t, exp_x, exp_y)
        x_tr = torch.real(x_tr) / (T * X * Y)

        return x_ss + x_tr


# ─────────────────────────────────────────────────────────────
# 3. Architecture LNO3d
# ─────────────────────────────────────────────────────────────

class LNO3dBruss(nn.Module):
    def __init__(self, width=8, modes1=4, modes2=4, modes3=4):
        super().__init__()
        self.fc0   = nn.Linear(4, width)
        self.conv0 = PR3d(width, width, modes1, modes2, modes3)
        self.w0    = nn.Conv3d(width, width, kernel_size=1)
        self.norm  = nn.InstanceNorm3d(width)
        self.fc1   = nn.Linear(width, 64)
        self.fc2   = nn.Linear(64, 1)

    def forward(self, x, t_grid, x_grid, y_grid):
        """x : (B, T, X, Y, 4) → out : (B, T, X, Y, 1)"""
        x = self.fc0(x).permute(0, 4, 1, 2, 3)  # (B, width, T, X, Y)

        x1 = self.norm(self.conv0(self.norm(x), t_grid, x_grid, y_grid))
        x2 = self.w0(x)
        x  = x1 + x2

        x = x.permute(0, 2, 3, 4, 1)             # (B, T, X, Y, width)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)                           # (B, T, X, Y, 1)
        return x


# ─────────────────────────────────────────────────────────────
# 4. Entraînement
# ─────────────────────────────────────────────────────────────

def build_model(width=8, modes1=4, modes2=4, modes3=4,
                lr=5e-3, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model     = LNO3dBruss(width=width, modes1=modes1,
                           modes2=modes2, modes3=modes3).to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                step_size=100, gamma=0.5)
    print(f"  Device     : {device}")
    print(f"  Paramètres : {sum(p.numel() for p in model.parameters())}")
    return model, optimizer, scheduler


def train_epoch(model, optimizer, loader, t_grid, x_grid, y_grid, u_norm):
    device    = next(model.parameters()).device
    criterion = LpLoss(size_average=True)
    model.train()
    total_loss, n_batches = 0.0, 0
    t_grid = t_grid.to(device)
    x_grid = x_grid.to(device)
    y_grid = y_grid.to(device)

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        out = model(x_batch, t_grid, x_grid, y_grid)   # (B,T,X,Y,1)

        loss_norm = criterion(out.reshape(out.shape[0], -1),
                              y_batch.reshape(y_batch.shape[0], -1))
        if torch.isnan(loss_norm):
            print("  [Warning] NaN loss — skipping batch")
            continue
        loss_norm.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss_norm.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


def train(model, optimizer, scheduler, loader,
          t_grid, x_grid, y_grid, u_norm,
          epochs=300, verbose=True):
    for g in [t_grid, x_grid, y_grid]:
        pass
    t_grid = torch.tensor(t_grid, dtype=torch.float32) \
             if not isinstance(t_grid, torch.Tensor) else t_grid
    x_grid = torch.tensor(x_grid, dtype=torch.float32) \
             if not isinstance(x_grid, torch.Tensor) else x_grid
    y_grid = torch.tensor(y_grid, dtype=torch.float32) \
             if not isinstance(y_grid, torch.Tensor) else y_grid

    losses = []
    for ep in range(epochs):
        loss = train_epoch(model, optimizer, loader,
                           t_grid, x_grid, y_grid, u_norm)
        scheduler.step()
        losses.append(loss)
        if verbose and (ep + 1) % 50 == 0:
            print(f"  epoch {ep+1:>3d}/{epochs} — loss={loss:.4e}"
                  f"  lr={scheduler.get_last_lr()[0]:.2e}")
    return losses


# ─────────────────────────────────────────────────────────────
# 5. Prédiction & Évaluation
# ─────────────────────────────────────────────────────────────

def predict(model, X, t_grid, x_grid, y_grid, u_norm, device=None):
    if device is None:
        device = next(model.parameters()).device
    if not isinstance(X, torch.Tensor):
        X = torch.tensor(X, dtype=torch.float32)
    for g in ['t_grid', 'x_grid', 'y_grid']:
        pass
    t_grid = torch.tensor(t_grid, dtype=torch.float32) \
             if not isinstance(t_grid, torch.Tensor) else t_grid
    x_grid = torch.tensor(x_grid, dtype=torch.float32) \
             if not isinstance(x_grid, torch.Tensor) else x_grid
    y_grid = torch.tensor(y_grid, dtype=torch.float32) \
             if not isinstance(y_grid, torch.Tensor) else y_grid
    model.eval()
    with torch.no_grad():
        out = model(X.to(device),
                    t_grid.to(device),
                    x_grid.to(device),
                    y_grid.to(device)).cpu().numpy()
    return u_norm.decode(out[:, :, :, :, 0])


def eval_model(model, loader, t_grid, x_grid, y_grid, u_norm):
    device    = next(model.parameters()).device
    criterion = LpLoss(size_average=True)
    t_grid = torch.tensor(t_grid, dtype=torch.float32) \
             if not isinstance(t_grid, torch.Tensor) else t_grid
    x_grid = torch.tensor(x_grid, dtype=torch.float32) \
             if not isinstance(x_grid, torch.Tensor) else x_grid
    y_grid = torch.tensor(y_grid, dtype=torch.float32) \
             if not isinstance(y_grid, torch.Tensor) else y_grid
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            out = model(x_batch,
                        t_grid.to(device),
                        x_grid.to(device),
                        y_grid.to(device)).cpu().numpy()
            out_dec = u_norm.decode(out[:, :, :, :, 0])
            y_dec   = y_batch.numpy()[:, :, :, :, 0]
            B = out_dec.shape[0]
            total += criterion(
                torch.tensor(out_dec).reshape(B, -1),
                torch.tensor(y_dec).reshape(B, -1)).item() * B
            n += B
    return total / n
