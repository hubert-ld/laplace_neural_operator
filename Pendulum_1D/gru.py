"""
gru.py — GRU solver for 1D Driven Pendulum
===================================================
Architecture Cao2023 (Table A.2) :
    - 1 couche GRU  (hidden_size=10)
    - 1 couche Dense linéaire (hidden_size → 1)
    - lr=0.001, batch=128
    - iter=20000 / 30000

Opérateur appris : f(t) ∈ R^{N+1} → réponse θ(t)
"""

import numpy as np
import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────
# 1. Architecture
# ─────────────────────────────────────────────────────────────

class GRUSolverPendulum(nn.Module):
    def __init__(self, input_size=1, hidden_size=10, output_size=1):
        super().__init__()
        self.gru   = nn.GRU(input_size, hidden_size, batch_first=True)
        self.dense = nn.Linear(hidden_size, output_size)

    def forward(self, f):
        """f : (batch, N+1, 1) → out : (batch, N+1, 1) (θ(t))"""
        h, _ = self.gru(f)
        return self.dense(h)


# ─────────────────────────────────────────────────────────────
# 2. Entraînement
# ─────────────────────────────────────────────────────────────

def build_model(hidden_size=10, lr=1e-3, device=None):
    """
    Instancie le modèle et l'optimiseur.

    Retourne
    --------
    model     : GRUSolverPendulum
    optimizer : Adam
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model     = GRUSolverPendulum(hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"  Device     : {device}")
    print(f"  Paramètres : {sum(p.numel() for p in model.parameters())}")
    return model, optimizer


def train_iter(model, optimizer, loader):
    """
    Effectue une itération (un batch) d'entraînement.

    Retourne
    --------
    loss : float
    """
    device    = next(model.parameters()).device
    criterion = nn.MSELoss()
    model.train()

    f_batch, y_batch = next(iter(loader))
    f_batch, y_batch = f_batch.to(device), y_batch.to(device)

    optimizer.zero_grad()
    loss = criterion(model(f_batch.unsqueeze(-1)), y_batch.unsqueeze(-1))
    loss.backward()
    optimizer.step()
    return loss.item()


def train(model, optimizer, loader, n_iter=30000, verbose=True):
    """
    Boucle d'entraînement complète (par itérations).

    Paramètres
    ----------
    model     : GRUSolverPendulum
    optimizer : torch.optim
    loader    : DataLoader  — batches (F, Theta), shape (B, N+1)
    n_iter    : int
    verbose   : bool

    Retourne
    --------
    losses : list[float]  — historique de la MSE par itération
    """
    device    = next(model.parameters()).device
    criterion = nn.MSELoss()
    losses    = []
    itr       = 0
    model.train()

    while itr < n_iter:
        for f_batch, y_batch in loader:
            if itr >= n_iter:
                break
            f_batch, y_batch = f_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            out  = model(f_batch.unsqueeze(-1))
            loss = criterion(out, y_batch.unsqueeze(-1))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            itr += 1
            if verbose and itr % 1000 == 0:
                print(f"  iter {itr:>6d}/{n_iter} — loss = {loss.item():.4e}")

    return losses


# ─────────────────────────────────────────────────────────────
# 3. Prédiction
# ─────────────────────────────────────────────────────────────

def predict(model, F, t=None, device=None):
    """
    F : array ou tensor (n_samples, N+1)
    t : ignoré (présent pour uniformiser l'interface avec FNO et LNO)
    Retourne Y_pred : array (n_samples, N+1)  (θ(t))
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        if not isinstance(F, torch.Tensor):
            F = torch.tensor(F, dtype=torch.float32)
        return model(F.unsqueeze(-1).to(device)).squeeze(-1).cpu().numpy()


# ─────────────────────────────────────────────────────────────
# 4. Sauvegarde / chargement
# ─────────────────────────────────────────────────────────────

def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f"  Modèle sauvegardé : {path}")


def load_model(path, hidden_size=10, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GRUSolverPendulum(hidden_size=hidden_size).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
