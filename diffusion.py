"""
Conditional diffusion model (DDPM) that learns the Inverse Geometric Model (pose -> q).
The network predicts the Gaussian noise that was added to q. Inference: predict_q().
"""
import csv
import os
import time

import torch
from torch import nn

from robot import Q_MAX, Q_MIN, angles_to_vectors, dgm, pose_error, pose_to_vector, vectors_to_angles

# Apple GPU if available, else CPU
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class NoisePredictor(nn.Module):
    """Noisy q (N, 12) + pose (N, 9) + t/T (N, 1)  ->  predicted noise (N, 6, 2)"""

    def __init__(self, hidden_size, hidden_layers):
        super().__init__()
        layers = [nn.Linear(22, hidden_size), nn.SiLU()]
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_size, hidden_size), nn.SiLU()]
        layers += [nn.Linear(hidden_size, 12), nn.Unflatten(-1, (6, 2))]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)       # not normalized: the noise is not a unit vector


def predict_noise(net, q0, p, t, noise, alpha_bars, T):
    """Adds noise to q0 up to the timestep t, then the network predicts that noise."""
    B = q0.shape[0]
    alpha_bar_t = alpha_bars[t - 1].view(B, 1, 1)

    # Forward diffusion
    qt = torch.sqrt(alpha_bar_t) * q0 + torch.sqrt(1 - alpha_bar_t) * noise

    # Model input
    x = torch.cat([
        qt.flatten(start_dim=1),
        p,
        (t.float() / T).unsqueeze(1),
    ], dim=1)

    return net(x)


def save_checkpoint(file, net, optimizer, scheduler, epoch, best_val_loss, cfg):
    torch.save({
        "epoch": epoch,
        "model": net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_val_loss": best_val_loss,
        "config": cfg,              # network size and noise schedule
    }, file)


def train(net, cfg, dataset, out_dir):
    """Trains the network. Returns the train and validation loss of each epoch."""
    if os.path.exists(f"{out_dir}/last.pt"):
        raise SystemExit(f"{out_dir} already has a training: rename or delete it first.")
    os.makedirs(f"{out_dir}/checkpoints", exist_ok=True)

    if cfg["init"]:     # continue from the weights of another training
        net.load_state_dict(torch.load(cfg["init"], map_location="cpu")["model"])

    device = DEVICE
    net.to(device)

    P = pose_to_vector(dataset["pose_train"])
    Q0 = angles_to_vectors(dataset["q_train"])
    P_val = pose_to_vector(dataset["pose_test"]).to(device)
    Q0_val = angles_to_vectors(dataset["q_test"]).to(device)

    # Noise schedule
    T = cfg["timesteps"]
    betas = torch.linspace(cfg["beta_start"], cfg["beta_end"], T, device=device)
    alphas = 1 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    # Fixed timesteps and noise for validation, so its loss is comparable between epochs
    generator = torch.Generator().manual_seed(0)
    t_val = torch.randint(1, T + 1, (len(Q0_val),), generator=generator).to(device)
    noise_val = torch.randn(Q0_val.shape, generator=generator).to(device)

    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    steps = cfg["epochs"] * -(-len(Q0) // cfg["batch_size"])    # epochs * batches per epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    loss_fn = nn.MSELoss()

    history_file = f"{out_dir}/training_history.csv"
    with open(history_file, "w", newline="") as file:
        csv.writer(file).writerow(["epoch", "train_loss", "val_loss", "learning_rate", "seconds"])

    train_losses, val_losses = [], []
    best_val_loss = float("inf")

    for epoch in range(1, cfg["epochs"] + 1):
        start = time.time()

        net.train()
        total = 0
        for batch in torch.randperm(len(Q0)).split(cfg["batch_size"]):
            q0 = Q0[batch].to(device)
            p = P[batch].to(device)
            B = q0.shape[0]

            # Random timestep and Gaussian noise per sample
            t = torch.randint(1, T + 1, (B,), device=device)
            noise = torch.randn_like(q0)

            # Predict noise
            noise_pred = predict_noise(net, q0, p, t, noise, alpha_bars, T)

            # Optimization
            optimizer.zero_grad()
            loss = loss_fn(noise_pred, noise)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * B

        # Validation: same procedure, with the fixed timesteps and noise
        net.eval()
        with torch.no_grad():
            noise_pred = predict_noise(net, Q0_val, P_val, t_val, noise_val, alpha_bars, T)
            val_loss = loss_fn(noise_pred, noise_val).item()

        train_loss = total / len(Q0)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        seconds = time.time() - start

        with open(history_file, "a", newline="") as file:
            csv.writer(file).writerow([epoch, train_loss, val_loss, scheduler.get_last_lr()[0], seconds])

        # Checkpoints
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(f"{out_dir}/best.pt", net, optimizer, scheduler, epoch, best_val_loss, cfg)
        save_checkpoint(f"{out_dir}/last.pt", net, optimizer, scheduler, epoch, best_val_loss, cfg)
        if epoch % cfg["checkpoint_interval"] == 0:
            save_checkpoint(f"{out_dir}/checkpoints/epoch_{epoch:03d}.pt",
                            net, optimizer, scheduler, epoch, best_val_loss, cfg)

        print(f"epoch {epoch}/{cfg['epochs']}", flush=True)

    return train_losses, val_losses


def predict_q(net, cfg, M):
    """Pose (N, 4, 4)  ->  q (N, 6), inside the joint limits"""
    net.to(DEVICE)
    net.eval()
    with torch.no_grad():
        p = pose_to_vector(M).to(DEVICE)
        T = cfg["timesteps"]
        N = len(p)

        # Same noise schedule as in train()
        betas = torch.linspace(cfg["beta_start"], cfg["beta_end"], T, device=DEVICE)
        alphas = 1 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        # Reverse diffusion: from pure noise q_T to q_0
        qt = torch.randn(N, 6, 2, device=DEVICE)
        for t in range(T, 0, -1):
            beta = betas[t - 1]
            alpha = alphas[t - 1]
            alpha_bar = alpha_bars[t - 1]

            # Same model input as in train()
            timestep = torch.full((N, 1), t / T, device=DEVICE)
            x = torch.cat([
                qt.flatten(start_dim=1),
                p,
                timestep,
            ], dim=1)

            noise_pred = net(x)

            # Mean of q_(t-1): remove the predicted noise
            correction = beta / torch.sqrt(1 - alpha_bar)
            mu = (qt - correction * noise_pred) / torch.sqrt(alpha)

            if t == 1:
                qt = mu                 # last step: no noise
            else:
                alpha_bar_prev = alpha_bars[t - 2]
                sigma = torch.sqrt(beta * (1 - alpha_bar_prev) / (1 - alpha_bar))
                qt = mu + sigma * torch.randn_like(qt)

        q0 = qt

    # atan2 does not need unit vectors
    return vectors_to_angles(q0.cpu()).clamp(Q_MIN, Q_MAX)


def predict_best_q(net, cfg, M, samples):
    """Samples several q for each pose and keeps the one whose DGM is closest to the pose"""
    M_repeated = M.repeat_interleave(samples, dim=0)            # (N * samples, 4, 4)
    q = predict_q(net, cfg, M_repeated)                         # (N * samples, 6)

    mm, degrees = pose_error(dgm(q), M_repeated)
    error = (mm / 1000 + torch.deg2rad(degrees)).view(len(M), samples)     # meters + radians
    best = error.argmin(dim=1)

    return q.view(len(M), samples, 6)[torch.arange(len(M)), best]
