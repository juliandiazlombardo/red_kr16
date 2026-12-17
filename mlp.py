"""
MLP that learns the Inverse Geometric Model (pose -> q) with MSE.
"""
import torch
from torch import nn

from robot import Q_MAX, Q_MIN, angles_to_vectors, pose_to_vector, vectors_to_angles


class MLP(nn.Module):
    """Pose (N, 9)  ->  one unit vector (cos, sin) per joint (N, 6, 2)"""

    def __init__(self, hidden_size, hidden_layers):
        super().__init__()
        layers = [nn.Linear(9, hidden_size), nn.SiLU()]
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_size, hidden_size), nn.SiLU()]
        layers += [nn.Linear(hidden_size, 12), nn.Unflatten(-1, (6, 2))]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        v = self.layers(x)                              # (N, 6, 2)
        return nn.functional.normalize(v, dim=-1)       # 6 unit vectors


def train(net, cfg, dataset):
    """Trains the network. Returns the train and test MSE of each epoch."""
    x, v = pose_to_vector(dataset["pose_train"]), angles_to_vectors(dataset["q_train"])
    x_test, v_test = pose_to_vector(dataset["pose_test"]), angles_to_vectors(dataset["q_test"])

    steps = cfg["epochs"] * -(-len(x) // cfg["batch_size"])     # epochs * batches per epoch
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

    train_mse, test_mse = [], []
    for epoch in range(cfg["epochs"]):
        net.train()
        total = 0
        for batch in torch.randperm(len(x)).split(cfg["batch_size"]):
            loss = nn.functional.mse_loss(net(x[batch]), v[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(batch)

        train_mse.append(total / len(x))
        net.eval()
        with torch.no_grad():
            test_mse.append(nn.functional.mse_loss(net(x_test), v_test).item())
        print(f"epoch {epoch + 1}/{cfg['epochs']}")

    return train_mse, test_mse


def predict_q(net, M):
    """Pose (N, 4, 4)  ->  q (N, 6), inside the joint limits"""
    net.eval()
    with torch.no_grad():
        v = net(pose_to_vector(M))
    return vectors_to_angles(v).clamp(Q_MIN, Q_MAX)
