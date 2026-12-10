"""
The KR16 robot: geometric model, dataset and error.
Nothing here depends on the network, so all the networks share it.
"""
import os
from math import cos, pi, sin

import torch

# Joint limits in radians: q1, q2, q3, q4, q5, q6
Q_MIN = torch.tensor([-3.2289, -2.7053, -2.2689, -6.1087, -2.2689, -6.1087])
Q_MAX = torch.tensor([ 3.2289,  0.6109,  2.6878,  6.1087,  2.2689,  6.1087])


# ------------------------------------------------- Direct Geometric Model
def dgm(q):
    """q (N, 6)  ->  end-effector pose (N, 4, 4)"""
    mdh_table = [
        # alpha     a       theta            r
        (pi,       0.0,    q[:, 0],         -0.675),
        (pi / 2,   0.26,   q[:, 1],          0.0),
        (0.0,      0.68,   q[:, 2] - pi / 2, 0.0),
        (pi / 2,  -0.035,  q[:, 3],         -0.67),
        (-pi / 2,  0.0,    q[:, 4],          0.0),
        (pi / 2,   0.0,    q[:, 5],          0.0),
        (pi,       0.0,    0 * q[:, 0] + pi, 0.158),   # wrist -> end-effector
    ]
    M = torch.eye(4).repeat(len(q), 1, 1)
    for alpha, a, theta, r in mdh_table:
        ca, sa, ct, st = cos(alpha), sin(alpha), torch.cos(theta), torch.sin(theta)
        T = torch.zeros(len(q), 4, 4)
        T[:, 0, 0] = ct;      T[:, 0, 1] = -st;                           T[:, 0, 3] = a
        T[:, 1, 0] = ca * st; T[:, 1, 1] = ca * ct; T[:, 1, 2] = -sa;     T[:, 1, 3] = -sa * r
        T[:, 2, 0] = sa * st; T[:, 2, 1] = sa * ct; T[:, 2, 2] = ca;      T[:, 2, 3] = ca * r
        T[:, 3, 3] = 1
        M = M @ T
    return M


# ------------------------------------- How the networks see poses and angles
def pose_to_vector(M):
    """Pose (N, 4, 4)  ->  position and two columns of the rotation (N, 9)"""
    return torch.cat([M[:, :3, 3], M[:, :3, 0], M[:, :3, 1]], dim=1)


def angles_to_vectors(q):
    """q (N, 6)  ->  one unit vector (cos, sin) per joint (N, 6, 2)"""
    return torch.stack([torch.cos(q), torch.sin(q)], dim=-1)


def vectors_to_angles(v):
    """One vector (cos, sin) per joint (N, 6, 2)  ->  q (N, 6)"""
    return torch.atan2(v[..., 1], v[..., 0])


# ----------------------------------------------------------------- Dataset
def load_dataset(cfg, file="dataset.pt"):
    """Loads the dataset. Creates it the first time, or if its config changed."""
    if os.path.exists(file):
        dataset = torch.load(file)
        if dataset["config"] == cfg:
            return dataset

    torch.manual_seed(cfg["seed"])          # same seed, same data
    n = cfg["n_train"]
    q = Q_MIN + (Q_MAX - Q_MIN) * torch.rand(n + cfg["n_test"], 6)
    M = dgm(q)

    dataset = {
        "config": cfg,
        "q_train": q[:n], "pose_train": M[:n],
        "q_test":  q[n:], "pose_test":  M[n:],
    }
    torch.save(dataset, file)
    return dataset


# ------------------------------------------------------------------- Error
def pose_error(M, M_target):
    """Distance (mm) and angle (degrees) between two poses"""
    distance = 1000 * (M[:, :3, 3] - M_target[:, :3, 3]).norm(dim=1)
    R = M[:, :3, :3].transpose(1, 2) @ M_target[:, :3, :3]
    cosine = (R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1) / 2
    return distance, torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))
