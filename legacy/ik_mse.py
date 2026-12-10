"""
MANIP project - Experiment 1: learning the Inverse Geometric Model (IGM) of the
Kuka KR16 with an MLP trained with MSE.

Hypothesis: when the dataset contains several IGM branches (shoulder / elbow /
wrist flip), MSE regression predicts the *average* of valid solutions, which is
generally not a valid solution. Restricting the data to a single branch makes
the IGM a function again and regression works.

Steps:
  1. sample q uniformly within the KR16 joint limits
  2. compute the pose with the DGM (MDH table from the lab)
  3. train an MLP pose -> q with MSE
  4. evaluate in TASK space: push predicted q through the DGM and compare poses

Usage:
  python ik_mse.py                  # default: 500k samples, 30 epochs
  python ik_mse.py --n 100000 --epochs 10   # quick test
Requires: numpy, torch, matplotlib
"""
import argparse, time
import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------- KR16 model
PI = np.pi
# Modified Denavit-Hartenberg table [alpha, a, theta offset, r] (Khalil-Kleinfinger)
MDH = np.array([
    [PI,      0.0,    0.0,    -0.675],
    [PI / 2,  0.26,   0.0,     0.0],
    [0.0,     0.68,  -PI / 2,  0.0],
    [PI / 2, -0.035,  0.0,    -0.67],
    [-PI / 2, 0.0,    0.0,     0.0],
    [PI / 2,  0.0,    0.0,     0.0],
])
MDH_E = np.array([PI, 0.0, PI, 0.158])  # constant wrist -> end-effector

# joint limits from ecn_manip/robots/kr16.urdf (rad)
Q_LOW = np.array([-3.2289, -2.7053, -2.2689, -6.1087, -2.2689, -6.1087])
Q_HIGH = np.array([3.2289, 0.6109, 2.6878, 6.1087, 2.2689, 6.1087])


def mdh_transform(alpha, a, theta, r):
    """Vectorised MDH transform: Rx(alpha) Tx(a) Rz(theta) Tz(r). theta: (N,)"""
    n = theta.shape[0]
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    M = np.zeros((n, 4, 4))
    M[:, 0, 0] = ct;       M[:, 0, 1] = -st;      M[:, 0, 2] = 0;    M[:, 0, 3] = a
    M[:, 1, 0] = ca * st;  M[:, 1, 1] = ca * ct;  M[:, 1, 2] = -sa;  M[:, 1, 3] = -sa * r
    M[:, 2, 0] = sa * st;  M[:, 2, 1] = sa * ct;  M[:, 2, 2] = ca;   M[:, 2, 3] = ca * r
    M[:, 3, 3] = 1
    return M


def dgm(q, return_wrist=False):
    """Direct Geometric Model. q: (N,6) -> fMe: (N,4,4)"""
    q = np.atleast_2d(q)
    M = np.tile(np.eye(4), (q.shape[0], 1, 1))
    for i, (alpha, a, off, r) in enumerate(MDH):
        M = M @ mdh_transform(alpha, a, q[:, i] + off, r)
        if return_wrist and i == 3:
            wrist = M[:, :3, 3].copy()  # frames 4, 5, 6 share the same origin
    alpha, a, th, r = MDH_E
    M = M @ mdh_transform(alpha, a, np.full(q.shape[0], th), r)
    return (M, wrist) if return_wrist else M


# ---------------------------------------------------------------- branches
def _elbow_singular_q3():
    """q3 where the arm is fully stretched (elbow singularity), found numerically."""
    q3 = np.linspace(-PI, PI, 20001)
    q = np.zeros((q3.size, 6)); q[:, 2] = q3
    _, w = dgm(q, return_wrist=True)
    # distance from joint-2 axis origin to wrist centre is maximal when stretched
    j2 = np.array([0.26, 0.0, 0.675])
    return q3[np.argmax(np.linalg.norm(w - j2, axis=1))]


Q3_STRETCHED = _elbow_singular_q3()


def branch_id(q):
    """Return (shoulder, elbow, wrist) signs in {-1,+1} for each configuration.
    The KR16 IGM has up to 2 x 2 x 2 = 8 solutions, one per combination."""
    q = np.atleast_2d(q)
    _, w = dgm(q, return_wrist=True)
    # shoulder: is the wrist centre in front of or behind axis 1 (in the arm plane)?
    # axis 1 is the base z axis; the arm plane direction is (cos(-q1), sin(-q1))
    # because joint 1 rotates about -z (alpha = pi in row 1)
    radial = w[:, 0] * np.cos(-q[:, 0]) + w[:, 1] * np.sin(-q[:, 0])
    shoulder = np.sign(radial)
    elbow = np.sign(np.sin(q[:, 2] - Q3_STRETCHED))
    wrist = np.sign(q[:, 4])
    return np.stack([shoulder, elbow, wrist], axis=1)


# ---------------------------------------------------------------- data
def pose_features(M):
    """Pose -> 9 features: position + first two columns of R (continuous 6D
    rotation representation, avoids Euler-angle jumps)."""
    return np.concatenate([M[:, :3, 3], M[:, :3, 0], M[:, :3, 1]], axis=1)


def q_to_target(q):
    """Predict sin/cos of each joint (12 values) to avoid the -pi/+pi jump."""
    return np.concatenate([np.sin(q), np.cos(q)], axis=1)


def target_to_q(y):
    return np.arctan2(y[:, :6], y[:, 6:])


def make_dataset(n, rng, single_branch=False):
    """Sample q uniformly in the joint limits. If single_branch, keep only the
    (+,+,+) branch so that pose -> q becomes a (near) one-to-one function."""
    out = []
    while sum(len(x) for x in out) < n:
        q = rng.uniform(Q_LOW, Q_HIGH, size=(n, 6))
        if single_branch:
            q = q[(branch_id(q) > 0).all(axis=1)]
        out.append(q)
    q = np.concatenate(out)[:n]
    X = pose_features(dgm(q))
    Y = q_to_target(q)
    return X.astype(np.float32), Y.astype(np.float32), q


# ---------------------------------------------------------------- model
class MLP(nn.Module):
    def __init__(self, d_in=9, d_out=12, width=256, depth=4):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train(X, Y, epochs, batch=1024, lr=1e-3, seed=0, label=""):
    torch.manual_seed(seed)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * int(np.ceil(len(X) / batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        total = 0.0
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            loss = nn.functional.mse_loss(model((Xt[idx] - mu) / sd), Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item() * len(idx)
        if ep == 0 or (ep + 1) % max(1, epochs // 5) == 0:
            print(f"  [{label}] epoch {ep + 1:3d}/{epochs}  MSE {total / len(X):.5f}"
                  f"  ({time.time() - t0:.0f}s)")
    model.eval()
    return lambda x: model((torch.from_numpy(x) - mu) / sd).detach().numpy()


# ---------------------------------------------------------------- evaluation
def task_space_error(q_pred, M_target):
    """Position error (mm) and orientation error (deg) of DGM(q_pred) vs target."""
    M = dgm(q_pred)
    pos = 1000 * np.linalg.norm(M[:, :3, 3] - M_target[:, :3, 3], axis=1)
    R_err = np.einsum("nji,njk->nik", M[:, :3, :3], M_target[:, :3, :3])
    cos = np.clip((np.trace(R_err, axis1=1, axis2=2) - 1) / 2, -1, 1)
    return pos, np.degrees(np.arccos(cos))


def summary(name, pos, ang):
    print(f"{name:<28} pos err  median {np.median(pos):7.1f} mm   p90 {np.percentile(pos, 90):7.1f} mm"
          f" | ori err median {np.median(ang):6.1f} deg   p90 {np.percentile(ang, 90):6.1f} deg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500_000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n_test", type=int, default=20_000)
    ap.add_argument("--fig", default="ik_mse_results.png")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    # sanity check: the branch labels must cover 8 combinations
    _, _, q = make_dataset(100_000, rng)
    combos, counts = np.unique(branch_id(q), axis=0, return_counts=True)
    print(f"Elbow stretched at q3 = {np.degrees(Q3_STRETCHED):.1f} deg")
    print("Branch frequencies in uniformly sampled data:")
    for c, k in zip(combos, counts):
        print(f"  shoulder {c[0]:+.0f} elbow {c[1]:+.0f} wrist {c[2]:+.0f}: {100 * k / len(q):5.1f} %")

    results = {}
    for name, single in [("A: all branches (MSE)", False), ("B: one branch (MSE)", True)]:
        print(f"\n== {name} ==")
        X, Y, _ = make_dataset(args.n, rng, single_branch=single)
        predict = train(X, Y, args.epochs, label=name[:1])
        Xte, Yte, qte = make_dataset(args.n_test, rng, single_branch=single)
        q_pred = target_to_q(predict(Xte))
        pos, ang = task_space_error(q_pred, dgm(qte))
        results[name] = dict(pos=pos, ang=ang, q_true=qte, q_pred=q_pred,
                             norm=np.linalg.norm(predict(Xte).reshape(-1, 2, 6), axis=1))
        summary(name, pos, ang)

    print("\nSummary (task-space error of DGM(q_pred) vs target pose):")
    for name, r in results.items():
        summary(name, r["pos"], r["ang"])

    # ------------------------------------------------------------ figure
    import matplotlib.pyplot as plt
    A, B = results["A: all branches (MSE)"], results["B: one branch (MSE)"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    bins = np.logspace(-1, 3.5, 60)
    ax[0].hist(A["pos"], bins=bins, alpha=.6, label="A: all branches")
    ax[0].hist(B["pos"], bins=bins, alpha=.6, label="B: one branch")
    ax[0].set_xscale("log"); ax[0].set_xlabel("position error (mm)"); ax[0].set_ylabel("count")
    ax[0].set_title("Task-space error of DGM(q_pred)"); ax[0].legend()

    b5 = np.linspace(-130, 130, 53)
    ax[1].hist(np.degrees(A["q_true"][:, 4]), bins=b5, alpha=.6, label="data (true q5)")
    ax[1].hist(np.degrees(A["q_pred"][:, 4]), bins=b5, alpha=.6, label="MSE prediction")
    ax[1].set_xlabel("q5 (deg)"); ax[1].set_title("A: wrist flip, prediction collapses to 0")
    ax[1].legend()

    # |(sin, cos)| norm: 1 for a valid angle, < 1 when the net averages two angles
    ax[2].hist(A["norm"][:, 0], bins=50, alpha=.6, label="A: joint 1")
    ax[2].hist(B["norm"][:, 0], bins=50, alpha=.6, label="B: joint 1")
    ax[2].set_xlabel("norm of predicted (sin q1, cos q1)")
    ax[2].set_title("Averaging signature: norm < 1"); ax[2].legend()

    fig.tight_layout(); fig.savefig(args.fig, dpi=150)
    print(f"\nFigure saved to {args.fig}")


if __name__ == "__main__":
    main()
