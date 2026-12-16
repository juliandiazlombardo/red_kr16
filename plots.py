"""
Plots of the training and of the error. They are saved in figures/.
"""
import os

import matplotlib.pyplot as plt
import seaborn as sns

BLUE, ORANGE = "#257de0", "#f47230"
sns.set_theme(style="whitegrid", rc={"grid.color": "#e7e7e7"})
os.makedirs("figures", exist_ok=True)


def plot_loss(name, train_mse, val_mse):
    epochs = range(1, len(train_mse) + 1)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    sns.lineplot(x=epochs, y=train_mse, color=BLUE, label="Train", ax=ax)
    sns.lineplot(x=epochs, y=val_mse, color=ORANGE, label="Validation", ax=ax)
    ax.set(title=f"{name.upper()}: MSE during training", xlabel="Epoch", ylabel="MSE")
    fig.savefig(f"figures/{name}_loss.png", dpi=200)


def plot_error(name, mm, degrees):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, error, unit, title in [(axes[0], mm, "mm", "position error"),
                                   (axes[1], degrees, "degrees", "orientation error")]:
        median = error.median().item()
        sns.histplot(error.numpy(), bins=50, color=BLUE, alpha=1, ax=ax)
        ax.axvline(median, color=ORANGE, linewidth=2)
        ax.set(title=f"{name.upper()}: {title} (median: {median:.0f} {unit})",
               xlabel=f"{title.capitalize()} ({unit})", ylabel="Test poses")
    fig.savefig(f"figures/{name}_error.png", dpi=200)
