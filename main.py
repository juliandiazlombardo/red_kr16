"""
Neural network as the Inverse Geometric Model of the KR16.

  python main.py train       trains the network and saves its plots in figures/
  python main.py evaluate    plots the error of the saved network in figures/
  python main.py simulate    moves the robot of the lab (only in the VM, use run.sh)

They use the MLP. Add "--model diffusion" to use the diffusion model (models/diffusion/).
"""
import argparse

import torch
import yaml

import diffusion
import mlp
from robot import dgm, load_dataset, pose_error

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "evaluate", "simulate"])
    parser.add_argument("--model", choices=["mlp", "diffusion"], default="mlp")
    args = parser.parse_args()
    command, model = args.command, args.model

    with open("config.yaml") as file:
        cfg = yaml.safe_load(file)

    dataset = load_dataset(cfg["data"])
    torch.manual_seed(cfg["data"]["seed"])      # same initial weights every time
    if model == "mlp":
        name = "mlp"
        net = mlp.MLP(cfg["mlp"]["hidden_size"], cfg["mlp"]["hidden_layers"])
    if model == "diffusion":
        name = cfg["diffusion"]["name"]         # its folder models/<name>/ and its figures
        net = diffusion.NoisePredictor(cfg["diffusion"]["hidden_size"], cfg["diffusion"]["hidden_layers"])

    if command == "train":
        from plots import plot_loss

        if model == "mlp":
            train_loss, val_loss = mlp.train(net, cfg["mlp"], dataset)
            torch.save(net.state_dict(), "mlp.pt")
        if model == "diffusion":
            train_loss, val_loss = diffusion.train(net, cfg["diffusion"], dataset, f"models/{name}")
        plot_loss(name, train_loss, val_loss)

    # The saved network: mlp.pt, or the best epoch of the diffusion model
    if model == "mlp":
        net.load_state_dict(torch.load("mlp.pt"))
        predict_q = lambda M: mlp.predict_q(net, M)
    if model == "diffusion":
        checkpoint = torch.load(f"models/{name}/best.pt", map_location="cpu")
        net.load_state_dict(checkpoint["model"])
        samples = cfg["diffusion"]["samples"]
        predict_q = lambda M: diffusion.predict_best_q(net, checkpoint["config"], M, samples)

    if command in ["train", "evaluate"]:
        from plots import plot_error

        q = predict_q(dataset["pose_test"])
        mm, degrees = pose_error(dgm(q), dataset["pose_test"])
        plot_error(name, mm, degrees)

    if command == "simulate":
        from simulate import simulate

        try:
            simulate(predict_q, dataset["pose_test"][:50])     # the first 50 test poses
        except KeyboardInterrupt:               # Ctrl+C to quit
            pass
