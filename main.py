"""
Neural network as the Inverse Geometric Model of the KR16.

  python main.py train                      trains the MLP and saves its plots in figures/
  python main.py train --model diffusion    trains the diffusion model, saved in models/diffusion/
  python main.py simulate                   moves the robot of the lab with the MLP
                                            (only in the VM, use run.sh)
"""
import argparse

import torch
import yaml

import diffusion
import mlp
from robot import dgm, load_dataset, pose_error

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "simulate"])
    parser.add_argument("--model", choices=["mlp", "diffusion"], default="mlp")
    args = parser.parse_args()
    command, model = args.command, args.model

    if command == "simulate" and model == "diffusion":
        parser.error("the diffusion model has no inference yet")

    with open("config.yaml") as file:
        cfg = yaml.safe_load(file)

    dataset = load_dataset(cfg["data"])
    torch.manual_seed(cfg["data"]["seed"])      # same initial weights every time
    if model == "mlp":
        net = mlp.MLP(cfg["mlp"]["hidden_size"], cfg["mlp"]["hidden_layers"])
    if model == "diffusion":
        net = diffusion.NoisePredictor(cfg["diffusion"]["hidden_size"], cfg["diffusion"]["hidden_layers"])

    if command == "train" and model == "mlp":
        from plots import plot_error, plot_loss

        train_mse, test_mse = mlp.train(net, cfg["mlp"], dataset)
        torch.save(net.state_dict(), "mlp.pt")

        q = mlp.predict_q(net, dataset["pose_test"])
        mm, degrees = pose_error(dgm(q), dataset["pose_test"])
        plot_loss("mlp", train_mse, test_mse)
        plot_error("mlp", mm, degrees)

    if command == "train" and model == "diffusion":
        from plots import plot_loss

        train_loss, val_loss = diffusion.train(net, cfg["diffusion"], dataset, "models/diffusion")
        plot_loss("diffusion", train_loss, val_loss)

    if command == "simulate":
        from simulate import simulate

        net.load_state_dict(torch.load("mlp.pt"))
        try:
            simulate(lambda M: mlp.predict_q(net, M), dataset["pose_test"])
        except KeyboardInterrupt:               # Ctrl+C to quit
            pass
