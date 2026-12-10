"""
Neural network as the Inverse Geometric Model of the KR16.

  python main.py train       trains the network and saves the plots in figures/
  python main.py simulate    moves the robot of the lab (only in the VM, use run.sh)
"""
import argparse

import torch
import yaml

import mlp
from robot import dgm, load_dataset, pose_error

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "simulate"])
    command = parser.parse_args().command

    with open("config.yaml") as file:
        cfg = yaml.safe_load(file)

    dataset = load_dataset(cfg["data"])
    torch.manual_seed(cfg["data"]["seed"])      # same initial weights every time
    net = mlp.MLP(cfg["mlp"]["hidden_size"], cfg["mlp"]["hidden_layers"])

    if command == "train":
        from plots import plot_error, plot_loss

        train_mse, test_mse = mlp.train(net, cfg["mlp"], dataset)
        torch.save(net.state_dict(), "mlp.pt")

        q = mlp.predict_q(net, dataset["pose_test"])
        mm, degrees = pose_error(dgm(q), dataset["pose_test"])
        plot_loss("mlp", train_mse, test_mse)
        plot_error("mlp", mm, degrees)

    if command == "simulate":
        from simulate import simulate

        net.load_state_dict(torch.load("mlp.pt"))
        try:
            simulate(lambda M: mlp.predict_q(net, M), dataset["pose_test"])
        except KeyboardInterrupt:               # Ctrl+C to quit
            pass
