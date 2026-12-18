# Neural inverse geometry of the Kuka KR16

Course project for Manipulator Modeling and Control (MANIP), Control & Robotics Master, Centrale Nantes, 2026.

The question: what happens if a neural network learns the inverse geometric model (IGM) of a robot from examples, with the usual mean squared error?
For the KR16, one pose can have up to eight joint configurations (shoulder, elbow and wrist). Trained with the MSE, an MLP gives the mean of these configurations, which is usually not a solution: its median error is 235 mm and 104°.
A conditional diffusion model (DDPM) with the same network size gives configurations near the real solutions: 31 mm and 8.8° with one sample, and 16 mm and 2.8° when the DGM picks the best of 16 samples.
The errors are always measured in the task space: the DGM of the predicted joints against the desired pose.

**Want to know more? Read the report: [report.pdf](report.pdf).**
It also contains the lab report (direct, inverse and kinematic models of the KR16, an RRP turret and the UR-10).

The KR16 in the lab simulation, moved by each network (four poses, 3 s each):

![The KR16 moved by the MLP and by the DDPM](figures/arm_animation.gif)

## Files

| File | What it has |
|---|---|
| `main.py` | Entry point: `train`, `evaluate` or `simulate` |
| `config.yaml` | Data and training parameters of both networks |
| `robot.py` | KR16 DGM, joint limits, dataset and pose error |
| `mlp.py` | The MLP: architecture, training and prediction |
| `diffusion.py` | The DDPM: noise predictor, training and sampling |
| `plots.py` | Loss and error plots, saved in `figures/` |
| `simulate.py` | Sends the predicted joints to the ROS 2 lab simulation |
| `run.sh` | Copies the project to the VM and starts the simulation there |
| `figures/` | Loss and error plots of the trained networks, and the arm animation |
| `models/*/training_history.csv` | Loss per epoch of the three DDPM trainings (200, 400 and 600 epochs) |
| `legacy/` | First scripts, before the project was split into modules |

The dataset (`dataset.pt`) and the trained weights (`*.pt`) are not in the repository. The dataset is generated again from the seed in `config.yaml`; the weights come from training.

## How to use it

Install the packages (the versions of numpy and scipy are the ones of the lab VM):

```bash
python -m venv kr16_train_env
kr16_train_env/bin/pip install -r requirements.txt
```

Train the MLP and plot its error on the test poses:

```bash
kr16_train_env/bin/python main.py train
```

`main.py evaluate` only plots the error of the saved network. Add `--model diffusion` to use the DDPM.
In `config.yaml`, `diffusion.name` chooses the folder `models/<name>/`, and `diffusion.init` the weights that the training starts from (`null` to start from random weights).

To see the robot move, the lab simulation (ROS 2 package `ecn_manip`) must be open in the VM, and the VM needs its own environment `~/red_kr16/kr16_sim_env` with the same packages. Then, from the Mac:

```bash
./run.sh                     # with the MLP
./run.sh --model diffusion   # with the DDPM
```

`run.sh` copies the project with rsync, so edit the code only on the Mac. Change `REMOTE` in `run.sh` to the address of your VM.
