#!/bin/bash
# Copies the project to the VM and runs the simulation there.
# The lab simulation must be already open in the VM.
#   ./run.sh                     with the MLP
#   ./run.sh --model diffusion   with the diffusion model

REMOTE="parallels@10.211.55.4"
cd "$(dirname "$0")"

rsync -avz --exclude-from='.rsyncignore' ./ "$REMOTE:~/red_kr16/" && \
ssh -t "$REMOTE" "bash -ic 'cd ~/red_kr16 && kr16_sim_env/bin/python main.py simulate $*'"
