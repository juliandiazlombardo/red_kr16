#!/bin/bash
# Copies the project to the VM and runs the simulation there.
# The lab simulation must be already open in the VM.

REMOTE="parallels@10.211.55.4"
cd "$(dirname "$0")"

rsync -avz --exclude-from='.rsyncignore' ./ "$REMOTE:~/red_kr16/" && \
ssh -t "$REMOTE" 'bash -ic "cd ~/red_kr16 && kr16_sim_env/bin/python main.py simulate"'
