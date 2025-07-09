#!/bin/bash

# Default number of runs
NUM_RUNS=${1:-5}

# Optional: Print usage
echo "Running script $NUM_RUNS times..."
export PYTHONPATH=/home/amir/projects/ann-to-graph

for ((i=1; i<=NUM_RUNS; i++))
do
  echo "▶️ Run #$i"
  python inference.py -M "/home/amir/projects/ann-to-graph/mlp/models/model_epoch_60.pth" -B 32 -T "cpu" -D 33 -P "/home/amir/projects/ann-to-graph/mlp/results/none/" -S 0.8
done
