#!/usr/bin/env bash
set -euo pipefail
python train.py "$@"
python evaluate.py --checkpoint checkpoints/final.pt --episodes 10
python plot_results.py
