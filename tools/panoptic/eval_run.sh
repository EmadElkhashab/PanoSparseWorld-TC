#!/usr/bin/env bash
# Evaluate a panoptic run on val: inference with saved predictions (one GPU, consecutive samples),
# then panoptic scoring. Writes <work dir>/val.log, preds/, panoptic_metrics.json and eval.done.
# usage: tools/panoptic/eval_run.sh <work dir> <config> <checkpoint> [gpu]
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-/home/alkhashe/anaconda3/envs/sparseworld/bin/python}
W=$1
CUDA_VISIBLE_DEVICES=${4:-0} $P -W ignore val.py --config "$2" --weights "$3" --save-preds "$W/preds" > "$W/val.log" 2>&1 &&
$P tools/panoptic/eval_panoptic.py --pred-dir "$W/preds" --workers 16 --out "$W/panoptic_metrics.json" > "$W/panoptic_eval.log" 2>&1
echo "exit=$?" > "$W/eval.done"
