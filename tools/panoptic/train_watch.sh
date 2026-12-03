#!/usr/bin/env bash
# Train one run on 3 GPUs with a watchdog that scores each epoch's checkpoint on the first 300 val
# samples (quick_eval.py on GPU 0, beside the training) and stops the run if mIoU at 0 s falls below
# <min mIoU>; a finished run is then evaluated on the full val set (eval_run.sh).
# usage: tools/panoptic/train_watch.sh <name> <config> <epochs> <min mIoU> [train.py arguments]
# Writes work_dirs/<name>/: launch.log, watch.log, train.done, stopped (if stopped) and all.done.
# GPUS (default 0,1,2): the training's GPUs, one process each; WATCH_GPU (default 0): the GPU of the epoch scores and
# the final evaluation (29 Oct: other users' jobs on GPU 0).
# WATCH_IDLE=1 (10 Nov): an epoch is scored only if no process runs on WATCH_GPU at that moment (another user's GPU,
# used only when free; the training's own GPU has no room for the score beside it); otherwise it is logged as not scored.
# FINAL_EVAL=0 skips the final evaluation: val.py runs out of RAM at the end of full val and leaves its dataloader
# workers behind (29 Oct); infer_sweep.py scores full val instead.
# Launch detached, e.g. setsid nohup bash tools/panoptic/train_watch.sh ... < /dev/null > /dev/null 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-/home/alkhashe/anaconda3/envs/sparseworld/bin/python}
T=tools/panoptic
name=$1 C=$2 epochs=$3 MIN_MIOU=$4
shift 4
W=work_dirs/$name
GPUS=${GPUS:-0,1,2} WATCH_GPU=${WATCH_GPU:-0} FINAL_EVAL=${FINAL_EVAL:-1}
NPROC=$(echo "$GPUS" | tr ',' '\n' | wc -l)

watchdog() {  # <pid of the training, also its process group>
    local pid=$1 n=${WATCH_FROM:-1} line miou  # WATCH_FROM: the first epoch to score (a resumed run)
    while kill -0 "$pid" 2>/dev/null; do
        if [ -f "$W/epoch_$n.pth" ]; then
            sleep 60  # let the checkpoint finish writing
            if [ "${WATCH_IDLE:-0}" != 0 ] && [ -n "$(nvidia-smi -i "$WATCH_GPU" --query-compute-apps=pid --format=csv,noheader)" ]; then
                echo "$(date '+%F %T') epoch $n: not scored, GPU $WATCH_GPU is in use" >> "$W/watch.log"
                n=$((n + 1))
                continue
            fi
            CUDA_VISIBLE_DEVICES=$WATCH_GPU $P -W ignore "$T/quick_eval.py" "$C" "$W/epoch_$n.pth" 300 \
                > "$W/watch_epoch_$n.log" 2>&1
            line=$(grep RESULT "$W/watch_epoch_$n.log")
            echo "$(date '+%F %T') epoch $n: ${line:-no result}" >> "$W/watch.log"
            miou=$(echo "$line" | sed -nE 's/.*mIoU ([0-9.]+).*/\1/p')
            if [ -n "$miou" ] && awk "BEGIN { exit !($miou < $MIN_MIOU) }"; then
                echo "$(date '+%F %T') stopped: mIoU at 0 s $miou < $MIN_MIOU" >> "$W/watch.log"
                touch "$W/stopped"
                kill -TERM -- -"$pid"
                return
            fi
            n=$((n + 1))
        fi
        sleep 60
    done
}

mkdir -p "$W"
date > "$W/started"
# own session, so the watchdog can stop the launcher, its workers and their loaders together
# MASTER_PORT: a port of its own for a second run beside another on the same GPUs
CUDA_VISIBLE_DEVICES=$GPUS setsid $P -W ignore -m torch.distributed.run --nproc_per_node $NPROC ${MASTER_PORT:+--master_port $MASTER_PORT} train.py \
    --config "$C" --work-dir "$W" "$@" > "$W/launch.log" 2>&1 &
pid=$!
watchdog "$pid" &
wpid=$!
wait "$pid"
echo "exit=$?" > "$W/train.done"
wait "$wpid"
if [ "$FINAL_EVAL" != 0 ] && [ ! -f "$W/stopped" ] && [ -f "$W/epoch_$epochs.pth" ]; then
    bash "$T/eval_run.sh" "$W" "$C" "$W/epoch_$epochs.pth" "$WATCH_GPU"
fi
echo done > "$W/all.done"
