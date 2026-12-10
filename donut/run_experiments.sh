#!/bin/bash
# The exact commands behind the numbers in donut/README.md. Run from the repo root, in this order:
#
#   bash donut/run_experiments.sh probe      # 300 updates at three learning rates, picks one
#   bash donut/run_experiments.sh main       # one epoch at the picked rate + evaluation
#   bash donut/run_experiments.sh baseline   # zero-shot DocVQA baseline
#   bash donut/run_experiments.sh runner_up  # one epoch at the probe's second-best rate
#   bash donut/run_experiments.sh extended   # two more epochs on top of the better one-epoch run
#   bash donut/run_experiments.sh ablations  # input resolution and training-set size
#
# Stages can be re-run: finished runs are skipped and interrupted ones resume.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
UPDATES=2610   # one epoch: 20,880 images / 8 images per update

# keep a Mac awake while this script runs
if command -v caffeinate >/dev/null; then caffeinate -is -w $$ & fi

train() {  # train <run> <train.py args...>
  local run=$1; shift
  if [ -f "runs/donut/$run/summary.json" ]; then echo "== $run: already done"; return; fi
  if [ -f "runs/donut/$run/checkpoints/last.pt" ]; then set -- "$@" --resume; fi
  echo "== $run: train.py $*"
  $PY donut/train.py --run "$run" "$@"
}

evaluate() {  # evaluate <run>
  if [ -f "results/donut/$1_test_metrics.json" ]; then echo "== $1: already evaluated"; return; fi
  $PY donut/evaluate.py --run "$1" --split validation test
}

probe_lr() {  # probe_lr <rank>: the rate with the rank-th lowest validation loss at the end of the probe
  $PY - "$1" <<'PYEOF'
import json, sys
probes = [p for p in json.load(open('runs/donut/lr_probe.json'))['probes'] if p['usable']]
print(f"{sorted(probes, key=lambda p: p['final_val_loss'])[int(sys.argv[1])]['lr']:g}")
PYEOF
}

reference() {  # the one-epoch run with the higher validation field accuracy: prints "<run> <lr>"
  $PY - <<'PYEOF'
import json
runs = ['donut_full_896', 'donut_full_896_runner_up']
accuracy = {r: json.load(open(f'results/donut/{r}_validation_metrics.json'))['field_accuracy'] for r in runs}
best = max(runs, key=accuracy.get)
print(best, f"{json.load(open(f'runs/donut/{best}/config.json'))['lr']:g}")
PYEOF
}

case "${1:-}" in
  probe)
    for lr in 1e-5 3e-5 1e-4; do
      train "lrprobe_lr$lr" --lr "$lr" --updates $UPDATES --stop-after 300 --val-every 50 --gen-every 300 --save-every 100000
      rm -rf "runs/donut/lrprobe_lr$lr/checkpoints"
    done
    $PY donut/lr_probe.py lrprobe_lr1e-5 lrprobe_lr3e-5 lrprobe_lr1e-4
    ;;
  main)
    train donut_full_896 --lr "$(probe_lr 0)" --updates $UPDATES
    evaluate donut_full_896
    ;;
  baseline)
    [ -f results/donut/donut_docvqa_pilot.json ] || $PY donut/zero_shot_docvqa.py --pilot 100
    $PY donut/zero_shot_docvqa.py --split validation test
    ;;
  runner_up)
    # The probe is too short to separate its two best rates, so the second one gets a full epoch too.
    train donut_full_896_runner_up --lr "$(probe_lr 1)" --updates $UPDATES
    evaluate donut_full_896_runner_up
    ;;
  extended)
    read -r REF LR < <(reference)
    train donut_full_896_ext --init-from "runs/donut/$REF/checkpoints/final" \
      --lr "$($PY -c "print($LR / 2)")" --updates $((2 * UPDATES))
    evaluate donut_full_896_ext
    ;;
  ablations)
    read -r REF LR < <(reference)
    train donut_full_640 --image-size 640 --lr "$LR" --updates $UPDATES
    evaluate donut_full_640
    train donut_frac25_896 --train-fraction 0.25 --lr "$LR" --updates $UPDATES
    evaluate donut_frac25_896
    train donut_frac10_896 --train-fraction 0.10 --lr "$LR" --updates $UPDATES
    evaluate donut_frac10_896
    ;;
  *)
    echo "usage: bash donut/run_experiments.sh {probe|main|baseline|runner_up|extended|ablations}" >&2
    exit 1
    ;;
esac
