#!/bin/bash
# The one final test-set evaluation (#14, #34): greedy and LM beam-search test
# CER for every frozen checkpoint in checkpoints/final/<exp_id>/ (a .ckpt and
# the run's hydra_configs/, made by scripts/freeze_checkpoints.py).
#
# Each checkpoint is evaluated with the model, channels, sampling rate and
# transforms it was trained with: scripts/evaluate.py reads them from its
# hydra_configs/, nothing is set by hand here. The CERs go in runs.csv's
# test_cer_greedy and test_cer_beam columns; predictions, S/D/I breakdowns and
# confusion matrices go in results/preds/ and results/figs/.
#
#   scripts/run_test.sh --dry-run [exp_id ...]   # val split, nothing logged:
#                                                # greedy must match best_val_cer
#   TEST_MODE=windows scripts/run_test.sh --final-test [exp_id ...]
#
# TEST_MODE (whole or windows) is the decision from the whole-session check
# (#33). DECODERS limits the decoders (default: ctc_greedy ctc_beam). A decoder
# whose test column is already filled is skipped, so a run that stopped part
# way can be started again without evaluating anything on test twice. The log
# goes to logs/.
set -uo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
DECODERS=${DECODERS:-ctc_greedy ctc_beam}  # e.g. DECODERS=ctc_greedy without kenlm

case "${1:-}" in
  --dry-run) SPLIT=val; shift ;;
  --final-test) SPLIT=test; shift
    case "${TEST_MODE:-}" in
      whole|windows) ;;
      *) echo "Set TEST_MODE=whole or TEST_MODE=windows (the #33 decision)"; exit 2 ;;
    esac ;;
  *) awk 'NR > 1 && !/^#/ {exit} NR > 1 {print substr($0, 3)}' "$0"; exit 2 ;;
esac

if [ $# -gt 0 ]; then
  EXP_IDS="$*"
else
  EXP_IDS=$(ls -d checkpoints/final/*/ 2>/dev/null | xargs -n1 basename)
fi
[ -n "$EXP_IDS" ] || { echo "Nothing in checkpoints/final/ (scripts/freeze_checkpoints.py)"; exit 2; }

mkdir -p logs
LOG=logs/run_test_${SPLIT}_$(date +%Y%m%d-%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
echo "=== $(date '+%F %T') split=$SPLIT test_mode=${TEST_MODE:--} log=$LOG"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo none)"

# Prints a runs.csv field for an exp ID (empty if missing)
field() {
  "$PYTHON" -c "import sys; sys.path.insert(0, '.')
from emg2qwerty.runs_log import read_runs
r = {x['exp_id']: x for x in read_runs()}.get(sys.argv[1], {})
print(r.get(sys.argv[2]) or '')" "$1" "$2"
}
# Prints the CER saved in a predictions file
cer_of() {
  "$PYTHON" -c "import json, sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['cer'])" "$1"
}

FAILED=""
for id in $EXP_IDS; do
  dir=checkpoints/final/$id
  ckpt=$(ls "$dir"/*.ckpt 2>/dev/null | head -1)
  if [ -z "$ckpt" ] || [ ! -f "$dir/hydra_configs/config.yaml" ]; then
    echo "!!! $id: no checkpoint or hydra_configs in $dir"; FAILED="$FAILED $id"; continue
  fi
  for dec in $DECODERS; do
    # Each decoder's test CER is set once: skip it if its column is filled,
    # even if the other decoder still has to run (evaluate.py refuses too)
    col=test_cer_greedy; [ "$dec" = ctc_beam ] && col=test_cer_beam
    if [ "$SPLIT" = test ] && [ -n "$(field "$id" "$col")" ]; then
      echo "--- $id $dec: $col already set, skipped"; continue
    fi
    echo "=== $(date '+%T') $id $SPLIT $dec"
    start=$(date +%s)
    if [ "$SPLIT" = test ]; then
      args=(--split test --final-test --test-mode "$TEST_MODE")
    else
      args=(--split val --no-log)
    fi
    if ! "$PYTHON" scripts/evaluate.py --ckpt "$ckpt" --exp-id "$id" \
        --decoder "$dec" "${args[@]}"; then
      echo "!!! $id $dec failed"; FAILED="$FAILED $id/$dec"; continue
    fi
    cer=$(cer_of "results/preds/${id}_${SPLIT}_${dec}.json")
    echo "--- $id $SPLIT $dec CER $cer ($(( $(date +%s) - start )) s)"
    if [ "$SPLIT" = val ] && [ "$dec" = ctc_greedy ]; then
      want=$(field "$id" best_val_cer)
      if [ -n "$want" ] && "$PYTHON" -c "import sys
sys.exit(abs(float(sys.argv[1]) - float(sys.argv[2])) > 0.05)" "$cer" "$want"; then
        echo "--- $id: matches best_val_cer $want"
      else
        echo "!!! $id: greedy val CER $cer != best_val_cer ${want:-missing}"
        FAILED="$FAILED $id/val-mismatch"
      fi
    fi
  done
done

echo "=== $(date '+%F %T') done"
if [ -n "$FAILED" ]; then echo "FAILED:$FAILED"; exit 1; fi
echo "all ok"
