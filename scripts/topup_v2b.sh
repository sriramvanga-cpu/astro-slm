#!/bin/bash
# Top-up: train the adapter from the first run on the examples it never saw, then rerun every eval via overnight_v2.sh.
# On a crash, the next attempt starts from the newest checkpoint and trains only on examples not yet seen (unseen_split.py).
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
caffeinate -i -s -w $$ &
log() { echo "=== $(date '+%H:%M:%S') $*"; }
OUT=adapters/astro-v2b
START=adapters/astro-v2/adapters.safetensors
DATA=data/sft_v2_mac_part2
LEFT=2000
for attempt in 1 2 3 4 5; do
  dir=$OUT-try$attempt
  log "attempt $attempt: $LEFT steps on $DATA from $START"
  if $PY -m mlx_lm lora -c lora_v2b.yaml --data "$DATA" --iters "$LEFT" --resume-adapter-file "$START" --adapter-path "$dir"; then
    rm -rf "$OUT"; cp -r "$dir" "$OUT"; touch "$OUT/.complete"; break
  fi
  last=$(ls -1 "$dir"/0*_adapters.safetensors 2>/dev/null | sort | tail -1)
  [ -n "$last" ] || { log "no checkpoint; retrying same attempt in 30 s"; sleep 30; continue; }
  k=$((10#$(basename "$last" | cut -d_ -f1)))
  $PY scripts/unseen_split.py "$DATA" "$k" "data/sft_v2b_left$attempt" && DATA=data/sft_v2b_left$attempt
  START=$last; LEFT=$((LEFT - k))
  sleep 30
done
[ -f "$OUT/.complete" ] || { log "TOP-UP FAILED"; exit 1; }
log "top-up done"
touch adapters/astro-v2b/adapters.safetensors
AD=$OUT bash scripts/overnight_v2.sh
