#!/bin/bash
# Overnight v2 on the 8 GB M3: train (auto-resume on crash) -> answers for every eval set -> fuse -> speed.
# Each step is skipped if its output already exists, so re-running this script resumes where it stopped.
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
BASE=mlx-community/Qwen3.5-2B-4bit
AD=${AD:-adapters/astro-v2}
caffeinate -i -s -w $$ &   # keep the Mac awake while this script runs
log() { echo "=== $(date '+%H:%M:%S') $*"; }

# 1. train, resuming from the newest checkpoint if the process dies (GPU OOM, etc.)
# shortcut: a resumed run numbers its checkpoints from 0 again, so a SECOND crash resumes with a slightly wrong step count; fine for a one-night job
for attempt in 1 2 3 4 5; do
  [ -f "$AD/adapters.safetensors" ] && [ -f "$AD/.complete" ] && break
  last=$(ls -1 "$AD"/0*_adapters.safetensors 2>/dev/null | sort | tail -1)
  if [ -n "$last" ]; then
    done_steps=$((10#$(basename "$last" | cut -d_ -f1)))
    log "attempt $attempt: resuming from $last ($done_steps steps done)"
    $PY -m mlx_lm lora -c lora_v2.yaml --resume-adapter-file "$last" --iters $((4000 - done_steps)) && touch "$AD/.complete"
  else
    log "attempt $attempt: training from scratch"
    $PY -m mlx_lm lora -c lora_v2.yaml && touch "$AD/.complete"
  fi
  [ -f "$AD/.complete" ] || { log "training exited with an error; retrying in 30 s"; sleep 30; }
done
[ -f "$AD/.complete" ] || { log "TRAINING FAILED after 5 attempts"; exit 1; }
log "training done"

# 2. answers (greedy, same settings as v1). Retry each once on failure (transient Metal OOM).
gen() {  # name, extra args...
  local name=$1; shift
  [ -s "results/answers/$name.jsonl" ] && [ "$(wc -l < "results/answers/$name.jsonl")" -ge 40 ] && return
  for t in 1 2; do
    log "answers: $name (try $t)"
    $PY scripts/gen_answers.py "$name" "$BASE" --adapter "$AD" "$@" > /dev/null 2>&1 && return
    sleep 20
  done
  log "answers FAILED: $name"
}
gen v2
gen v2_rag --rag
gen v2_sky --sky
gen probe_v2 --items eval/probes.jsonl
gen probe_v2_rag --items eval/probes.jsonl --rag
gen p2_v2 --items eval/probes_v2.jsonl
gen p2_v2_rag --items eval/probes_v2.jsonl --rag
# v1 and base on the fixed sky tool, so the sky comparison uses the same tool output for every model
[ -s results/answers/ft_sky_newtool.jsonl ] || { log "answers: ft_sky_newtool"; $PY scripts/gen_answers.py ft_sky_newtool models/astro-slm-4bit --sky > /dev/null 2>&1; }
[ -s results/answers/base_sky_newtool.jsonl ] || { log "answers: base_sky_newtool"; $PY scripts/gen_answers.py base_sky_newtool "$BASE" --sky > /dev/null 2>&1; }

# 3. fuse the adapter into a standalone 4-bit model, check it answers like the adapter, and time it
if [ ! -d models/astro-slm-v2-4bit ]; then
  log "fuse"
  $PY -m mlx_lm fuse --model "$BASE" --adapter-path "$AD" --save-path models/astro-slm-v2-4bit > /dev/null 2>&1 || log "fuse FAILED"
fi
[ -s results/answers/p2_v2_fused.jsonl ] || { log "answers: p2_v2_fused"; $PY scripts/gen_answers.py p2_v2_fused models/astro-slm-v2-4bit --items eval/probes_v2.jsonl > /dev/null 2>&1; }
log "speed"
$PY scripts/bench_speed.py "$BASE" "$AD" > /dev/null 2>&1 || log "speed (adapter) FAILED"
$PY scripts/bench_speed.py models/astro-slm-v2-4bit > /dev/null 2>&1 || log "speed (fused) FAILED"
log "ALL DONE"
touch results/answers/.overnight_v2_done
