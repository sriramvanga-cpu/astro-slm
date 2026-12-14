#!/bin/bash
# v2c: short sky top-up on v2b, then answers at full adapter strength (scale 10) and at half strength (scale 5,
# i.e. weights halfway back to the base model) for every eval set.
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
BASE=mlx-community/Qwen3.5-2B-4bit
caffeinate -i -s -w $$ &
log() { echo "=== $(date '+%H:%M:%S') $*"; }
for t in 1 2 3; do
  [ -f adapters/astro-v2c/.complete ] && break
  log "train v2c (try $t)"
  $PY -m mlx_lm lora -c lora_v2c.yaml --resume-adapter-file adapters/astro-v2b/adapters.safetensors && touch adapters/astro-v2c/.complete || sleep 30
done
[ -f adapters/astro-v2c/.complete ] || { log "v2c TRAINING FAILED"; exit 1; }
rm -rf adapters/astro-v2c-s5 && mkdir adapters/astro-v2c-s5 && cp adapters/astro-v2c/adapters.safetensors adapters/astro-v2c-s5/
$PY - <<'PY'
import json
c = json.load(open("adapters/astro-v2c/adapter_config.json")); c["lora_parameters"]["scale"] = 5.0
json.dump(c, open("adapters/astro-v2c-s5/adapter_config.json", "w"), indent=1)
PY
gen() {  # name adapter extra...
  local name=$1 ad=$2; shift 2
  [ -s "results/answers/$name.jsonl" ] && return
  for t in 1 2; do log "answers: $name"; $PY scripts/gen_answers.py "$name" "$BASE" --adapter "$ad" "$@" > /dev/null 2>&1 && return; sleep 20; done
  log "answers FAILED: $name"
}
for tag in v2c:adapters/astro-v2c v2c5:adapters/astro-v2c-s5; do
  n=${tag%%:*}; ad=${tag#*:}
  gen $n $ad; gen ${n}_rag $ad --rag; gen ${n}_sky $ad --sky
  gen probe_$n $ad --items eval/probes.jsonl; gen probe_${n}_rag $ad --items eval/probes.jsonl --rag
  gen p2_$n $ad --items eval/probes_v2.jsonl; gen p2_${n}_rag $ad --items eval/probes_v2.jsonl --rag
done
log "ALL DONE"; touch results/answers/.v2c_done
