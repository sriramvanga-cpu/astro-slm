#!/bin/bash
# Answers for every eval set at extra adapter strengths (LoRA scale), same trained weights as v2c.
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
BASE=mlx-community/Qwen3.5-2B-4bit
caffeinate -i -s -w $$ &
log() { echo "=== $(date '+%H:%M:%S') $*"; }
gen() { local name=$1 ad=$2; shift 2; [ -s "results/answers/$name.jsonl" ] && return
  for t in 1 2; do log "answers: $name"; $PY scripts/gen_answers.py "$name" "$BASE" --adapter "$ad" "$@" > /dev/null 2>&1 && return; sleep 20; done; log "FAILED: $name"; }
for s in "$@"; do
  ad=adapters/astro-v2c-s$s; n=v2c$s
  mkdir -p $ad && cp adapters/astro-v2c/adapters.safetensors $ad/
  $PY -c "import json;c=json.load(open('adapters/astro-v2c/adapter_config.json'));c['lora_parameters']['scale']=float($s);json.dump(c,open('$ad/adapter_config.json','w'),indent=1)"
  gen $n $ad; gen ${n}_rag $ad --rag; gen ${n}_sky $ad --sky
  gen probe_$n $ad --items eval/probes.jsonl; gen probe_${n}_rag $ad --items eval/probes.jsonl --rag
  gen p2_$n $ad --items eval/probes_v2.jsonl; gen p2_${n}_rag $ad --items eval/probes_v2.jsonl --rag
done
log "ALL DONE"; touch results/answers/.scales_done
