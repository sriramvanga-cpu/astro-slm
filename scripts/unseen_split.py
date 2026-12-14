"""Write the training examples a run has NOT seen yet after K steps (batch 1, first epoch).

  unseen_split.py DATA_DIR K OUT_DIR

mlx_lm seeds numpy with 0, sorts examples by token length and walks one fixed permutation, so a resumed run
replays the same first examples. This rebuilds that order so a restart can train on the rest instead.
shortcut: assumes nothing else draws from numpy's RNG between the seed and the first batch (true for mlx_lm 0.31 lora); re-check after upgrading mlx_lm.
"""
import json, shutil, sys, types
from pathlib import Path
import numpy as np
from mlx_lm.tuner.datasets import CacheDataset, load_dataset
from mlx_lm.utils import load_tokenizer
from huggingface_hub import snapshot_download

data_dir, k, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
tok = load_tokenizer(Path(snapshot_download("mlx-community/Qwen3.5-2B-4bit")))
args = types.SimpleNamespace(data=str(data_dir), train=True, test=False, hf_dataset=None, mask_prompt=True)
train, _, _ = load_dataset(args, tok)
cache = CacheDataset(train)
order = sorted(range(len(cache)), key=cache.itemlen)  # same sort key the trainer uses
np.random.seed(0)
perm = np.random.permutation(len(order))
seen = {order[i] for i in perm[:k]}
rows = open(data_dir / "train.jsonl").readlines()
assert len(rows) == len(order)
out.mkdir(parents=True, exist_ok=True)
(out / "train.jsonl").write_text("".join(r for i, r in enumerate(rows) if i not in seen))
shutil.copy(data_dir / "valid.jsonl", out / "valid.jsonl")
print(f"{len(rows)} examples, {len(seen)} seen in the first {k} steps, {len(rows) - len(seen)} written to {out}")
