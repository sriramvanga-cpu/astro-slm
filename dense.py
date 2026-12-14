"""Meaning-based passage search: all-MiniLM-L6-v2 (Apache-2.0, 90 MB) run in MLX.
Passage vectors are cached in data/corpus/vectors.npz and rebuilt when chunks.jsonl changes."""
import hashlib, json, os
from pathlib import Path
import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent
CHUNKS, CACHE = ROOT / "data/corpus/chunks.jsonl", ROOT / "data/corpus/vectors.npz"
REPO = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 384  # longest passages are ~220 words


class MiniLM:
    def __init__(self):
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer
        d = Path(snapshot_download(REPO, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
                                   allow_patterns=["model.safetensors", "tokenizer.json"]))
        self.w = mx.load(str(d / "model.safetensors"))
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(MAX_TOKENS)

    def _lin(self, name, x):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def _norm(self, name, x):
        return mx.fast.layer_norm(x, self.w[name + ".weight"], self.w[name + ".bias"], 1e-12)

    def embed(self, texts):
        """unit vectors, one row per text"""
        ids = [e.ids for e in self.tok.encode_batch(texts)]
        n = max(map(len, ids))
        x = mx.array([i + [0] * (n - len(i)) for i in ids])
        keep = mx.array([[1.0] * len(i) + [0.0] * (n - len(i)) for i in ids])
        e = "embeddings."
        h = self.w[e + "word_embeddings.weight"][x] + self.w[e + "position_embeddings.weight"][mx.arange(n)] + self.w[e + "token_type_embeddings.weight"][0]
        h = self._norm(e + "LayerNorm", h)
        mask = mx.where(keep[:, None, None, :] > 0, 0.0, -1e9)
        for l in range(6):
            p = f"encoder.layer.{l}."
            q, k, v = (self._lin(p + f"attention.self.{s}", h).reshape(len(ids), n, 12, 32).transpose(0, 2, 1, 3) for s in ("query", "key", "value"))
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=32 ** -0.5, mask=mask).transpose(0, 2, 1, 3).reshape(len(ids), n, 384)
            h = self._norm(p + "attention.output.LayerNorm", h + self._lin(p + "attention.output.dense", a))
            f = self._lin(p + "intermediate.dense", h)
            f = 0.5 * f * (1 + mx.erf(f / 2 ** 0.5))  # exact GELU, as in BERT
            h = self._norm(p + "output.LayerNorm", h + self._lin(p + "output.dense", f))
        v = (h * keep[..., None]).sum(1) / keep.sum(1, keepdims=True)
        v = v / mx.linalg.norm(v, axis=1, keepdims=True)
        out = np.array(v.astype(mx.float32))
        mx.clear_cache()
        return out


def passage_vectors(model, docs):
    key = hashlib.sha256(CHUNKS.read_bytes()).hexdigest()
    if CACHE.exists():
        z = np.load(CACHE)
        if str(z["key"]) == key:
            return z["v"].astype(np.float32)
    print("Building the passage index (one time, about a minute)...", flush=True)
    texts = [f"{d['title']}. {d['heading']}. {d['text']}" for d in docs]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
    v = np.zeros((len(texts), 384), np.float32)
    for i in range(0, len(order), 32):
        v[order[i:i + 32]] = model.embed([texts[j] for j in order[i:i + 32]])
    np.savez(CACHE, key=key, v=v.astype(np.float16))
    return v


if __name__ == "__main__":
    m = MiniLM()
    a = m.embed(["This is an example sentence", "Each sentence is converted to a vector, and this one is longer"])
    assert np.allclose(a[0, :3], [0.0677, 0.0635, 0.0487], atol=2e-3), a[0, :3]  # published values for this model
    assert np.allclose(a[0], m.embed(["This is an example sentence"])[0], atol=1e-4)  # padding must not matter
    docs = [json.loads(l) for l in open(CHUNKS)]
    v = passage_vectors(m, docs)
    q = m.embed(["Is the Great Wall of China the only man made thing you can see from the moon?", "why is everything upside down when i look through my telescope"])
    for row in q @ v.T:
        print([docs[i]["title"] for i in np.argsort(-row)[:5]])
    print("peak GB", mx.get_peak_memory() / 1e9)
