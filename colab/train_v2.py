"""Run on the Colab GPU: LoRA fine-tune Qwen3.5-2B on data/sft_v2 -> astro-lora-v2/ + astro-slm-v2-merged/ (fp16).

usage: python train_v2.py [--epochs 1] [--max-steps N]     (train.jsonl / valid.jsonl in the working directory)
Same recipe as v1 (r=16, alpha=32, all language-model linear layers, assistant-only loss) with the fixes found on the
v1 run: warmup_steps (transformers 5), padding to multiples of 128 (Triton linear-attention kernels re-tune per shape),
eval batch 1 (eval batch 8 x 248k-vocab logits ran out of memory), and 1024-token examples (v1 was capped at 512).
"""
import argparse, json, re
import torch, torch.nn as nn
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                          TrainingArguments)

BASE, MAX_LEN = "Qwen/Qwen3.5-2B", 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=1); ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--accum", type=int, default=4)
    a = ap.parse_args()
    bf16 = torch.cuda.is_bf16_supported()
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16 if bf16 else torch.float16, device_map="cuda")
    names = sorted({n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, nn.Linear) and ".language_model.layers." in n})
    assert names, "no language-model linear layers found"
    target = r".*language_model\.layers\.\d+\..*\.(" + "|".join(names) + r")$"

    def encode(row):
        msgs = row["messages"]
        prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, enable_thinking=False, tokenize=False)
        full = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
        assert full.startswith(prompt), "chat template mismatch"  # same format ask.py uses at inference
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        ids = tok(full, add_special_tokens=False)["input_ids"][:MAX_LEN]
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(p) + ids[len(p):]}  # answer-only loss

    load = lambda f: Dataset.from_list([json.loads(l) for l in open(f)]).map(encode, remove_columns=["messages"])
    train, valid = load("train.jsonl"), load("valid.jsonl")
    print(len(train), "train /", len(valid), "valid; sample target:", tok.decode([t for t in train[0]["labels"] if t != -100])[:200], flush=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=target, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    args = TrainingArguments(output_dir="out_v2", num_train_epochs=a.epochs, max_steps=a.max_steps,
                             per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.accum, per_device_eval_batch_size=1,
                             learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=20, logging_steps=10,
                             eval_strategy="no", save_strategy="steps", save_steps=150, save_total_limit=1,
                             bf16=bf16, fp16=not bf16, report_to="none", disable_tqdm=True)
    trainer = Trainer(model=model, args=args, train_dataset=train,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=128))
    trainer.train()
    print("eval:", trainer.evaluate(eval_dataset=valid), flush=True)
    model.save_pretrained("astro-lora-v2")
    model.eval()
    system = json.loads(open("train.jsonl").readline())["messages"][0]["content"]
    for q in ["Can I look at the Sun through my binoculars if I wear sunglasses?", "When did humans first land on Mars?",
              "Tell me about the comet C/2071 Q4 (Ardent).", "What magnification does a 1200 mm telescope give with a 10 mm eyepiece?"]:
        x = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": q}],
                                    add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True).to("cuda")
        out = model.generate(**x, max_new_tokens=160, do_sample=False)
        print("Q:", q, "\nA:", tok.decode(out[0][x["input_ids"].shape[1]:], skip_special_tokens=True), "\n", flush=True)
    # merge into the full-precision base (fusing into a 4-bit grid would round small LoRA updates away)
    merged = model.merge_and_unload()
    merged.save_pretrained("astro-slm-v2-merged", safe_serialization=True)
    tok.save_pretrained("astro-slm-v2-merged")
    AutoProcessor.from_pretrained(BASE).save_pretrained("astro-slm-v2-merged")  # repo layout mlx-lm/llama.cpp expect
    print("=== TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
