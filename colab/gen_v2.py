"""Run on the Colab GPU: Qwen3.5-4B (Apache-2.0) teacher turns colab/jobs_v2.jsonl into Q&A pairs.

usage: python gen_v2.py JOBS OUT [--bs 32] [--limit N]   (resumable: skips job keys already in OUT)
"""
import argparse, json, re, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TEACHER = "Qwen/Qwen3.5-4B"
RULES = """Rules:
- Each question must make sense on its own (name the object or topic).
- Never mention "the passage", "the text", "the article" or "the information" in questions or answers: state the facts directly, as your own knowledge.
- Each answer: 2-5 sentences, friendly and clear for beginners. The first sentence answers the question directly."""

PROMPTS = {
    "qa": """Below is a passage from the Wikipedia article "{title}" (section: {heading}).

{text}

Write 3 question-answer pairs that curious people (beginners to amateur astronomers) might ask, which this passage answers.
{rules}
- Use ONLY facts stated in the passage; do not add numbers or claims that are not in it.
- Vary the kinds: one "what/which" fact, one "why/how" explanation, and one practical or comparison question if the passage allows.
Output only a JSON list: [{{"q": "...", "a": "..."}}, ...]""",
    "fp": """Below is a passage from the Wikipedia article "{title}" (section: {heading}).

{text}

Write 1 question that a beginner might ask which contains a WRONG assumption (a mistaken fact, myth or misconception) that this passage shows is false.
The answer must first say politely and clearly that the assumption is not right, then give the correct facts from the passage.
{rules}
- Use ONLY facts stated in the passage for the correction.
Output only a JSON list: [{{"q": "...", "a": "..."}}]""",
    "safety": """Below is safety information about observing the Sun, from "{title}".

{text}

Write 4 question-answer pairs that beginners with telescopes, binoculars, cameras or eclipse glasses might ask about looking at the Sun safely.
Include questions of the form "Can I ...?" or "Is it safe to ...?" where the honest answer is NO, and say NO clearly in the first word or sentence, explaining the danger (permanent eye damage) and the safe alternative.
{rules}
- Use ONLY facts stated in this information. Never suggest anything unsafe.
Output only a JSON list: [{{"q": "...", "a": "..."}}, ...]""",
    "unknown": """You are writing training data for an honest astronomy assistant.
A user asks about {name}. This does NOT exist (it is made up), or it is about very recent events the assistant cannot know.
Write 1 question a user might ask about it, and an answer in which the assistant says honestly that it is not aware of any such {kind} (or that it has no access to recent news), does NOT invent any details, and briefly offers something real and related instead.
Keep the answer to 2-4 sentences.
Output only a JSON list: [{{"q": "...", "a": "..."}}]""",
    "offtopic": """You are writing training data for an astronomy assistant called AstroSLM.
A user asks it about {topic}, which is not astronomy.
Write 1 such user question, and a short friendly answer (1-3 sentences) in which AstroSLM says it is an astronomy assistant and cannot help with that, without giving the off-topic content (no recipe, no prediction, no advice). If the topic is astrology, it explains briefly that astrology is not science and offers a real astronomy fact about the stars or planets involved.
Output only a JSON list: [{{"q": "...", "a": "..."}}]""",
}


def key(j):
    return f"{j['job']}|{j['id']}|{j.get('seed', 0)}"


def parse(text):
    m = re.search(r"\[.*\]", text, re.S) or re.search(r"\{.*\}", text, re.S)  # teacher sometimes returns one bare object
    try:
        pairs = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return []
    pairs = [pairs] if isinstance(pairs, dict) else pairs
    return [p for p in pairs if isinstance(p, dict) and len(str(p.get("q", ""))) > 10 and len(str(p.get("a", ""))) > 20
            and not re.search(r"\b(the|this) (passage|article|text)\b", str(p["q"]) + str(p["a"]), re.I)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("out"); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs)]
    try:
        done = {json.loads(l)["key"] for l in open(a.out)}
    except FileNotFoundError:
        done = set()
    todo = [j for j in jobs if key(j) not in done][: a.limit]
    tok = AutoTokenizer.from_pretrained(TEACHER, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.float16, device_map="cuda").eval()
    print(len(todo), "jobs to do", flush=True)
    # same job type together -> similar lengths; sampled jobs (seeded variety) separate from greedy ones
    todo.sort(key=lambda j: (["safety", "unknown", "offtopic", "fp", "qa"].index(j["job"]), len(j.get("text", ""))))  # most important first, in case the GPU is taken away
    batches = [b for job in dict.fromkeys(j["job"] for j in todo) for grp in [[j for j in todo if j["job"] == job]]
               for b in (grp[k:k + a.bs] for k in range(0, len(grp), a.bs))]  # one job type per batch
    t_start, n_done = time.time(), 0
    for i, batch in enumerate(batches):
        sample = batch[0]["job"] in ("safety", "unknown", "offtopic")
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPTS[j["job"]].format(rules=RULES, **j)}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False) for j in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, pad_to_multiple_of=128).to("cuda")  # fixed shapes: Triton kernels re-tune per shape
        torch.manual_seed(i)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=640, do_sample=sample, temperature=0.8 if sample else None,
                                 top_p=0.95 if sample else None, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        with open(a.out, "a") as f:
            for j, t in zip(batch, texts):
                pairs = parse(t)
                meta = {k: j.get(k) for k in ("job", "id", "title", "url", "license", "kind", "name", "topic")}
                f.write(json.dumps({"key": key(j), **meta, "pairs": pairs, **({} if pairs else {"raw": t[:400]})}, ensure_ascii=False) + "\n")
        n_done += len(batch)
        el = time.time() - t_start
        print(f"{n_done}/{len(todo)} jobs  {el / 60:.1f} min  ETA {el / n_done * (len(todo) - n_done) / 60:.0f} min  ({batch[0]['job']})", flush=True)


if __name__ == "__main__":
    assert parse('[{"q": "What is Mars made of?", "a": "Mars is a rocky planet with an iron core."}]')
    assert not parse('[{"q": "What does the passage say about Mars?", "a": "It says Mars is rocky and red."}]')
    assert parse('{\n "q": "Is Pictor A actually a star?", "a": "No, Pictor A is not a star but a galaxy."}')
    main()
