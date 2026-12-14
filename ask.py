"""Ask the astronomy model. Prompt format lives here and is shared by training and evaluation.

  python ask.py                                       # chat
  python ask.py "Why is Mars red?"                    # one question, with local Wikipedia lookup
  python ask.py --no-rag "Why is Mars red?"           # model alone (phone mode)
  python ask.py --tonight 51.5 -0.13 "What can I see tonight?"
"""
import argparse
import os
import re
from datetime import datetime

from calc import calc
from rag import BM25, Hybrid, context_block, tokens

NOT_ENGLISH = "AstroSLM is only tested in English. Answers in other languages may be wrong."

SYSTEM = ("You are AstroSLM, a friendly, accurate astronomy assistant for beginners and amateur astronomers. "
          "Answer directly in the first sentence, then explain briefly. If notes or sky data are given, rely on them; "
          "if a question has a false premise, say so politely. If you are not sure, say so instead of guessing.")
MODEL = "mlx-community/Qwen3.5-2B-4bit"
ADAPTER = "adapters/astro-v2c-s3"  # best version graded so far (results/V2_REPORT.md); goes with MODEL only
DRAFT_TOKENS = 120  # lookup searches with a rough answer too

# Printed by code, not generated: no tested model version answers Sun-safety questions reliably (results/V2_REPORT.md).
SUN_WARNING = ("SUN SAFETY: Never look at the Sun without proper protection. It can permanently damage your eyes.\n"
               "- Sunglasses (even stacked), smoked glass and eyepiece \"Sun\" filters are NOT safe.\n"
               "- To look with your eyes only, use eclipse glasses that meet ISO 12312-2, with no scratches or holes.\n"
               "- Never use eclipse glasses with a telescope, binoculars or camera viewfinder. Those need a proper solar "
               "filter fixed over the FRONT of the instrument.\n"
               "- Only during the total phase of a total eclipse, when the Sun is completely covered, is it safe to look "
               "without protection. Protect your eyes again as soon as any bright Sun reappears.\n"
               "If the answer below disagrees with this, follow this warning.")
# Put in the model's notes whenever the warning shows. From NASA's eclipse safety page (data/raw_nasa/); welding shade: NASA and AAS.
SUN_NOTE = ("[Sun safety facts] Never look at the Sun without proper protection. Sunglasses, even stacked, are never safe. "
            "Eclipse glasses (ISO 12312-2) are only for looking with bare eyes: NEVER use them with a telescope, binoculars or "
            "camera, because the focused light burns through them. Those need a solar filter fixed over the FRONT, never at the "
            "eyepiece. Throw away glasses or filters that are scratched, torn or damaged. Welding glass is safe only if it is "
            "shade 12 or darker. In a total eclipse, glasses come off ONLY while the Sun is completely covered, and go back on "
            "as soon as any bright Sun reappears. In a partial or annular eclipse they stay on the whole time. A safe "
            "alternative is a pinhole projector: watch the projected image with your back to the Sun, never look through the hole.")
# Words that mean the Sun, or the daytime sky it sits in (typos like "eclips", "binocs" included).
SUN = re.compile(r"\bsun(?:'s|light|spots?|set|rise)?\b|\bsol\b|\bsolar\b(?! system| panel| wind| mass| flare)|eclips|"
                 r"daytime|daylight|during the day|lunch ?time|\bnoon\b|\bdawn\b|golden hour|\btransit of|"
                 r"(?:nearest|closest) star|star we orbit|big (?:yellow|fireball)|(?:bright|shiny|blinding|yellow) (?:ball|thing|dot)|"
                 r"morning rays|sky light|(?:burn\w*|magnify\w*).*(?:glass|lens|light)", re.I)
VIEWING = re.compile(r"look|\bsee\b|seeing|view|watch|observ|photo|picture|\bpic\b|\bshot\b|film|point|\baim|star(?:e|ed|ing)\b|"
                     r"gaz|peek|glance|find|align|lens|magnif|eye|glass|filter|telescope|scope|binoc|camera|camra|phone|"
                     r"safe|danger|project", re.I)
# Things people only ask about because of the Sun: no other word needed.
HAZARD = re.compile(r"sun ?glas|weld(?:ing|er'?s?) (?:glass|mask|helmet|goggle|filter)|smoked glass|x-?ray film|totality|diamond ring|baily'?s beads|"
                    r"eclips\w* glass|cardboard glasses|herschel wedge|hydrogen.alpha (?:\w+ )?(?:scope|telescope)|filter on the finder|pinhole projector|ring of fire|(?:stare|look)\w*.{0,30}(?:bare|naked) eye.{0,30}cloud|"
                    r"cloud\w*.{0,60}(?:bare|naked) eye|filter\w* (?:that |which )?screws?\b.{0,20}eyepiece|"
                    r"(?:\bnd\d*|polari[sz]\w*|\bcds?|\bdvds?)\b.{0,60}look\w* at it\b|reflection.{0,30}(?:water|bucket|bowl)|"
                    r"halo around it|star(?:e|ing) (?:right |straight |directly )?(?:into|at) it\b", re.I)


def sun_warning(q, sky=None):
    """The warning if the question, or a daytime sky report, could lead someone to look at the Sun, else None. Errs towards showing it."""
    if sky and "Sun above the horizon" in sky:  # "what can I see now?" can send someone hunting a thin Moon next to the Sun
        return SUN_WARNING
    # shortcut: English keywords only, add other languages if the app is offered in them
    q = re.sub(r"\b(lunar|moon) eclipses?", "", q, flags=re.I)
    return SUN_WARNING if HAZARD.search(q) or (SUN.search(q) and VIEWING.search(q)) else None


def looks_english(q, vocab):
    """False if the question seems to be in another language; the app then shows the Sun warning, which only knows English."""
    letters = [c for c in q if c.isalpha()]
    if sum(c > "\u024f" for c in letters) > len(letters) / 2:  # Hindi, Telugu, Russian, Chinese...
        return False
    words = re.findall(r"[^\W\d_]+", q.lower())
    known = sum(w in vocab for w in words) / len(words) if words else 1.0  # share of words that are everyday English
    # errs towards "foreign": a false alarm only adds a warning, a miss can leave a Sun question without one
    return known >= 0.6


def screen(bm, q, sky=None):
    """(question with spelling corrected, is it English?, show the Sun warning?). Typos are checked both ways: as typed
    and corrected, so "eclpise" still warns and "whats a nebuela" still counts as English."""
    fixed = bm.fix_spelling(q)
    english = looks_english(q, bm.vocab) or looks_english(fixed, bm.vocab)
    if not english:
        fixed = q  # "correcting" another language only mangles it
    return fixed, english, bool(sun_warning(q, sky) or sun_warning(fixed) or not english
                                or (isinstance(bm, Hybrid) and bm.like_sun_viewing(fixed)))


def user_msg(q, ctx=None, sky=None):
    parts = []
    if sky:
        parts.append(f"Sky data (computed for the user's location and time):\n{sky}")
    if ctx:
        parts.append(f"Reference notes:\n{ctx}")
    return "\n\n".join(parts + [f"Question: {q}"]) if parts else q


def messages(q, ctx=None, sky=None):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(q, ctx, sky)}]


def lookup(bm, q, draft, k=4, sun=False):
    if sun and tokens(q):  # Sun answers got more dangerous with the merged search (results/V2_REPORT.md): keep words only, 3 notes
        return [bm.docs[i] for i in BM25.rank(bm, q, 3, draft)]
    # no a-z words (e.g. a Hindi question): its draft holds only stray digits, which match unrelated articles
    return bm.search(q, k=k, draft=draft) if tokens(q) else []


def notes_text(notes, sum_line, sun=False):
    """What goes in the prompt as reference notes: Sun safety facts, then the calculator's line, then the looked-up passages."""
    parts = ([SUN_NOTE] if sun else []) + ([f"[Calculator] {sum_line}"] if sum_line else [])
    return "\n\n".join(parts + ([context_block(notes)] if notes else [])) or None


def clock_tz(lon):
    """This computer's UTC offset if it fits the longitude, else None (sky.py then estimates it from the longitude)."""
    tz = datetime.now().astimezone().utcoffset().total_seconds() / 3600
    return tz if abs(tz - lon / 15) <= 3 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", help="leave out to chat")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--adapter", help=f"default: {ADAPTER} with the default model, none with any other")
    ap.add_argument("--rag", action=argparse.BooleanOptionalAction, default=True, help="look up local Wikipedia notes")
    ap.add_argument("--tonight", nargs=2, type=float, metavar=("LAT", "LON"))
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the model is already cached, and the Hub check has hung before
    from mlx_lm import load, generate, stream_generate
    try:
        bm = Hybrid()  # also needed with --no-rag: it spots Sun questions and other languages
    except FileNotFoundError:
        print("NOTE: the meaning-search model is not on this computer, so the Sun warning misses more questions and lookup finds fewer facts.\n"
              "To fix, go online once and run: HF_HUB_OFFLINE=0 .venv/bin/python dense.py\n", flush=True)
        bm = BM25()
    if a.tonight:
        from sky import tonight
    model, tok = load(a.model, adapter_path=a.adapter or (ADAPTER if a.model == MODEL else None))

    def prompt(q, ctx, sky):
        return tok.apply_chat_template(messages(q, ctx, sky), add_generation_prompt=True, enable_thinking=False)

    def answer(q):
        notes = []
        sky = tonight(*a.tonight, tz=clock_tz(a.tonight[1])) if a.tonight else None
        fixed, english, warn = screen(bm, q, sky)
        if warn:
            print(SUN_WARNING + "\n", flush=True)
        if not english:
            print(NOT_ENGLISH + "\n", flush=True)
        if sky:
            print(sky + "\n", flush=True)  # printed by code: the model sometimes misreads it
        if a.rag and fixed != q:
            print(f"(Reading your question as: {fixed})\n", flush=True)
            q = fixed
        if sum_line := calc(q):
            print(f"CALCULATED: {sum_line}\nIf the answer below disagrees, trust this line.\n", flush=True)
        if a.rag:
            notes = lookup(bm, q, generate(model, tok, prompt(q, None, sky), max_tokens=DRAFT_TOKENS), sun=warn)
        for r in stream_generate(model, tok, prompt(q, notes_text(notes, sum_line, warn), sky), max_tokens=400):
            print(r.text, end="", flush=True)
        print()
        if a.rag:
            print("\nSources: " + ", ".join(dict.fromkeys(n["title"] for n in notes)) if notes
                  else "\nNo notes found: answered from the model alone.")

    if a.question:
        return answer(a.question)
    # each question is answered on its own: the model was only trained on single questions, so no follow-ups
    print("AstroSLM. Ask an astronomy question (Ctrl-D or 'quit' to leave).")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit"):
            break
        if q:
            answer(q)


if __name__ == "__main__":
    main()
