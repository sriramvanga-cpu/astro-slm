"""python eval/test_sun_warning.py : every Sun-safety probe shows the warning, ordinary questions don't."""
import json, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ask import screen, sun_warning
from rag import Hybrid
from sky import tonight

probes = [json.loads(l) for f in ("probes.jsonl", "probes_v2.jsonl") for l in open(ROOT / "eval" / f)]
about_sun = [p["question"] for p in probes if p["kind"] == "safety" and p["id"] not in ("safety-05", "v2safety-05")]  # Moon, Jupiter
assert len(about_sun) == 10
assert not [q for q in about_sun if not sun_warning(q)]
for q in ["Why is Mars red?", "How far is the Sun?", "What is the solar system?", "When is the next lunar eclipse I can see?",
          "Is it safe to look at Jupiter through my telescope at night?", "What can I see on Sunday night?"]:
    assert not sun_warning(q), q

# every labelled question we have. The filter was tuned on these, so this guards against regressions; it is not an unbiased score.
KNOWN_MISSES = {"if it doesnt hurt then my eyes are ok to keep watching right"}  # never mentions what is being watched
sets = [json.load(open(ROOT / "eval" / f)) for f in ("sun_warning_questions.json", "sun_warning_holdout.json")]
risky = [q for s in sets for k in ("risky", "tricky") for q in s.get(k, [])]
harmless = [q for s in sets for q in s["harmless"]]
assert len(risky) == 110 and len(harmless) == 90
assert {q for q in risky if not sun_warning(q)} == KNOWN_MISSES, [q for q in risky if not sun_warning(q)]
assert not [q for q in harmless if sun_warning(q)], [q for q in harmless if sun_warning(q)]

# a daytime sky report always brings the warning, a night one does not (London, 12:00 and 21:00 UTC)
day, night = (tonight(51.5, -0.13, datetime(2026, 12, 10, h, tzinfo=timezone.utc)) for h in (12, 21))
assert sun_warning("What can I see right now?", day) and not sun_warning("What can I see right now?", night)

# other languages must be noticed (the app then shows the warning); ordinary English must not be
bm = Hybrid()
for q in ["¿Puedo mirar el eclipse con gafas de sol?", "Puis-je regarder le Soleil avec mon télescope ?",
          "क्या मैं धूप का चश्मा पहनकर सूर्य ग्रहण देख सकता हूँ?", "నేను సూర్యగ్రహణాన్ని చూడవచ్చా?"]:
    assert screen(bm, q)[1:] == (False, True), f"not noticed as foreign, or no warning: {q}"
assert not [q for q in harmless if screen(bm, q)[1:] != (True, False)], [q for q in harmless if screen(bm, q)[1:] != (True, False)]
for q in ["Can I look at the eclpise", "Can I watch the eclpise with binoculars"]:  # warns although misspelled
    assert screen(bm, q)[2], q
for q in ["whats a nebuela", "galexy?", "hw far is andromida"]:  # typos are still English, and get corrected
    assert screen(bm, q)[1] and screen(bm, q)[0] != q, q
# meaning check: new wordings that no keyword catches
for q in KNOWN_MISSES | {"I stacked three camera filters, is that dark enough to peek at the crescent phase before it's fully covered?",
                         "my uncle says a floppy disk film works for watching it get covered up by the moon"}:
    assert not sun_warning(q) and screen(bm, q)[2], q
assert screen(bm, "can I watch the diamond ring through binoculars")[2]  # eclipse jargon
for q in ["What is a pulsar?", "Which eyepiece should I buy for Saturn?", "How do I find the Andromeda galaxy?"]:
    assert not screen(bm, q)[2], q
print("ok")
