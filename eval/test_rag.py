"""python eval/test_rag.py : does lookup find the right article for plain questions? (no model needed)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ask import lookup
from rag import Hybrid

# question, article(s) that answer it, a rough draft of the kind the model writes (right idea, sloppy details)
CASES = [
    ("Which planet spins on its side?", {"Uranus"}, "Uranus spins on its side with a tilt of 98 degrees."),
    ("how old is everything?", {"Age of the universe", "Universe", "Big Bang"}, "The universe is about 13.8 billion years old, measured from the expansion and the cosmic microwave background."),
    ("what is a dob?", {"Dobsonian telescope"}, "A Dobsonian telescope is a Newtonian reflector on a simple altazimuth mount."),
    ("biggest planet", {"Jupiter"}, "Jupiter is the biggest planet, a gas giant."),
    ("whats the closest star", {"Proxima Centauri", "Alpha Centauri"}, "The closest star to the Sun is Proxima Centauri, 4.2 light-years away."),
    ("first person in space", {"Yuri Gagarin", "Vostok 1"}, "Yuri Gagarin was the first human in space, in 1961 on Vostok 1."),
    ("when did humans land on the moon", {"Apollo 11", "Apollo program"}, "Humans first landed on the Moon in July 1969 with Apollo 11."),
    ("how far is a light year", {"Light-year"}, "A light-year is the distance light travels in one year, about 9.46 trillion km."),
    ("what is a parsec", {"Parsec"}, "A parsec is about 3.26 light-years."),
    ("why do we have summer and winter", {"Season", "Axial tilt"}, "Seasons happen because Earth's axis is tilted 23.5 degrees."),
    ("why do astronauts float", {"Weightlessness"}, "Astronauts float because they are in free fall, which is called weightlessness."),
    ("why does the moon change shape", {"Lunar phase"}, "The lunar phase changes as we see different parts of the sunlit side."),
    ("who found uranus", {"Uranus", "William Herschel"}, "William Herschel discovered Uranus in 1781."),
    ("how does a barlow work", {"Barlow lens"}, "A Barlow lens increases the effective focal length and magnification."),
    ("what is an exit pupil", {"Exit pupil"}, "The exit pupil is the width of the light beam leaving the eyepiece."),
    ("where do shooting stars in august come from", {"Perseids"}, "The August meteors are the Perseids, from comet Swift-Tuttle."),
    ("brightest star at night", {"Sirius"}, "Sirius is the brightest star in the night sky."),
    ("why do stars twinkle", {"Twinkling", "Astronomical seeing"}, "Stars twinkle because of turbulence in the atmosphere, called scintillation or astronomical seeing."),
    ("the dark patches on the sun", {"Sunspot"}, "Sunspots are cooler, darker areas on the Sun."),
    ("which rover flew a helicopter", {"Ingenuity (helicopter)", "Perseverance (rover)"}, "The Perseverance rover carried the Ingenuity helicopter on Mars."),
]

bm = Hybrid()


def misses(with_draft):
    return [q for q, want, draft in CASES if not want & {d["title"] for d in lookup(bm, q, draft if with_draft else "")}]


plain, drafted = misses(False), misses(True)
print(f"right article found: {len(CASES) - len(plain)}/{len(CASES)} from the question alone, "
      f"{len(CASES) - len(drafted)}/{len(CASES)} with a draft")
print("missed with a draft:", drafted or "none")
assert not lookup(bm, "चंद्रमा पृथ्वी की परिक्रमा कितने दिनों में करता है?", "लगभग 29.5 दिनों में")  # no a-z words: ask.py must say "No notes found"
for typed, want in [("will our galexy and ondromida collide", "will our galaxy and andromeda collide"), ("jupitor and satrun", "jupiter and saturn"),
                    ("Tell me about Zorvath-7c", None), ("my grandma has a scratch on her welding mask", None), ("bigest planet", None)]:
    assert bm.fix_spelling(typed) == (want or typed), (typed, bm.fix_spelling(typed))
assert len(drafted) <= 3, "lookup got worse"
