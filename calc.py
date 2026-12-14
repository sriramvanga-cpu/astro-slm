"""Telescope and distance sums done by code: one line of plain text, or None unless every number is clearly labelled."""
import re

N = r"(\d+(?:\.\d+)?)"
SCOPE = r"(?:telescope|scope|refractor|reflector|newtonian|dob\w*|f/)"


def max_useful_magnification(aperture_mm):
    """Highest magnification worth using on a telescope of this aperture."""
    return min(2 * aperture_mm, 300)  # 2x per mm is the optical limit; above ~300x the air blurs the view on most nights


def one(q, *patterns):
    """The value the patterns find in the question; None if there is none, or if there are several different ones."""
    found = {float(x) for p in patterns for x in re.findall(p, q)}
    return found.pop() if len(found) == 1 else None


def fmt(x):
    return f"{x:,.0f}" if x >= 100 else f"{x:.3g}"


def optics(q):
    if "barlow" in q or "reducer" in q:  # these change the focal length
        return None
    eyepiece = one(q, N + r" ?-?mm (?:\w+ )?eyepiece", r"eyepiece (?:of|is) " + N + " ?mm")
    focal = one(q, N + r" ?-?mm (?:of )?focal length", r"focal length (?:is|of|=) ?" + N)
    aperture = one(q, N + r" ?-?mm (?:of )?aperture", r"aperture (?:is|of|=) ?" + N + " ?mm")
    ratio = one(q, r"\bf/ ?" + N)
    power = one(q, N + r" ?x\b", r"magnification of " + N)
    field = one(q, N + r"(?: ?°|[ -]deg)")
    assumed = ""
    inches = one(q, N + r"(?: ?\"|[ -]?inch(?:es)?)[ -]" + SCOPE)
    size = one(q, N + r" ?-?mm " + SCOPE)
    if inches and not aperture:
        aperture = inches * 25.4
    elif size and size <= 360 and not aperture:
        aperture, assumed = size, f" (taking {size:g} mm as the aperture)"
    elif size and size >= 500 and not focal:
        focal, assumed = size, f" (taking {size:g} mm as the focal length)"
    if {float(x) for x in re.findall(N + r" ?-?mm\b", q)} - {eyepiece, focal, aperture}:  # e.g. "25mm and 10mm eyepieces"
        return None
    if aperture and ratio and not focal:
        focal = aperture * ratio
    if focal and aperture and not ratio:
        ratio = focal / aperture
    if focal and eyepiece and not power:
        power = focal / eyepiece

    if "exit pupil" in q:
        if aperture and power:
            return f"Exit pupil = aperture / magnification = {fmt(aperture)} mm / {fmt(power)} = {fmt(aperture / power)} mm{assumed}."
        if eyepiece and ratio:
            return f"Exit pupil = eyepiece focal length / focal ratio = {fmt(eyepiece)} mm / {fmt(ratio)} = {fmt(eyepiece / ratio)} mm."
    elif re.search(r"true field|field of view|actual field", q):
        if field and power:
            return f"True field of view = apparent field / magnification = {fmt(field)} / {fmt(power)} = {fmt(field / power)} degrees{assumed}."
    elif re.search(r"focal ratio|f.?ratio|f.?number", q):
        if focal and aperture:
            return f"Focal ratio = focal length / aperture = {fmt(focal)} / {fmt(aperture)} = f/{fmt(ratio)}."
    elif re.search(r"\b(?:highest|max\w*|most)\b.*(?:magnif|power)", q):
        if aperture:
            return (f"Highest useful magnification for {fmt(aperture)} mm of aperture: about {fmt(max_useful_magnification(aperture))}x"
                    f"{assumed}. The rule is 2x per mm, up to about 300x because the air blurs the view beyond that on most nights.")
    elif re.search(r"(?:what|which|need).*eyepiece", q) and focal and power and not eyepiece:
        return f"Eyepiece needed = focal length / magnification = {fmt(focal)} mm / {fmt(power)} = {fmt(focal / power)} mm{assumed}."
    elif re.search(r"magnif|power", q) and focal and eyepiece:
        return f"Magnification = focal length / eyepiece = {fmt(focal)} mm / {fmt(eyepiece)} mm = {fmt(power)}x{assumed}."


def distance(q):
    parallax = one(q, r"parallax (?:angle )?(?:is|of) " + N + r" ?(?:arc ?sec|\"|″)")
    if parallax:
        return f"Distance = 1 / parallax = 1 / {parallax:g} = {fmt(1 / parallax)} parsecs = {fmt(3.2616 / parallax)} light-years."
    mags = re.findall(r"magnitude (-?\d+(?:\.\d+)?)", q)
    if len(mags) == 2 and re.search(r"how (?:many|much)", q) and re.search(r"bright|faint|dim", q):
        a, b = sorted(map(float, mags))
        return f"Brightness ratio = 2.512^({b:g} - {a:g}) = {fmt(100 ** ((b - a) / 5))}: magnitude {a:g} is that many times brighter than {b:g}."
    if re.search(r"how long", q) and re.search(r"\b(?:light|radio|signal|message)\b", q):
        far = re.findall(N + r" (million |billion )?(km|kilomet\w+|miles?|au)\b", q)
        if len(far) == 1:
            n, big, unit = far[0]
            km = float(n) * {"": 1, "million ": 1e6, "billion ": 1e9}[big] * {"k": 1, "m": 1.609344, "a": 149_597_870.7}[unit[0]]
            s = km / 299_792.458
            took = f"{s:.3g} seconds" if s < 120 else f"{s / 60:.3g} minutes" if s < 7200 else f"{s / 3600:.3g} hours"
            return f"Light and radio travel 299,792 km each second, so {fmt(float(n))} {big}{unit} takes {took} one way."


def calc(question):
    q = re.sub(r"(?<=\d),(?=\d{3})", "", question.lower().replace("degree", "deg"))
    return distance(q) or optics(q)


if __name__ == "__main__":
    for q, want in [
        ("My telescope has a 1200 mm focal length and I use a 25 mm eyepiece. What magnification is that?", "= 48x"),
        ("A telescope has 150 mm aperture and 750 mm focal length. What is its focal ratio?", "= f/5."),
        ("My 10 mm eyepiece has a 68 degree apparent field. On a 1000 mm telescope, what is the true field of view?", "= 0.68 degrees"),
        ("What exit pupil do I get with a 200 mm f/6 Dobsonian and a 30 mm eyepiece?", "= 5 mm"),
        ("What exit pupil do I get with an 80 mm telescope at 40x?", "= 2 mm"),
        ("My telescope's focal length is 900 mm. What eyepiece focal length gives me 150x magnification?", "= 6 mm"),
        ("If a star has a parallax of 0.1 arcseconds, how far away is it?", "32.6 light-years"),
        ("How many times brighter is a magnitude 1 star than a magnitude 6 star?", "= 100:"),
        ("how much brighter is magnitude -1.5 than magnitude 1", "= 10:"),
        ("If Mars is 56 million km away, how long does a radio signal take to reach it?", "3.11 minutes"),
        ("how long does light take to go 1 AU", "8.32 minutes"),
        ("Roughly what is the highest useful magnification for a 100 mm telescope?", "about 200x"),
        ("max magnification for a 16 inch dob", "about 300x"),
        ("what power do i get from a 10mm eyepiece in my 8 inch f/6 dob", "= 122x"),
        ("magnification of a 25mm plossl eyepiece with 1,200mm focal length", "= 48x"),
        ("what magnification is a 10mm eyepiece with a 2x barlow in a 1000mm focal length scope?", None),  # barlow
        ("what magnification do a 10mm eyepiece and a 25mm eyepiece give at 1000mm focal length?", None),  # two answers
        ("My 1200mm focal length scope came with 25mm and 10mm eyepieces. What magnification does each one give?", None),
        ("what magnification is a 10mm eyepiece with my 50mm finder and 1000mm focal length", None),
        ("what magnification do I need to see saturn's rings", None),
        ("How long does sunlight take to reach Earth?", None),
        ("Why is Mars red?", None),
    ]:
        got = calc(q)
        assert (want in got) if want and got else got == want, (q, got)
    print("ok")
