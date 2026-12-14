"""NASA Planetary Fact Sheet (public domain, NSSDC/GSFC) -> templated Q&A in data/sft/factsheet_qa.jsonl."""
import html, json, re, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = "https://nssdc.gsfc.nasa.gov/planetary/factsheet/"
# row label -> (question template, answer template)
T = {
    "Diameter (km)": ("How big is {b}?", "{B} has a diameter of about {v} km."),
    "Gravity (m/s2)": ("What is the surface gravity on {b}?", "Gravity at the surface of {B} is about {v} m/s² (Earth's is 9.8 m/s²)."),
    "Length of Day (hours)": ("How long is a day on {b}?", "A day on {B} (sunrise to sunrise) lasts about {v} hours."),
    "Orbital Period (days)": ("How long does {b} take to orbit {c}?", "{B} takes about {v} Earth days to complete one orbit."),
    "Distance from Sun (106 km)": ("How far is {b} from {c}?", "{B} is on average about {v} million km from {c}."),
    "Mean Temperature (C)": ("What is the average temperature on {b}?", "The mean temperature on {B} is about {v} °C."),
    "Number of Moons": ("How many moons does {b} have?", "According to NASA's fact sheet, {B} has {v} known moons (new small moons are still being found for the giant planets)."),
    "Ring System?": ("Does {b} have rings?", "{yn}"),
    "Escape Velocity (km/s)": ("What is the escape velocity of {b}?", "The escape velocity of {B} is about {v} km/s."),
}


def rows():
    page = urllib.request.urlopen(URL, timeout=30).read().decode("latin-1")
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)]
        if cells:
            yield cells


def main():
    table = list(rows())
    bodies = [b.title() for b in table[0][1:]]
    out = []
    for cells in table[1:]:
        if cells[0] not in T:
            continue
        qt, at = T[cells[0]]
        for b, v in zip(bodies, cells[1:]):
            v = v.rstrip("*")
            if b == "Earth" and cells[0] in ("Length of Day (hours)", "Mean Temperature (C)", "Gravity (m/s2)"):
                continue
            if v.lower().startswith("unknown") or (b == "Moon" and cells[0] == "Number of Moons"):
                continue
            c = "Earth" if b == "Moon" else "the Sun"
            name = "the Moon" if b == "Moon" else b
            yn = f"Yes, {name} has a ring system." if v == "Yes" else f"No, {name} has no ring system."
            out.append({"q": qt.format(b=name, c=c), "a": at.format(B=name[0].upper() + name[1:], v=v, c=c, yn=yn),
                        "source": "NASA Planetary Fact Sheet", "url": URL, "license": "Public domain (US Government work)"})
    with open(ROOT / "data/sft/factsheet_qa.jsonl", "w") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
    assert any(x["q"] == "How long is a day on Mars?" for x in out)
    print(len(out), "pairs")


if __name__ == "__main__":
    main()
