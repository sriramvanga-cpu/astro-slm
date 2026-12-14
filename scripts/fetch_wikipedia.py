"""Fetch plain-text astronomy articles from English Wikipedia (CC BY-SA 4.0).

Titles = Vital Articles L5 Astronomy + L4 Astronomy section + a hand-picked list of
missions, astronomers and amateur-observing topics. Output: data/corpus/wikipedia.jsonl
"""
import json, re, time, urllib.parse, urllib.request
from pathlib import Path

API = "https://en.wikipedia.org/w/api.php"
UA = {"User-Agent": "wikipedia-text-fetch/0.1 (educational, non-commercial)"}
OUT = Path(__file__).resolve().parent.parent / "data/corpus/wikipedia.jsonl"
SKIP = {"see also", "references", "external links", "further reading", "notes", "bibliography",
        "sources", "citations", "footnotes", "gallery", "explanatory notes", "notes and references"}

EXTRA = """Amateur astronomy|Astrophotography|Telescope|Refracting telescope|Reflecting telescope|Catadioptric system
|Schmidt–Cassegrain telescope|Maksutov telescope|Dobsonian telescope|Newtonian telescope|Equatorial mount|Altazimuth mount
|Telescope mount|Eyepiece|Barlow lens|Focal length|F-number|Magnification|Exit pupil|Binoculars|Finderscope|Solar filter
|Bortle scale|Light pollution|Dark-sky preserve|Astronomical seeing|Limiting magnitude|Averted vision|Adaptation (eye)
|Star hopping|Planisphere|Star chart|Messier object|Caldwell catalogue|New General Catalogue|Deep-sky object|Lucky imaging
|Dark-frame subtraction|Flat-field correction|Autoguider|Polar alignment|Charge-coupled device|Active-pixel sensor
|Digital single-lens reflex camera|Long-exposure photography|Star trail|Astronomical filter|Nebula filter|Solar telescope
|Meteor shower|Perseids|Geminids|Leonids|Quadrantids|Lyrids|Orionids|Eta Aquariids|Aurora|Satellite flare|Zodiacal light
|Gegenschein|Noctilucent cloud|Conjunction (astronomy)|Opposition (astronomy)|Elongation (astronomy)|Apparent retrograde motion
|Lunar phase|Lunar eclipse|Solar eclipse|Supermoon|Blue moon|Equinox|Solstice|Twilight|Sidereal time|Ecliptic|Zodiac
|Horizontal coordinate system|Apparent magnitude|Absolute magnitude|Asterism (astronomy)|Big Dipper|Summer Triangle
|Winter Hexagon|Orion's Belt|Moon illusion|Far side of the Moon|Tidal locking|Earthshine|Analemma|Daylight saving time
|Apollo program|Apollo 11|Apollo 13|Apollo 8|Voyager program|Voyager 1|Voyager 2|Pioneer 10|Pioneer 11
|Hubble Space Telescope|James Webb Space Telescope|Chandra X-ray Observatory|Spitzer Space Telescope|Kepler space telescope
|Transiting Exoplanet Survey Satellite|Gaia (spacecraft)|Cassini–Huygens|Galileo (spacecraft)|Juno (spacecraft)|New Horizons
|Rosetta (spacecraft)|Philae (spacecraft)|Sojourner (rover)|Spirit (rover)|Opportunity (rover)|Curiosity (rover)
|Perseverance (rover)|Ingenuity (helicopter)|Mars Reconnaissance Orbiter|Parker Solar Probe|Solar Orbiter
|Solar and Heliospheric Observatory|International Space Station|Artemis program|Artemis I|Artemis II|Chang'e 4|Chang'e 5
|Chang'e 6|Chandrayaan-3|Chandrayaan-2|Mars Orbiter Mission|Hayabusa2|OSIRIS-REx|Double Asteroid Redirection Test
|Lucy (spacecraft)|Psyche (spacecraft)|Europa Clipper|Jupiter Icy Moons Explorer|BepiColombo|Dawn (spacecraft)|MESSENGER
|Magellan (spacecraft)|Venera|Mariner program|Viking program|Sputnik 1|Vostok 1|Yuri Gagarin|Neil Armstrong
|Event Horizon Telescope|LIGO|Vera C. Rubin Observatory|Very Large Telescope|Extremely Large Telescope|Arecibo Telescope
|Atacama Large Millimeter Array|Square Kilometre Array|Five-hundred-meter Aperture Spherical Telescope|Hipparcos
|Planck (spacecraft)|Wilkinson Microwave Anisotropy Probe|Cosmic Background Explorer|Euclid (spacecraft)
|Nancy Grace Roman Space Telescope|Tianwen-1|Zhurong (rover)|Luna 9|Lunokhod 1|Skylab|Mir|Tiangong space station
|Nicolaus Copernicus|Galileo Galilei|Johannes Kepler|Isaac Newton|Tycho Brahe|Edwin Hubble|Henrietta Swan Leavitt
|William Herschel|Caroline Herschel|Annie Jump Cannon|Cecilia Payne-Gaposchkin|Carl Sagan|Stephen Hawking
|Subrahmanyan Chandrasekhar|Vera Rubin|Jocelyn Bell Burnell|Edmond Halley|Charles Messier|Ptolemy|Hipparchus
|Aristarchus of Samos|Eratosthenes|Christiaan Huygens|Giovanni Domenico Cassini|Clyde Tombaugh|Urbain Le Verrier
|Georges Lemaître|Fritz Zwicky|Astrology and astronomy|Pluto|IAU definition of planet
|Light-year|Parsec|Season|Weightlessness"""


def api(**params):
    url = API + "?" + urllib.parse.urlencode(params | {"format": "json", "formatversion": 2})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except Exception:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed: {url}")


def links(page, start=None, stop=None):
    text = api(action="parse", page=page, prop="wikitext", redirects=1)["parse"]["wikitext"]
    if start:
        text = text.split(start, 1)[1].split(stop, 1)[0]
    return [l.strip() for l in re.findall(r"\[\[([^\]|#]+)", text) if ":" not in l]


def sections(text):
    """Split explaintext (exsectionformat=wiki) into [(heading, body)], dropping reference-type sections."""
    out, head, skip_level = [], "Introduction", None
    for part in re.split(r"^(={2,6}\s*.+?\s*={2,6})\s*$", text, flags=re.M):
        m = re.match(r"^(={2,6})\s*(.+?)\s*={2,6}$", part)
        if m:
            level, head = len(m.group(1)), m.group(2)
            if skip_level and level > skip_level:
                continue  # subsection of a skipped section
            skip_level = level if head.lower() in SKIP else None
            continue
        body = re.sub(r"\n{3,}", "\n\n", part).strip()
        if body and not skip_level:
            out.append({"heading": head, "text": body})
    return out


def main():
    titles = links("Wikipedia:Vital_articles/Level_5/Physical_sciences/Astronomy")
    titles += links("Wikipedia:Vital_articles/Level_4/Physical_sciences", "==Astronomy", "==Chemistry")
    titles += [t.strip() for t in EXTRA.split("|")]
    titles = list(dict.fromkeys(titles))
    rows = [json.loads(l) for l in OUT.open()] if OUT.exists() else []
    done = {r["requested"] for r in rows}
    print(f"{len(titles)} titles, {len(done)} already fetched", flush=True)
    seen_pages = {r["pageid"] for r in rows if "pageid" in r}
    failed = []
    with OUT.open("a") as f:
        for i, t in enumerate(titles):
            if t in done:
                continue
            try:
                q = api(action="query", prop="extracts|info", explaintext=1, exsectionformat="wiki",
                        redirects=1, titles=t)["query"]
            except RuntimeError as e:  # transient failure: skip now, a rerun retries it
                print(e, flush=True)
                failed.append(t)
                continue
            page = q["pages"][0]
            if page.get("missing") or not page.get("extract") or page["pageid"] in seen_pages:
                f.write(json.dumps({"requested": t, "missing": True}) + "\n")
                continue
            seen_pages.add(page["pageid"])
            f.write(json.dumps({
                "requested": t, "title": page["title"], "pageid": page["pageid"], "revid": page.get("lastrevid"),
                "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(page["title"].replace(" ", "_")),
                "license": "CC BY-SA 4.0", "sections": sections(page["extract"]),
            }, ensure_ascii=False) + "\n")
            if i % 50 == 0:
                print(f"{i}/{len(titles)} {page['title']}", flush=True)
            time.sleep(0.1)  # be polite: serial requests with a small gap
    if failed:
        raise SystemExit(f"{len(failed)} articles NOT fetched, rerun to retry: {', '.join(failed)}")


if __name__ == "__main__":
    main()
