"""Tonight's sky, computed offline with PyEphem: the facts the model narrates (it never guesses positions)."""
import math
from datetime import datetime, timedelta, timezone
import ephem

BODIES = {"Moon": ephem.Moon, "Mercury": ephem.Mercury, "Venus": ephem.Venus, "Mars": ephem.Mars,
          "Jupiter": ephem.Jupiter, "Saturn": ephem.Saturn}
STARS = ["Sirius", "Canopus", "Arcturus", "Vega", "Capella", "Rigel", "Procyon", "Betelgeuse", "Altair",
         "Aldebaran", "Antares", "Spica", "Pollux", "Deneb", "Regulus", "Fomalhaut", "Polaris"]
COMPASS = "N NE E SE S SW W NW".split()


def worth_showing(alt_deg: float, mag: float, sun_alt_deg: float) -> bool:
    """Should an object at this altitude and magnitude be listed for a naked-eye observer right now?"""
    if alt_deg < 10:  # below rooftops/haze
        return False
    if sun_alt_deg > -6:  # daylight/civil twilight: only the Moon, and Venus/Jupiter once the Sun is down
        return mag < -9 or (sun_alt_deg < 0 and mag < -1.5)
    # twilight: only bright objects; dark sky: suburban naked-eye stars (~mag 2.5, our list is all brighter)
    return mag < (0.5 if sun_alt_deg > -12 else 2.5)


def observer(lat, lon, when):
    o = ephem.Observer()
    o.lat, o.lon, o.date = str(lat), str(lon), when
    o.pressure = 0  # skip refraction; a degree of error doesn't matter for "is it up?"
    return o


def tonight(lat: float, lon: float, when: datetime | None = None, tz: float | None = None) -> str:
    """Plain-text sky report for the given place and UTC time (default: now). tz = hours from UTC (default: from longitude)."""
    tz = round(lon / 15) if tz is None else tz  # shortcut: solar-time zone, ignores political zones and DST; pass tz from the device clock
    when = when or datetime.now(timezone.utc)
    o = observer(lat, lon, when)
    sun = ephem.Sun(o)
    sun_alt = math.degrees(sun.alt)
    sky = ("daylight, Sun above the horizon" if sun_alt > 0 else "civil twilight, too bright for stars" if sun_alt > -6
           else "nautical twilight, only bright objects" if sun_alt > -12 else "astronomical twilight, nearly dark" if sun_alt > -18
           else "dark")
    lines = [f"Location {lat:.2f}, {lon:.2f}; local time {when + timedelta(hours=tz):%Y-%m-%d %H:%M} (UTC{tz:+g}); "
             f"Sun altitude {sun_alt:.0f} deg ({sky})"]
    try:
        now_local = (when + timedelta(hours=tz)).date()
        local = lambda d: (lambda t: t.strftime("%H:%M") + (" tomorrow" if t.date() > now_local else ""))(d.datetime() + timedelta(hours=tz))
        lines.append(f"Next sunset {local(o.next_setting(ephem.Sun()))}, next sunrise {local(o.next_rising(ephem.Sun()))} (local time)")
    except ephem.AlwaysUpError:
        lines.append("Midnight sun: the Sun does not set today")
    except ephem.NeverUpError:
        lines.append("Polar night: the Sun does not rise today")
    moon = ephem.Moon(o)
    waxing = ephem.next_full_moon(when) < ephem.next_new_moon(when)
    lines.append(f"Moon: {moon.phase:.0f}% illuminated, {'waxing' if waxing else 'waning'}, in {ephem.constellation(moon)[1]}")
    for name, cls in BODIES.items():
        b = cls(o)
        alt, az = math.degrees(b.alt), math.degrees(b.az)
        if worth_showing(alt, b.mag, sun_alt):
            lines.append(f"VISIBLE {name}: magnitude {b.mag:.1f}, {alt:.0f} deg up in the {COMPASS[round(az / 45) % 8]}, in {ephem.constellation(b)[1]}")
    if not any(l.startswith("VISIBLE") and not l.startswith("VISIBLE Moon") for l in lines):
        lines.append("VISIBLE planets: none right now (all are below the horizon, too low, or lost in twilight)")  # silence made the model invent planets
    up = []
    for s in STARS:
        st = ephem.star(s)
        st.compute(o)
        if worth_showing(math.degrees(st.alt), st.mag, sun_alt):
            up.append(f"{s} ({COMPASS[round(math.degrees(st.az) / 45) % 8]})")
    if up:
        lines.append("Bright stars up: " + ", ".join(up))
    return "\n".join(lines)


if __name__ == "__main__":
    # London, 2026-12-10 21:00 UTC: dark; Saturn sits about 35 deg up in the SW (checked with ephem).
    r = tonight(51.5, -0.13, datetime(2026, 12, 10, 21, 0, tzinfo=timezone.utc))
    print(r)
    assert "(dark)" in r and "VISIBLE Saturn" in r, r
