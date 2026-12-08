"""Turns a written description into a map plan (settings + an exact list of locations).

Two routes: Claude (needs an Anthropic API key in Settings) or the built-in reader, which understands counts and
simple wording. Either way the counts you wrote are checked against the plan and any gap is reported."""
import json
import re
import urllib.request
import urllib.error
import numpy as np
from .locations import TYPES

NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
       "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
       "sixteen": 16, "twenty": 20, "single": 1, "couple": 2}
WORDS = [  # checked in order; first match wins
    ("military_fob", r"(?:military\s+)?(?:fobs?|forward\s+operating\s+bases?|outposts?|checkpoints?)"),
    ("military_base", r"(?:military|army|naval)\s+(?:bases?|compounds?|installations?)|barracks"),
    ("airfield", r"air\s?fields?|air\s?strips?|airports?|runways?"),
    ("port", r"ports?|harbou?rs?|docks|shipyards?"),
    ("industrial", r"industrial\s+(?:areas?|zones?|sites?|parks?|districts?)|factor(?:y|ies)|quarr(?:y|ies)|power\s+plants?|refiner(?:y|ies)"),
    ("castle", r"castles?|fort(?:s|ress|resses)?|ruins"),
    ("camp", r"camps?|campsites?|hunting\s+camps?"),
    ("city", r"cit(?:y|ies)"),
    ("town", r"towns?"),
    ("village", r"villages?|hamlets?|settlements?"),
]
SIZE_WORDS = {"small": "S", "tiny": "S", "little": "S", "medium": "M", "mid": "M", "large": "L", "big": "L",
              "huge": "L", "major": "L", "main": "L", "capital": "L"}
A, B, C = (["Bel", "Kra", "Nov", "Star", "Zel", "Dob", "Vys", "Gor", "Mal", "Pol", "Tul", "Sev", "Ber", "Kam", "Lop",
            "Ol", "Rog", "Sol", "Tish", "Ust", "Vol", "Cher", "Dol", "Grish", "Kab", "Msta", "Nad", "Prig", "Elek"],
           ["o", "a", "e", "i", "ino", "ovo", "ny", "aya", "en", "ar", "ich", "ets"],
           ["gorsk", "vka", "sk", "pol", "grad", "no", "ye", "vo", "ka", "zino", "lesy", "", "", "var", "most"])


def make_name(rng, kind):
    if kind == "military_fob":
        return "FOB " + rng.choice(["Anvil", "Bastion", "Cobalt", "Dagger", "Ember", "Falcon", "Granite", "Havoc", "Iron",
                                    "Jackal", "Kilo", "Lancer", "Mako", "Nomad", "Onyx", "Pike", "Raven", "Sabre", "Talon", "Viper"])
    base = rng.choice(A) + rng.choice(B) + rng.choice(C)
    suffix = {"airfield": " Airfield", "port": " Docks", "industrial": " Works", "castle": " Keep",
              "camp": " Camp", "military_base": " Base"}.get(kind, "")
    return base + suffix


def expected_counts(prompt):
    """Counts stated in the text, e.g. '10 cities, 4 military fobs and one airfield' -> {city:10, military_fob:4, airfield:1}."""
    text = prompt.lower()
    used = np.zeros(len(text), dtype=bool)
    out, sizes = {}, {}
    num = r"(\d{1,3}|" + "|".join(NUM) + r")"
    size = r"(?:\s+(" + "|".join(SIZE_WORDS) + r"))?"
    for kind, pat in WORDS:
        for m in re.finditer(rf"\b{num}{size}\s+(?:[a-z\-]+\s+){{0,2}}?({pat})\b", text):
            if used[m.start(3):m.end(3)].any():
                continue
            used[m.start():m.end()] = True
            c = int(m.group(1)) if m.group(1).isdigit() else NUM[m.group(1)]
            out[kind] = out.get(kind, 0) + c
            sizes.setdefault(kind, []).extend([SIZE_WORDS.get(m.group(2) or "", "M")] * c)
    return out, sizes


def read_settings_from_text(prompt):
    t = prompt.lower()
    terrain = {}
    if re.search(r"\bislands?\b|archipelago", t):
        terrain["style"] = "island"
    elif re.search(r"\bcoast|peninsula|shore|seaside|bay\b", t):
        terrain["style"] = "coastal"
    elif re.search(r"\binland|landlocked|no (?:sea|ocean|water)\b", t):
        terrain["style"] = "inland"
    if re.search(r"mountain|alpine|rugged|cliffs|peaks", t):
        terrain.update(ruggedness=8, max_height_m=520)
    elif re.search(r"\bhills?\b|hilly|rolling", t):
        terrain.update(ruggedness=5, max_height_m=280)
    elif re.search(r"\bflat\b|plains|farmland|steppe|marsh", t):
        terrain.update(ruggedness=2, max_height_m=120)
    if re.search(r"dense(?:ly)? forest|heavily forested|thick forest|jungle|taiga", t):
        terrain["forest_percent"] = 70
    elif re.search(r"sparse|open country|few trees|barren|desert|tundra", t):
        terrain["forest_percent"] = 15
    size = None
    m = re.search(r"(\d{1,2})(?:\.\d)?\s*(?:x|by)\s*\d{1,2}\s*k", t) or re.search(r"(\d{1,2})\s*km", t)
    if m:
        size = 15360 if int(m.group(1)) >= 13 else 10240 if int(m.group(1)) >= 8 else 5120
    return terrain, size


HINT_WORDS = [
    ("northeast", r"north[\s-]?east"), ("northwest", r"north[\s-]?west"), ("southeast", r"south[\s-]?east"), ("southwest", r"south[\s-]?west"),
    ("north", r"north(?:ern)?(?![\s-]?(?:east|west))"), ("south", r"south(?:ern)?(?![\s-]?(?:east|west))"),
    ("east", r"(?<!north)(?<!south)(?<!north[\s-])(?<!south[\s-])east(?:ern)?"), ("west", r"(?<!north)(?<!south)(?<!north[\s-])(?<!south[\s-])west(?:ern)?"),
    ("center", r"middle|cent(?:er|re|ral)|heart of"), ("coast", r"coast(?:al)?|shore|beach|seaside|by the sea|waterfront"),
    ("inland", r"inland|interior"), ("mountain", r"mountains?|peak|highlands?"), ("hill", r"hill(?:top|s)?|ridge"),
    ("valley", r"valley|lowlands?|plains?"),
]


def read_hints(prompt):
    """Where each kind of location was asked for, from plain wording like 'an airfield toward the middle, a bit south'.
    Returns {kind: [hint for the 1st one, hint for the 2nd, ...]} and {kind: hint for all of that kind}."""
    text = prompt.lower()
    per, general = {}, {}
    parts = re.split(r"[.;\n]|,(?=\s*(?:and\s+)?(?:\d|" + "|".join(NUM) + r")\b)|\band\s+(?=(?:\d|" + "|".join(NUM) + r")\b)", text)
    for seg in parts:
        kind = None
        for k, pat in WORDS:
            if re.search(rf"\b(?:{pat})\b", seg):
                kind = k
                break
        if not kind:
            continue
        after = seg[re.search(rf"\b(?:{WORDS[[w[0] for w in WORDS].index(kind)][1]})\b", seg).end():]
        found = [name for name, pat in HINT_WORDS if re.search(rf"\b(?:{pat})\b", after)]
        hint = " ".join(found)
        c, _ = expected_counts(seg)
        if c.get(kind):
            per.setdefault(kind, []).extend([hint] * c[kind])
        elif hint:
            general[kind] = hint
    return per, general


def plan_offline(prompt, seed=1):
    counts, sizes = expected_counts(prompt)
    rng = np.random.default_rng(seed)
    per, general = read_hints(prompt)
    locs = []
    for kind, _ in WORDS:
        for i in range(counts.get(kind, 0)):
            hl = per.get(kind, [])
            hint = (hl[i] if i < len(hl) else "") or general.get(kind, "")
            locs.append(dict(type=kind, name=make_name(rng, kind), size=sizes[kind][i], hint=hint, notes=""))
    terrain, size = read_settings_from_text(prompt)
    return dict(terrain=terrain, size_m=size, locations=locs, summary="")


SYSTEM = """You plan fictional maps for the game DayZ. Read the user's description and reply with ONE JSON object and nothing else.

Schema:
{
 "name": short map name (letters and spaces),
 "summary": one or two sentences describing the world,
 "size_m": 5120, 10240 or 15360,
 "terrain": {"style": "island"|"coastal"|"inland", "land_percent": 20-100, "max_height_m": 60-900,
             "ruggedness": 0-10, "forest_percent": 0-85},
 "locations": [ {"type": one of TYPES, "name": invented place name, "size": "S"|"M"|"L",
                 "hint": zero or more of: north south east west northeast northwest southeast southwest center coast inland mountain hill valley,
                 "notes": what this place is like, in the user's own terms, for the people who will detail it later} ]
}
TYPES: city, town, village, airfield, military_fob, military_base, port, industrial, castle, camp, poi

Rules:
- The location list is a contract. If the user gives a number for a kind of place, output exactly that many of that type. Never add places the user did not ask for and never merge or drop any.
- If the user names a place or describes one, keep their name and put their description in notes.
- Use "poi" for anything that fits no other type and say what it is in notes.
- Choose size_m 10240 when there are more than about 8 locations or any large city; otherwise 5120, unless the user states a size.
- Pick terrain values that match the description. If the user says nothing, use island, 55, 320, 5, 45."""


def plan_with_claude(prompt, api_key, model="claude-sonnet-5-5", timeout=120):
    body = json.dumps({"model": model, "max_tokens": 6000, "system": SYSTEM,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, method="POST",
                                 headers={"content-type": "application/json", "x-api-key": api_key,
                                          "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:400]
        raise RuntimeError(f"Claude returned an error ({e.code}): {detail}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach Claude: {e.reason}")
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise RuntimeError("Claude's reply did not contain a plan. Try again or simplify the description.")
    return json.loads(m.group(0))


def make_plan(prompt, settings, base_spec):
    """Returns (spec, notes). notes is a list of plain sentences about how the plan was made and any count gaps."""
    notes = []
    plan = None
    key = (settings.get("api_key") or "").strip()
    if key:
        try:
            plan = plan_with_claude(prompt, key, settings.get("model") or "claude-sonnet-5-5")
            notes.append("Planned by Claude.")
        except Exception as e:  # fall back, but say so
            notes.append(f"Claude planning failed ({e}). Used the built-in reader instead.")
    if plan is None:
        plan = plan_offline(prompt, int(base_spec.get("seed", 1)))
        if not key:
            notes.append("Planned by the built-in reader (counts and simple wording only). Add an Anthropic API key in Settings for full prompt understanding.")
    spec = json.loads(json.dumps(base_spec))
    if plan.get("name"):
        spec["name"] = str(plan["name"])[:40]
    if plan.get("summary"):
        spec["summary"] = str(plan["summary"])[:600]
    if plan.get("size_m") in (5120, 10240, 15360):
        spec["size_m"] = plan["size_m"]
    spec["grid"] = 2048 if int(spec["size_m"]) == 15360 else int(spec["size_m"]) // 10
    for k, v in (plan.get("terrain") or {}).items():
        if k in ("style", "land_percent", "max_height_m", "ruggedness", "forest_percent") and v is not None:
            spec["terrain"][k] = v
    locs = []
    for l in plan.get("locations") or []:
        t = str(l.get("type", "poi")).lower().replace(" ", "_")
        locs.append(dict(type=t if t in TYPES else "poi", name=str(l.get("name") or "")[:40],
                         size=str(l.get("size") or "M").upper()[:1], hint=str(l.get("hint") or ""),
                         notes=str(l.get("notes") or "")[:400]))
    # the contract: counts written in the prompt must match the plan
    want, sizes = expected_counts(prompt)
    rng = np.random.default_rng(int(base_spec.get("seed", 1)) + 9)
    have = {}
    for l in locs:
        have[l["type"]] = have.get(l["type"], 0) + 1
    for kind, c in want.items():
        got = have.get(kind, 0)
        if got < c:
            for i in range(c - got):
                locs.append(dict(type=kind, name=make_name(rng, kind), size="M", hint="", notes=""))
            notes.append(f"You asked for {c} {TYPES[kind]['label'].lower()} location(s); the plan had {got}, so {c - got} were added.")
        elif got > c:
            notes.append(f"You asked for {c} {TYPES[kind]['label'].lower()} location(s) but the plan has {got}. Remove the extras below if they are not wanted.")
    for l in locs:
        if not l["name"]:
            l["name"] = make_name(rng, l["type"])
    spec["locations"] = locs
    spec["prompt"] = prompt
    return spec, notes


DESIGN_SYSTEM = """You are the lead environment designer for a DayZ map. For every location in the list, decide what kind of
place it is so a builder can construct it believably. Reply with ONE JSON object and nothing else:
{"locations": {"<exact location name>": {
   "story": one plain sentence saying what this place is and why it exists here,
   "pattern": "linear" (strung along one road) | "organic" (grew over time) | "compact" (tight knot of streets),
   "density": number 0.6 (scattered) to 1.5 (packed),
   "greenery": 0 | 1 | 2 (how many trees and gardens),
   "wear": 0 | 1 | 2 (how run-down: abandoned cars, rubbish),
   "features": zero or more of ["market", "park", "allotments", "checkpoint", "fuel_station", "cemetery", "farms"]
}}}
Make neighbouring places differ from one another. Fit each place to its type, size and position (coast, hill, inland)
and to the overall description of the map. Villages are small: no market or park. Use every location name exactly as given."""


def design_locations(spec, api_key, model="claude-sonnet-5-5"):
    """Asks Claude for a design brief per location. Returns {name: brief}; raises RuntimeError if the call fails."""
    lines = [f"- {l.get('name')}: {l.get('type')}, size {l.get('size', 'M')}, position hint: {l.get('hint') or 'none'}; notes: {l.get('notes') or 'none'}"
             for l in spec.get("locations", [])]
    user = (f"Map description: {spec.get('prompt') or spec.get('summary') or 'not given'}\n"
            f"Map: {spec.get('size_m', 5120) / 1000:.0f} km square, {spec.get('terrain', {}).get('style', 'island')}.\nLocations:\n" + "\n".join(lines))
    body = json.dumps({"model": model, "max_tokens": 6000, "system": DESIGN_SYSTEM,
                       "messages": [{"role": "user", "content": user}]}).encode()
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, method="POST",
                                 headers={"content-type": "application/json", "x-api-key": api_key, "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Claude returned an error ({e.code}): {e.read().decode(errors='replace')[:300]}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach Claude: {e.reason}")
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise RuntimeError("Claude's reply did not contain a design.")
    out = json.loads(m.group(0)).get("locations") or {}
    return {str(k): v for k, v in out.items() if isinstance(v, dict)}
