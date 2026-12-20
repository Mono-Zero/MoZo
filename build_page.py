#!/usr/bin/env python3
"""Builds mozo-chat.html from page.template.html, mozo-runtime.js and the intents in gen.py.

The page's quick-answer brain (typo-tolerant phrase matching) and the model's training
chats come from the same intent list, so they never drift apart. Change gen.py, then:

    python3 build_page.py        writes mozo-chat.html, and the same page as web/index.html
"""
import json, random, re, itertools
from pathlib import Path
import gen

here = Path(__file__).parent
rng = random.Random(11)
CAP = 12   # most slot combinations kept per phrasing, so the page stays small

def expand(phrase):
    """One phrasing with {slots} becomes several concrete phrasings, each remembering what it picked."""
    names = sorted(set(re.findall(r"\{(\w+)\}", phrase)))
    if not names:
        return [[phrase, 0]]
    if "pa" in names or "pb" in names:
        combos = [{"pa": a, "pb": b} for a, b in gen.PAIRS]
    else:
        combos = [dict(zip(names, c)) for c in itertools.product(*(gen.SLOTS[n] for n in names))]
    rng.shuffle(combos)
    return [[re.sub(r"\{(\w+)\}", lambda m: d[m.group(1)], phrase), d] for d in combos[:CAP]]

# One entry per intent: its example phrasings (for matching), its replies, and flags the page
# needs (serious moments get no jokes, some intents skip the follow-up hook).
items = []
for name, (users, bots, _) in gen.I.items():
    if name in gen.MODEL_ONLY:
        continue
    seen, phrases = set(), []
    for u in users:
        for ph, d in expand(u):
            if ph not in seen:
                seen.add(ph); phrases.append([ph, d])
    items.append({"n": name, "s": int(name in gen.SERIOUS), "h": int(name not in gen.NO_HOOK), "u": phrases, "b": bots})

# Only ship the slot lists that replies actually use, to keep the page small.
used = {k for it in items for b in it["b"] for k in re.findall(r"\{(\w+)\}", b)} - {"pa", "pb"}
brain = {"i": items, "slots": {k: gen.SLOTS[k] for k in used}, "pairs": gen.PAIRS,
         "rep": gen.REPEATS, "srep": gen.SERIOUS_REPEAT, "hooks": gen.HOOKS}
blob = json.dumps(brain, ensure_ascii=False, separators=(",", ":"))

# The template has two markers. The brain JSON and the worker source are pasted in, so the
# result is one self-contained HTML file with no extra requests.
tpl = (here / "page.template.html").read_text()
assert "/*BRAIN*/null" in tpl and "/*WORKER*/" in tpl, "template is missing a marker"
worker = (here / "mozo-runtime.js").read_text()
assert "</script" not in worker
page = tpl.replace("/*BRAIN*/null", blob).replace("/*WORKER*/", worker)
(here / "mozo-chat.html").write_text(page)
(here / "web").mkdir(exist_ok=True)
(here / "web" / "index.html").write_text(page)       # web/ is the folder to upload: index.html plus model/
print(f"{len(items)} intents, {sum(len(i['u']) for i in items)} phrasings, brain {len(blob) / 1024:.0f} KB")
