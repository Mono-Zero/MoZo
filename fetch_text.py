#!/usr/bin/env python3
"""Builds the plain-text pile MoZo reads first, from Common Pile (openly licensed text).

Common Pile is terabytes, so this streams a capped sample from a few chosen
subsets instead of downloading everything. Government publications (usgpo) are one
of those subsets.

Needs:  pip install datasets
Run:    python3 fetch_text.py --dry-run        shows the plan, downloads nothing
        python3 fetch_text.py --mb 300         builds about 300 MB of text
        python3 fetch_text.py --allow-bysa     also uses share-alike sources (see below)

Writes pretrain.txt, pretrain_val.txt and DATA.pretrain.md next to the script.
"""
import argparse, hashlib, random, re, sys
from pathlib import Path

# name in common-pile, share of the budget, license class, why it is here
#   pd   = public domain or CC0, no strings
#   by   = needs attribution (listed in DATA.pretrain.md)
#   bysa = share-alike, so it may put conditions on what you publish. Off by default.
SOURCES = [
    ("project_gutenberg", .25, "pd",   "public domain books, clean English prose"),
    ("youtube",           .25, "by",   "CC BY video transcripts, natural spoken language"),
    ("ubuntu_irc",        .15, "pd",   "public domain chat logs, the closest thing to chat"),
    ("usgpo",             .15, "pd",   "US government publications, formal but clean grammar"),
    ("uk_hansard",        .10, "by",   "parliament debates, spoken style, Open Parliament Licence"),
    ("stackexchange",     .10, "bysa", "Q and A, conversational, share-alike"),
]
PIECE = 20_000       # characters per training piece
PER_DOC = 3          # at most this many pieces from one document, so no single book dominates
rng = random.Random(7)

def open_stream(name):
    """Prefer the filtered version of a subset, fall back to the raw one."""
    from datasets import load_dataset
    last = None
    for suffix in ("_filtered", ""):
        try:
            ds = load_dataset(f"common-pile/{name}{suffix}", split="train", streaming=True)
            if hasattr(ds, "shuffle"):      # shuffles shard order too, so we don't only sample the start
                ds = ds.shuffle(seed=7, buffer_size=1000)
            return ds, name + suffix
        except Exception as e:
            last = e
    raise RuntimeError(f"could not open common-pile/{name}: {last}")

def clean(t):
    t = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", t)
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()

def pieces(t):
    """Cut a document into paragraph-aligned pieces and keep a few random ones."""
    out, cur = [], ""
    for para in t.split("\n\n"):
        if len(cur) + len(para) > PIECE and cur:
            out.append(cur); cur = ""
        cur += para + "\n\n"
    if cur.strip(): out.append(cur)
    rng.shuffle(out)
    return [p.strip() for p in out[:PER_DOC]]

def usable(p):
    """Crude English filter: long enough and mostly plain ASCII."""
    return len(p) >= 200 and sum(c.isascii() for c in p) / len(p) >= .95

def take(name, budget_bytes, seen):
    """Pull pieces from one subset until its byte budget is used. Returns (pieces, bytes, dataset id)."""
    ds, used_id = open_stream(name)
    got, size, shown = [], 0, 0
    for ex in ds:
        for p in pieces(clean(ex.get("text") or "")):
            key = hashlib.md5(p[:300].encode()).hexdigest()
            if not usable(p) or key in seen: continue
            seen.add(key); got.append(p); size += len(p.encode())
            if size - shown >= 10e6:                 # a heartbeat, so a long download doesn't look frozen
                shown = size; print(f"    {name}: {size / 1e6:.0f} of {budget_bytes / 1e6:.0f} MB", flush=True)
            if size >= budget_bytes: return got, size, used_id
    return got, size, used_id          # the subset ran out before the budget did

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=float, default=300, help="total size to build, in megabytes")
    ap.add_argument("--allow-bysa", action="store_true", help="include share-alike sources")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    plan = [s for s in SOURCES if s[2] != "bysa" or a.allow_bysa]
    total = sum(s[1] for s in plan)
    print(f"plan for {a.mb:.0f} MB:")
    for n, share, lic, why in plan:
        print(f"  {n:18} {a.mb * share / total:6.1f} MB  [{lic}]  {why}")
    if a.dry_run: return

    seen, chunks, rows = set(), [], []
    for n, share, lic, why in plan:
        want = a.mb * 1e6 * share / total
        print(f"  {n}: opening, the first piece can take a few minutes...", flush=True)
        try:
            got, size, used = take(n, want, seen)
            note = "" if size >= want * .98 else "  (ran out early)"
            print(f"  {n}: {size / 1e6:.1f} MB from common-pile/{used}{note}")
            chunks += got; rows.append((n, used, lic, size, len(got)))
        except Exception as e:
            print(f"  {n}: FAILED, {e}", file=sys.stderr); rows.append((n, "-", lic, 0, 0))

    if not chunks: sys.exit("nothing downloaded")
    rng.shuffle(chunks)                         # mix the sources so training sees all of them throughout
    cut = int(len(chunks) * .98)
    here = Path(__file__).parent
    (here / "pretrain.txt").write_text("\n\n".join(chunks[:cut]) + "\n")
    (here / "pretrain_val.txt").write_text("\n\n".join(chunks[cut:]) + "\n")

    lines = ["# Data sources, plain-text pile", "",
             "Built by fetch_text.py from Common Pile v0.1 (https://huggingface.co/common-pile).",
             "Each dataset card lists its own license terms. Check them before publishing anything.", "",
             "| source | dataset used | license class | MB | pieces |", "|---|---|---|---|---|"]
    lines += [f"| {n} | {"common-pile/" + u if u != "-" else "failed, nothing used"} | {lic} | {s / 1e6:.1f} | {c} |" for n, u, lic, s, c in rows]
    lines += ["", "Attribution: sources marked `by` need credit to their authors. The dataset cards link to them.",
              "Caveats: license detection was automatic and dated late 2024, and some US government documents quote copyrighted material."]
    (here / "DATA.pretrain.md").write_text("\n".join(lines) + "\n")
    print(f"done: {len(chunks)} pieces, {sum(r[3] for r in rows) / 1e6:.0f} MB")

if __name__ == "__main__":
    main()
