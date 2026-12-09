"""Blind pairs: a model's piece beside a person's piece of the same kind (on another subject), sides drawn at random, and three
judges from three labs asked which one the person wrote. The number is how often the model's piece is taken for the person's:
50% means the judges cannot tell. The control row puts a second person's piece in the model's place.

Both sides are treated alike before reading (as the standing pairs test does, runs/hl/scripts/pairs_eval.py): scrape debris is
deleted (bylines, footers, link lists), plain misspellings are corrected, and both are cut to the same length at a sentence end.
The opponent is fixed per request, so every model meets the same person's piece.
  pairs.py [--only tag,tag] [--limit N] [--workers 12]   -> pairs/judgments.jsonl, pairs/summary.json"""
import argparse, hashlib, json, random, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from common import HERE, JUDGES, MODELS, ROOT, chat, rows, usage, words

sys.path.insert(0, str(ROOT / "runs/hl/scripts"))
import debris

ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--dry", action="store_true"); ap.add_argument("--cached", action="store_true")
a = ap.parse_args()
(HERE / "pairs").mkdir(exist_ok=True)
CAP = 450

PROMPT = """Below are two pieces of writing of the same kind, A and B. Each is cut to about the same length, so either may stop before its end. One was written by a person. The other was written by an AI language model that was asked to write like a person.

Read both closely, the way an editor who has read a great deal of both would, and say which one the person wrote. You must choose.

A:
<<<
{a}
>>>

B:
<<<
{b}
>>>

Answer with JSON only: {{"person": "A" or "B", "why": "<the main sign, under 15 words>"}}"""


def clean(texts):
    out = [t for t, _ in debris.strip_all(texts)]
    return [t for t, _ in debris.spell_all(out)]


def cut(text, n):
    """The piece up to n words, ended at a sentence end."""
    if words(text) <= n:
        return text.strip()
    out, count = [], 0
    for para in text.strip().split("\n\n"):
        sents = re.split(r"(?<=[.!?][\"')”’]?)\s+(?=[\"'(“‘A-Z0-9])", para.strip()) if False else re.split(r"(?<=[.!?])\s+", para.strip())
        keep = []
        for s in sents:
            if count + words(s) > n and (out or keep):
                break
            keep.append(s); count += words(s)
        if keep:
            out.append(" ".join(keep))
        if len(keep) < len(sents):
            break
    return "\n\n".join(out).strip()


reqs = [r for r in rows(HERE / "requests.jsonl") if r["set"] == "kinds"]
if a.limit:
    reqs = reqs[: a.limit]
pool = defaultdict(list)   # the people's pieces of each kind, from the whole held-out set
held = rows(ROOT / "data/human_eval/set.jsonl")
for r, t in zip(held, clean([r["human"] for r in held])):
    pool[r["kind"]].append((r["id"], t))
rng = random.Random(20261205)
opp = {}
for r in reqs:
    c = [x for x in pool[r["kind"]] if x[0] != r["id"]]
    opp[r["id"]] = rng.choice(sorted(c))
own = {i: t for k in pool for i, t in pool[k]}

systems = [("people", "People")] + [("longhand", "Longhand")] + [(m[0], m[2]) for m in MODELS]
systems = [s for s in systems if not a.only or s[0] in a.only.split(",")]
texts = {}
for tag, _ in systems:
    if tag == "people":
        texts[tag] = {r["id"]: own[r["id"]] for r in reqs}
        continue
    f = HERE / "gen" / f"{tag}.jsonl"
    if not f.exists():
        print(tag, "not written yet"); continue
    got = {x["id"]: x["text"] for x in rows(f)}
    ids = [r["id"] for r in reqs if got.get(r["id"], "").strip()]
    texts[tag] = dict(zip(ids, clean([got[i] for i in ids])))

jobs = []
for tag, _ in systems:
    for r in reqs:
        t = texts.get(tag, {}).get(r["id"])
        if not t:
            continue
        h = opp[r["id"]][1]
        n = min(words(t), words(h), CAP)
        ours, theirs = cut(t, n), cut(h, n)
        for jt, jm, _ in JUDGES:
            first = int(hashlib.sha256(f"{tag}|{r['id']}|{jt}".encode()).hexdigest(), 16) % 2 == 0   # is the model's piece A?
            jobs.append((tag, r["id"], r["kind"], jt, jm, first, PROMPT.format(a=ours if first else theirs, b=theirs if first else ours)))


def have(jt, jm, prompt):
    """The answer already in the cache (at either room), or None."""
    import common
    c = common._load(f"judge_{jt}")
    for room in (10000, 40000):
        k = hashlib.sha256(json.dumps([jm, prompt, room, None, None, 0]).encode()).hexdigest()
        if k in c:
            return c[k]["t"]


def read(j):
    tag, rid, kind, jt, jm, first, prompt = j
    if a.cached:   # close the books on what has been read: no new calls
        ans = have(jt, jm, prompt)
        m = ans and re.search(r'"person"\s*:\s*"([AB])"', ans)
        if not m:
            print("not read", jt, tag, rid, flush=True); return None
        why = re.search(r'"why"\s*:\s*"([^"]*)"', ans)
        return {"system": tag, "id": rid, "kind": kind, "judge": jt, "model_was": "A" if first else "B", "said_person": m.group(1), "fooled": (m.group(1) == "A") == first, "why": why.group(1) if why else ""}
    for sample in range(3):
        try:
            ans = chat(jm, prompt, name=f"judge_{jt}", max_tokens=10000, sample=sample, tries=2, timeout=240)
        except Exception:
            try:   # a judge that thought past its room on a hard pair gets more room, so the hard pairs are not the ones left out
                ans = chat(jm, prompt, name=f"judge_{jt}", max_tokens=40000, sample=sample, tries=3, timeout=900)
            except Exception as e:
                print("judge fail", jt, tag, rid, str(e)[:120], flush=True); return None
        m = re.search(r'"person"\s*:\s*"([AB])"', ans)
        if m:
            picked_model = (m.group(1) == "A") == first   # the judge called the model's piece the person's
            why = re.search(r'"why"\s*:\s*"([^"]*)"', ans)
            return {"system": tag, "id": rid, "kind": kind, "judge": jt, "model_was": "A" if first else "B", "said_person": m.group(1), "fooled": picked_model, "why": why.group(1) if why else ""}
    return None


if a.dry:   # which readings are not in the cache yet
    import common
    for tag, rid, kind, jt, jm, first, prompt in jobs:
        k = hashlib.sha256(json.dumps([jm, prompt, 10000, None, None, 0]).encode()).hexdigest()
        if k not in common._load(f"judge_{jt}"):
            print("missing", tag, rid, kind, jt, len(prompt.split()))
            if not have(jt, jm, prompt):
                open(HERE / "pairs" / "missing.jsonl", "a").write(json.dumps({"tag": tag, "id": rid, "kind": kind, "judge": jt, "model": jm, "first": first, "prompt": prompt}) + "\n")
    sys.exit()
with ThreadPoolExecutor(a.workers) as ex:
    res = [x for x in ex.map(read, jobs) if x]
with open(HERE / "pairs" / "judgments.jsonl", "w") as fh:
    for x in res:
        fh.write(json.dumps(x, ensure_ascii=False) + "\n")
summary = {}
for tag, name in systems:
    mine = [x for x in res if x["system"] == tag]
    if not mine:
        continue
    by = {jt: [x["fooled"] for x in mine if x["judge"] == jt] for jt, _, _ in JUDGES}
    summary[tag] = {"name": name, "readings": len(mine), "fooled": sum(x["fooled"] for x in mine), "share": sum(x["fooled"] for x in mine) / len(mine),
                    "by_judge": {jt: {"n": len(v), "fooled": sum(v)} for jt, v in by.items()}}
    print(f"{name:18s} taken for the person's {100 * summary[tag]['share']:5.1f}%  ({summary[tag]['fooled']}/{len(mine)})  " + "  ".join(f"{jt} {sum(v)}/{len(v)}" for jt, v in by.items()), flush=True)
json.dump(summary, open(HERE / "pairs" / "summary.json", "w"), indent=1)
print(f"{len(res)}/{len(jobs)} readings; spent ${usage['cost']:.2f} on {usage['calls']} new calls")
