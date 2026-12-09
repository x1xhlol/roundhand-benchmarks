"""How Pangram reads every first try (and, as the control, the pieces people wrote for the same requests).
A piece is "fully human" when Pangram's verdict is Human and no part of it is flagged (fraction_human >= 0.999): the bar the
site's own deliveries are held to. Scores are cached (runs/pangram_cache.jsonl), so a rerun is free; a credit gap is waited out.
  score_pangram.py [--only tag,tag] [--workers 3]   -> scores/<tag>.jsonl"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from common import HERE, MODELS, ROOT, rows

sys.path.insert(0, str(ROOT / "scripts"))
import pangram

ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--workers", type=int, default=3)
a = ap.parse_args()
(HERE / "scores").mkdir(exist_ok=True)
reqs = rows(HERE / "requests.jsonl")


RESERVE = 20.0   # dollars left in the account for the live site: nothing new is scored below it
_bal = {"at": 0.0, "v": None}
_bal_lock = __import__("threading").Lock()


def balance():
    with _bal_lock:
        if time.time() - _bal["at"] > 20:
            try:
                _bal["v"] = float(__import__("requests").get(pangram.BASE + "/balance", headers={"x-api-key": pangram.KEY}, timeout=30).json()["available_balance_usd"])
            except Exception:
                _bal["v"] = None
            _bal["at"] = time.time()
        return _bal["v"]


def read(text):
    if pangram.cached(text):
        return pangram.cached(text)
    for attempt in range(400):
        b = balance()
        if b is not None and b < RESERVE:
            if attempt % 10 == 0:
                print(time.strftime("%H:%M:%S"), f"holding: Pangram balance ${b:.2f} is under the ${RESERVE:.0f} kept for the site", flush=True)
            time.sleep(60); continue
        try:
            return pangram.score(text)
        except pangram.NoCredits as e:
            print(time.strftime("%H:%M:%S"), "waiting:", e, flush=True); time.sleep(45)
        except Exception as e:
            print("pangram error:", str(e)[:160], flush=True); time.sleep(5 + 3 * attempt)
    return None


def verdict(p):
    if not p:
        return None
    short = p.get("prediction_short") or ""
    if short == "Human" and (p.get("fraction_human") or 0) >= 0.999:
        return "fully human"
    return {"Human": "human, part flagged", "Mixed": "mixed", "AI": "ai"}.get(short, short.lower() or "unknown")


def run(tag, items):
    todo = [(i, t) for i, t in items if t.strip()]
    with ThreadPoolExecutor(a.workers) as ex:
        ps = list(ex.map(lambda it: read(it[1]), todo))
    got = {i: p for (i, _), p in zip(todo, ps)}
    with open(HERE / "scores" / f"{tag}.jsonl", "w") as fh:
        for i, t in items:
            p = got.get(i)
            fh.write(json.dumps({"id": i, "words": len(t.split()), "verdict": verdict(p) if t.strip() else "no answer", "short": p and p.get("prediction_short"),
                                 "fraction_ai": p and p.get("fraction_ai"), "fraction_ai_assisted": p and p.get("fraction_ai_assisted"), "fraction_human": p and p.get("fraction_human")}) + "\n")
    v = [verdict(got.get(i)) for i, _ in todo]
    print(f"{tag}: fully human {v.count('fully human')}/{len(items)} | " + ", ".join(f"{k} {v.count(k)}" for k in sorted(set(x or 'unscored' for x in v))), flush=True)


sets = [("people", None), ("longhand", None)] + [(m[0], None) for m in MODELS]
for tag, _ in sets:
    if a.only and tag not in a.only.split(","):
        continue
    if tag == "people":
        items = [(r["id"], r["human"].strip()) for r in reqs if r["set"] == "kinds"]
    else:
        f = HERE / "gen" / f"{tag}.jsonl"
        if not f.exists():
            print(tag, "not written yet"); continue
        items = [(r["id"], r["text"]) for r in rows(f)]
    run(tag, items)
