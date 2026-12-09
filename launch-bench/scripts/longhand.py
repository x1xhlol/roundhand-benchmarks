"""Longhand's first tries: the writer production serves (GET /version says which), each brief once, in one go, with the settings
the site's own first-try runs use (scripts/checked.py Writer.oneshot: temperature 1.0, top_p 0.95, length control 0.9-1.1 of the
length asked, end bias 12). One candidate, no checks, no retry of a piece that came back. Resumable: finished ids are kept.
  longhand.py [--url http://127.0.0.1:8869] [--threads 6]   -> gen/longhand_step.jsonl, then gen/longhand.jsonl"""
import argparse, json, re, time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import requests
from common import HERE, rows, words

ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://127.0.0.1:8869"); ap.add_argument("--threads", type=int, default=6)
a = ap.parse_args()
step = HERE / "gen" / "longhand_step.jsonl"
done = {r["id"]: r for r in rows(step) if r.get("output")}
briefs = [b for b in rows(HERE / "briefs.jsonl") if b["id"] not in done]
print("served:", requests.get(a.url + "/version", timeout=30).text.strip(), "| to write:", len(briefs), "| kept:", len(done), flush=True)
lock = Lock()


def one(b):
    target = int(re.search(r"about (\d+) words", b["prompt"]).group(1))
    req = {"prefix": b["prompt"], "n": 1, "max_new": int(target * 1.6) + 40, "temperature": 1.0, "top_p": 0.95, "ban_dash": False,
           "min_words": int(0.9 * target) + 2, "end_words": target, "stop_words": int(1.1 * target), "end_bias": 12}
    o = None
    for attempt in range(20):   # the same request again only when the server gave no answer at all (a dropped connection)
        try:
            o = requests.post(a.url + "/gen", json=req, timeout=3600).json()["outs"][0]
            if o:
                break
        except Exception:
            time.sleep(5)
    text = (o or {}).get("text", "").strip()
    row = {"id": b["id"], "sample": 0, "ended": bool(o and o["ended"]), "output": text}
    with lock, open(step, "a") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


t0 = time.time()
with ThreadPoolExecutor(a.threads) as ex:
    list(ex.map(one, briefs))
got = {r["id"]: r for r in rows(step) if r.get("output")}
with open(HERE / "gen" / "longhand.jsonl", "w") as fh:
    for b in rows(HERE / "briefs.jsonl"):
        r = got.get(b["id"])
        t = r["output"] if r else ""
        fh.write(json.dumps({"id": b["id"], "raw": t, "text": t, "words": words(t), "ended": bool(r and r["ended"])}, ensure_ascii=False) + "\n")
print(f"{len(got)}/{len(rows(HERE / 'briefs.jsonl'))} written in {(time.time() - t0) / 60:.1f} min", flush=True)
