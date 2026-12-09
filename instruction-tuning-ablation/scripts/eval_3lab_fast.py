"""Exact 3-lab launch-benchmark blind Turing pairs scorer (Claude Opus 5.5 + GPT-6.2 Sol + Gemini 4 Carbon).

Matches bakeoff/launch-bench/pairs.py bit-for-bit on:
  - Exact 100 kinds requests (bakeoff/launch-bench/requests.jsonl, set == "kinds")
  - Exact fixed human opponents (random.Random(20261205) over data/human_eval/set.jsonl)
  - Exact debris.strip_all + debris.spell_all + cut(CAP=450)
  - Exact PAIR_PROMPT and OpenRouter 3-lab JUDGES (opus, sol, carbon)
  - Reads existing cached judgments from bakeoff/launch-bench/cache/ (read-only) and stores new
    calls in runs/v6/site_bench_100/cache/ so bakeoff/launch-bench/ is never mutated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(".")
LB = ROOT / "bakeoff" / "launch-bench"
OUT = ROOT / "runs" / "v6" / "site_bench_100"
CACHE = OUT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
LB_CACHE = LB / "cache"

sys.path.insert(0, str(ROOT / "runs" / "hl" / "scripts"))
import debris

KEY = (Path(os.environ.get("OPENROUTER_KEY_FILE", "~/.config/longhand/openrouter_key"))).read_text().strip()
URL = "https://openrouter.ai/api/v1/chat/completions"
CAP = 450

JUDGES = [
    ("opus", "anthropic/claude-opus-5.5", "Claude Opus 5.5"),
    ("sol", "openai/gpt-6.2-sol", "GPT-6.2 Sol"),
    ("carbon", "google/gemini-4-carbon", "Gemini 4 Carbon"),
]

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

_lock = threading.Lock()
_mem: dict[str, dict] = {}
usage = {"cost": 0.0, "calls": 0}


def load_rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open()] if p.exists() else []


def words(t: str) -> int:
    return len(t.split())


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    hw = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / den
    return (max(0.0, 100 * (ctr - hw)), min(100.0, 100 * (ctr + hw)))


def _load_cache(name: str) -> dict:
    with _lock:
        if name not in _mem:
            c = {}
            for base in (LB_CACHE, CACHE):
                f = base / f"{name}.jsonl"
                if f.exists():
                    for l in f.open():
                        try:
                            r = json.loads(l)
                            c[r["k"]] = r
                        except Exception:
                            pass
            _mem[name] = c
        return _mem[name]


def chat(model: str, prompt: str, name: str, max_tokens: int = 10000, sample: int = 0, tries: int = 5, timeout: int = 240) -> str:
    k = hashlib.sha256(json.dumps([model, prompt, max_tokens, None, None, sample]).encode()).hexdigest()
    c = _load_cache(name)
    if k in c:
        return c[k]["t"]
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "usage": {"include": True}}
    err = None
    for a in range(tries):
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {KEY}"}, json=body, timeout=timeout)
        except requests.RequestException as e:
            err = e
            time.sleep(3 + 3 * a)
            continue
        if r.status_code in (408, 429, 500, 502, 503, 504, 524, 529):
            err = r.status_code
            time.sleep(3 + 4 * a + random.random() * 3)
            continue
        if r.status_code != 200:
            raise RuntimeError(f"openrouter {r.status_code}: {r.text[:300]}")
        d = r.json()
        if d.get("error") or not d.get("choices"):
            err = str(d)[:200]
            time.sleep(3 + 3 * a)
            continue
        ch = d["choices"][0]
        t = (ch["message"].get("content") or "").strip()
        if not t:
            err = f"empty ({ch.get('finish_reason')})"
            time.sleep(2 + 2 * a)
            continue
        u = d.get("usage") or {}
        row = {"k": k, "t": t, "finish": ch.get("finish_reason"), "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"), "cost": u.get("cost")}
        with _lock:
            c[k] = row
            usage["cost"] += u.get("cost") or 0.0
            usage["calls"] += 1
            with (CACHE / f"{name}.jsonl").open("a") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return t
    raise RuntimeError(f"{model}: {err}")


def cut(text: str, n: int) -> str:
    if words(text) <= n:
        return text.strip()
    out, count = [], 0
    for para in text.strip().split("\n\n"):
        sents = re.split(r"(?<=[.!?])\s+", para.strip())
        keep = []
        for s in sents:
            if count + words(s) > n and (out or keep):
                break
            keep.append(s)
            count += words(s)
        if keep:
            out.append(" ".join(keep))
        if len(keep) < len(sents):
            break
    return "\n\n".join(out).strip()


def clean(texts: list[str]) -> list[str]:
    out = [t for t, _ in debris.strip_all(texts)]
    return [t for t, _ in debris.spell_all(out)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--gen", required=True, help="Path to gen.jsonl with {id, text}")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--cached-only", action="store_true", help="Do not make new judge API calls; aggregate cached readings only")
    a = ap.parse_args()

    reqs = [r for r in load_rows(LB / "requests.jsonl") if r["set"] == "kinds"]
    held = load_rows(ROOT / "data/human_eval/set.jsonl")
    pool = defaultdict(list)
    for r, t in zip(held, clean([r["human"] for r in held])):
        pool[r["kind"]].append((r["id"], t))
    rng = random.Random(20261205)
    opp = {}
    for r in reqs:
        c = [x for x in pool[r["kind"]] if x[0] != r["id"]]
        opp[r["id"]] = rng.choice(sorted(c))

    got = {x["id"]: x["text"] for x in load_rows(Path(a.gen)) if x.get("text", "").strip()}
    ids = [r["id"] for r in reqs if r["id"] in got]
    cleaned = dict(zip(ids, clean([got[i] for i in ids])))

    jobs = []
    for r in reqs:
        t = cleaned.get(r["id"])
        if not t:
            continue
        h = opp[r["id"]][1]
        n = min(words(t), words(h), CAP)
        ours, theirs = cut(t, n), cut(h, n)
        for jt, jm, _ in JUDGES:
            first = int(hashlib.sha256(f"{a.tag}|{r['id']}|{jt}".encode()).hexdigest(), 16) % 2 == 0
            jobs.append((a.tag, r["id"], r["kind"], jt, jm, first, PROMPT.format(a=ours if first else theirs, b=theirs if first else ours)))

    print(f"[eval_3lab] {a.label} ({a.tag}): {len(ids)}/100 texts -> {len(jobs)} judge readings (workers={a.workers})", flush=True)
    t0 = time.time()

    def read_one(j):
        tag, rid, kind, jt, jm, first, prompt = j
        c = _load_cache(f"judge_{jt}")
        for room in (10000, 20000, 40000):
            for sample in range(1):
                k = hashlib.sha256(json.dumps([jm, prompt, room, None, None, sample]).encode()).hexdigest()
                if k in c:
                    ans = c[k]["t"]
                    m = re.search(r'"person"\s*:\s*"([AB])"', ans)
                    if m:
                        picked_model = (m.group(1) == "A") == first
                        why = re.search(r'"why"\s*:\s*"([^"]*)"', ans)
                        return {
                            "system": tag, "id": rid, "kind": kind, "judge": jt,
                            "model_was": "A" if first else "B", "said_person": m.group(1),
                            "fooled": picked_model, "why": why.group(1) if why else "",
                        }
        if a.cached_only:
            return None
        for sample in range(2):
            try:
                ans = chat(jm, prompt, name=f"judge_{jt}", max_tokens=10000, sample=sample, tries=2, timeout=90)
            except Exception:
                try:
                    ans = chat(jm, prompt, name=f"judge_{jt}", max_tokens=40000, sample=sample, tries=1, timeout=150)
                except Exception as e:
                    print("judge fail", jt, tag, rid, str(e)[:120], flush=True)
                    return None
            m = re.search(r'"person"\s*:\s*"([AB])"', ans)
            if m:
                picked_model = (m.group(1) == "A") == first
                why = re.search(r'"why"\s*:\s*"([^"]*)"', ans)
                return {
                    "system": tag, "id": rid, "kind": kind, "judge": jt,
                    "model_was": "A" if first else "B", "said_person": m.group(1),
                    "fooled": picked_model, "why": why.group(1) if why else "",
                }
        return None

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        res = [x for x in ex.map(read_one, jobs) if x]

    jpath = OUT / f"{a.out_prefix}_judgments.jsonl"
    with jpath.open("w") as fh:
        for x in res:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")

    fooled = sum(x["fooled"] for x in res)
    n_r = len(res)
    ci = wilson(fooled, n_r)
    by_j = {jt: {"n": sum(1 for x in res if x["judge"] == jt), "fooled": sum(1 for x in res if x["judge"] == jt and x["fooled"])} for jt, _, _ in JUDGES}
    by_k = defaultdict(lambda: [0, 0])
    for x in res:
        by_k[x["kind"]][1] += 1
        if x["fooled"]:
            by_k[x["kind"]][0] += 1

    summary = {
        "tag": a.tag,
        "label": a.label,
        "fooled": fooled,
        "readings": n_r,
        "pct": round(100 * fooled / max(1, n_r), 1),
        "ci95": [round(ci[0], 1), round(ci[1], 1)],
        "by_judge": by_j,
        "by_kind": {k: {"fooled": v[0], "n": v[1], "pct": round(100 * v[0] / max(1, v[1]), 1)} for k, v in sorted(by_k.items())},
        "cost_usd": round(usage["cost"], 4),
        "new_calls": usage["calls"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    spath = OUT / f"{a.out_prefix}_summary.json"
    spath.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"\n=== {a.label} ({a.tag}) ===\n"
        f"  Overall: {fooled}/{n_r} ({summary['pct']}%, 95% CI {ci[0]:.1f}-{ci[1]:.1f}%) | "
        + "  ".join(f"{jt} {d['fooled']}/{d['n']}" for jt, d in by_j.items())
        + f"\n  Spent ${usage['cost']:.2f} on {usage['calls']} new calls in {summary['elapsed_s']}s -> {spath}",
        flush=True,
    )
    for k, d in summary["by_kind"].items():
        print(f"    {k:58s}: {d['fooled']:2d}/{d['n']:2d} ({d['pct']:5.1f}%)", flush=True)


if __name__ == "__main__":
    main()
