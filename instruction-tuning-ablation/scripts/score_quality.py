"""Blind editorial quality evaluation (prose, natural, coherence, substance, genre_fit, adherence, ending, alone)
using Azure Sol (gpt-6.1-sol) with the exact rubric from scripts/v6/eval_v6.py, cached in runs/v6/llm_cache.jsonl.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(".")
sys.path.insert(0, str(ROOT / "scripts" / "v6"))
import eval_v6  # noqa: E402
import llm_multi  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gen", required=True)
ap.add_argument("--briefs", default=str(ROOT / "bakeoff/launch-bench/briefs.jsonl"))
ap.add_argument("--out", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--workers", type=int, default=20)
a = ap.parse_args()

briefs = {r["id"]: r for r in (json.loads(l) for l in open(a.briefs))}
gens = [json.loads(l) for l in open(a.gen) if json.loads(l).get("text", "").strip()]


def score_one(row):
    rid = row["id"]
    b = briefs.get(rid)
    if not b:
        return None
    prompt_txt = b["prompt"]
    req_line = ""
    for line in prompt_txt.splitlines():
        if line.startswith("Request:"):
            req_line = line.split(":", 1)[1].strip()
            break
    jp = eval_v6.JUDGE_PROMPT.format(request=req_line, brief=prompt_txt, piece=row["text"])
    res = llm_multi.ask_json(jp, eval_v6.JUDGE_SCHEMA, model="sol", name="ablation_judge")
    return {"id": rid, "words": len(row["text"].split()), "judge": res}


t0 = time.time()
with ThreadPoolExecutor(max_workers=a.workers) as ex:
    rows = [r for r in ex.map(score_one, gens) if r and r.get("judge")]

metrics = ["prose", "natural", "coherence", "substance", "genre_fit", "adherence", "ending"]
means = {m: round(statistics.mean(r["judge"][m] for r in rows), 2) for m in metrics}
alone_human = sum(1 for r in rows if r["judge"].get("alone") == "person")
clumsy = round(statistics.mean(r["judge"].get("clumsy_count", 0) for r in rows), 2)
strung = round(statistics.mean(r["judge"].get("strung_count", 0) for r in rows), 2)
mean_words = round(statistics.mean(r["words"] for r in rows), 1)

summary = {
    "label": a.label,
    "n": len(rows),
    "mean_words": mean_words,
    "means": means,
    "alone_human": alone_human,
    "alone_human_pct": round(100.0 * alone_human / max(1, len(rows)), 1),
    "clumsy_mean": clumsy,
    "strung_mean": strung,
    "elapsed_s": round(time.time() - t0, 1),
    "rows": rows,
}
Path(a.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print(
    f"=== {a.label} (n={len(rows)}, mean_words={mean_words}) ===\n"
    f"  prose={means['prose']} natural={means['natural']} coherence={means['coherence']} substance={means['substance']} "
    f"genre_fit={means['genre_fit']} adherence={means['adherence']} ending={means['ending']}\n"
    f"  alone_human={alone_human}/{len(rows)} ({summary['alone_human_pct']}%) | clumsy={clumsy} strung={strung} ({summary['elapsed_s']}s)",
    flush=True,
)
