"""Score a launch-bench gen.jsonl file (140 pieces) on Pangram 4.1 via shared cache."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["V6_PANGRAM_CAP"] = "1300.0"

ROOT = Path(".")
sys.path.insert(0, str(ROOT / "scripts" / "v6"))
import pg_client  # noqa: E402


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return (100 * max(0.0, cen - hw), 100 * min(1.0, cen + hw))


def verdict_label(res: dict) -> str:
    short = res.get("prediction_short")
    fh = float(res.get("fraction_human") or 0.0)
    if short == "Human":
        return "fully human" if fh >= 0.9999 else "human (part flagged)"
    if short == "Mixed":
        return "mixed"
    return "ai"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.gen) if json.loads(l).get("text", "").strip()]
    out_p = Path(a.out)
    done = {}
    if out_p.exists():
        for l in out_p.open():
            r = json.loads(l)
            done[r["id"]] = r

    t0 = time.time()

    def one(r):
        if r["id"] in done:
            return done[r["id"]]
        txt = r["text"]
        res = pg_client.score(txt, tag=a.tag)
        return {
            "id": r["id"],
            "words": len(txt.split()),
            "verdict": verdict_label(res),
            "short": res.get("prediction_short"),
            "fraction_ai": res.get("fraction_ai"),
            "fraction_ai_assisted": res.get("fraction_ai_assisted"),
            "fraction_human": res.get("fraction_human"),
        }

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        scored = list(ex.map(one, rows))

    with out_p.open("w") as fh:
        for s in scored:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")

    n = len(scored)
    full = sum(1 for s in scored if s["verdict"] == "fully human")
    part = sum(1 for s in scored if s["verdict"] == "human (part flagged)")
    mixed = sum(1 for s in scored if s["verdict"] == "mixed")
    ai = sum(1 for s in scored if s["verdict"] == "ai")
    ci = wilson(full, n)
    print(
        f"=== Pangram 4.1 [{a.tag}] (n={n}, {time.time()-t0:.1f}s) ===\n"
        f"  Fully human: {full}/{n} ({100*full/n:.1f}%, 95% CI {ci[0]:.1f}-{ci[1]:.1f}%) | "
        f"Part flagged: {part} | Mixed: {mixed} | AI: {ai} | Verdict=Human: {full+part}/{n}",
        flush=True,
    )


if __name__ == "__main__":
    main()
