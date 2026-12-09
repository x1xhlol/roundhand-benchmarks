# Roundhand Public Benchmarks & Instruction-Tuning Ablation

Open evaluation archive for **Roundhand 1.1** (`gemma4-v6.3` + `story-v1` + `planner-s2`), the specialist prose model trained by [Longhand](https://www.longhand.sh).

- **Model Card (PDF):** [`roundhand-model-card.pdf`](./roundhand-model-card.pdf) (also hosted at [longhand.sh/roundhand-model-card.pdf](https://www.longhand.sh/roundhand-model-card.pdf))
- **Technical Blog Post:** [longhand.sh/blog/roundhand](https://www.longhand.sh/blog/roundhand)
- **Live Benchmarks Page:** [longhand.sh/benchmarks](https://www.longhand.sh/benchmarks)

## Why We Published Everything

Self-reported charts only go so far. This repository publishes the unedited outputs, prompts, decoding parameters, detector verdicts, judge transcripts, exclusions, and evaluation scripts behind every benchmark claim Longhand makes so independent researchers can audit, re-score, or replicate our measurements directly.

## Repository Contents

| Path | Description |
| --- | --- |
| [`roundhand-model-card.pdf`](./roundhand-model-card.pdf) | Full technical Model Card for Roundhand 1.1 (`gemma4-v6.3`, `story-v1`, `planner-s2`). |
| [`launch-bench/`](./launch-bench/) | All 140 launch-benchmark requests, `[Brief]` prompts, verbatim flagship `ask_as_user` prompts, unedited outputs for 10 systems (Roundhand 1.1 raw & site, Roundhand 1, and 6 frontier chat models), Pangram 4.1 verdicts, verbatim 3-lab blind Turing judge prompt & raw judgments, and evaluation scripts. |
| [`slop-index/`](./slop-index/) | All 1,068 scored outputs from our December 9, 2026 self-run of [The Slop Index](https://www.theslopindex.com) open-source harness (**11.3** overall, vs 16.4–40.6 across the 87-model public board), full summary JSON, and exact accounting of all 52 unscored slots (`39` empty pipeline results, `6` HTTP 429s, `7` timeouts). |
| [`instruction-tuning-ablation/`](./instruction-tuning-ablation/) | Controlled 6-stage instruction-tuning ablation on `Gemma 4 31B` disentangling pretrained weights, Google chat instruction tuning, identical 21,648-example SFT, 11-round DPO + `story-v1`, and the full Longhand production pipeline, alongside the 100-piece human reference baseline. |

## Controlled Instruction-Tuning Ablation Summary (140 Launch-Bench Requests)

| Configuration | Pangram 4.1 | 3-Lab Blind Pairs | Prose (1–5) | Natural (1–5) | Coherence (1–5) | Substance (1–5) | Alone Human |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B PT (pretrained base) | 100.0% (30/30) | N/A (plain cont.) | — | — | — | — | — |
| Gemma 4 31B IT (zero-shot) | 0.7% (1/140) | 0.0% (0/300) | 3.71 | 2.97 | 3.87 | 3.59 | 2.1% |
| Gemma 4 31B PT + identical SFT | 97.1% (136/140) | 19.4% (58/299) | 2.82 | 3.01 | 2.59 | 3.03 | 35.0% |
| Gemma 4 31B IT + identical SFT | 85.7% (120/140) | 6.0% (18/298) | 2.34 | 2.44 | 2.39 | 2.86 | 12.9% |
| Roundhand 1.1 + story-v1 (raw 1-shot) | 98.6% (138/140) | 29.7% (88/296) | 3.24 | 3.81 | 3.10 | 3.55 | 82.9% |
| Full Roundhand 1.1 pipeline (site) | 100.0% (99/99) | 28.2% (83/294) | 3.61 | 4.11 | 3.55 | 3.75 | 91.9% |
| Human reference baseline | 100.0% (100/100) | 53.0% (158/298) | 3.33 | 4.15 | 3.89 | 3.94 | 97.0% |

## Copyright Notice for Human Reference Texts

To respect third-party copyrights, full text for the 100 pre-2022 human reference pieces (82 FineWeb + 18 WritingPrompts) is **omitted** from this repository. Instead, [`launch-bench/human_metadata.jsonl`](./launch-bench/human_metadata.jsonl) publishes each piece's ID, genre, source bucket, exact word count, normalized SHA-256 content hash, and Pangram 4.1 verdict so evaluators can verify matching length and provenance without redistributing copyrighted prose.

## Independent Verification

If you maintain a writing benchmark (such as EQ-Bench, The Slop Index, or a human editorial study) and want to benchmark Roundhand 1.1 independently on your own prompts, contact `support@longhand.sh` for unconditional API access and evaluation credits.

## License

- Evaluation and training scripts: **MIT License**
- Benchmark requests, model outputs, scores, and documentation: **CC-BY-4.0**
