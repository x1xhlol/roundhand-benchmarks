# Launch Benchmark Archive (140 Writing Requests)

- `requests.jsonl`: All 140 requests (`100` matched-genre `kinds` + `40` fact-dense `site` requests).
- `briefs.jsonl`: Exact `[Brief]` prompts provided to Roundhand.
- `flagship_prompts.jsonl`: Exact `ask_as_user` plain-English prompts provided to the 6 flagship chat models and `gemma-4-31b-it`.
- `human_metadata.jsonl`: Metadata, word counts, normalized SHA-256 hashes, and Pangram 4.1 verdicts for the 100 pre-2022 human reference texts (copyrighted full text omitted).
- `outputs/`: Unedited first-try outputs for every evaluated system (`roundhand-1.1-prod-raw`, `roundhand-1.1-prod-site`, `roundhand-1.1-base-raw`, `roundhand-1.0-raw`, and 6 frontier chat models).
- `pangram/verdicts.jsonl`: Full Pangram 4.1 JSON verdicts across all evaluated systems.
- `pairs/`: Verbatim 3-lab Turing judge prompt (`judge_prompt.txt`) and raw JSON judgments from Claude Opus 5.5, GPT-6.2 Sol, and Gemini 4 Carbon.
