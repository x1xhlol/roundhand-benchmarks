# Controlled Instruction-Tuning Ablation (`Gemma 4 31B`)

Holds base architecture (`Gemma 4 31B`), SFT dataset (`21,648` curated pre-2022 documents), LoRA hyperparameters (`r=128, alpha=128, lr=8e-5, seed=42, ep0.75`), evaluation prompts (`140` launch-bench requests), decoding parameters, and all three evaluators constant across six configurations plus the 100-piece human reference baseline.

- `summary.json`: Consolidated metrics for all 6 stages + People.
- `outputs/`: Unedited JSONL generations for every evaluated stage.
- `scores/`: Pangram 4.1 verdicts, 3-lab blind Turing pair summaries & raw judgments, and blind editorial quality JSONs.
- `scripts/`: Sanitized FSDP LoRA training and evaluation scripts.
