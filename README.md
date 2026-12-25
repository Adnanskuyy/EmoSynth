# EmoSynth — Does LLM-Made Dialogue Fix Class Imbalance in Emotion Recognition?

A complete, pre-registered experiment on **MELD** (text-only emotion recognition
in conversation): generate class-targeted synthetic *Friends*-style dialogue with
an LLM, filter it with an independent judge + contamination screens, and measure
— at three doses, three seeds each — whether it lifts the minority classes a
fine-tuned encoder starves on.

**Result (test set, mean ± std over 3 seeds):**

| Training data | weighted-F1 | macro-F1 | fear | disgust | sadness |
|---|---|---|---|---|---|
| MELD train (9,989) | **0.606 ± 0.007** | 0.428 | 0.186 | 0.201 | 0.301 |
| **+ 2,444 filtered synthetic** | 0.603 ± 0.010 | **0.432 ± 0.015** | **0.227** | **0.244** | 0.285 |
| + 1,222 unfiltered (ablation) | 0.601 ± 0.017 | 0.427 | 0.215 | 0.214 | 0.287 |

**The honest one-liner:** class-targeted, filtered synthetic data lifted the two
most starved classes — **fear +4.1 and disgust +4.3 F1** — without costing
overall accuracy; sadness didn't move and the smallest dose actively hurt.
Verdict by a guardrail written before any numbers existed; mixed results
published verbatim.

Full write-up: **[experiment report](docs/superpowers/reports/2027-01-synthetic-augmentation-report.md)** ·
[design spec](docs/superpowers/specs/2026-12-07-synthetic-augmentation-design.md) ·
[execution plan](docs/superpowers/plans/2026-12-19-replan.md)

**Live demo:** **[justnan-emosynth.hf.space](https://justnan-emosynth.hf.space)** —
the arm-3 checkpoint behind a Gradio UI (Hugging Face Space on ZeroGPU; weights at
[huggingface.co/Justnan/emosynth-arm3](https://huggingface.co/Justnan/emosynth-arm3)).

## How it works

```
MELD train (9,989 real utterances, 47% neutral / 2.7% fear)
        +
deepseek-v4.1-flash  →  6,969 candidate scenes, labeled by construction
        ↓
F1–F7 filter cascade
  length · English · e5-large dedup (cos ≥ 0.95)
  test/dev contamination screens (cos ≥ 0.90 — test/dev never enter prompts)
  glm-5.3 judge, temp 0 (different model family than the generator)
        ↓  2,692 accepted → nested doses D1 ⊂ D2 ⊂ D3
        ↓
ModernBERT-base fine-tuned per arm — identical frozen config, 3 seeds,
test touched exactly once per run
```

Only the training data varies between arms — a data-centric result, not an
architecture swap. The classifier you'd deploy is the 149M-param encoder;
the LLMs are offline data tooling and never serve inference.

## Key findings (beyond the table)

- **The generator, not labeling, is the bottleneck**: dedup dropped 31–64% of
  candidates (self-repetition); the independent judge dropped only ~1% —
  by-construction prompts reliably produce emotion-readable utterances.
- **Calibration stress-test**: the frozen recipe (lr 2e-5, 5 epochs) beat 8-epoch
  and low-lr variants on dev; class-weighted loss *lost* on both macro and
  weighted F1 — the free loss knob didn't do what 2,444 dialogues did.
- **Fully reproducible**: the arms matrix ran twice, bit-identically, under
  fixed seeds (42/43/44).
- Baseline context: always-neutral ≈ 48% accuracy; text-only MELD SOTA ≈ 70
  w-F1 (context models ~65). A no-context encoder at 0.60 is in-band.

## Quickstart

```bash
uv sync                                    # torch 2.11.0+cu128, transformers 5.15.0
uv run scripts/verify_data.py              # asserts splits vs Poria et al. 2019
uv run scripts/run_baseline.py --smoke     # 2-minute end-to-end pipeline check
uv run scripts/run_matrix.py               # arms 0–4 × 3 seeds + guardrail verdict
```

Generation and filtering need an OpenAI-compatible relay endpoint (generator +
judge model names and thresholds in `config/filters.json`; credentials stay in
`.env` / local auth — never committed).

## Repository layout

```text
config/            model.json · train.json · doses.json · filters.json — all frozen
data/meld/raw/     official MELD CSVs (committed; public research dataset)
data/synthetic/    manifest.jsonl (6,969 raw) · accepted.jsonl (2,692) · doses/d{1,2,3}
src/               data · generation (relay, prompts, manifest) · filters (F1–F7) · training · eval
scripts/           verify_data · run_baseline · run_calibration · generate_pool · run_filters · run_matrix
evaluation/        results (table + 15 per-run JSONs w/ confusion matrices) · filters (funnel, margin log)
docs/superpowers/  specs / plans / reports — the experiment's paper trail
```

## Rules the experiment holds itself to

1. Test/dev splits never touch generation, few-shot, or the judge.
2. Every number is mean ± std over 3 seeds; every synthetic example traces to
   its prompt hash and few-shot source ids.
3. Identical training config across all arms — only data varies.
4. The adoption guardrail (spec §11) was written before any run; negative and
   mixed results publish verbatim.

## Credits

- **MELD**: Poria et al., *MELD: A Multimodal Multi-Party Dataset for Emotion
  Recognition in Conversations*, ACL 2019 (arXiv:1810.02508) — Friends dialogues,
  public research dataset.
- **ModernBERT-base**: Warner et al. 2024 (answerdotai).
- **multilingual-e5-large** embeddings via fastembed.
- Generator deepseek-v4.1-flash, judge glm-5.3 (different families by design).

*Lineage: my final-year project — "Developing Intrusive Thought Mechanic Using
Emotion Classification and Behavior Tree" (PENS, 2024, built at Karya Pagi
Studio) — classified player dialogue lines and switched NPC responses through
Unreal Behavior Trees, but left fear and disgust unusable on MELD. Its planned
v2 (March 2026) was never executed; after graduating I rebuilt that plan and
extended it into this controlled synthetic-data experiment, as portfolio
evidence for the Apple Developer Institute AIML program.*
