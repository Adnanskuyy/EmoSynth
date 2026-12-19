# EmoSynth — Synthetic Data Augmentation for Emotion Recognition in Conversation

Text-only ERC experiment: does class-targeted, by-construction, filtered LLM-generated
dialogue lift minority-emotion F1 on the MELD benchmark? Companion to the game-NPC
emotion pipeline (final project v2).

**Status:** Phase 0 — scaffold + Arm 0 baseline (Dec 19–23, 2026).

- **Spec (design of record):** `docs/superpowers/specs/2026-12-07-synthetic-augmentation-design.md`
- **Replan (calendar of record):** `docs/superpowers/plans/2026-12-19-replan.md`
- **Lineage:** university final project (MELD → ModernBERT → deployed classifier), planned
  March 2026 but never executed. Rebuilt post-graduation as portfolio evidence for the
  Apple Developer Institute AIML application (submit target ~Jan 10, 2027).

## Frozen decisions — locked 2026-12-19

| # | Decision | Answer |
|---|---|---|
| D1 | Scope before Jan 10 | Full experiment: baseline + 5 arms + report in the application package |
| D2 | Baseline model (spec Q1) | ModernBERT-base, utterance-only input |
| D3 | Generator (spec §5) | opencode-go relay throughout; local Ollama = emergency fallback |
| D4 | Campus deadline | None — portfolio evidence only |

## Quickstart

```bash
uv sync                          # torch 2.11.0+cu128, transformers 5.15.0 (matches InternAI's cache)
uv run scripts/verify_data.py    # check MELD splits against spec §2 ground truth
uv run scripts/run_baseline.py --smoke   # tiny end-to-end pipeline check (~2 min)
uv run scripts/run_baseline.py           # Arm 0: MELD train, 3 seeds, mean±std
```

## Layout

```text
config/          model.json · train.json · doses.json · filters.json (frozen)
data/meld/raw/   official MELD train/dev/test CSVs (committed — public research dataset)
data/synthetic/  manifest + accepted pool (committed — reproducibility)
src/data/        MELD loaders + verification
src/training/    frozen training loop (spec §8) — identical across all arms
src/eval/        weighted/macro/per-class F1, confusion matrices
src/generation/  Phase 1: prompt builder, relay adapter, manifest writer
src/filters/     Phase 1: F1–F7 cascade with funnel logging
scripts/         verify_data · run_baseline · (Phase 1–2: generate_pool, run_matrix, build_report)
evaluation/      results CSVs/JSON + filter reports (committed)
docs/superpowers/  specs / plans / reports
```

## Rules of the house (spec §3)

1. Test/dev splits never touch generation, few-shot, or the judge — radioactive.
2. Every arm runs 3 seeds (42/43/44); every reported number is mean±std.
3. Identical training config across all arms — the ONLY variable is training data.
4. Negative results are kept and published verbatim.
5. Adoption guardrail (spec §11) was written before any numbers exist.
