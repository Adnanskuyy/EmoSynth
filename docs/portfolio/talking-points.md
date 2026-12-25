# Talking points — EmoSynth

Prepared 2026-12-25 for the AIML interview window (Feb 15–26).
Every number here traces to `docs/superpowers/reports/2027-01-synthetic-augmentation-report.md`
§3 (raw CSV: `evaluation/results/matrix_summary.csv`; per-seed paired diffs below were
recomputed from `evaluation/results/matrix_runs.csv`).

## 60–90 second pitch (~190 words)

Most emotion-recognition benchmarks are dominated by neutral and joy; the rare classes get
starved. I ran a pre-registered experiment on MELD asking whether class-targeted,
LLM-generated, filtered dialogue can fix that. I generated ~7,000 short *Friends*-style
scenes with deepseek-v4.1-flash, each labelled by construction — the prompt demands the
target emotion in the final utterance — then ran a seven-stage filter cascade: length,
language, dedup, test and dev contamination screens, and an independent judge from a
different model family. 2,692 survived. I then trained ModernBERT-base at three nested
doses — 611, 1,222, 2,444 examples — plus an unfiltered ablation at the middle dose,
three seeds per arm, identical training config, test touched once. A guardrail written
before any numbers existed picked arm 3, the 2,444 filtered set, as the default recipe.
Fear rose 4.1 and disgust 4.3 F1 while weighted-F1 held within 0.4 points of baseline;
sadness did not move (−1.6), and the smallest dose actively hurt. Macro-F1 moved only
+0.5 — an honest partial positive. The dose curve is not monotone, filtering helps only
slightly more than seed noise, and all of it is published, including the parts that miss
the pre-registered hope.

## Numbers cheat sheet — test set, mean ± std over seeds 42/43/44

| Arm | Training data | weighted-F1 | macro-F1 | fear | disgust | sadness |
|---|---|---|---|---|---|---|
| 0 | 9,989 MELD | 0.6064 ± 0.0068 | 0.4275 ± 0.0077 | 0.186 ± 0.017 | 0.201 ± 0.012 | 0.301 ± 0.008 |
| 1 | +611 filtered (D1, 0.5×) | 0.6020 ± 0.0074 | 0.4218 ± 0.0063 | 0.220 ± 0.036 | 0.167 ± 0.033 | 0.271 ± 0.028 |
| 2 | +1,222 filtered (D2, 1×) | 0.6048 ± 0.0042 | 0.4308 ± 0.0095 | 0.219 ± 0.019 | 0.218 ± 0.033 | 0.285 ± 0.027 |
| **3** | **+2,444 filtered (D3, 2×)** | 0.6025 ± 0.0103 | **0.4321 ± 0.0149** | **0.227 ± 0.017** | **0.244 ± 0.009** | 0.285 ± 0.031 |
| 4 | +1,222 **unfiltered** (ablation) | 0.6009 ± 0.0165 | 0.4268 ± 0.0138 | 0.215 ± 0.009 | 0.214 ± 0.022 | 0.287 ± 0.011 |

Guardrail eligibility floor = baseline weighted-F1 − 1.0 pt = 0.6064 − 0.0100 = **0.5964**.
All four augmented arms clear it.

Other numbers worth knowing cold: 6,969 raw candidates → 2,692 accepted (38.7%);
judge pass 97–99%; dedup dropped 4,002 (31–64% per class); contamination screens dropped
95 test + 28 dev; calibration dev macro-F1 winner = frozen config 0.4358 (class-weighted
loss 0.4260, lr 1e-5/8ep 0.4250, lr 2e-5/8ep 0.4121, lr 1e-5/5ep 0.4081);
full matrix ran twice bit-identically; ~4 GPU-hours for the full matrix (both passes)
on an RTX 4050 6 GB.

## Defense 1 — the dose-response

- **Dose ladder.** 0.5× / 1× / 2× MELD's train minority counts: fear 268 → +134 / 268 / 536;
  disgust 271 → +136 / 271 / 542; sadness 683 → +341 / 683 / 1,366. Nesting is exact
  (D1 ⊂ D2 ⊂ D3 from one accepted pool) → 611 / 1,222 / 2,444 added; D3 adds ≈24% to
  train size, the deliberate ceiling.
- **What the data shows** (arm 1 → 2 → 3, baseline 0.4275 macro):
  macro 0.4218 → 0.4308 → 0.4321 · fear 0.2199 → 0.2192 → 0.2268 ·
  disgust 0.1665 → 0.2180 → 0.2440 · sadness 0.2706 → 0.2851 → 0.2846.
- **The honest read:** the curve is **non-monotone at the entry**. D1 (611) dropped macro
  below baseline (−0.6 pt) and blew up per-class variance 2–4× (fear ±3.6 pts vs ±1.7
  baseline; disgust 0.167 = −3.5 pts **below** baseline). From D2 → D3 the ordering is
  right on macro and disgust (fear is flat from D1 to D2, then rises at D3). So the claim
  is not "more is always better" — it is "below a threshold synthetic data is noise, and
  the gains concentrate in disgust/fear at the top dose". D4+ is future work.
- **"Is +0.5 macro just noise?"** Per-seed arm3−arm0 differences: macro +1.2, −0.4, +0.5
  (mean +0.45 ± 0.83) → yes, the macro gain is inside seed noise; I don't lean on it.
  The case rests on the two per-class gains, which are consistent across seeds:
  fear +5.0, +2.9, +4.4 (mean +4.1 ± 1.1) and disgust +3.9, +4.7, +4.2 (mean +4.3 ± 0.4 —
  the tightest cell in the table). Sadness −0.9, −4.8, +0.8 (mean −1.6 ± 2.9) → not a
  reliable move; I report it as "did not improve".
- **Why D1 hurt:** the smallest dose changes the priors least while adding the most
  per-example noise — and each seed landed differently (macro per-seed −2.2, +0.04, +0.4
  vs baseline). Low dose = variance, not signal.

## Defense 2 — the filter ablation (Arm 4 vs Arm 2)

- **Design.** Arm 4 = same count as D2 (**1,222**), same class mix, but schema-valid only —
  i.e. before the F1–F7 cascade. Arm 2 vs 4 at fixed dose isolates the cascade.
- **Result.** Filtered beats unfiltered on 4 of 5 metrics, all by ~0.4 pt:
  weighted 0.6048 vs 0.6009 · macro 0.4308 vs 0.4268 · fear 0.2192 vs 0.2150 ·
  disgust 0.2180 vs 0.2141 · sadness 0.2851 vs 0.2870 (−0.2).
- **The honest read:** paired per-seed differences flip sign on macro (+2.2, −0.7, −0.3
  pts; mean +0.4 ± 1.6) → **direction consistent, effect near seed noise**. I claim
  "filtering helps modestly", not "filtering produced a significant gain".
- **What the cascade did do, measurably:** dedup (e5-large cosine ≥ 0.95) removed 4,002
  of 6,969 candidates (31–64% per class) — the flash-tier generator repeats itself, the
  real bottleneck; the contamination screens removed 95 test + 28 dev near-matches that
  could have inflated or invalidated the test numbers; the independent judge (glm-5.3,
  temp 0, different family) passed 97–99% — by-construction labelling works. ~2,100
  borderline (0.85–0.90) similarities were logged, not dropped.
- **"So is filtering worth it?"** Yes as hygiene and as cost control (dedup alone shrinks
  the pool by a third to two-thirds); but the measured quality gain at fixed dose is
  small, and I say that. Without arm 4 the result would have confounded filter with dose.
- **What's missing (own it):** no naive-oversampling arm (duplicating real minority
  rows), so I can't claim the gain is specific to *synthetic* data versus any rebalance.
  Class-weighted loss was the calibration side-arm and it lost on both metrics
  (macro 0.426 vs 0.436, wF1 0.553 vs 0.578).

## Defense 3 — the measured-best adoption rule

- **The rule (spec §11, written before any numbers existed):** the default training recipe
  is the arm with the **best macro-F1 among arms whose weighted-F1 ≥ baseline − 1.0 pt**;
  if none qualifies, the baseline stays and the negative result is published.
- **Application:** floor 0.5964; all four augmented arms eligible (weighted-F1
  0.6009–0.6048); best macro among them = arm 3, 0.4321 → **default recipe = MELD +
  2,444 filtered synthetic**.
- **Where else it was used:** the dev-only calibration picked the original config
  (lr 2e-5, 5 epochs) over 8-epoch and low-lr variants — and over class-weighted loss,
  the "obvious" imbalance answer, which lost on both metrics. The data picked, not me.
  Same rule as InternAI ("the default retriever must be the measured best").
- **"Adopted ≠ big effect."** Yes — the rule makes the *choice* reproducible, not the
  effect large. Effect size stated plainly: fear +4.1, disgust +4.3, macro +0.5 (in noise),
  wF1 −0.4 (inside the guardrail), sadness −1.6.
- **Why trust it:** test touched once per run (checkpoint = best dev macro-F1); 15 runs
  pre-declared; fixed seeds 42/43/44; the full matrix executed twice and reproduced to
  4 decimals; no re-rolls — the one mid-experiment rerun was to capture the missing
  confusion matrices and matched the first table exactly.

## Other likely questions

- **Why MELD / why ModernBERT-base / utterance-only?** MELD is the standard ERC benchmark
  (Poria et al. 2019, official splits verified against the paper: 9,989 / 1,109 / 2,610).
  ModernBERT-base, utterance-only input was frozen in the design and keeps this a
  **data-centric** result: only the training data varies across arms, never architecture.
  Context models reach ~65 w-F1 → headroom I deliberately did not chase (future work).
- **0.60 w-F1 vs SOTA 0.70 — why low?** Text-only, no-context encoders run 63–67 on MELD
  (EmoBERTa 65.6, DialogueCRN 65.8, COSMIC 64.3); my 0.606 baseline is in that band for a
  low-budget reproduction. SOTA uses context, audio and larger models. Also test majority
  floor ≈48% and neutral:minority 25:1.
- **Why macro-F1 headline?** weighted-F1 is dominated by neutral/joy; macro weights the
  starved classes equally — which is the question. Both are reported, plus accuracy
  (0.619 vs 0.621) which is weak because of the 48% floor.
- **Fear gain = boldness?** Seed 42 confusion: fear correct 8/50 → 13/50, fear→neutral
  19 → 16, but **neutral→fear errors rose 6 → 17**. Real recall gain, paid for in
  precision — good for recall-first uses, a cost for precision-first ones.
- **Why didn't sadness move?** Sadness is the largest of the three (683 train; 1,393
  accepted at 31.7% acceptance — lowest) and its F1 is flat at 0.285 vs 0.301 baseline.
  Possibly the LLM's sadness utterances are close to what the model already learns;
  untested hypothesis, reported as a null.
- **What would you do differently?** (1) generator diversity before dose — dedup attrition
  says a single flash-tier generator at temp 0.9 is the ceiling; (2) add a naive
  oversampling control; (3) more seeds — 3 gives wide stds; (4) context input.
- **Deviations from spec (report §6):** embedder e5-base → e5-large (fastembed 0.8.0 ships
  large only); weight decay 0.01 documented; 2 generation top-ups; 4,096-token budget for
  reasoning models; the matrix rerun.
- **Cost / time:** 22-day build from scaffold to final report (Dec 7 → Dec 21);
  ~4 GPU-hours for the full matrix (both passes) on a 6 GB RTX 4050; generation =
  ~7k relay calls.

## Live demo

**https://justnan-emosynth.hf.space** — Gradio on a Hugging Face ZeroGPU Space running the
arm-3 checkpoint (`huggingface.co/Justnan/emosynth-arm3`, unmodified fp32 export;
Space repo `huggingface.co/spaces/Justnan/emosynth`).

- Type an English utterance → 7-class distribution (anger, disgust, fear, joy, neutral,
  sadness, surprise). The examples in the UI come from the local demo set.
- Warm call ~1.8 s; first call after idle is a ~8 s ZeroGPU cold start — say so before
  clicking, don't let it look broken.
- Good demo utterances: "Oh my God, she actually said yes! I can't stop smiling!" (joy) ·
  "You did WHAT with my sandwich?! I literally labeled it!" (anger) ·
  "The meeting moved to 3pm in conference room B." (neutral).
- If the Space is unreachable in an interview: fall back to the report tables +
  `evaluation/results/*.json`, then offer to run the local demo (`uv run python app.py`,
  `models/arm3`).
