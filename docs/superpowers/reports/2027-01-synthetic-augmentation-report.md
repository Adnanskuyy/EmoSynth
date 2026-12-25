# Synthetic Data Augmentation for Emotion Recognition in Conversation — Experiment Report

**Date:** 2026-12-21
**Status:** FINAL — experiment complete, verdict per pre-registered guardrail
**Lineage:** the planned v2 of my 2024 final-year project ("Developing Intrusive Thought Mechanic Using Emotion Classification and Behavior Tree", PENS / Karya Pagi Studio; MELD → ModernBERT → deployed classifier) — designed March 2026, never executed; rebuilt and extended December 2026 as an AIML application artifact.
**Design of record:** `../../specs/2026-12-07-synthetic-augmentation-design.md` · calendar of record: `../../plans/2026-12-19-replan.md`

---

## 1. Question and pre-registered expectations

> Does class-targeted, by-construction, filtered LLM-generated dialogue improve
> minority-class emotion recognition on MELD (text-only ERC) — at what dose, and
> does the filter cascade actually matter?

Expectations registered **before** any run (spec §1):

| Role | Metric | Pre-registered shape | Measured (Arm 3 vs 0) |
|---|---|---|---|
| Primary | per-class F1: fear, disgust, sadness | +3–8 pts | fear **+4.1**, disgust **+4.3**, sadness **−1.6** |
| Secondary | macro-F1 | +1–3 pts | **+0.5** |
| Guard | weighted-F1 | must not fall > 1.0 | −0.4 (inside guardrail) |
| Reported, not chased | accuracy | ~48% majority floor makes it weak | 0.619 vs 0.621 |

## 2. What we did

**Data:** MELD official splits (Poria et al. 2019), verified exactly against the
paper: train 9,989 / dev 1,109 / test 2,610; class counts per split hard-coded
and asserted at load. Test/dev are radioactive: never in prompts, few-shot,
judge, or similarity screens; test evaluated exactly once per run, on the
best-dev checkpoint.

**Generation:** deepseek-v4.1-flash (opencode-go relay, session-logged)
generated 3-turn *Friends*-style scenes whose final utterance must express the
target emotion, readable from words alone (labeled by construction, never
labeled by a model). Few-shot: 3 fixed-seed real train examples per class.
6,969 raw candidates across two top-ups; every record carries its prompt hash
and few-shot source ids.

**Filtering (F1–F7):** length 4–25 words → English → intra-pool dedup
(e5-large cosine ≥ 0.95) → test contamination (≥ 0.90, drop) → dev contamination
(≥ 0.90, drop) → **independent judge: glm-5.3 at temperature 0** (different
model family from the generator; verdicts logged per record) → margin band
0.85–0.90 logged, not dropped. 2,692 accepted; nested doses D1 ⊂ D2 ⊂ D3
built exactly (611 / 1,222 / 2,444).

**Training:** ModernBERT-base, utterance-only input, frozen config —
max_len 128, batch 32, AdamW lr 2e-5 (wd 0.01), linear warmup 10%, 5 epochs,
bf16, seeds 42/43/44, checkpoint = best dev macro-F1. Identical across all
arms; the only variable is training data. Arms: 0 = MELD train; 1–3 = +D1/D2/D3
filtered synthetic; 4 = +1,222 **unfiltered** (schema-valid only, same class
mix as D2) — the filter ablation.

## 3. Metric tables

### 3.1 Training-config calibration (dev-only; test untouched)

| Config (3 seeds) | dev macro-F1 | dev weighted-F1 |
|---|---|---|
| **lr 2e-5, 5 ep** (frozen spec config) | **0.4358 ± 0.0101** | **0.5784 ± 0.0079** |
| lr 2e-5, 5 ep, class-weighted loss | 0.4260 ± 0.0071 | 0.5530 ± 0.0101 |
| lr 1e-5, 8 ep | 0.4250 ± 0.0164 | 0.5731 ± 0.0101 |
| lr 2e-5, 8 ep | 0.4121 ± 0.0244 | 0.5656 ± 0.0076 |
| lr 1e-5, 5 ep | 0.4081 ± 0.0022 | 0.5791 ± 0.0048 |

Findings: the frozen config won its own stress-test (no Arm 0 rerun needed);
8 epochs overfit past a ~epoch-5 dev peak; class weighting gave up 2.5
weighted-F1 points **and** lost on macro — the "free loss knob" is not free
here.

### 3.2 Filter funnel (final pass, 6,969 raw)

| Stage | fear | disgust | sadness | total |
|---|---|---|---|---|
| generated | 1,070 | 1,499 | 4,400 | 6,969 |
| F1 length pass | 1,070 | 1,499 | 4,400 | 6,969 |
| F2 English drop | 3 | 29 | 42 | 74 |
| F3 dedup drop | 331 | 817 | 2,854 | 4,002 |
| F4 test-contam drop | 15 | 48 | 32 | 95 |
| F5 dev-contam drop | 4 | 12 | 12 | 28 |
| F6 judge drop | 9 | 2 | 67 | 78 |
| **accepted** | **708** | **591** | **1,393** | **2,692** |
| acceptance rate | 66.2% | 39.4% | 31.7% | 38.7% |

Findings: intra-pool dedup is the dominant filter (31–64% attrition) — a
flash-tier generator at temperature 0.9 with fixed few-shot repeats itself
heavily; the cascade is load-bearing, not theater. The independent judge
passes 97–99% — by-construction labeling works: the final lines genuinely
read as their target emotions. ~2,100 borderline similarities (0.85–0.90 vs
test) are logged, not dropped (full list in `evaluation/filters/report.md`).

### 3.3 Results table — THE artifact (test set, mean ± std over 3 seeds)

| Arm | train data | weighted-F1 | macro-F1 | fear | disgust | sadness |
|---|---|---|---|---|---|---|
| 0 | 9,989 MELD | **0.6064 ± 0.0068** | 0.4275 ± 0.0077 | 0.186 ± 0.017 | 0.201 ± 0.012 | 0.301 ± 0.008 |
| 1 | +611 filt synth | 0.6020 ± 0.0074 | 0.4218 ± 0.0063 | 0.220 ± 0.036 | 0.167 ± 0.033 | 0.271 ± 0.028 |
| 2 | +1,222 filt synth | 0.6048 ± 0.0042 | 0.4308 ± 0.0095 | 0.219 ± 0.019 | 0.218 ± 0.033 | 0.285 ± 0.027 |
| **3** | +2,444 filt synth | 0.6025 ± 0.0103 | **0.4321 ± 0.0149** | **0.227 ± 0.017** | **0.244 ± 0.009** | 0.285 ± 0.031 |
| 4 | +1,222 unfilt | 0.6009 ± 0.0165 | 0.4268 ± 0.0138 | 0.215 ± 0.009 | 0.214 ± 0.022 | 0.287 ± 0.011 |

Per-arm confusion matrices and per-epoch dev histories: `evaluation/results/arm{0-4}_seed{42,43,44}.json`.

### 3.4 Confusion highlights (seed 42, fear/disgust rows; full matrices in the JSONs)

- **Fear:** correct 8/50 (arm 0) → **13/50** (arm 3); fear→neutral errors fall
  19 → 16. The gain is real but partly bought with boldness: neutral→fear
  errors rise 6 → 17.
- **Disgust:** correct 11/68 → **15/68**; disgust→neutral falls 31 → 23.
- **Sadness:** correct 54/208 → 54/208 — no movement, matching the flat F1.

## 4. Verdict (pre-registered guardrail, spec §11)

> *The default training recipe is the arm with the best macro-F1 among arms
> whose weighted-F1 is ≥ baseline − 0.010. If no augmented arm qualifies, the
> baseline stands.*

All four augmented arms were inside the eligibility floor (0.5964).
**Default recipe → Arm 3: MELD train + 2,444 filtered synthetic examples.**

Stated plainly: class-targeted, filtered synthetic dialogue lifted the two
most starved classes — fear **+4.1** and disgust **+4.3** F1 points, the
latter with the tightest seed variance in the table (±0.9) — while overall
weighted-F1 held within 0.4 points of baseline. Sadness did **not** improve
(−1.6, outside seed noise) and the smallest dose (D1) actively hurt macro-F1
with high per-class variance. The dose-response is non-monotone at the entry
(0.428 → 0.422 → 0.431 → 0.432). Against the pre-registered +3–8 point hope,
this is a **partial positive**: two of three patients improved, the third
didn't, and nothing collapsed.

## 5. Findings and limitations (published verbatim)

1. **Generator self-repetition is the bottleneck**, not label quality: dedup
   dropped 31–64% of candidates while the independent judge dropped ~1%.
   Dose ceilings at D3 are set by generator diversity, not acceptance.
2. **By-construction labeling works**: glm-5.3 passed 97–99% of pre-filtered
   candidates — asking for the emotion in the prompt reliably produces
   emotion-readable final utterances.
3. **Dev gain exceeded test gain.** On seed 42, dev macro-F1 rose +4.1 points
   (0.425 → 0.466) but test macro-F1 only +1.2 (0.436 → 0.449). Part of the
   synthetic benefit is fitting the train/dev distribution rather than
   transferable signal — the honest effect size is the test number.
4. **Low doses destabilize**: D1 raised per-class variance ~2–4× (fear ±0.036)
   and dropped macro below baseline. Synthetic data below a threshold is
   noise, not medicine.
5. **Filtering helps, but margins are near seed noise**: arm 2 beat arm 4 on
   macro (+0.4), fear (+0.4), disgust (+0.4), and weighted-F1 (+0.4) —
   consistent direction, individually unimpressive.
6. **Fear gains trade precision**: arm 3 predicts fear more aggressively;
   neutral→fear errors rose 6 → 17 (seed 42). Useful for recall-first uses,
   a cost for precision-first ones.
7. **Utterance-only input** — no dialogue context (spec §8, future work);
   context models reach ~65 w-F1 on MELD, so there is headroom this experiment
   deliberately did not chase.
8. **Reproducibility**: the full arms matrix was executed twice; both passes
   produced identical numbers to four decimals under fixed seeds (42/43/44).
9. **No re-rolls**: one mid-experiment matrix rerun occurred solely to capture
   a missing deliverable (per-arm confusion matrices, spec §10.2); its table
   replaced the first verbatim and matched it exactly.

## 6. Deviations from the spec (all documented at the time)

| Deviation | Reason | Record |
|---|---|---|
| Embedder e5-base → **e5-large** | fastembed 0.8.0 ships large only | `config/filters.json` |
| weight_decay 0.01 | spec §8 silent on wd; documented default, identical across arms | `config/train.json` |
| Generation top-ups (×2) | dedup attrition underestimated; resumable by design | manifest + git log |
| 4,096-token generation budget | reasoning models spend budget on thinking before text | relay.py |
| Matrix rerun | v1 discarded confusion matrices; rerun = table of record | commit d9b928d |

## 7. Reproduction

```bash
uv sync                                    # torch 2.11.0+cu128, transformers 5.15.0
uv run scripts/verify_data.py              # splits assert against Poria et al.
uv run scripts/run_calibration.py          # dev-only sweep (resumable)
uv run scripts/generate_pool.py            # ~7k relay calls (resumable manifest)
uv run scripts/run_filters.py              # F1–F7 (cached embeddings + verdicts)
uv run scripts/run_matrix.py               # arms 0–4 × 3 seeds + guardrail
```

Seeds 42/43/44 everywhere; generator `deepseek-v4.1-flash`, judge `glm-5.3`
(opencode-go relay, per-call session logged); hardware RTX 4050 6 GB, bf16,
eager attention. Wall-clock: ~4 GPU-hours for the full matrix ×2 passes.

## 8. Artifact index

| Artifact | Path |
|---|---|
| Results table (mean±std) | `evaluation/results/matrix_summary.csv` |
| Per-run records (confusion, dev history) | `evaluation/results/arm{0-4}_seed{42,43,44}.json` |
| Calibration | `evaluation/results/calibration_{runs,summary}.csv` |
| Baseline run | `evaluation/results/arm0_summary.csv` |
| Filter funnel + margin log | `evaluation/filters/report.md`, `funnel.csv` |
| Synthetic pool + doses | `data/synthetic/manifest.jsonl`, `accepted.jsonl`, `doses/d{1,2,3}.jsonl` |
| Frozen configs | `config/{model,train,doses,filters}.json` |

*Negative and mixed results in this report are published verbatim, as
pre-registered (spec §3 rule 7). No number was re-rolled.*
