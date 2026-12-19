# Synthetic Data Augmentation for Emotion Recognition in Conversation — Experiment Design

**Date:** 2026-12-07
**Status:** DRAFT v1 — executable as written; three open questions carry defaults so nothing blocks (§14)
**Owner:** Adnan
**Lineage:** final project v2 (BERT + MELD + game NPC dialogue). Baseline must stay comparable to the thesis model (§4).
**Sibling tooling:** `C:\Dev\03_Projects\InternAI` — embedding stack (multilingual-e5), eval CLI pattern, report discipline.
**Execution note:** task-by-task implementation fits the superpowers workflows (`subagent-driven-development` / `executing-plans`). Checkboxes land in a `docs/superpowers/plans/` file when execution starts.

---

## 1. Research question

> Does class-targeted, by-construction, filtered LLM-generated synthetic dialogue improve
> minority-class emotion recognition on MELD (text-only ERC) — at what dose, and does the
> filter cascade actually matter?

| Role | Metric | Success shape |
|---|---|---|
| **Primary** | per-class F1 on fear, disgust, sadness (MELD test) | +3–8 pts over baseline |
| Secondary | macro-F1 | +1–3 pts |
| Guard | weighted-F1 | must not fall > 1.0 below baseline |
| Reported, not chased | accuracy | ~48% majority floor makes it near-meaningless |

Honest prior, stated before any run: weighted-F1 moves ±1 (it is dominated by neutral/joy);
the deliverable is the minority-class dose-response table. A negative result is a valid result
and is published verbatim — no re-rolls until a win.

## 2. Ground truth (fixed facts, not re-derived)

MELD official splits (Poria et al. 2019, `arxiv.org/abs/1810.02508`):

| | train | dev | test |
|---|---|---|---|
| Utterances | 9,989 | 1,109 | 2,610 |
| Dialogues | 1,038 | 114 | 280 |

Train class counts: neutral 4,710 (47.15%) · joy 1,743 · surprise 1,205 · anger 1,109 ·
sadness 683 · disgust 271 · fear 268. Majority:minority ≈ 18:1 in train, **25:1 in test**
(1,256 neutral vs 50 fear); fear+disgust < 5% of test. Average utterance ≈ 8 words.
Reference band (MELD test, weighted-F1): SOTA ~70.4 (PRC-Emo 2025); text/context models
63–67 (EmoBERTa 65.61, DialogueCRN 65.77, COSMIC 64.28). A BERT-family baseline in the
low-to-mid 60s is normal, not a failure.

**The test split is radioactive.** It never enters a prompt, a few-shot seed, an example
pool, or any similarity "before dropping" step. Dev is used for checkpoint selection only.
MELD is famous enough that any large generator has likely memorized chunks of it — this is
why the contamination screen (§6 F4/F5) is mandatory, not optional.

## 3. Non-negotiable rules

1. Test/dev never touch generation, few-shot, or the judge.
2. Every arm runs 3 seeds (42, 43, 44); every reported number is mean±std.
3. Identical training config across all arms — the ONLY variable is training data.
4. All synthetic examples trace to their prompt (manifest, §5).
5. Every filter drop is logged with a reason (§6).
6. One results table (§10). The verdict rule (§11) is written before the numbers exist.
7. Negative results are kept and published.

## 4. Arm 0 — baseline rebuild

- Model: **Q1 ANSWERED (2026-12-19): ModernBERT-base, utterance-only input (no dialogue
  context)** — per `FinalProject/Planning.md` + README, the thesis docs of record. No trained
  config ever existed to port (Q3 answered); Arm 0 builds it fresh and it is the frozen baseline.
- Re-running the baseline matters: the delta we measure is against *our own* rebuilt number
  with the same architecture — a data-centric result, not an architecture swap.
- Output: weighted-F1, macro-F1, per-class F1, confusion matrix (test), mean±std over seeds.

## 5. Generation design

**By construction, never by labeling.** The prompt demands a labeled artifact:

> Write a short exchange in the style of a *Friends* scene (3 turns). The FINAL utterance
> must be spoken by the second character and must express **{EMOTION}** — the emotion should
> be readable from the words themselves, not stage directions. Final utterance: 4–15 words,
> casual spoken American English.

- Few-shot: 3 real **train-split** examples of the target class, sampled with a fixed seed;
  their `source_ids` are recorded in the manifest.
- Target classes: **fear, disgust, sadness** — the three patients. Neutral and joy get nothing.
- Temperature 0.8–1.0; one scene = one candidate; overproduce ~2× the accepted target to
  survive filter attrition.
- Output schema (JSONL, one line per candidate):

```json
{"synthetic_id": "syn-fear-000042", "target_emotion": "fear", "scene": "...",
 "utterance": "...", "few_shot_source_ids": ["bukhari:..."], "generator": "qwen2.5:7b-instruct@ollama",
 "prompt_hash": "sha256:...", "created_at": "2026-12-20T21:14:03Z"}
```

**Dose ladder (accepted, post-filter, nested subsets — D1 ⊂ D2 ⊂ D3):**

| Dose | fear (268) | disgust (271) | sadness (683) | total added |
|---|---|---|---|---|
| D1 = 0.5× | +134 | +136 | +341 | **611** |
| D2 = 1× | +268 | +271 | +683 | **1,222** |
| D3 = 2× | +536 | +542 | +1,366 | **2,444** |

D3 adds ≈ 24% to train size — the deliberate ceiling; higher doses shift the whole
distribution and are future work, not this experiment.

**Generator options** (document model + version + full prompts in-repo either way):
(a) local Ollama, 7–8B-class instruct model — free, fully reproducible, slower;
(b) configured API provider — faster; log provider/model/version; keys live in `.env` only.
**Decided 2026-12-19: configured relay (opencode-go) throughout — faster.** Local Ollama is the
emergency fallback, not the default. Provider/model/version logged either way; reproducibility
stays part of the story.

## 6. Filter cascade (ordered, all stages logged)

| # | Filter | Rule | Rationale |
|---|---|---|---|
| F1 | Schema/length | non-empty utterance, 4–25 words, scene present | malformed output |
| F2 | Language | English detector pass | MELD is English |
| F3 | Intra-pool dedup | cosine ≥ 0.95 within synthetic pool → drop | generator repetition |
| F4 | **Test contamination screen** | cosine ≥ 0.90 vs any test utterance → **drop** | memorization guard |
| F5 | Dev contamination screen | cosine ≥ 0.90 vs any dev utterance → drop | selection-integrity guard |
| F6 | **Emotion verification (judge)** | independent LLM at temp 0 returns `{reads_as_E: yes/no, strongest_emotion}` → drop if `no` or `strongest ≠ E` | by-construction labels still need the "does it read as E" check |
| F7 | Margin log | borderline 0.85–0.90 similarities logged, not dropped | transparency |

- Embeddings: `multilingual-e5-base` (sentence-transformers/fastembed — the InternAI stack).
- The judge should preferably be a **different model family** from the generator
  (self-judging correlates errors). Judge identity + version logged.
- Output: `evaluation/filters/report.md` — funnel counts per class with drop reasons.

## 7. Arms matrix

| Arm | Training data | What it proves |
|---|---|---|
| 0 | MELD train | rebuilt baseline |
| 1 | train + D1 filtered | dose entry |
| 2 | train + D2 filtered | dose mid |
| 3 | train + D3 filtered | dose ceiling |
| 4 | train + D2 **unfiltered** (schema-valid only, pre-cascade) | **does the filter matter** — the ablation that makes the study honest |

5 arms × 3 seeds = 15 runs. Identical config everywhere.

## 8. Training protocol (frozen)

- Input: utterance text only (per Q1 default; context windows = future work).
- `max_len` 128 · batch 32 · lr 2e-5 (AdamW) · linear warmup 10% · 5 epochs ·
  eval each epoch on dev · checkpoint = best dev macro-F1 · test touched **once** at the end.
- Seed control: `random`, `numpy`, `torch` (+ CUDA where applicable), data shuffling seeded.
- fp16/bf16 allowed if stable on the local GPU (RTX-class, CUDA 12.8 toolchain already used by InternAI).
- Budget estimate: BERT-base, 10k–12.5k examples × 5 epochs → tens of minutes per run on the
  local GPU; the whole matrix is one–two evenings of GPU time. Generation (~5k raw calls) is
  the longer pole: a few hours via API or overnight local.

**Calibration addendum (2026-12-19):** a one-time, dev-set-only sweep (lr 2e-5/1e-5 ×
epochs 5/8, plus a class-weighted-loss side-arm) runs before the arms matrix. The grid
winner — selected by mean dev macro-F1 over 3 seeds — becomes the frozen config for ALL
arms; Arm 0 is rerun under it if it differs from the original run. The class-weight arm is
a reported side-comparison (loss-centric vs data-centric imbalance handling) and is never
eligible as the arms config. The test set is NOT evaluated during calibration; it is
touched once, on the frozen config's Arm 0. Pre-calibration Arm 0 (lr 2e-5, ep 5) is
archived at commit d2af6ab.

## 9. Calendar (coexists with SKD prep — GPU runs are async)

| Phase | Window | Deliverable |
|---|---|---|
| 0 — scaffold + baseline | Dec 8–14 | repo skeleton, MELD ingestion, Arm 0 (3 seeds) |
| 1 — generate + filter | Dec 15–28 | accepted pool (D3), filter funnel report, contamination report |
| 2 — matrix | Dec 29–Jan 7 | 15 runs, results table |
| 3 — report | Jan 8–9 | experiment report + README v2, ready to link in the AIML package |

AIML application submission target: ~Jan 10 (deadline Feb 1). Interview window Feb 15–26 —
the results table lands with weeks of margin.

## 10. Reporting deliverables

1. **Results table** (the artifact): rows = arms 0–4; columns = weighted-F1, macro-F1,
   F1-fear, F1-disgust, F1-sadness; every cell mean±std over 3 seeds.
2. Confusion matrix per arm (seed-median).
3. Filter funnel: candidates → F1..F6 counts per class.
4. Contamination report: # dropped at F4/F5, cosine distributions, F7 borderline list.
5. Written at `docs/superpowers/reports/2027-01-synthetic-augmentation-report.md`,
   InternAI report style (what we did / metric tables / verdict / carry-over findings).

## 11. Adoption guardrail (decided in advance)

> The default training recipe is the arm with the best macro-F1 **among arms whose
> weighted-F1 is ≥ baseline − 1.0**. If no augmented arm qualifies, the baseline stands and
> the negative result is published as the finding.

Same pattern as InternAI's "default retriever must be the measured best" rule.

## 12. Repo skeleton (target state)

```
EmoSynth/
├── README.md
├── pyproject.toml            # uv, torch cu128 index (InternAI pattern)
├── config/
│   ├── model.json            # Q1 answer / default, frozen
│   ├── doses.json            # D1/D2/D3 per-class targets
│   └── filters.json          # thresholds, embedder, judge identity
├── data/meld/raw/            # train/dev/test CSVs (public research dataset, committed)
├── data/synthetic/           # manifest + accepted pool (committed — reproducibility)
├── src/
│   ├── data/                 # MELD loaders, dose subset builder
│   ├── generation/           # prompt builder, generator adapters (ollama/api), manifest writer
│   ├── filters/              # F1–F7 cascade, funnel logger
│   ├── training/             # frozen train loop, seeding, checkpoint selection
│   └── eval/                 # metrics (weighted/macro/per-class), confusion matrices, table builder
├── scripts/                  # run_baseline.py, generate_pool.py, run_matrix.py, build_report.py
├── evaluation/
│   ├── results/              # per-run CSVs + the results table (committed)
│   └── filters/report.md
└── docs/superpowers/{specs,plans,reports}/
```

## 13. Game integration — explicitly out of scope for this spec

- **Engine decision: Unreal stays.** No engine switch before the AIML cycle closes — the
  engine is invisible to reviewers, the ML experiment is the substance, and Unreal behavior
  trees are already the proven path. Unity revisit = post-interviews, if wanted for its own sake.
- Deployment packaging (post-experiment): FastAPI wrapper around the winning checkpoint
  (InternAI pattern), behavior-tree diagram, and a 60–90s capture from the existing build —
  or a thin web client if the old build no longer runs.
- **Q2 (game dialogue language) gates the deployment model, not this experiment**: if the
  game's dialogue options are Indonesian, the English-MELD classifier needs mBERT/XLM-R or a
  stated limitation. The experiment itself is pure MELD-English either way.

## 14. Open questions (defaults keep execution unblocked)

| # | Question | Default if unanswered |
|---|---|---|
| Q1 | Exact thesis BERT variant + input format (utterance-only? context?) | **ANSWERED 2026-12-19: ModernBERT-base, utterance-only** (thesis docs of record) |
| Q2 | Language of the game's dialogue options | English assumed for the demo path; deployment model decision deferred |
| Q3 | Location/extractability of the old training config | **ANSWERED 2026-12-19: no trained config ever existed** — FinalProject = 1 commit, no train.py, never trained; nothing to port |
