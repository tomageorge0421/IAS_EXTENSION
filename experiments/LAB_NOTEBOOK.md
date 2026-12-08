# Lab notebook: Gorilla extension

Goal: extend "Gorilla: LLM Connected with Massive APIs" (Patil et al., 2023) as in `../proposal/Gorilla_Extension_Proposal.docx`.
Committed steps P1 to P4, optional P5 (decided at Step 7). Plan: Step 0 setup, 1 model selection, 2 equivalence metric, 3 main grid (P1), 4 verify-and-repair (P3), 5 drift (P4), 6 consolidation, 7 optional fine-tuning (P5), 8 write-up.
Environment and conventions: see `ENVIRONMENT.md`.

---
## Pilot (frozen baseline, 2026-10-08 to 2026-10-23)
Model `qwen2.5-coder:7b`, temperature 0, one run per setting, files in `results/pilot/`, CIs in `results/pilot/summary_ci.json`.

**Benchmark audit.** The repo's evaluator counts a call correct if the matched API has the same domain as the gold API (checked for Torch Hub, `ast_eval_th.py`; HF and TF scripts not inspected). 77 of 94 Torch Hub APIs share the domain "Classification". The 688 TF Hub test questions have only 62 distinct gold APIs. Re-running the released response files with the original evaluator did not reproduce the paper (e.g. retriever-aware oracle 93.0 vs 67.2 in the paper; fine-tuned 0-shot 75.8 vs 59.1).

**Retrieval only (no LLM), top-1; domain hit / exact recall.**
| Hub | paper BM25 | clean BM25 | dense | hybrid |
|---|---|---|---|---|
| Torch Hub (186 q) | 50.5 / 8.1 | 56.5 / 10.2 | 86.6 / 9.7 | 82.3 / 12.9 |
| TF Hub (688 q) | 41.0 / 0.9 | 38.1 / 0.9 | 65.8 / 0.6 | 66.1 / 1.3 |
| HuggingFace (834 q) | 19.2 / 4.8 | 30.3 / 10.0 | 55.5 / 16.5 | 53.0 / 14.7 |

**End-to-end, Torch Hub (186 q): domain / exact / hallucination (%).** none 72.6/4.3/16.1; paper BM25 k1 51.6/8.6/3.8; dense k1 84.9/9.7/1.6; hybrid k1 80.1/12.9/2.2; dense k3 88.2/14.5/2.2; hybrid k3 83.9/14.0/1.6; paper BM25 k3 61.3/10.2/0.5; oracle 98.4/98.4/1.6.
Paired differences: dense k1 minus paper BM25 k1, domain +33.3 [24.7, 41.4], exact +1.1 [-3.8, 5.9]; paper BM25 k1 minus none, domain -21.0 [-29.6, -11.8].

**End-to-end, 120 sampled q per hub (none / paper BM25 / dense / oracle), domain / exact / halluc.** TF Hub: 35.0/30.8/61.7, 56.7/33.3/3.3, 76.7/51.7/1.7, 99.2/99.2/0.0. HuggingFace: 16.7/4.2/53.3, 16.7/8.3/20.8, 49.2/22.5/10.8, 93.3/93.3/6.7. Dense minus paper BM25, exact: TF +18.3 [8.3, 28.3], HF +14.2 [6.7, 22.5].

**Constraints (45 synthetic questions, valid-answer rate).** none 46.7; retrieval only 0.0 (every retrieved API lacks accuracy metadata, so unverifiable); metadata pre-filter 100 (constraint extraction 100% accurate); filter with true constraint 100. Valid by construction once filtered; 41 of 94 APIs have parseable top-1 accuracy.

**Drift, Torch Hub.** Single changed doc, follows new doc: control 100, rename 96.7, move 97.8, swap 89.0 (n=155), rename + old-name hint 94.0. Conflicting docs (100 q each), follows new doc: moved repo undated new-first 21 / new-last 0; moved dated 25 / 73; renamed dated 37 / 95.

Caveats: one small general model, one run per setting, synthetic constraint and drift questions, matching not execution.

---
## Step 0: setup and baseline freeze (2026-11-12)
**Done**
- Project moved to `~/Documents/Facultate` (the app copied it into a nested `Facultate/Facultate`; flattened by hand). Not carried over by the move: `.venv`, `.venv312` contents, `deck_tools/node_modules`, `.git` folders.
- Rebuilt `.venv312` (numpy, requests, rank-bm25); `requirements.txt` written. Restarted Ollama; both models present.
- Refactor of the harness: run settings via environment variables, outputs in `results/<phase>/<model>_t<temp>_r<rep>/`, run registry (`report()` in `common.py`), `analysis.py` defaults to the pilot folder.
- Pilot frozen: 38 files moved to `results/pilot/`, SHA-256 in `results/PILOT_MANIFEST.sha256`. Embedding caches and `retrieval_metrics.json` stay in `results/`.

**Check.** Refactored code at temperature 0 reproduced the frozen pilot exactly: 75 of 75 outputs identical across Torch Hub (none, dense), TF Hub (dense), drift (rename), conflict (move) and constraint (prefilter). So the refactor changed no behaviour and greedy decoding is deterministic here. Check outputs: `results/check/`.

**Limitations noted**
- The original tree-sitter evaluator environment (`.venv`, Python 3.9) was not recreated; the reproduction check from 2026-10-08 is recorded above but would need that parser rebuilt to repeat.
- Repo commit hash not recorded (shallow clone, `.git` not carried over).
- `deck_tools/node_modules` must be reinstalled at Step 8.

**Next:** Step 1, model selection.

---
## Step 1: model selection (2026-11-12)
**Candidates.** `llama3.1:8b` (4.9 GB) and `qwen3:8b` (5.2 GB), as listed in the proposal, next to the pilot model `qwen2.5-coder:7b`. Qwen3's thinking mode is switched off through the API (`think: false`, `chat_extras()` in `common.py`); no `<think>` tags appeared in any output.

**Test.** Same first 30 Torch Hub questions for each model, no docs and dense top-1, temperature 0 (phase `step1_smoke`, files in `results/step1_smoke/`, log in `results/step1_smoke_resources.log`).

| Model | Loaded size / placement | none: s per q | dense k1: s per q | format failures | mean answer length (chars) |
|---|---|---|---|---|---|
| qwen2.5-coder:7b | 5.0 GB, 100% GPU | 2.1 | 5.5 | 0 / 60 | 66 / 110 |
| llama3.1:8b | 5.8 GB, 100% GPU | 2.0 | 5.4 | 0 / 60 | 60 / 110 |
| qwen3:8b | 6.6 GB, 100% GPU | 2.4 | 5.0 | 0 / 60 | 68 / 110 |

**Selection criteria (not accuracy):** fits in memory fully on the GPU, speed, and answering with only the call. All three pass, so both new models are kept: Llama 3.1 8B and Qwen3 8B.

**For information only (n=30, too small to compare models; intervals would be about +-15 points).** halluc / domain / exact, no docs: qwen2.5-coder 13.3/73.3/6.7; llama3.1 43.3/56.7/3.3; qwen3 6.7/80.0/6.7. Dense k1: 3.3/83.3/6.7; 10.0/76.7/6.7; 3.3/83.3/6.7. First hint, not a finding: Llama 3.1 hallucinates more without docs, and retrieval helps all three.

**Observation: memory pressure.** System swap grew from 6.0 GB to 10.4 GB during the test (many other apps open). Speeds were unaffected and every model stayed 100% on GPU, but for the overnight runs the heavy apps (browsers, IDEs) should be closed.

**Decision:** main grid (Step 3) with qwen2.5-coder:7b, llama3.1:8b, qwen3:8b. Full grid per model per run is estimated at about 70 min (qwen2.5-coder, pilot timings); the 8B models may be 10-20% slower.
**Next:** Step 2, equivalence-aware metric (no model runs).

---
## Step 2: equivalence-aware metric (2026-11-13), status: built, awaiting a decision on validation
**Design (in `equiv.py`).** Two APIs are in the same group if (R1) they share a model handle that identifies a model (org/model or URL; generic calls such as `joblib.load('model.joblib')` are not merged), (R2) same domain label and similar `functionality` text (complete-link clustering, content-word Jaccard >= 0.5, direction-aware so "speech to text" is not "text to speech"), or (R3) same domain and same informative training dataset (e.g. all ImageNet classifiers). Uses metadata only, no descriptions and no embeddings, so it does not favour any retriever. Sensitivity variants: `no_dataset` (R1+R2), `identical_words`, `handle_only` (= exact), `domain_only` (= domain). Group assignments saved in `results/step2_equiv_groups.json`; review sample in `results/equiv_groups_review.md`; re-scored pilot in `results/step2_rescore_pilot.json` (`rescore.py`).

**Sanity checks passed.** `handle_only` equals the exact metric exactly (max difference 0.0); `domain_only` is within 5 points of the domain metric (differences come from identical handles that appear under two domain labels).

**Design iterations (for the methods section).**
1. v1 chained merges on api_name gave giant meaningless groups (TF 238, HF 151 APIs). Fixed by removing name-based merging and using complete-link clustering.
2. v1 merged "Speech-To-Text" with "Text-to-Speech". Fixed with direction-aware tokens.
3. Generic handles (e.g. `joblib.load('model.joblib')`, 29 HF entries) were merged as identical. Fixed: only handles containing org/model or a URL merge.
4. Torch Hub functionality labels name architectures, not tasks, so ImageNet classifiers stayed in separate groups; added R3 (same domain and dataset).

**Dataset findings (new, for the paper).**
- 221 of the 696 TF Hub entries are the same API (`universal-sentence-encoder/4`), duplicated (the rest of the entries reduce to 80 distinct calls).
- Test questions are heavily skewed. Constant-answer baselines (always return the single most common answer): TF Hub exact 33.6%; Torch Hub domain 84.9% (always answering any "Classification" API); Torch Hub equivalence (primary groups) 64.5% (gold in the 61-API ImageNet group); HuggingFace 3-5% (no skew). Full numbers in `results/step2_trivial_baselines.json`.
- Consequence for the pilot: Torch Hub dense k1 domain accuracy (84.9%) equals the constant baseline; TF no-docs exact accuracy (30.8%) is close to the constant baseline (33.6%). Earlier statements about absolute accuracy must be read against these baselines (the paired differences between retrievers are unaffected).

**Re-scored pilot, equivalence (primary) vs domain vs exact, %.**
| Hub / setting | domain | equiv | exact |
|---|---|---|---|
| Torch none | 72.6 | 61.3 | 4.3 |
| Torch paper BM25 k1 | 51.6 | 40.9 | 8.6 |
| Torch dense k1 | 84.9 | 34.4 | 9.7 |
| Torch dense k3 | 88.2 | 40.3 | 14.5 |
| Torch oracle | 98.4 | 98.4 | 98.4 |
| TF none / BM25 / dense | 35.0 / 56.7 / 76.7 | 35.0 / 58.3 / 76.7 | 30.8 / 33.3 / 51.7 |
| HF none / BM25 / dense | 16.7 / 16.7 / 49.2 | 16.7 / 13.3 / 45.0 | 4.2 / 8.3 / 22.5 |

**Key observation (unflattering, important).** On Torch Hub the equivalence metric reverses the ranking: no docs (61.3) beats dense k1 (34.4) [paired -26.9, CI -37.1 to -16.7]. Cause: with no docs the model answers a famous ImageNet classifier (e.g. ResNet), and 64.5% of the test questions have an ImageNet classifier as gold. With retrieval the model returns the semantically nearest specific API (e.g. a bird-species classifier for an animal question, or an `ImageNet` model whose dataset field is missing so R3 cannot place it in the ImageNet group), which the grouping counts as wrong. So the metric is sensitive to label noise and to what "interchangeable" means. On TF Hub and HuggingFace the ranking is unchanged and dense wins significantly (TF +18.3 [8.3, 28.3] vs paper BM25; HF +31.7 [22.5, 40.8]).

**Open decision (user).** Whether to validate the grouping against human judgement (label about 60 question/answer pairs as valid or not, then report which metric variant agrees best), or to report equivalence only as one sensitivity level next to domain and exact, flagged as unvalidated. Whichever is chosen, all tables will also show the constant-answer baselines.
**Next:** write `ANALYSIS_PLAN.md` (fix metrics and primary comparisons before Step 3), then Step 3.

---
## Step 2b: validation of the metrics by blind LLM annotators (2026-11-13)
**Setup.** As fixed in `ANALYSIS_PLAN.md` (written before labels existed). 104 items from pilot outputs (89 non-exact answers: 30 Torch Hub, 29 TF Hub, 30 HuggingFace; 15 exact-match controls). Two independent annotator agents (annotator A: Claude Fable 5.2; annotator B: Claude Opus), blind to gold API, setting and metric verdicts, guideline `labeling/GUIDELINE.md`. Files: `labeling/items.jsonl`, `labels_A.jsonl`, `labels_B.jsonl`, `private/key.json`, `agreement.json` (`labeling/agreement.py`). Deviation from plan: TF Hub had 29 eligible items, not 30.
**This is LLM-judge validation, not human validation.** Both annotators are Claude models, so their agreement may overstate independence. A human spot-check is recommended.

**Annotator agreement.** Three-level kappa 0.94; binary (score >= 1) kappa 0.93, raw agreement 97.1%. Score counts A: 49 / 25 / 30 (2 / 1 / 0), B: 48 / 27 / 29. Controls (gold API as answer): 14 of 15 judged valid by both, 13 of 15 fully suitable, so a small part of the gold labels is itself questionable.

**Finding 1: exact match badly under-counts.** Among answers that are a real API but not the gold one, 68.6% were judged acceptable or better (39.8% fully suitable) on the items where annotators agree (n = 86 / 88).

**Finding 2: metric agreement with the annotators (reference = items where both agree).**
| Metric | kappa (valid = score >= 1, primary) | precision / recall | kappa (valid = score 2 only) |
|---|---|---|---|
| domain | 0.343 | 0.875 / 0.593 | 0.442 |
| equiv primary (R1+R2+R3) | 0.368 | 0.968 / 0.508 | 0.490 |
| equiv no_dataset, identical_words | 0.219 | 0.952 / 0.339 | 0.309 |
| exact | 0.0 (never says correct on these items) | - / 0.0 | 0.0 |

**Decision by the pre-registered rule.** Best variant is `primary` with kappa 0.368, below the 0.4 bar. Therefore equivalence is reported as an UNVALIDATED sensitivity level, and conclusions rest on hallucination, domain and exact, read against the constant-answer baselines. (Under the stricter definition, valid = fully suitable, primary reaches 0.49; reported as a sensitivity analysis only.)
Interpretation: the equivalence metric is precise (when it says correct, annotators agree 97%) but misses half of the acceptable answers; domain is less precise (87.5%) with slightly higher recall. No automatic metric here tracks judged validity well.

**Finding 3 (descriptive, small n, about 10 items per cell, not for inference).** Judged validity of non-exact answers by setting (valid / n): Torch Hub none 7/10, BM25 7/10, dense 8/10; TF Hub 8/9, 5/10, 9/9; HuggingFace 7/10, 3/10, 5/8. So the Torch Hub reversal seen with the equivalence metric (no docs above dense) is not supported by the annotators: it looks like an artefact of the grouping.

**Consequence for later steps.** A judged-validity score on a sample of Step 3 outputs (same guideline and annotators) is a candidate addition, to be decided with the user; it would be a deviation from the plan and must be recorded as such.

## Step 3: main grid, started 2026-11-13 19:32
Design in `ANALYSIS_PLAN.md` section 4. Queue `queue_step3.sh`, outputs `results/main/`, progress `results/step3_summary.jsonl`. Greedy runs for the three models first, then three sampled repeats (temperature 0.7, seeds 1-3). TF Hub and HuggingFace use 300 sampled questions (pilot used 120).

### Deviation recorded (2026-11-13): judged-validity score added
Approved by the user after Step 2b. Full design in `ANALYSIS_PLAN.md` section 7 (Amendment 1), fixed before any Step 3 result was inspected; sampling script `labeling/build_judge_sample.py` written at the same time and to be run once the greedy runs finish. 50 paired questions per hub, three models, three settings; two blind LLM annotators label unique non-exact, non-hallucinated answers; hallucinations count as not valid and exact matches as valid by definition.

### Step 3a: LLM-judged validity of the greedy runs (2026-11-14, 02:10-02:30)
**Status of the queue.** The three greedy runs (temperature 0) finished at 02:07 with an empty error log (qwen2.5-coder 19:32-21:36, llama3.1 21:36-23:49, qwen3 23:49-02:07). The sampled repeats started automatically and were still running when this entry was written.
**Procedure.** As fixed in `ANALYSIS_PLAN.md` section 7. `labeling/build_judge_sample.py` drew 50 questions per hub (seed 0), same questions for the 3 models x 3 settings: 1,350 judged answers. Of these 306 are hallucinations (not valid by definition), 227 exact matches (valid by definition), and the remaining 817 map to 378 unique (question, answered API) pairs (177 Torch Hub, 75 TF Hub, 126 HuggingFace), labelled by two blind annotator agents (A: Claude Fable 5.2, B: Claude Opus) with the Step 2b guideline. Files: `labeling/judge/items.jsonl`, `labels_A.jsonl`, `labels_B.jsonl`, `private/key.json`; scoring `labeling/judge_score.py` -> `results/step3_judged_validity.json`.
**Honesty notes.** (1) Before the sample was built I had already seen the automatic summary lines (hallucination / domain / exact) of the greedy runs while checking progress; the design and the sampling script were fixed before that and were not changed. (2) Annotator A reported reading descriptions truncated to about 230 characters and without the `domain` / `performance` fields; annotator B read the full records. (3) Both annotators are Claude models; this is not human validation.

**Annotator agreement (378 pairs).** Three-level kappa 0.82; binary (score >= 1) kappa 0.85, raw agreement 93.7%; score 2 only kappa 0.89. Scores 2 / 1 / 0: A 163 / 113 / 102, B 144 / 112 / 122. Lower than in Step 2b (0.94), with systematic differences: detector offered for a classification request (A: 1, B: 0) and open-domain chatbots for support requests (A: 2, B: 1).

**Judged-valid rate, % [95% bootstrap CI], primary rule (both annotators >= 1), n = 50 questions per hub.**
| Hub | Model | no docs | paper BM25 | dense |
|---|---|---|---|---|
| Torch Hub | qwen2.5-coder | 78 [66, 88] | 72 [58, 84] | 64 [50, 76] |
| Torch Hub | llama3.1 | 50 [36, 64] | 66 [52, 78] | 64 [50, 76] |
| Torch Hub | qwen3 | 72 [60, 84] | 64 [50, 78] | 62 [48, 76] |
| TF Hub | qwen2.5-coder | 42 [30, 56] | 68 [54, 80] | 94 [86, 100] |
| TF Hub | llama3.1 | 36 [22, 50] | 74 [62, 86] | 92 [84, 98] |
| TF Hub | qwen3 | 40 [26, 54] | 66 [52, 78] | 94 [86, 100] |
| HuggingFace | qwen2.5-coder | 30 [18, 42] | 22 [12, 34] | 54 [40, 68] |
| HuggingFace | llama3.1 | 18 [8, 30] | 28 [16, 40] | 54 [40, 68] |
| HuggingFace | qwen3 | 36 [22, 50] | 26 [14, 38] | 54 [40, 68] |

**Paired differences, points [95% CI].**
| Hub | Model | dense - BM25 | BM25 - none | dense - none |
|---|---|---|---|---|
| Torch Hub | qwen2.5-coder | -8 [-26, 10] | -6 [-20, 10] | -14 [-30, 2] |
| Torch Hub | llama3.1 | -2 [-18, 16] | +16 [-4, 36] | +14 [-4, 32] |
| Torch Hub | qwen3 | -2 [-20, 16] | -8 [-26, 10] | -10 [-28, 8] |
| TF Hub | qwen2.5-coder | +26 [14, 38] | +26 [6, 46] | +52 [36, 66] |
| TF Hub | llama3.1 | +18 [6, 30] | +38 [22, 54] | +56 [40, 70] |
| TF Hub | qwen3 | +28 [16, 40] | +26 [4, 48] | +54 [38, 68] |
| HuggingFace | qwen2.5-coder | +32 [14, 50] | -8 [-22, 6] | +24 [6, 42] |
| HuggingFace | llama3.1 | +26 [6, 46] | +10 [-4, 24] | +36 [14, 56] |
| HuggingFace | qwen3 | +28 [8, 46] | -10 [-24, 4] | +18 [0, 36] |

**Pooled over the three hubs (150 questions per model; descriptive, hubs weighted equally by sample).** none / BM25 / dense: qwen2.5-coder 50.0 / 54.0 / 70.7; llama3.1 34.7 / 56.0 / 70.0; qwen3 49.3 / 52.0 / 70.0. dense - BM25: +16.7 [6.7, 26.7], +14.0 [4.0, 23.3], +18.0 [8.0, 28.0]. BM25 - none: +4.0 [-6.0, 14.0], +21.3 [12.0, 30.7], +2.7 [-8.0, 14.0].
**Sensitivity.** Either annotator >= 1: dense 78.7-80.0, BM25 57.3-61.3, none 34.7-51.3; dense - BM25 +17.3 to +22.0, all CIs above zero. Both = 2 (fully suitable): dense 50.7-51.3, BM25 32.7-38.0, none 23.3-36.7; dense - BM25 +13.3 to +18.0, all CIs above zero. The ranking does not depend on the rule.

**What this shows.**
1. On TF Hub and HuggingFace dense retrieval gives clearly more valid answers than the paper's BM25 for all three models (CIs exclude zero in 6 of 6 cells). On TF Hub BM25 also beats no docs; on HuggingFace it does not (for the two Qwen models the point estimate is negative).
2. On Torch Hub no difference is significant at n = 50, and for the two Qwen models the point estimates run the other way (no docs highest). The pilot's large domain-accuracy gain of dense over BM25 on Torch Hub (+33 points) is therefore NOT confirmed as a gain in judged validity. Composition explains it: with dense docs almost no answers are hallucinated (0-1 of 50) but 17-19 of 50 are real APIs judged unsuitable (the nearest specific model, not a suitable one), against 4-9 with no docs, where the model names a well-known general model.
3. With dense retrieval the three models are indistinguishable (70.0-70.7 pooled; identical 54 on HuggingFace). Models differ mainly without docs: llama3.1 hallucinates far more (41 of 50 on HuggingFace, 25 of 50 on Torch Hub) and so gains most from any retrieval. The retriever matters more than the choice among these three models.
4. Even with dense retrieval, about 30% of answers are not valid overall, and 46% on HuggingFace.
**Limits.** n = 50 per hub (single-rate CI about +-14 points); LLM annotators; one retrieval depth (k = 1); greedy decoding only. The exact / domain / hallucination analysis on the full sets with seeds follows when the queue ends.
**Next.** Wait for `DONE` in `results/step3_summary.jsonl`, then the full Step 3 analysis (CIs, paired differences, constant baselines, variability over seeds). Step 4 starts only after the user confirms.

## Step 4 preparation and two problems found in Step 3 (2026-11-14, 11:20-12:10)
**Step 4 prepared, not run.** Design fixed in `ANALYSIS_PLAN.md` section 8 before any repair output existed (arms `retry`, `cand_q`, `cand_c`; one repair round; only flagged answers change). Script `repair_eval.py`; 1,822 flagged greedy answers over 3 models x 3 hubs x 3 settings, so about 5,500 repair calls for the three arms. Dry run and a 3-item live smoke on llama3.1 (`results/check/`) worked. The feedback wording was changed before any real run from "does not exist in the hub" to "is not in the hub API catalogue we use", because many flagged answers name real models (e.g. `t5-base`) that are simply absent from APIBench.

**Problem 1: import lines parsed as answers (TF Hub and HuggingFace only).** `generic_run.py` keeps only the first non-empty line of the reply and does not store the raw text. When the reply starts with `from transformers import pipeline`, that line is scored, finds no model id, and is counted as a hallucination; the real call on the next line is lost. First lines without any call, greedy runs, of 300: HuggingFace llama3.1 none 42 / BM25 19 / dense 12 / oracle 17; qwen2.5-coder 10 / 13 / 18 / 19; qwen3 8 / 3 / 6 / 7; TF Hub at most 6. Sampled runs are worse (up to 78 of 300). Effect: hallucination on HuggingFace is overstated and accuracy understated, most for llama3.1 (up to 14 points), and it also explains part of the gap between oracle and 100%. Torch Hub is not affected (`extract_call` searches the whole reply and the raw text is stored). The pilot HuggingFace numbers and the Step 3a judged-validity table share this bias.
**Problem 2: one seed per run gives correlated sampling.** Sampled runs pass the same seed for every question, so every question gets the same random draws; the first-token draw is shared by all questions. Evidence: qwen2.5-coder, HuggingFace, no docs: seed 1 gives 241 of 300 hallucinations and 0 of 300 answers identical to greedy; seed 2 gives 171 (same as greedy) and 94 identical. The spread over seeds therefore reflects three shared draws, not independent per-question noise, and overstates run-to-run variability.
**Proposed fix (needs the user's decision, queue left untouched meanwhile).** (a) Store the raw reply and parse the first line that contains a call; (b) seed = repeat x 1,000,003 + question index; (c) greedy runs: regenerate only the affected rows (greedy decoding is deterministic; check that the regenerated first line equals the stored one), then re-score and rebuild the affected judged-validity cells; (d) rerun the sampled repeats with the fixed seeding. Both problems and the fix are deviations to be reported in the paper.

## Step 3 relaunch after the two fixes (2026-11-14, 11:20-11:45). Deviation, decided by the user (option A).
**What was done.** Old queue stopped at 11:20. The five completed or partial shared-seed repeat folders were moved to `results/main_discarded_shared_seed/` (kept, not analysed). Code changes: `run_llm.generate` uses seed = repeat x 1,000,003 + question index for sampled runs (greedy unchanged, seed 0); `generic_run.py` stores the raw reply and parses the first line that contains a call and is not an import or comment (old parser kept as `first_line_v1`). New queue `queue_step3b.sh` (log `results/step3b_summary.jsonl`, errors `results/step3b_errors.log`): greedy fix, then three sampled repeats; repeats started 11:37, expected to end around 08:00 on 2026-11-15.
**Greedy fix (`fix_greedy_parse.py`, 11:24-11:37).** For TF Hub and HuggingFace, every stored answer whose first line was not a call was regenerated; originals in `results/main_v1_parse/`. All 296 regenerated replies reproduced the stored first line exactly (296 of 296), which also confirms that greedy decoding is deterministic here. Hallucinations removed, of 300 questions, HuggingFace none / BM25 / dense / oracle: qwen2.5-coder 0 / 6 / 7 / 9; llama3.1 7 / 10 / 6 / 10; qwen3 0 / 0 / 1 / 1. TF Hub: at most 1 per file. So the bias was 0 to 3.3 points of hallucination, not the "up to 14 points" first estimated from the count of import-like first lines: most of those replies contain nothing but the import line (a real format failure, still scored as a hallucination).
**Corrected greedy numbers, HuggingFace, halluc / domain / exact %.** qwen2.5-coder: none 57.0 / 16.7 / 2.7; BM25 15.7 / 19.7 / 6.0; dense 9.7 / 53.3 / 18.0; oracle 3.0 / 96.3 / 96.3. llama3.1: none 85.3 / 8.7 / 2.3; BM25 31.7 / 18.3 / 5.3; dense 15.3 / 50.7 / 18.7; oracle 6.7 / 93.0 / 93.0. qwen3: none 61.7 / 12.3 / 3.0; BM25 12.0 / 19.0 / 5.3; dense 10.0 / 51.7 / 18.0; oracle 2.3 / 97.0 / 97.0.
**Judged validity re-scored (`labeling/update_judge_sample.py`).** Same 50 questions per hub. 9 of 1,350 cells changed, all on HuggingFace (7 hallucination -> real API already labelled, 2 -> exact); no new pair needed a label. Previous table kept as `results/step3_judged_validity_v1_parse.json`. HuggingFace judged-valid % now: qwen2.5-coder 30 / 24 / 56; llama3.1 20 / 30 / 56; qwen3 36 / 26 / 56 (none / BM25 / dense); every change is at most +2 points. Pooled over hubs: qwen2.5-coder 50.0 / 54.7 / 71.3; llama3.1 35.3 / 56.7 / 70.7; qwen3 49.3 / 52.0 / 70.7; dense - BM25 +16.7 [6.7, 26.7], +14.0 [4.0, 23.3], +18.7 [8.7, 28.7]. The four conclusions of Step 3a are unchanged. Torch Hub and TF Hub tables of Step 3a are unchanged.
**Still biased, not fixed:** the pilot's TF Hub / HuggingFace numbers (old parser, no raw text stored). They are quoted only as pilot results.

**Step 4 chained (2026-11-14 22:20).** User confirmed. `queue_step4.sh` waits for `DONE` in `results/step3b_summary.jsonl`, then runs `repair_eval.py` for arm `cand_q` (all models), then `retry`, then `cand_c`; log `results/step4_summary.jsonl`, errors `results/step4_errors.log`.

## Step 3: full analysis of the main grid (2026-11-15, 07:35)
**Runs.** Queue `queue_step3b.sh` ended 2026-11-15 07:34 with an empty error log. Per model: 1 greedy run (parse-fixed) + 3 sampled runs (temperature 0.7, one seed per question), 4 settings, 3 hubs: 144 files, 9,432 answers per run type and model set. Analysis `step3_analysis.py` -> `results/step3_analysis.json` (all numbers below, plus between-model differences). 95% percentile bootstrap over questions, 5,000 resamples, paired where a difference is shown. "halluc" here = matches no database API or no parsable call.
**Constant-answer baselines on the same questions.** Torch Hub (186 q): always "Classification" gives domain 84.9; single most common API 3.2 exact; largest equivalence group 64.5. TF Hub (300 q): domain 31.0, exact 35.3. HuggingFace (300 q): domain 6.0, exact 1.0.

**Greedy results, % (hallucination / domain / exact).**
| Hub | Model | no docs | paper BM25 | dense | oracle |
|---|---|---|---|---|---|
| Torch | qwen2.5-coder | 16.1 / 72.6 / 4.3 | 3.8 / 51.6 / 8.6 | 1.6 / 84.9 / 9.7 | 1.6 / 98.4 / 98.4 |
| Torch | llama3.1 | 43.5 / 56.5 / 2.7 | 14.5 / 43.5 / 8.6 | 4.8 / 81.7 / 9.7 | 1.6 / 98.4 / 89.2 |
| Torch | qwen3 | 13.4 / 70.4 / 3.8 | 8.1 / 46.2 / 8.6 | 3.8 / 83.3 / 9.1 | 1.6 / 98.4 / 96.8 |
| TF | qwen2.5-coder | 59.7 / 36.3 / 32.7 | 3.7 / 53.0 / 29.7 | 1.3 / 77.7 / 53.0 | 0.7 / 99.0 / 99.0 |
| TF | llama3.1 | 61.3 / 29.3 / 17.0 | 16.3 / 53.7 / 32.7 | 6.0 / 77.0 / 53.7 | 2.3 / 97.3 / 97.0 |
| TF | qwen3 | 67.3 / 15.0 / 14.0 | 10.3 / 46.3 / 23.7 | 2.0 / 76.7 / 51.3 | 0.3 / 99.3 / 99.0 |
| HF | qwen2.5-coder | 57.0 / 16.7 / 2.7 | 15.7 / 19.7 / 6.0 | 9.7 / 53.3 / 18.0 | 3.0 / 96.3 / 96.3 |
| HF | llama3.1 | 85.3 / 8.7 / 2.3 | 31.7 / 18.3 / 5.3 | 15.3 / 50.7 / 18.7 | 6.7 / 93.0 / 93.0 |
| HF | qwen3 | 61.7 / 12.3 / 3.0 | 12.0 / 19.0 / 5.3 | 10.0 / 51.7 / 18.0 | 2.3 / 97.0 / 97.0 |
Single-rate CI half-widths are about 5-7 points (see JSON).

**Primary paired differences, points [95% CI], order qwen2.5-coder; llama3.1; qwen3.**
| Hub | Comparison | hallucination | domain | exact |
|---|---|---|---|---|
| Torch | dense - BM25 | -2.2 [-4.8, 0.5]; -9.7 [-15.1, -4.8]; -4.3 [-9.1, 0.5] | +33.3 [24.7, 41.9]; +38.2 [30.1, 46.2]; +37.1 [29.0, 45.2] | +1.1; +1.1; +0.5 (all CIs include 0) |
| Torch | BM25 - none | -12.4 [-17.2, -7.5]; -29.0 [-37.1, -21.0]; -5.4 [-11.8, 1.1] | -21.0 [-29.6, -12.4]; -12.9 [-22.0, -3.8]; -24.2 [-33.9, -14.5] | +4.3 [-0.5, 9.1]; +5.9 [1.6, 10.8]; +4.8 [0.0, 9.7] |
| Torch | dense - none | -14.5 [-19.9, -9.7]; -38.7 [-46.2, -31.2]; -9.7 [-15.1, -4.3] | +12.4 [5.9, 18.8]; +25.3 [17.7, 32.8]; +12.9 [5.4, 20.4] | +5.4; +7.0; +5.4 |
| TF | dense - BM25 | -2.3 [-5.0, 0.3]; -10.3 [-15.0, -6.0]; -8.3 [-12.0, -4.7] | +24.7 [18.7, 30.7]; +23.3 [17.3, 29.3]; +30.3 [24.3, 36.7] | +23.3 [17.7, 29.3]; +21.0 [15.0, 27.0]; +27.7 [21.7, 33.7] |
| TF | BM25 - none | -56.0 [-62.0, -50.3]; -45.0 [-51.7, -38.3]; -57.0 [-63.3, -50.3] | +16.7 [9.0, 24.3]; +24.3 [17.0, 31.3]; +31.3 [24.3, 38.3] | -3.0 [-9.0, 3.3]; +15.7 [10.0, 21.7]; +9.7 [4.3, 15.3] |
| HF | dense - BM25 | -6.0 [-11.0, -1.0]; -16.3 [-22.7, -9.7]; -2.0 [-6.3, 2.3] | +33.7 [27.3, 40.3]; +32.3 [25.7, 38.7]; +32.7 [26.0, 39.3] | +12.0 [7.7, 16.7]; +13.3 [9.0, 18.0]; +12.7 [8.0, 17.3] |
| HF | BM25 - none | -41.3 [-48.0, -34.3]; -53.7 [-59.7, -47.7]; -49.7 [-55.3, -43.7] | +3.0 [-2.3, 8.3]; +9.7 [5.0, 14.3]; +6.7 [1.3, 11.7] | +3.3 [0.3, 6.3]; +3.0 [0.3, 6.0]; +2.3 [-0.7, 5.3] |

**Findings (rule: "clear" = CI excludes 0 for at least two of three models).**
1. **Dense retrieval beats the paper's BM25 on domain accuracy on every hub and for every model** (+23 to +38 points, 9 of 9 CIs exclude 0), and on exact match on TF Hub (+21 to +28) and HuggingFace (+12 to +13). The pilot result generalises to the two newer models.
2. **The paper's BM25 lowers domain accuracy on Torch Hub compared with no documents at all** (-13 to -24, clear for 3 of 3 models), although it lowers hallucination. On TF Hub it helps domain accuracy (+17 to +31); on HuggingFace the gain is small (+3 to +10, clear).
3. **Any retrieval cuts hallucination sharply** on TF Hub and HuggingFace (-41 to -57 points with BM25, clear). So the retriever's quality decides whether the answer is right, not whether it exists.
4. **Torch Hub domain accuracy is close to uninformative.** Always answering "Classification" scores 84.9, which equals the best non-oracle result (dense 81.7-84.9) and is above every no-docs result. Step 3a's judged validity agrees: no clear dense advantage on Torch Hub. Torch Hub conclusions should rest on hallucination and judged validity only.
5. **The retriever matters more than the model.** With dense documents the three models differ by at most 3.2 points in domain accuracy and 1.7 in exact on any hub. Without documents they differ a lot: llama3.1 hallucinates 27-28 points more than qwen2.5-coder on Torch Hub and HuggingFace; on TF Hub qwen2.5-coder reaches 32.7 exact against 17.0 and 14.0, but that is at the level of the constant-answer baseline (35.3: it names the universal sentence encoder).
6. **With the oracle document all models reach 93-99% domain accuracy**, so reading one correct document is not the bottleneck; retrieval is (dense to oracle: +14 to +17 points on Torch, +20 to +23 on TF, +42 to +45 on HuggingFace). llama3.1 loses exact match with the oracle on Torch Hub (89.2 against 98.4).
7. **Run-to-run variability (3 sampled runs, per-question seeds).** The range over seeds is at most 3.3 points with documents and at most 6.5 without. With documents the sampled means stay within about 2 points of greedy for the two Qwen models; llama3.1 loses more (hallucination up to +6.7 with BM25 on TF Hub). Without documents sampling is clearly worse than greedy: e.g. llama3.1 on Torch Hub, hallucination 43.5 -> 54.7 and domain 56.5 -> 44.5; qwen2.5-coder on TF Hub, exact 32.7 -> 26.0. Temperature hurts closed-book answers most.
8. **Equivalence metric (unvalidated sensitivity level).** On TF Hub and HuggingFace it tracks domain accuracy. On Torch Hub the reversal seen in the pilot persists for all three models (no docs above dense by 14 to 27 points); judged validity does not support a reversal of that size (differences of -14 to +14, none clear), so this remains a grouping artefact plus a real tendency of retrieval to return over-specific models.
**Limits.** One prompt format; k = 1 only; TF Hub and HuggingFace on a 300-question sample; three models of similar size (7-8B); exact and domain depend on APIBench's single gold label; comparison with the paper's Table 1 is context only (Step 6).
**Next.** Step 4 (`queue_step4.sh`) started automatically at 07:34.

### Step 4a: main repair variant (`cand_q`) finished; judged validity after repair (2026-11-15, 11:05-11:30)

**Status.** `cand_q` finished for the three models at 11:03 (3.5 h, 0 errors); `retry` and `cand_c` still running. Full Step 4 analysis (CIs on automatic metrics, three arms compared) follows when the queue ends; this entry records the raw `cand_q` rates and the judged-validity part.

**Raw rates, `cand_q`, hallucination % before -> after (n = 186 / 300 / 300).** Torch Hub: qwen2.5-coder none 16.1 -> 1.1, BM25 3.8 -> 1.1, dense 1.6 -> 1.1; llama3.1 43.5 -> 1.1, 14.5 -> 0.5, 4.8 -> 0.5; qwen3 13.4 -> 1.1, 8.1 -> 0.5, 3.8 -> 1.1. TF Hub: 59.7 -> 0.3, 3.7 -> 0.0, 1.3 -> 0.3; 61.3 -> 1.3, 16.3 -> 0.3, 6.0 -> 0.3; 67.3 -> 1.3, 10.3 -> 0.0, 2.0 -> 0.3. HuggingFace: 57.0 -> 6.3, 15.7 -> 2.3, 9.7 -> 2.7; 85.3 -> 5.0, 31.7 -> 2.3, 15.3 -> 2.3; 61.7 -> 5.7, 12.0 -> 1.7, 10.0 -> 4.0. Domain accuracy with no docs after repair: Torch 84.9 / 88.2 / 80.6, TF 80.7 / 78.3 / 67.0, HF 45.7 / 60.0 / 49.3 (per-config lines in `results/step4_summary.jsonl`).

**Judged validity procedure.** `labeling/build_repair_sample.py`: same 50 questions per hub as Step 3a; unflagged answers keep their Step 3a cell, flagged answers take the repaired call. 297 of 1,350 cells were repaired: 88 exact, 24 still hallucinated, 185 other real APIs (107 cells reuse an existing label; 47 new (question, API) pairs). The 47 new pairs were labelled by the same two blind annotators (A: Claude Fable 5.2, B: Claude Opus), same guideline, reading only the guideline and `labeling/judge/items_repair.jsonl`; this time annotator A was told to read full descriptions. Agreement on the 47: three-level kappa 0.97, binary agreement 100%. Files: `judge/labels_A_repair.jsonl`, `labels_B_repair.jsonl`, `private/key_repair.json`; scoring `labeling/judge_score_repair.py` -> `results/step4_judged_validity.json`.

**Judged valid %, before -> after repair (rule: both annotators >= 1; after - before with 95% CI).**

| Hub | Model | No docs | Paper BM25 | Dense | No docs + repair minus dense top-1 |
|---|---|---|---|---|---|
| Torch | qwen2.5-coder | 78 -> 86 (+8 [2, 16]) | 72 -> 74 | 64 -> 64 | +22 [8, 36] |
| Torch | llama3.1 | 50 -> 86 (+36 [22, 50]) | 66 -> 72 | 64 -> 66 | +22 [10, 36] |
| Torch | qwen3 | 72 -> 82 (+10 [2, 20]) | 64 -> 72 | 62 -> 62 | +20 [4, 36] |
| TF | qwen2.5-coder | 42 -> 94 (+52 [38, 66]) | 68 -> 70 | 94 -> 94 | 0 [-6, 6] |
| TF | llama3.1 | 36 -> 94 (+58 [44, 72]) | 74 -> 82 | 92 -> 94 | +2 [-4, 10] |
| TF | qwen3 | 40 -> 98 (+58 [44, 72]) | 66 -> 78 | 94 -> 94 | +4 [-4, 12] |
| HF | qwen2.5-coder | 30 -> 62 (+32 [20, 46]) | 24 -> 34 | 56 -> 62 | +6 [-8, 20] |
| HF | llama3.1 | 20 -> 72 (+52 [38, 66]) | 30 -> 48 | 56 -> 64 | +16 [2, 30] |
| HF | qwen3 | 36 -> 68 (+32 [20, 46]) | 26 -> 28 | 56 -> 62 | +12 [-4, 28] |

Pooled over hubs (150 questions): no docs 50.0 -> 80.7, 35.3 -> 84.0, 49.3 -> 82.7; BM25 54.7 -> 59.3, 56.7 -> 67.3, 52.0 -> 59.3; dense 71.3 -> 73.3, 70.7 -> 74.7, 70.7 -> 72.7. No docs + repair minus dense top-1 (unrepaired): +9.3 [2.7, 16.0], +13.3 [6.7, 20.0], +12.0 [4.0, 20.0]. Dense + repair minus no docs + repair: -7.3 [-14.7, -0.7], -9.3 [-16.0, -3.3], -10.0 [-18.0, -2.0].

**Fate of the 297 repaired answers (all models and settings).** Torch Hub (50): 7 exact, 29 other judged valid, 12 real but judged unsuitable, 2 still hallucinated. TF Hub (104): 49 / 47 / 6 / 2. HuggingFace (143): 32 / 51 / 40 / 20.

**Findings (judged-validity part only).**
1. Repair with candidates raises judged validity of closed-book answers clearly for all three models on all three hubs (9 of 9 intervals exclude zero; pooled +31 to +49 points).
2. Closed-book answering plus one repair round is at least as good as always retrieving one dense document: pooled +9 to +13 points, clear for 3 of 3 models under the main rule. The gain comes from Torch Hub (+20 to +22), where dense top-1 pushes the model to an over-specific API while the closed-book model names a suitable general one and is corrected only when it invents something; on TF Hub the two are equal (0 to +4), on HuggingFace +6 to +16 (clear for llama3.1 only). Cost: 0.13 to 0.85 extra calls per question instead of a document in every prompt.
3. With dense documents repair adds little (pooled +2 to +4), because few answers are flagged; and dense + repair stays 7 to 10 points BELOW no docs + repair, for the same Torch Hub reason.
4. HuggingFace remains the hard hub: 40 of 143 repaired answers are real APIs judged unsuitable and 20 are still hallucinated.

**Sensitivity.** Rule "either annotator >= 1": no docs + repair minus dense = +2.0 [-4.0, 8.0], +8.0 [1.3, 14.7], +4.7 [-2.7, 11.3] (clear for 1 of 3 models only), so finding 2 holds as "not worse", and as "better" only under the stricter rules (both = 2: +9.3 [1.3, 17.3], +8.7 [0.7, 16.0], +8.7 [0.0, 17.3]). Finding 1 holds under all three rules.

**Limits.** (a) The repair prompt shows three dense candidates, dense top-1 shows one document, so finding 2 is not an equal-information comparison; a dense top-3 baseline was not in the plan and is not run. (b) The verifier flags only catalogue membership, so unsuitable-but-real answers are never repaired. (c) Annotators are LLMs; n = 50 per hub; the judged sample and the repair design were fixed before any repair output was seen, but the Step 3 automatic numbers were known.

### Step 4: full analysis of verify-and-repair (2026-11-15, 15:25-15:50)

**Status.** `queue_step4.sh` ended at 15:22: 81 of 81 configurations (3 arms x 3 models x 3 hubs x 3 settings), 0 errors, about 7 h 50 min. Flagged greedy answers: 204 Torch Hub, 684 TF Hub, 895 HuggingFace (1,783 per arm; 5,349 repair calls). Analysis: `step4_analysis.py` -> `results/step4_analysis.json` (paired 95% bootstrap CIs over questions, 5000 resamples). Judged validity: entry Step 4a above.

**Table A. No-docs setting, hallucination / domain / exact (%), before and after one repair round.**

| Hub | Model | Before | `cand_q` (primary) | `retry` | `cand_c` |
|---|---|---|---|---|---|
| Torch | qwen2.5-coder | 16.1 / 72.6 / 4.3 | 1.1 / 84.9 / 9.7 | 7.5 / 77.4 / 4.3 | 2.2 / 74.7 / 5.4 |
| Torch | llama3.1 | 43.5 / 56.5 / 2.7 | 1.1 / 88.2 / 9.7 | 31.2 / 66.1 / 2.7 | 3.8 / 64.0 / 3.2 |
| Torch | qwen3 | 13.4 / 70.4 / 3.8 | 1.1 / 80.6 / 8.6 | 5.9 / 74.7 / 3.8 | 1.1 / 73.7 / 4.3 |
| TF | qwen2.5-coder | 59.7 / 36.3 / 32.7 | 0.3 / 80.7 / 52.3 | 56.0 / 38.7 / 34.7 | 0.0 / 80.7 / 58.7 |
| TF | llama3.1 | 61.3 / 29.3 / 17.0 | 1.3 / 78.3 / 49.0 | 19.7 / 57.7 / 35.3 | 0.3 / 71.7 / 45.0 |
| TF | qwen3 | 67.3 / 15.0 / 14.0 | 1.3 / 67.0 / 37.7 | 66.0 / 15.7 / 14.7 | 0.0 / 46.3 / 32.7 |
| HF | qwen2.5-coder | 57.0 / 16.7 / 2.7 | 6.3 / 45.7 / 12.0 | 48.0 / 21.3 / 3.7 | 24.3 / 34.0 / 6.7 |
| HF | llama3.1 | 85.3 / 8.7 / 2.3 | 5.0 / 60.0 / 18.7 | 64.3 / 15.0 / 4.7 | 11.7 / 40.3 / 9.0 |
| HF | qwen3 | 61.7 / 12.3 / 3.0 | 5.7 / 49.3 / 13.7 | 51.7 / 16.7 / 3.7 | 13.3 / 37.0 / 6.3 |

**Table B. `cand_q` with documents, hallucination before -> after (%).** BM25: Torch 3.8 -> 1.1, 14.5 -> 0.5, 8.1 -> 0.5; TF 3.7 -> 0.0, 16.3 -> 0.3, 10.3 -> 0.0; HF 15.7 -> 2.3, 31.7 -> 2.3, 12.0 -> 1.7. Dense: Torch 1.6 -> 1.1, 4.8 -> 0.5, 3.8 -> 1.1; TF 1.3 -> 0.3, 6.0 -> 0.3, 2.0 -> 0.3; HF 9.7 -> 2.7, 15.3 -> 2.3, 10.0 -> 4.0. Domain gain with dense docs: +0.5 to +7.0 points. All 27 before/after numbers per arm with CIs are in the JSON.

**Table C. Fate of flagged answers (all models and settings; still hallucinated / real, wrong domain / right domain not exact / exact).**

| Arm | Torch (204) | TF (684) | HF (895) |
|---|---|---|---|
| `cand_q` | 15 / 37 / 107 / 45 | 13 / 157 / 239 / 275 | 97 / 297 / 350 / 151 |
| `retry` | 112 / 25 / 67 / 0 | 494 / 76 / 46 / 68 | 684 / 122 / 67 / 22 |
| `cand_c` | 23 / 139 / 37 / 5 | 3 / 263 / 158 / 260 | 232 / 355 / 247 / 61 |

**Table D. No docs + `cand_q` repair minus dense top-1 without repair (points [95% CI]); cost = extra calls per question.**

| Hub | Model | Hallucination | Domain | Exact | Cost |
|---|---|---|---|---|---|
| Torch | qwen2.5-coder | -0.5 [-2.7, 1.6] | 0.0 [-4.8, 4.8] | 0.0 [-5.4, 5.4] | 0.16 |
| Torch | llama3.1 | -3.8 [-7.5, -0.5] | +6.5 [2.2, 11.3] | 0.0 [-4.8, 4.8] | 0.44 |
| Torch | qwen3 | -2.7 [-5.4, -0.5] | -2.7 [-9.1, 3.8] | -0.5 [-4.8, 3.2] | 0.13 |
| TF | qwen2.5-coder | -1.0 [-2.7, 0.3] | +3.0 [-0.7, 6.7] | -0.7 [-5.0, 3.7] | 0.60 |
| TF | llama3.1 | -4.7 [-7.7, -2.0] | +1.3 [-3.3, 6.0] | -4.7 [-8.7, -0.7] | 0.61 |
| TF | qwen3 | -0.7 [-2.7, 1.0] | -9.7 [-14.7, -4.7] | -13.7 [-18.7, -8.7] | 0.67 |
| HF | qwen2.5-coder | -3.3 [-7.0, 0.3] | -7.7 [-13.3, -2.0] | -6.0 [-10.3, -1.7] | 0.57 |
| HF | llama3.1 | -10.3 [-14.7, -6.0] | +9.3 [4.3, 14.0] | 0.0 [-4.0, 4.0] | 0.85 |
| HF | qwen3 | -4.3 [-8.0, -0.7] | -2.3 [-8.3, 3.3] | -4.3 [-9.3, 0.7] | 0.62 |

**Findings.**
1. **Repair with question-based candidates removes almost all hallucination.** After one round: at most 1.1% on Torch Hub, 1.3% on TF Hub, 6.3% on HuggingFace, from up to 85.3%. The reduction is clear (CI excludes 0) in 25 of 27 model x hub x setting cells; the two exceptions are dense-doc cells with 3-4 flagged answers. By construction no score can go down.
2. **It is the candidates, not the feedback.** Being told only that the API is not in the catalogue (`retry`) leaves most flagged answers hallucinated (112 of 204, 494 of 684, 684 of 895) and gives almost no exact matches (4 of 27 exact gains clear). `cand_q` minus `retry` in the no-docs setting: hallucination -4.8 to -64.7 points, domain +5.9 to +51.3, exact +4.8 to +23.0; all 27 intervals exclude 0. `retry` helps llama3.1 most (TF Hub 61.3 -> 19.7): this model often knows a valid alternative, the Qwen models mostly invent another name.
3. **Candidates should be retrieved with the question, not with the hallucinated call.** `cand_c` removes hallucination about as well on Torch Hub and TF Hub but worse on HuggingFace (11.7-24.3% left vs 5.0-6.3%), and domain accuracy is lower in 8 of 9 no-docs cells (by 6.7 to 24.2 points). The hallucinated name is usually not a near-miss of the right API: on Torch Hub 139 of 204 `cand_c` repairs land in the wrong domain. Exception: TF Hub with qwen2.5-coder, where `cand_c` gives more exact matches (58.7 vs 52.3, diff 6.3 [2.3, 10.3]); there the invented URL is often a wrong variant of the right model.
4. **Late retrieval is roughly as good as always retrieving, on automatic metrics, and cheaper.** No docs + repair against dense top-1: hallucination is equal or lower everywhere (clear on Torch Hub and HuggingFace for 2 of 3 models); domain accuracy shows no clear difference on any hub (two cells clearly higher, two clearly lower, five undecided); exact match is clearly lower on TF Hub for 2 of 3 models (-4.7, -13.7) and not clearly different elsewhere. Cost: 0.13 to 0.85 extra calls per question, and documents are read only for flagged answers. Step 4a adds that on judged validity late retrieval is not worse and, under the main rule, better (+9 to +13 pooled), driven by Torch Hub.
5. **Repair on top of retrieval gives small gains.** With dense docs few answers are flagged (1-15%); domain +0.5 to +7.0 points. With paper BM25 docs repair helps more (domain up to +18.7 for llama3.1 on HuggingFace) but stays far below dense, because unflagged wrong answers are never touched.
6. **What is left.** After `cand_q`, residual hallucination is the model ignoring three valid candidates (15 + 13 + 97 cases); far more repaired answers are real APIs in the wrong domain (37 / 157 / 297), which a membership check cannot see. When the gold API is among the three candidates the model picks it in 45 of 108 (Torch Hub) and 141 of 249 (HuggingFace) cases.

**Limits.** One repair round; the verifier uses the scorer's own database (stated in advance); repair prompts show three candidates against one document for dense top-1, so finding 4 is not an equal-information comparison (dense top-3 with these three models was not run); greedy only, one run per cell (deterministic); the `gold_in_cands` count is by database index and under-counts on TF Hub, where several records share one model URL (15 of 684 against 275 exact repairs), so it is not reported for TF Hub; the wording of the feedback message was changed once before any run (notebook, Step 4 preparation).

**Next.** Step 5 (drift) is NOT chained: the user will read this analysis first and then decide.

---
## Step 5: documentation drift and conflicting documentation (P4)

### Step 5 preparation and launch (2026-11-20, 19:00-19:25)
**Decision (user).** After reading the Step 4 analysis the user asked to run Step 5, full version, and not to chain it automatically (it was started on their instruction).

**Design.** Fixed in `ANALYSIS_PLAN.md` section 9 before any production output: three hubs, three models, greedy; single changed document (control, rename, move, swap on Torch Hub, version on TF Hub, rename with old-name hint) and conflicting documents (rename and move, undated and dated, new document first or last; strategies none / instruction / keep-newest; shuffled order derived from the two orders, no extra calls). Hypotheses H1-H4 written in advance; the plan states that the Torch Hub pilot already showed the main pattern, so this is replication plus extension.

**Mutation rules for TF Hub and HuggingFace (new).** TF Hub: rename = last non-numeric URL segment + `_v2`; move = publisher replaced by `acme-labs`; version = trailing version + 1. HuggingFace: rename = model name + `-v2`; move = organisation replaced by `acme-labs`. Every occurrence of the old identifier in the gold document is replaced (boundary-aware regex); a question is skipped if the gold document has not exactly one identifier, if the mutation cannot be applied, or if the old identifier remains afterwards. Classification: identifier matching on the generated call (`follow` / `stale` / `mixed_or_other` / `format_fail`); Torch Hub reuses the pilot's `mutate` and `classify` (swap now uses a per-question seed instead of a shared generator, so the chosen sibling differs from the pilot).

**Checks before the run.** (1) The TF Hub and HuggingFace 300-question sample reproduced exactly the Step 3 question set. (2) Applicable questions per cell: single document Torch 183 (swap 155), TF 150, HF 146; conflict cells 100 per hub (same 100 questions in every conflict cell of a hub, both mutations applicable). (3) Unit tests of the classifier for both identifier styles (follow, stale, both, other, no call). (4) Longest conflict prompt 5,701 characters (limit 8,192 tokens, no truncation risk). (5) Smoke run, 3 questions in six cells, qwen2.5-coder, phase `check` (outputs deleted afterwards, not part of the results): all outputs well-formed; mutated documents inspected by eye for each mutation type. One undated Torch Hub `move` conflict with the new document first was answered with the old repository in 2 of 3 cases, consistent with the pilot.

**Run.** `queue_step5.sh` (one model at a time, per hub: 5/5/4 single-document cells and 14 conflict cells), log `results/step5_summary.jsonl`, errors `results/step5_errors.log`, `MODEL_DONE` lines and a final `DONE`. Calls: 2,221 single-document + 4,200 conflict per model, 19,263 in total. Speed estimate from Step 3/4 (about 3 s per one-document call, about 4.5 s per two-document call): about 7 h per model, about 21 h in total; this has been optimistic before. Started 2026-11-20 19:21. Ollama server had to be restarted by hand first (it was not running after the break).

**Next.** Write `step5_analysis.py` while the queue runs (tested on partial output, not to be interpreted), then the full analysis and notebook entry when `DONE` appears.

### Step 5: full analysis (2026-11-21, 15:00)
**Run.** `queue_step5.sh` finished 2026-11-21 14:58: 168 of 168 cells, error log empty (qwen2.5-coder 2026-11-20 19:21 to 11-21 00:50, llama3.1 to 07:37, qwen3 to 14:58; about 19.5 h). `step5_analysis.py` -> `results/step5_analysis.json` (now also `conflict_avg`: per-cell rates averaged over rename and move per question, with bootstrap CIs; used by Fig. 6). Tables 7-10 in `results/step6_tables.md`, Fig. 6 in `figures/`. Rule for "clear": CI excludes 0 for at least two of three models. Cells with 100 conflict questions have CIs of about +-10 points.

**Single changed document (follow-new %, qwen2.5-coder / llama3.1 / qwen3).**
| Hub | control | rename | move | swap / version | rename_hint |
|---|---|---|---|---|---|
| Torch | 100 / 90.7 / 98.4 | 96.7 / 85.8 / 95.1 | 97.8 / 90.7 / 98.9 | swap 86.5 / 79.4 / 83.9 | 94.0 / 71.0 / 86.3 |
| TF Hub | 99.3 / 98.0 / 99.3 | 98.7 / 98.7 / 98.7 | 88.0 / 65.3 / 73.3 | version 99.3 / 97.3 / 99.3 | 66.0 / 96.0 / 67.3 |
| HuggingFace | 96.6 / 91.8 / 97.9 | 97.3 / 91.8 / 97.9 | 97.9 / 93.2 / 99.3 | - | 97.9 / 89.7 / 97.9 |

**Conflicting documents (follow-new %, averaged over rename and move, order = position of the new document).**
| Hub, model | undated, new first | undated, new last | dated, new first | dated, new last | instruction, new first | keep newest only |
|---|---|---|---|---|---|---|
| Torch, qwen2.5-coder | 23.5 | 19.0 | 31.0 | 84.0 | 46.5 | 98.0 |
| Torch, llama3.1 | 31.5 | 38.5 | 28.0 | 58.0 | 43.5 | 89.0 |
| Torch, qwen3 | 49.5 | 3.5 | 62.5 | 67.5 | 93.5 | 96.5 |
| TF, qwen2.5-coder | 3.0 | 7.0 | 3.0 | 44.0 | 21.5 | 92.0 |
| TF, llama3.1 | 43.5 | 35.5 | 45.0 | 41.5 | 47.5 | 73.0 |
| TF, qwen3 | 14.5 | 1.0 | 50.0 | 93.5 | 91.5 | 89.5 |
| HF, qwen2.5-coder | 30.5 | 27.5 | 33.0 | 93.0 | 53.5 | 97.0 |
| HF, llama3.1 | 43.5 | 27.5 | 45.0 | 52.0 | 61.0 | 95.5 |
| HF, qwen3 | 49.5 | 34.5 | 80.5 | 98.5 | 96.5 | 98.0 |
(Values checked against `conflict_avg` in the JSON; CIs per cell are there and in Tables 8-9. Instruction column: new document first.)

**Findings.**
1. **A single changed document is mostly followed, but not always, and the drop depends on the kind of change.** Control is 97-100% for the two Qwen models; llama3.1 is lower (90.7 Torch, 91.8 HF) because it more often answers with something else. Rename and move on Torch Hub and HuggingFace cost 0-5 points. The exception is TF Hub `move` (publisher replaced): -11 to -33 points, clear for 3 of 3 models. `swap` on Torch Hub costs 10 to 14 points (clear, 3 of 3). `version` (trailing number +1) costs nothing.
2. **The old-name hint ("I used to load it as X") hurts on some hub-model pairs and not on others.** Torch Hub: -2.7 / -14.8 / -8.7 points (clear 3 of 3, largest for llama3.1). TF Hub: -32.7 and -31.3 for the two Qwen models, -2.7 for llama3.1 (clear 2 of 3). HuggingFace: no effect.
3. **With two conflicting documents the answer mostly follows the position, not the content.** Undated: the new document is followed in 1-50% of answers; the sign of the position effect differs by model (qwen3 follows the first document: -46 / -13.5 / -15 points new-last minus new-first on the three hubs; qwen2.5-coder and llama3.1 are near zero or mixed). So without dates there is no consistent recency or primacy rule across models.
4. **Dates help mainly when the new document is also last.** Dated minus undated, new document last: +65.0 / +19.5 / +64.0 (Torch), +37 / +6 / +92.5 (TF), +65.5 / +24.5 / +64 (HF), clear on all three hubs. With the new document first, dates change little (clear on Torch only). In the dated condition the position effect is large for qwen2.5-coder and qwen3 (+53 and +5 on Torch; +41 and +43.5 on TF; +60 and +18 on HF) but not for llama3.1 (+30, -3.5, +7). Reading dates is thus not independent of position.
5. **The instruction "rely on the most recent last_updated date" helps clearly** (all three models on Torch and HF, 2 of 3 on TF, in both orders): +15 to +31 points on Torch, +2.5 to +57.5 on TF, +1.5 to +42.5 on HF. It does not remove the position effect for qwen2.5-coder and llama3.1 (new first: 43-47% on Torch and TF).
6. **Giving only the newest document (`keep_newest`) is the strongest fix**: 89-98% on Torch, 49-99% on TF (the low value is llama3.1 on `move`, 49%, close to its single-document value of 65%), 95-99% on HF; clear gain over the plain dated conflict for 3 of 3 models in the new-first order on all hubs.
7. **Shuffled order** (answers of the two fixed orders mixed with a seeded coin, no extra calls): undated 5.5-38.5%, dated 27-90.5%; the model gap in item 4 remains.

**Hypotheses written in advance (section 9), checked.**
- **H1 partly confirmed.** Control near 100: yes for Qwen models, not for llama3.1 (91-98). Rename/move above 85%: yes except TF Hub `move` (65-88%) and llama3.1 rename on Torch (85.8, borderline). `swap` and `rename_hint` lower: swap yes; rename_hint yes on Torch and for two models on TF, no on HuggingFace. `version` is not lower.
- **H2 partly confirmed.** Dated position effect above 30 points: yes for two of three models on Torch and TF Hub, one of three on HuggingFace (llama3.1 and, on HF, qwen3 are below). Smaller without dates: yes (undated effects are small or negative; they are not "smaller positive" for qwen3, which reverses sign).
- **H3 mostly confirmed.** Instruction and keep-newest raise follow-new in the new-first order (clear). Keep-newest close to the single-document rate: yes for qwen2.5-coder and qwen3 and on Torch and HF, but 10-20 points lower for llama3.1 on TF `move`.
- **H4 not confirmed.** Models differ a lot: llama3.1 hardly uses dates, qwen3 uses them strongly on TF Hub and HuggingFace but weakly on Torch Hub, qwen2.5-coder follows the last dated document. Hubs also differ (TF Hub `move` is the hardest single change; HuggingFace single-document changes are almost always followed).

**Limits.** Follow-new is identifier matching, not execution. Mutations are synthetic and change only identifiers (a real rename would change more of the text). In conflict cells the old identifier is in the prompt, so "stale" cannot separate copying the old document from remembering the old name. 100 conflict questions per hub (same questions in every cell of a hub), single greedy run per cell, three 7-8B models, no human labels. Items 3-5 describe these prompts (two documents, fixed wording); other wordings could move the numbers.

---
## Step 6: consolidation and figures

### Step 6, part 1: figures and tables for Steps 3-4 (2026-11-21, 01:10-01:40, while Step 5 runs)
**Decision (user).** "Yes, start step 6 right after step 5." Parts that do not depend on Step 5 were prepared while the Step 5 queue runs (no model calls, light CPU).
**Done.** `step6_figures.py` draws only from stored analysis files: Fig. 1 main grid (hallucination, domain, exact; 3 hubs x 4 settings x 3 models, 95% CIs, constant-answer baselines dashed); Fig. 2 judged validity (Step 3a); Fig. 3 repair arms without documents; Fig. 4 judged validity before and after repair; Fig. 5 context against the paper's Table 1 (zero-shot hallucination of GPT-3.5, GPT-4, Claude and fine-tuned Gorilla, numbers taken from the earlier review deck, `presentation/build_deck.js`; labelled "context only"); Fig. 6 drift and conflict is drawn once Step 5 data exist. `step6_tables.py` writes `results/step6_tables.md` (Tables 1-6 now; 7-10 for Step 5 later). All figures inspected by eye; one fix (baseline label moved into the legend).
**Dependency installed.** matplotlib 3.11.2 and its dependencies into the project venv (for figures only); `requirements.txt` and `ENVIRONMENT.md` updated. Nothing else installed.
**Still to do in Step 6 after Step 5 ends:** Step 5 analysis and notebook entry; Fig. 6 and Tables 7-10; consolidated findings and deviations list; README rewrite; checksum manifest of the result files (`results/RESULTS_MANIFEST.sha256`); optional human spot-check proposal.

### Step 6, part 2: Step 5 figure and tables, consolidation (2026-11-21, 15:00-15:40)
**Done.** Fig. 6 redrawn with proper kind-averaged rates and bootstrap CIs (`conflict_avg`), all six figures regenerated (`figures/*.png` and `.pdf`); `results/step6_tables.md` now holds Tables 1-10 (the "tables written: 0" print of `step6_tables.py` is cosmetic, it counts a different prefix); `README.md` rewritten (old pilot version replaced); `results/RESULTS_MANIFEST.sha256` lists 411 files (analysis JSONs, summaries, all raw output files under `results/main`, annotator labels) and verifies clean with `shasum -a 256 -c`.

**Consolidated findings (one line each; details and CIs in the steps above).**
1. No-docs hallucination is high (Torch 13-44%, TF 60-67%, HF 57-85%); any retrieval cuts it (Step 3).
2. Retrieval quality, not retrieval itself, decides correctness: paper BM25 lowers Torch Hub domain accuracy below no-docs (clear, 3 of 3); dense is clearly better than BM25 on TF Hub and HuggingFace (Step 3).
3. Torch Hub domain accuracy is uninformative (constant answer 84.9); conclusions there rest on hallucination and judged validity (Steps 3, 3a).
4. Verify-and-repair with question-based candidates cuts hallucination to at most 1.1 / 1.3 / 6.3% (Torch / TF / HF); retry-only leaves most hallucinations (Step 4).
5. Closed-book + one repair round is not worse than dense top-1 and, on judged validity, +9 to +13 points better pooled (stronger under "both = 2", weaker under "either >= 1"); not an equal-information comparison (Step 4a).
6. Drift: one changed document is followed 97-100% by the Qwen models except TF Hub `move` (65-88%) and Torch `swap` (84-87%); llama3.1 is lower throughout (Step 5).
7. Conflicts: position beats content; dates help when the new document is last; the date instruction helps; keeping only the newest document works best; models differ strongly, H4 rejected (Step 5).

**Deviations and non-ideal events, all documented earlier.** (a) Judged-validity score added after the plan (2026-11-13, "Deviation recorded"). (b) Step 3 relaunched after a parsing fix and a shared-seed problem, user chose option A; the discarded outputs are kept in `results/main_discarded_shared_seed` and `results/main_v1_parse`. (c) Step 4 and Step 5 time estimates were optimistic (Step 5: 19.5 h in total, first model 5.5 h versus 7 h estimated for all three). (d) `ollama serve` was started with a log in `/tmp`. (e) matplotlib and its dependencies were installed for Step 6 only. (f) A wrong cell count (126 instead of 168) was reported in a status message and corrected. (g) Step 5 was started on the user's instruction after reading Step 4 and was not chained.

**Not done, on purpose.** Human spot-check of LLM-annotated items (optional; proposed to the user), dense top-3 baseline for Step 4, execution-based evaluation, P5 fine-tuning (Step 7, user decision).
**Next.** User reviews Step 5/6 results; Step 7 discussion of P5; Step 8 paper (5-10 pages) and third PowerPoint from these notes.

### Step 6, part 3: third LLM annotator on a 30-item sample (2026-11-21, 16:00). NOT a human check.
**Decision (user).** User asked for a 30-item spot-check but did not want to label items themselves. It was therefore run as a third blind LLM annotator (C: a fresh opus agent given only `GUIDELINE.md` and 30 shuffled items, no setting and no earlier scores). This does not replace human labels and is reported as such.
**Sample.** From the 425 labelled items (Steps 3a and 4a), seed 11: 10 where A and B both gave 2, 10 valid-by-both-rule items with at least one 1 (borderline), 10 where at least one gave 0 (sampling depends on A/B scores, so the sample over-represents disagreement-prone cases). Files: `labeling/judge/labels_C_spot.jsonl`; key and sample ids in `labeling/judge/private/`.
**Result (n = 30).** C scores: 11 / 9 / 10 for 0 / 1 / 2. Exact agreement with A 90.0% [76.7, 100.0], kappa 0.849; with B 96.7% [90.0, 100.0], kappa 0.950. "Valid" (C >= 1 versus A and B both >= 1): agreement 96.7% [90.0, 100.0], kappa 0.927; one disagreement (C = 0, A = B = 1). A versus B on the same items: 93.3% exact.
**Reading.** The third annotator reproduces the validity rule on 29 of 30 items. All three annotators are Claude models, so this shows the labels are stable across prompts/model versions, not that humans would agree. Limit stays: no human labels.

---
## Step 7: retrieval-noise-aware fine-tuning (P5, reduced version)

### Step 7 preparation and launch of phase A (2026-11-21, 17:00-18:20)
**Decision (user).** "Do the reduced version of P5"; may run until Monday morning and be stopped and restarted (resumable); early check wanted instead of waiting for the end. Design and stop rule fixed in `ANALYSIS_PLAN.md` section 10 before any output.
**Setup.** New separate environment `.venv_mlx` (mlx-lm 0.32.2, mlx 0.32.4, transformers 5.24.0; pins in `requirements_mlx.txt`), so the frozen environment of Steps 3-6 is untouched. Model `mlx-community/Qwen2.5-Coder-3B-Instruct-4bit` (1.75 GB download). Scripts: `p5_data.py` (training variants), `p5_train.py` (resumable training), `p5_eval.py` (evaluation with the Step 3 / Step 5 pipeline, generator replaced by MLX), `queue_p5a.sh` (phase A).
**Training data (`p5_data/meta.json`).** 2,987 training and 150 validation examples (Torch Hub 787 + 50 because the whole Torch Hub training split has only 837 examples, TF Hub 1,100 + 50, HuggingFace 1,100 + 50). No training question equals an evaluation question. Longest example 1,019 tokens (limit 2,048, nothing dropped); mean 112 / 423 / 447 tokens for V0 / V1 / V2. Dense top-1 is the correct API in the V2 training documents for 13.3% (Torch Hub), 48.7% (TF Hub), 16.5% (HuggingFace): V2 therefore trains mostly with wrong documents on Torch Hub and HuggingFace (real retrieval noise).
**Problems found and fixed during setup.** (1) A first version of the length filter counted the 2 keys of a tokenizer dict instead of tokens, so nothing was dropped by mistake; fixed, re-run, same result (nothing exceeds the limit). (2) The first training test (batch size 4) ran out of GPU memory while the machine was swapping (swap 9-12 GB used; Teams, Chrome and WebKit processes use about 6 GB). Training uses batch size 1 with gradient accumulation 4 (same effective batch of 4, about 750 optimizer updates). (3) mlx-lm's "tokens/s" column counts only answer tokens: speed is about 2.3 s per V1/V2 example, so about 1.9 h per V1/V2 variant and about 0.5 h for V0 (estimates before the run).
**Deviations from section 10, all minor.** Batch 1 x accumulation 4 instead of batch 4 (identical effective batch); validation loss every 250 iterations over all 150 validation examples instead of every 100 (cost); adapter checkpoint every 100 iterations as planned. Restart after a stop continues from the latest checkpoint with fresh optimizer state (mlx-lm does not save it) on the remaining examples.
**Evaluation speed.** About 1 s per answer with MLX (smoke test), so one slice (3 hubs x 100 questions x 2 settings = 600 answers) takes about 10 min.
**Launched.** `queue_p5a.sh` at 2026-11-21 18:20 under `caffeinate`: base slice, then for V0, V1, V2: train, slice. Log `results/p5_summary.jsonl`, errors `results/p5_errors.log`; ends with `PHASE_A_DONE`. After it: apply the early-check rule, then phase B (full grid and conflict test for base and the three tuned models).

### Step 7, phase A result and start of phase B (2026-11-21, 23:20)
Phase A finished (training 3 variants, 17:20 to 23:07 with slices). Validation loss: V0 2.04 -> 0.30, V1 0.78 -> 0.002, V2 1.78 -> 0.28 (all fall > 20%).
Slice (first 100 q/hub, 3B 4-bit, greedy), pooled differences to base, points [95% CI]:
- V0 no docs: halluc -22 [-28,-16], domain +38 [+33,+44]; dense: halluc -2 (n.s.), domain +2 (n.s.)
- V1 no docs: halluc +59 [+53,+64], domain -30 [-36,-25] (copies documents, helpless without one); dense: halluc -5 [-7,-2], domain +2 [+0.3,+4]
- V2 no docs: halluc -13 [-20,-6], domain +24 [+17,+31]; dense: halluc 0 [-4,+4], domain +7 [+2,+11]
Pre-registered stop rule (>= 5 pt halluc reduction or >= 5 pt domain gain, none/dense, pooled): met (V0, V2) -> continue. No hyperparameter changes.
Caveat: training and test APIs come from the same database, so the no-doc gains partly reflect memorised names.
Phase B launched 23:20 (queue_p5b.sh: full grid + conflict test for base, V0, V1, V2; resumable).

### Step 7, phase B result and bookkeeping (2026-11-22)
Phase B ran 23:18 to 05:08 with no errors (error log: only HF progress noise). All four models (base, V0, V1, V2) have the full grid (4 settings x 3 hubs; Torch 186, TF/HF 300 questions) and the 12 conflict cells (rename/move x new first/last x 3 hubs, 100 q, dated, no strategy). Analysis: `p5_analysis.py full` -> `results/p5_analysis.json`; figures `fig7_p5_grid`, `fig8_p5_conflict`; tables 11-14 in `results/step7_tables.md` (`step7_report.py`).
Pooled differences to base (points, 95% CI): V0 no docs halluc -25 [-29,-22], domain +39 [+36,+43]; V1 no docs halluc +57 [+53,+60], domain -27 [-30,-24]; V1 oracle exact +9 [+7,+11]; V2 BM25 domain +24 [+20,+28], oracle exact -25 [-28,-21]. V2 minus V1: BM25 domain +23 [+19,+27], dense +3 [+1,+6]; oracle: V1 ahead by 11 domain, 34 exact.
Hypotheses (pre-registered, section 10):
- H5a (tuning lowers no-doc hallucination): confirmed for V0 and V2 (clear on all hubs, V2 not on Torch: +5 [-2,+12]); V1 is the opposite, 95-100% without a document.
- H5b (V2 > V1 under real retrieval, V1 > V2 with oracle): confirmed (BM25, dense, oracle). V2 has higher hallucination than V1 under BM25 (+13).
- H5c (tuned models follow the new document less): partly. V0 and V2 yes in most cells (e.g. Torch new-first 33 -> 8 / 7); V1 follows whichever document is first (83-87% new-first, 0-9% new-last) so it is the most order-dependent.
- H5d (larger gains on TF/HF than Torch): partly. TF Hub clearly largest (V0 domain +68, V2 +63 without docs); HuggingFace gain (+20 / +11) is not larger than Torch (+25 / 0 for V2 on Torch, where base is already high).
Limits: one 3B 4-bit model, one training seed, LLM-free scoring only (no judged validity), training and test APIs from the same database (memorised names), V2 training documents mostly wrong on Torch/HF (dense top-1 same API 13% / 49% / 17%), MLX results not comparable in absolute numbers to Ollama results. Optimizer state was not reset (no restarts happened).
Bookkeeping done: ENVIRONMENT.md and README updated; manifest regenerated (below). Next: wait for the user's instructions on Step 8 (paper and PowerPoint).

---
## Step 8: paper (2026-11-22)
**Decision (user).** Paper in Overleaf project `paper_IAS`, IEEE two-column conference style, with abstract and conclusion, 7-8 pages first (10 pages only if the teacher asks); structure modelled on the example `Second_paper_RC.pdf` (title/abstract/index terms, Roman-numbered sections, tables with captions, numeric references). PowerPoint (8-10 slides) only after the user has read and approved the paper.
**Done.** `main.tex` (IEEEtran, 2 columns) and `references.bib` (25 entries) written in Overleaf; compiles without errors; 7 pages including references. Sections: I Introduction, II Background and Related Work, III Experimental Setup (with Table I and a reproducibility subsection), IV Retrieval and Hallucination (Fig. 2), V Verify and Repair (Fig. 3, Table IV), VI Documentation Drift and Conflicts (Fig. 4), VII Fine-Tuning with Retrieval Noise (Fig. 5, Tables II-III), VIII Discussion (answers to the four questions, limitations), IX Conclusions. Fig. 1 is a TikZ overview.
**Method note.** Figures are drawn in LaTeX (pgfplots/TikZ) from numbers copied from the stored analysis JSON files (means over models where stated), because files could not be uploaded to Overleaf from the automation. They have no error bars; the intervals are in the tables of the repository (`results/step6_tables.md`, `results/step7_tables.md`).
**To check before submission.** All text numbers were taken from the stored results; reference entries were written from memory (authors, venues, years) and should be checked once against the original papers; the affiliation was taken from the example paper.
**Update (2026-11-22, later): paper extended to 8 pages** (7.6 pages of content incl. references, compiles without errors). Added from the proposal gap list: benchmark audit paragraph (Section III-A: 77/94 Torch domain labels, 62 distinct TF gold APIs, released responses do not reproduce the paper's tables), failed equivalence metric (Section III-C: kappa 0.37 < 0.4 bar, so judged validity used), new subsection IV-B "Retriever Variants, Sampled Runs and Constraints" (pilot: cleaned BM25, hybrid, top-3; three sampled runs per cell: mean spread 2.0 points halluc, 1.8 domain, dense > BM25 in 9 of 9 pairs; 45-question constraint pilot, labelled as pilot). Waiting for the user to read the paper and check references before the PowerPoint.
**Update (2026-11-22, evening): paper figures upgraded (now 8.5 pages incl. references, compiles without errors).** Added at the user's request: (1) single-document drift figure (Fig. 4, per model, per edit, with 95% CIs; Step 5 data), (2) per-model conflict figure (Fig. 5, replaces the model-averaged chart; conditions U/D/I first/last and newest-only), (3) error bars on the Step 3 grid (Fig. 2), the repair figure (Fig. 3, now per model instead of the mean over models) and the tuning figure (Fig. 6), (4) exact-match row in the tuning figure plus a paragraph on exact match. Text corrected where the per-model data contradicted a summary sentence (Llama 3.1 is not lower than the Qwen models in every single-document edit: the old-name hint on TensorFlow Hub hurts the Qwen models, 66.0% and 67.3%, but not Llama 3.1, 96.0%). Technical note: the first version used pgfplots with error bars and exceeded the free Overleaf compile time; the figures are now drawn as plain TikZ shapes generated from the same numbers (values copied from `results/step3_analysis.json`, `step4_analysis.json`, `step5_analysis.json`, `p5_analysis.json`, one decimal).
**Update (2026-11-22, night): final-check fixes applied to the paper.** (1) Notebook labels "Step 3/4/5/7" removed from text, captions, Table I and Fig. 1 (replaced by section references and study names); (2) "the paper's BM25" and similar replaced by "Gorilla's ..." (ambiguity between the Gorilla paper and this paper); (3) two claims softened in the Discussion (repair vs. retraining; advice on conflicting documents now "our results suggest"); (4) duplicate "Figure shows" sentence removed. Pages 1-2 re-checked in the compiled PDF (9 pages, no errors). Waiting for the user to read the paper and check the references.

## Step 8b: final PowerPoint (2026-12-04)
12 slides with speaker notes on every slide: `presentation/Gorilla_Extension_Final.pptx` (built by `presentation/build_final_deck.js` with pptxgenjs from `deck_tools/`; node modules reinstalled with `npm install`). Structure: title; Gorilla and open points; proposal vs delivered (P1-P5); setup; P1 retrieval; judged validity / P2; P3 repair; P4 single-document drift; P4 conflicts; P5 setup and results; P5 trade-offs; conclusions, limits, next steps. Charts are native PowerPoint charts (editable) with numbers from the stored analysis JSON files (means over models or hubs where the title says so; no error bars on slides, they are in the paper). Rendered to PDF through PowerPoint and checked slide by slide; table overflow on slide 3 and chart headroom fixed. Waiting for the user's remarks.
