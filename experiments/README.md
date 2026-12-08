# Gorilla extension: retrieval, verify-and-repair and documentation drift

Experiments on top of the Gorilla paper (Patil et al., 2023, arXiv:2305.15334) and its public repo (`../gorilla`).
Everything runs locally on a MacBook (M1 Pro, 16 GB) with Ollama; no paid API. Models: `qwen2.5-coder:7b`, `llama3.1:8b`, `qwen3:8b` (general models, NOT the fine-tuned Gorilla). Greedy decoding (temperature 0, seed 0) for all main results.
Intervals are 95% bootstrap CIs over questions (5,000 resamples, paired where stated). A difference is called **clear** if its CI excludes 0 for at least two of the three models.
Full record of every step, decisions and deviations: `LAB_NOTEBOOK.md`. Pre-registered plans: `ANALYSIS_PLAN.md`. Software and model versions: `ENVIRONMENT.md`, `../requirements.txt`.

## Scoring
- **hallucination**: the call matches no API in the hub database.
- **domain** / **exact**: matched API is in the gold domain / is the gold API (constant-answer baselines are reported next to them).
- **judged validity** (Steps 3a, 4a): two blind LLM annotators (Claude, default model and opus) rate whether the answer is a valid solution; valid = both rate at least 1. These are LLM labels, not human labels.

## Steps
| Step | What | Main files |
|---|---|---|
| Pilot | one model, 120-question samples | `drift_eval.py`, `drift_conflict.py`, `constraint_eval.py`, `results/pilot` |
| 1-2 | model selection, equivalence-aware metric, validation by annotators | `equiv.py`, `labeling/` |
| 3 | main grid: 3 models x 3 hubs x {no docs, paper BM25, dense, oracle}; greedy plus 3 sampled runs | `run_llm.py`, `generic_run.py`, `queue_step3*.sh`, `step3_analysis.py` |
| 4 | verify-and-repair (hallucination detection + candidate-based retry) | `repair_eval.py`, `queue_step4.sh`, `step4_analysis.py`, `labeling/judge_score_repair.py` |
| 5 | documentation drift and conflicting documentation | `drift_step5.py`, `queue_step5.sh`, `step5_analysis.py` |
| 7 | LoRA fine-tuning of a 3B model on three variants (no document / gold document / dense top-1 document), full grid + conflict test (MLX) | `p5_data.py`, `p5_train.py`, `p5_eval.py`, `queue_p5a.sh`, `queue_p5b.sh`, `p5_analysis.py`, `step7_report.py`, `results/p5/`, `results/step7_tables.md` |
| 6 | figures, tables, consolidation | `step6_figures.py`, `step6_tables.py`, `figures/`, `results/step6_tables.md`, `results/RESULTS_MANIFEST.sha256` |

Step 7 uses a separate environment (`../.venv_mlx`, `../requirements_mlx.txt`); its model (Qwen2.5-Coder-3B 4-bit) is not comparable in absolute numbers to the 7-8B Ollama results. Raw model outputs: `results/main/<model>_t<temp>_r<run>/*.jsonl`. Analyses: `results/step{3,4,5}_analysis.json`, `results/step{3,4}_judged_validity.json`.

## Reproduce
```bash
ollama serve &                      # server is not started automatically
../.venv312/bin/python step3_analysis.py && ../.venv312/bin/python step4_analysis.py && ../.venv312/bin/python step5_analysis.py
../.venv312/bin/python step6_figures.py && ../.venv312/bin/python step6_tables.py
shasum -a 256 -c results/RESULTS_MANIFEST.sha256   # run from this folder
```
Re-running the model queues (`queue_step*.sh`) takes roughly 6 h (Step 3), 5 h (Step 4) and 19 h (Step 5).

## Headline results
1. **Without documents the small models hallucinate a lot** (up to 85% on HuggingFace); any retrieval cuts it sharply. The paper's BM25 can lower domain accuracy on Torch Hub below no-docs; dense retrieval does better on TF Hub and HuggingFace. Torch Hub domain accuracy is close to uninformative (constant answer scores 84.9).
2. **Verify-and-repair removes almost all hallucination** with one extra round (at most 1.1% Torch, 1.3% TF, 6.3% HF after repair). The candidates do the work, not the feedback message. Closed-book + repair is at least as good as dense top-1 on judged validity (+9 to +13 points pooled), at 0.13-0.85 extra calls per question.
3. **Documentation drift:** a single changed document is followed 97-100% (Qwen models) except TF Hub `move` and Torch Hub `swap`. With two conflicting documents the models mostly follow position, not content; dates help mainly when the new document is also last; a "use the most recent date" instruction helps clearly; showing only the newest document is the strongest fix. Models differ strongly (H4 not confirmed).

4. **Fine-tuning (Step 7, 3B model, one seed):** tuning without documents (V0) lowers no-document hallucination by 25 points and raises domain accuracy by 39 (pooled). Tuning with the gold document (V1) makes the model depend on documents (95-100% hallucination without one) and copy the first document in conflicts. Tuning with real retrieved documents (V2) is much better under paper BM25 (+24 domain points over base, +23 over V1) but clearly worse with the oracle document (exact match -25 vs base). Both V0 and V2 follow a new document much less often in conflicts.

## Limits
Three 7-8B models (one 3B model, one training seed and the same API database for training and test in Step 7), greedy single runs for Steps 4-5, LLM annotators, synthetic drift mutations, identifier matching instead of execution, TF Hub and HuggingFace on 300-question samples, comparison with the paper's tables is context only. See the limits sections in the notebook.
