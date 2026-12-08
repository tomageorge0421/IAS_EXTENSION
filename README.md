# Reliable API calling for LLMs: an extension of Gorilla

This repository contains (1) the original **Gorilla** code, (2) our **extension experiments** on top of it, (3) the **paper** that reports them, (4) the **presentation**, and (5) the original **proposal**.

Everything was run locally on one MacBook Pro (M1 Pro, 16 GB) with open models and **no paid API**.

> **Author:** George Toma, Technical University of Cluj-Napoca
> **Original work:** *Gorilla: Large Language Model Connected with Massive APIs*, Patil, Zhang, Wang, Gonzalez, 2023 ([arXiv:2305.15334](https://arxiv.org/abs/2305.15334))

---

## 1. Repository layout

| Folder / file | What it contains |
|---|---|
| [`gorilla/`](gorilla) | The original Gorilla repository, **unchanged** (code, APIBench data, evaluators). Under its original Apache-2.0 license (`gorilla/LICENSE`). We use its data and evaluation scripts. |
| [`experiments/`](experiments) | **Our additions**: all experiment code, results, annotator labels, analysis, figures, the lab notebook. See section 3. |
| [`paper/paper_IAS.pdf`](paper/paper_IAS.pdf) | The paper (IEEE two-column format, 9 pages with references). |
| [`presentation/Gorilla_Extension_Final.pptx`](presentation/Gorilla_Extension_Final.pptx) | The final 12-slide presentation, with speaker notes. Earlier decks are in `presentation/previous/` (review of the Gorilla paper, and an earlier results deck). |
| [`proposal/Gorilla_Extension_Proposal.docx`](proposal/Gorilla_Extension_Proposal.docx) | The original proposal that defined the work (items P1 to P5). |
| [`requirements.txt`](requirements.txt), [`requirements_mlx.txt`](requirements_mlx.txt) | Exact package versions: experiments with Ollama, and fine-tuning with MLX. |

---

## 2. What we did (from the proposal)

The proposal "*Reliable API calling for LLMs: retrieval, constraints and documentation drift*" started from open points we found in Gorilla:

- the claim that the model adapts to changing documentation rests on two examples and no metric;
- retrieval is limited to top-1 BM25 or an LLM index;
- the benchmark is lenient: 77 of 94 Torch Hub APIs share one domain label, and the 688 TensorFlow Hub test questions map to only 62 distinct reference APIs;
- the released response files do not reproduce the paper's tables (for example 93.0 against 67.2).

All five proposal items were carried out:

| Item | Question | What was done | Status |
|---|---|---|---|
| **P1** | Does the retriever matter? | Three open models (Qwen2.5-Coder 7B, Llama 3.1 8B, Qwen3 8B) x three APIBench hubs x four settings (no documents, Gorilla's BM25, dense retrieval, oracle document), greedy plus three sampled runs. | Done |
| **P2** | A fairer metric? | An equivalence-aware score was built and validated against annotators. It **failed our pre-set bar** (kappa 0.37 < 0.4), so we added an **LLM-judged validity** score instead (two blind LLM annotators, a third one on a 30-item sample). | Changed, reported |
| **P3** | Can hallucination be repaired? | Verify every call against the API catalogue, then one repair round in three variants (retry only, candidates from the flagged call, candidates from the question). | Done |
| **P4** | Does the model follow changed documentation? | Five edit types (rename, move, swap, version, rename with hint), then two conflicting documents with order, dates, an instruction and keep-only-the-newest. | Done |
| **P5** (optional) | Does the training recipe survive retrieval noise? | Reduced version: Qwen2.5-Coder 3B (4-bit), LoRA, three variants trained on the same data (V0 no document, V1 gold document = Gorilla recipe, V2 documents from a real retriever). Design and stop rule fixed before any output. | Done (reduced) |

---

## 3. The code (`experiments/`)

Start with [`experiments/README.md`](experiments/README.md) (steps, how to reproduce, headline results) and [`experiments/LAB_NOTEBOOK.md`](experiments/LAB_NOTEBOOK.md) (every step, decision, deviation and result, in order). The analysis designs, written **before** the runs, are in [`experiments/ANALYSIS_PLAN.md`](experiments/ANALYSIS_PLAN.md); software and model versions are in [`experiments/ENVIRONMENT.md`](experiments/ENVIRONMENT.md).

| Study | Code | Outputs |
|---|---|---|
| Pilot, benchmark audit | `drift_eval.py`, `drift_conflict.py`, `constraint_eval.py`, `retrieval_eval.py` | `results/pilot/` |
| Metrics (equivalence, constant-answer baselines) | `equiv.py`, `rescore.py` | `results/step2_*.json` |
| P1 retrieval grid | `run_llm.py`, `generic_run.py`, `queue_step3*.sh`, `step3_analysis.py` | `results/main/`, `results/step3_analysis.json` |
| Judged validity (LLM annotators) | `labeling/` (guideline, sampling, scoring) | `labeling/judge/labels_*.jsonl`, `results/step3_judged_validity.json` |
| P3 verify and repair | `repair_eval.py`, `queue_step4.sh`, `step4_analysis.py` | `results/step4_analysis.json`, `results/step4_judged_validity.json` |
| P4 drift and conflicts | `drift_step5.py`, `queue_step5.sh`, `step5_analysis.py` | `results/step5_analysis.json` |
| P5 fine-tuning | `p5_data.py`, `p5_train.py`, `p5_eval.py`, `queue_p5a.sh`, `queue_p5b.sh`, `p5_analysis.py` | `p5_data/` (training sets), `p5_models/*/final` (LoRA adapters), `results/p5/`, `results/p5_analysis.json` |
| Figures and tables | `step6_figures.py`, `step6_tables.py`, `step7_report.py` | `figures/` (PNG and PDF), `results/step6_tables.md`, `results/step7_tables.md` |

Notes:

- **Raw model outputs** are stored as `.jsonl` under `experiments/results/main/<model>_t<temperature>_r<run>/` (and `results/p5/`). Every run is logged in `results/run_registry.jsonl`.
- **Integrity:** `experiments/results/RESULTS_MANIFEST.sha256` lists SHA-256 checksums of the result files. Check with `cd experiments && shasum -a 256 -c results/RESULTS_MANIFEST.sha256`.
- **Not included:** the intermediate fine-tuning checkpoints (about 2.2 GB) and the virtual environments. The final adapters of the three tuned models are included.

### Reproducing

```bash
# Experiments on the 7-8B models (Ollama must be running)
python -m venv .venv312 && .venv312/bin/pip install -r requirements.txt
ollama serve &                       # models: qwen2.5-coder:7b, llama3.1:8b, qwen3:8b, nomic-embed-text
cd experiments
../.venv312/bin/python step3_analysis.py && ../.venv312/bin/python step4_analysis.py && ../.venv312/bin/python step5_analysis.py

# Fine-tuning (Apple Silicon, MLX)
python -m venv .venv_mlx && .venv_mlx/bin/pip install -r requirements_mlx.txt
../.venv_mlx/bin/python p5_data.py   # builds the three training variants
./queue_p5a.sh                       # trains V0, V1, V2 and runs the early check
./queue_p5b.sh                       # full evaluation of base and tuned models
../.venv_mlx/bin/python p5_analysis.py full
```

The analysis scripts re-compute every number in the paper from the stored raw outputs. Re-running the model queues takes roughly 6 h (retrieval), 5 h (repair), 19 h (drift) and 11 h (fine-tuning) on the laptop.

---

## 4. The paper (`paper/paper_IAS.pdf`)

*Retrieval, Repair and Drift in API-Calling Language Models: An Extension of Gorilla Run on a Laptop.*

It follows the proposal in four studies:

1. **Retrieval and hallucination.** Retrieval quality decides, not retrieval itself. Gorilla's BM25 is worse than giving no document on Torch Hub (domain accuracy -21 points for Qwen2.5-Coder), while a dense retriever raises LLM-judged validity by 14 to 19 points over BM25. On Torch Hub the constant-answer baseline for domain accuracy is already 84.9%, so conclusions there rest on hallucination, exact match and judged validity.
2. **Verify and repair.** Telling the model its call is invalid helps little; the list of catalogue candidates does the work. One repair round leaves at most 1.1% (Torch Hub), 1.3% (TF Hub) and 6.3% (HuggingFace) hallucinated answers, for 0.13 to 0.85 extra model calls per question.
3. **Documentation drift.** One changed document is mostly followed (93 to 99% for rename and move), with exceptions (TF Hub move 75%, Torch Hub swap 83%). With two conflicting documents the models follow position more than content; showing only the newest document (85 to 97%) is the most robust fix.
4. **Fine-tuning with retrieval noise.** Training with the gold document (Gorilla's recipe) makes the model depend on documents (95 to 100% hallucination without one) and sensitive to their order. Training with real retrieved documents is far more robust under real retrieval (+24 domain points with BM25) but costs exact match when the document is correct (-25 points).

The paper also reports the benchmark audit, the failed equivalence metric, a pilot on other retrievers and metadata constraints, and a statement of limits.

---

## 5. The presentation (`presentation/Gorilla_Extension_Final.pptx`)

12 slides, with speaker notes on every slide:

1. Title
2. Starting point: Gorilla and the open points we found
3. The proposal and what was delivered (P1 to P5)
4. How the experiments were run
5. P1: retrieval quality decides
6. Judged validity and the P2 metric
7. P3: verify and repair
8. P4: one changed document
9. P4: two conflicting documents
10. P5: fine-tuning with retrieval noise
11. P5: what the training variants cost
12. Conclusions, limits and next steps

---

## 6. Limits

- Annotators for judged validity are **language models** (two Claude models and a third on a 30-item sample); there are **no human labels**.
- Fine-tuning uses one 3B model (4-bit), one seed and one epoch; training and test APIs come from the same database, so part of the gain without documents is probably memorised API names.
- Calls are matched by name, not executed.
- TensorFlow Hub and HuggingFace are evaluated on 300-question samples.
- Comparison with the numbers in the Gorilla paper is qualitative only (different prompts, scoring and models).

---

## 7. Credits and license

- The `gorilla/` folder is the original Gorilla repository by Patil et al. (UC Berkeley) under the **Apache License 2.0**; see `gorilla/LICENSE`.
- Models used: Qwen2.5-Coder, Llama 3.1, Qwen3 (via Ollama), `nomic-embed-text` (embeddings), and Qwen2.5-Coder-3B-Instruct 4-bit (MLX) for fine-tuning; see their respective licenses.
- Our additions are in `experiments/`, `paper/`, `presentation/` and `proposal/`.
