# Environment (for reproducibility)

| Item | Value |
|---|---|
| Machine | MacBook Pro, Apple M1 Pro, 16 GB unified memory |
| OS | macOS 26.6.2 (arm64) |
| Python | 3.12.14 (`.venv312`, packages in `../requirements.txt`) |
| LLM runtime | Ollama 0.40.1 (local server, `http://localhost:11434`) |
| Generator model (pilot) | `qwen2.5-coder:7b`, 7.6B parameters, Q4_K_M, digest id dae161e27b0e |
| Embedding model | `nomic-embed-text`, 137M parameters, F16, digest id 0a109f422b47 |
| Generation settings | system prompt in `run_llm.py`, `num_ctx` 8192, `num_predict` 160; pilot: temperature 0, seed 0 |
| Data | `gorilla/data/` from a shallow clone of github.com/ShishirPatil/gorilla (main), taken 2026-10-08; commit hash not recorded (the `.git` folder was not carried over when the project moved) |

## Conventions
- Output layout: `results/<phase>/<model>_t<temperature>_r<repeat>/<experiment file>.jsonl`; phases are `pilot` (frozen baseline), `main` (new experiments), `check` (sanity runs).
- Every run appends one line to `results/run_registry.jsonl` (time, model, temperature, repeat, script, arguments, summary numbers).
- Run settings are controlled by environment variables: `GORILLA_MODEL`, `GORILLA_TEMP`, `GORILLA_REP` (also the sampling seed), `GORILLA_PHASE`.
- Scoring: `domain` (paper-style, same domain as gold), `exact` (gold API itself), `halluc` (matches no API in the database). All intervals are 95% percentile bootstrap over questions (`analysis.py`, 5000 resamples).
- Pilot files are checksummed in `results/PILOT_MANIFEST.sha256`; they must not be edited.

## Added in Steps 3-6 (2026-11)
| Item | Value |
|---|---|
| Models used in the main grid | `qwen2.5-coder:7b` (dae161e27b0e), `llama3.1:8b` (46e0c10c039e), `qwen3:8b` (500a1f067a9f, thinking off via `think: false`); embeddings `nomic-embed-text` (0a109f422b47) |
| Ollama | 0.40.1; the server is started by hand (`ollama serve`) and was restarted on 2026-11-20 |
| Plotting | matplotlib 3.11.2 (installed 2026-11-21 into `.venv312` for Step 6 figures only; no experiment depends on it); `requirements.txt` updated |
| Step 6 outputs | `figures/` (PNG 200 dpi and PDF), `results/step6_tables.md` (generated from the stored analysis JSON files by `step6_figures.py` and `step6_tables.py`) |

## Added in Step 7 (P5, 2026-11-21/22)
| Item | Value |
|---|---|
| Fine-tuned model | `mlx-community/Qwen2.5-Coder-3B-Instruct-4bit`, LoRA (rank 8, scale 20, 16 layers, lr 1e-4, one epoch, batch 1 x accumulation 4, answer-only loss) |
| Stack | separate venv `.venv_mlx` (Python 3.12): mlx 0.32.4, mlx-lm 0.32.2, transformers 5.24.0; full list in `../requirements_mlx.txt`. `.venv312` was not touched except matplotlib use for `step7_report.py`. |
| Training data / adapters | `p5_data/` (V0, V1, V2 jsonl + `meta.json`), `p5_models/<variant>/final/` (adapters, about 2.3 GB for all segments and checkpoints), `train_summary.json` per variant |
| Retrieval during evaluation | Ollama must be running (`nomic-embed-text` query embeddings) |
| Step 7 outputs | `results/p5/`, `results/p5_summary.jsonl`, `results/p5_analysis*.json`, `figures/fig7_p5_grid`, `figures/fig8_p5_conflict`, `results/step7_tables.md` (made by `step7_report.py`) |
| Runtime | phase A (training 3 variants + slices) 18:20 to 23:07; phase B (full grid + conflict for 4 models) 23:18 to 05:08 |
