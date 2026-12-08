#!/bin/bash
# Experiment B queue: end-to-end Torch Hub runs. Resumable (each config appends to its own jsonl).
cd "$(dirname "$0")"
for cfg in "none 0" "oracle 1" "bm25_paper 1" "dense 1" "hybrid_rrf 1" "dense 3" "hybrid_rrf 3" "bm25_paper 3"; do
  ../.venv312/bin/python run_llm.py $cfg >> results/queue_B_summary.jsonl 2>> results/queue_B_errors.log
done
echo DONE >> results/queue_B_summary.jsonl
