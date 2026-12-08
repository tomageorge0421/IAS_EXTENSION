#!/bin/bash
cd "$(dirname "$0")"
for c in "drift_conflict.py move 1 new_first" "drift_conflict.py move 1 stale_first" "drift_conflict.py move 0 new_first" "drift_conflict.py move 0 stale_first" "drift_conflict.py rename 1 new_first" "drift_conflict.py rename 1 stale_first" \
  "generic_run.py tensorflowhub none 0" "generic_run.py tensorflowhub bm25_paper 1" "generic_run.py tensorflowhub dense 1" "generic_run.py tensorflowhub oracle 1" \
  "generic_run.py huggingface none 0" "generic_run.py huggingface bm25_paper 1" "generic_run.py huggingface dense 1" "generic_run.py huggingface oracle 1"; do
  ../.venv312/bin/python $c >> results/queue_2_summary.jsonl 2>> results/queue_2_errors.log
done
echo DONE >> results/queue_2_summary.jsonl
