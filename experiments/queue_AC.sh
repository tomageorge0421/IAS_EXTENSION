#!/bin/bash
# Waits for queue B to finish, then runs experiments A (drift) and C (constraints).
cd "$(dirname "$0")"
while ! grep -q DONE results/queue_B_summary.jsonl; do sleep 30; done
for c in constraint_eval.py:plain constraint_eval.py:retr constraint_eval.py:prefilter constraint_eval.py:oracle_f drift_eval.py:control drift_eval.py:rename drift_eval.py:move drift_eval.py:swap drift_eval.py:rename_hint; do
  ../.venv312/bin/python ${c%%:*} ${c##*:} >> results/queue_AC_summary.jsonl 2>> results/queue_AC_errors.log
done
echo DONE >> results/queue_AC_summary.jsonl
