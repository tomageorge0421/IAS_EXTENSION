#!/bin/bash
# Step 5 (P4): documentation drift and conflicting documentation (ANALYSIS_PLAN.md section 9). Greedy runs, three models, three hubs.
# One model at a time (no reloads). Resumable: rerun the script to continue (finished questions are skipped).
cd "$(dirname "$0")"
S=results/step5_summary.jsonl; E=results/step5_errors.log
export GORILLA_PHASE=main GORILLA_TEMP=0 GORILLA_REP=0
PY=../.venv312/bin/python
for m in qwen2.5-coder:7b llama3.1:8b qwen3:8b; do
  export GORILLA_MODEL=$m
  echo "{\"start\": \"$m\", \"at\": \"$(date '+%F %T')\"}" >> $S
  for hub in torchhub tensorflowhub huggingface; do
    case $hub in torchhub) extra=swap;; tensorflowhub) extra=version;; huggingface) extra=;; esac
    for mut in control rename move $extra rename_hint; do
      $PY drift_step5.py single $hub $mut >> $S 2>> $E
    done
    for kind in rename move; do
      for dated in 0 1; do
        for order in new_first stale_first; do
          $PY drift_step5.py conflict $hub $kind $dated $order none >> $S 2>> $E
        done
      done
      for order in new_first stale_first; do
        $PY drift_step5.py conflict $hub $kind 1 $order instruction >> $S 2>> $E
      done
      $PY drift_step5.py conflict $hub $kind 1 na keep_newest >> $S 2>> $E
    done
  done
  echo "MODEL_DONE $m" >> $S
  ollama stop $m >/dev/null 2>&1
done
echo DONE >> $S
