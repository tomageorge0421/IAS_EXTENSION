#!/bin/bash
# Step 4 (P3): verify-and-repair on the Step 3 greedy answers (ANALYSIS_PLAN.md section 8). Chained: waits for Step 3 to end.
# Primary arm (cand_q) first for all models, then retry and cand_c. Resumable: rerun the script to continue.
cd "$(dirname "$0")"
S=results/step4_summary.jsonl; E=results/step4_errors.log
until grep -q DONE results/step3b_summary.jsonl; do
  pgrep -f queue_step3b.sh >/dev/null || { echo "{\"abort\": \"step 3 queue stopped without DONE\", \"at\": \"$(date '+%F %T')\"}" >> $S; exit 1; }
  sleep 60
done
export GORILLA_PHASE=main GORILLA_TEMP=0 GORILLA_REP=0
PY=../.venv312/bin/python
for arm in cand_q retry cand_c; do
  for m in qwen2.5-coder:7b llama3.1:8b qwen3:8b; do
    export GORILLA_MODEL=$m
    echo "{\"start\": \"$m $arm\", \"at\": \"$(date '+%F %T')\"}" >> $S
    for hub in torchhub tensorflowhub huggingface; do
      for s in none_k0 bm25_paper_k1 dense_k1; do
        $PY repair_eval.py $hub $s $arm >> $S 2>> $E
      done
    done
    ollama stop $m >/dev/null 2>&1
  done
  echo "ARM_DONE $arm" >> $S
done
echo DONE >> $S
