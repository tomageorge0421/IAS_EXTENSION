#!/bin/bash
# Step 1: smoke test of candidate models on the same 30 Torch Hub questions (none + dense top-1).
cd "$(dirname "$0")"
export GORILLA_PHASE=step1_smoke GORILLA_TEMP=0 GORILLA_REP=0
LOG=results/step1_smoke_resources.log; : > $LOG
for m in qwen2.5-coder:7b llama3.1:8b qwen3:8b; do
  export GORILLA_MODEL=$m
  echo "== $m  swap before: $(sysctl -n vm.swapusage)" >> $LOG
  ../.venv312/bin/python run_llm.py none 0 30 >> results/step1_smoke_summary.jsonl 2>> results/step1_smoke_errors.log
  ../.venv312/bin/python run_llm.py dense 1 30 >> results/step1_smoke_summary.jsonl 2>> results/step1_smoke_errors.log
  ollama ps >> $LOG
  echo "swap after: $(sysctl -n vm.swapusage)" >> $LOG
  ollama stop $m >/dev/null 2>&1
done
echo DONE >> results/step1_smoke_summary.jsonl
