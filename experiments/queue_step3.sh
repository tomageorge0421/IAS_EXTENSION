#!/bin/bash
# Step 3 (P1): main grid. Greedy runs for all models first, then 3 sampled repeats. Resumable: rerun the script to continue.
cd "$(dirname "$0")"
export GORILLA_PHASE=main
PY=../.venv312/bin/python
S=results/step3_summary.jsonl; E=results/step3_errors.log
one_run () {
  for cfg in "none 0" "bm25_paper 1" "dense 1" "oracle 1"; do
    $PY run_llm.py $cfg >> $S 2>> $E
    $PY generic_run.py tensorflowhub $cfg 300 >> $S 2>> $E
    $PY generic_run.py huggingface $cfg 300 >> $S 2>> $E
  done
}
for spec in "0 0" "0.7 1" "0.7 2" "0.7 3"; do
  set -- $spec; export GORILLA_TEMP=$1 GORILLA_REP=$2
  for m in qwen2.5-coder:7b llama3.1:8b qwen3:8b; do
    export GORILLA_MODEL=$m
    echo "{\"start\": \"$m t$1 r$2\", \"at\": \"$(date '+%F %T')\"}" >> $S
    one_run
    ollama stop $m >/dev/null 2>&1
  done
done
echo DONE >> $S
