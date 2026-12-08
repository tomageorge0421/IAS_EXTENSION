#!/bin/bash
# Step 3, second launch (2026-11-14): (1) fix the greedy TF Hub / HuggingFace rows, (2) three sampled repeats with one seed per question.
# Resumable: rerun the script to continue.
cd "$(dirname "$0")"
export GORILLA_PHASE=main
PY=../.venv312/bin/python
S=results/step3b_summary.jsonl; E=results/step3b_errors.log
export GORILLA_TEMP=0 GORILLA_REP=0
if ! grep -q GREEDY_FIXED $S 2>/dev/null; then
  for m in qwen2.5-coder:7b llama3.1:8b qwen3:8b; do
    export GORILLA_MODEL=$m
    echo "{\"start\": \"$m greedy parse fix\", \"at\": \"$(date '+%F %T')\"}" >> $S
    $PY fix_greedy_parse.py >> $S 2>> $E
    ollama stop $m >/dev/null 2>&1
  done
  echo GREEDY_FIXED >> $S
fi
one_run () {
  for cfg in "none 0" "bm25_paper 1" "dense 1" "oracle 1"; do
    $PY run_llm.py $cfg >> $S 2>> $E
    $PY generic_run.py tensorflowhub $cfg 300 >> $S 2>> $E
    $PY generic_run.py huggingface $cfg 300 >> $S 2>> $E
  done
}
for rep in 1 2 3; do
  export GORILLA_TEMP=0.7 GORILLA_REP=$rep
  for m in qwen2.5-coder:7b llama3.1:8b qwen3:8b; do
    export GORILLA_MODEL=$m
    echo "{\"start\": \"$m t0.7 r$rep\", \"at\": \"$(date '+%F %T')\"}" >> $S
    one_run
    ollama stop $m >/dev/null 2>&1
  done
done
echo DONE >> $S
