#!/bin/bash
# Step 7 (P5), phase A: base slice, then for each variant: train, slice. Sequential (memory). Resumable: rerun to continue.
# Slice = first 100 questions of each test set, settings none and dense (ANALYSIS_PLAN.md section 10, early check).
cd "$(dirname "$0")"
PY=../.venv_mlx/bin/python; S=results/p5_summary.jsonl; E=results/p5_errors.log
echo "{\"phaseA_start\": \"$(date '+%F %T')\"}" >> $S
$PY p5_eval.py p5-base none grid 100 none,dense >> $S 2>> $E
for v in v0_none v1_oracle v2_dense; do
  $PY p5_train.py $v >> $S 2>> $E
  tag=p5-${v%%_*}
  $PY p5_eval.py $tag p5_models/$v/final grid 100 none,dense >> $S 2>> $E
  echo "{\"variant_done\": \"$v\", \"at\": \"$(date '+%F %T')\"}" >> $S
done
echo PHASE_A_DONE >> $S
