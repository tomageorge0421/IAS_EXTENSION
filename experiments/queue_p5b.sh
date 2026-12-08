#!/bin/bash
# Step 7 (P5), phase B: full grid + conflict test for base, V0, V1, V2. Sequential, resumable (rerun to continue).
cd "$(dirname "$0")"
PY=../.venv_mlx/bin/python; S=results/p5_summary.jsonl; E=results/p5_errors.log
echo "{\"phaseB_start\": \"$(date '+%F %T')\"}" >> $S
for spec in "p5-base none" "p5-v0 p5_models/v0_none/final" "p5-v1 p5_models/v1_oracle/final" "p5-v2 p5_models/v2_dense/final"; do
  set -- $spec
  $PY p5_eval.py $1 $2 grid all >> $S 2>> $E
  $PY p5_eval.py $1 $2 conflict >> $S 2>> $E
  echo "{\"phaseB_model_done\": \"$1\", \"at\": \"$(date '+%F %T')\"}" >> $S
done
echo PHASE_B_DONE >> $S
