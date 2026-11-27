#!/bin/bash
K=~/kazvlm; W=$K/work; export HF_HOME=$K/hf PYTHONUNBUFFERED=1
cd $K/kazvlm_clean; source $K/venv/bin/activate
log() { echo "[$(date '+%d.%m %H:%M')] $*" | tee -a $K/logs/progress.log; }
log "start qolda_hf"
for bs in 4 2 1; do
  python baselines/qolda_hf.py --corpus $W/karpathy_test_kk.json --images $K/images --out $W/preds_ktest/qolda.jsonl --batch-size $bs >> $K/logs/qolda_hf.log 2>&1 && { log "ok    qolda_hf ($(wc -l < $W/preds_ktest/qolda.jsonl) images)"; break; }
  log "      qolda_hf batch $bs failed, retrying smaller"
done
KP=(); for n in A_seed0 B_seed0 C_seed0 qolda; do [ -e $W/preds_ktest/$n.jsonl ] && KP+=(--pred $n=$W/preds_ktest/$n.jsonl); done
rm -rf $W/results/karpathy_test
log "start eval_karpathy_test"
python scripts/evaluate.py "${KP[@]}" --out $W/results/karpathy_test >> $K/logs/eval_karpathy_test.log 2>&1 && log "ok    eval_karpathy_test" || log "FAIL  eval_karpathy_test"
log "qolda finished"
