#!/bin/bash
# Seeds 1-2 for A/B/C; after each seed, mean ± std over all finished seeds. Restartable.
K=~/kazvlm; W=$K/work
export HF_HOME=$K/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
CORPUS=$K/data/coco_kazakh_train_FULL.json IMAGES=$K/images SPLIT=$W/split.json
log() { echo "[$(date '+%d.%m %H:%M')] $*" | tee -a $K/logs/progress.log; }
step() {
  local name=$1 done=$2; shift 2
  if [ -n "$done" ] && [ -e "$done" ]; then log "skip  $name (done)"; return 0; fi
  log "start $name"
  if "$@" >> $K/logs/$name.log 2>&1; then log "ok    $name"; else log "FAIL  $name (see logs/$name.log)"; return 1; fi
}
cd $K/kazvlm_clean; source $K/venv/bin/activate
until grep -q "qolda finished" $K/logs/progress.log; do sleep 60; done
log "extra seeds started"
for seed in 1 2; do
  for p in C B A; do
    n=${p}_seed$seed
    for attempt in 1 2 3; do
      step train_$n "" python scripts/train.py --preset $p --seed $seed --corpus $CORPUS --images $IMAGES --split $SPLIT --out $W/runs && break
      sleep 120
    done
    [ -e $W/runs/$n/run_info.json ] && step gen_$n $W/preds/$n.jsonl python scripts/generate.py --run $W/runs/$n --corpus $CORPUS --images $IMAGES --split $SPLIT --out $W/preds/$n.jsonl
  done
  PRED=(); for p in A B C; do for s in $(seq 0 $seed); do [ -e $W/preds/${p}_seed$s.jsonl ] && PRED+=(--pred ${p}_seed$s=$W/preds/${p}_seed$s.jsonl); done; done
  step eval_seeds_0-$seed $W/results/seeds_0-$seed/summary.json python scripts/evaluate.py "${PRED[@]}" --out $W/results/seeds_0-$seed
done
log "extra seeds finished"
