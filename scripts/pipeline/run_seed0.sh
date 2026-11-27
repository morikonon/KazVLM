#!/bin/bash
# Whole seed-0 pipeline. Safe to restart: finished steps are skipped, training resumes.
K=~/kazvlm; W=$K/work
export HF_HOME=$K/hf HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
CORPUS=$K/data/coco_kazakh_train_FULL.json IMAGES=$K/images SPLIT=$W/split.json KTEST=$W/karpathy_test_kk.json
QPORT=23571
mkdir -p $W $K/logs
log() { echo "[$(date '+%d.%m %H:%M')] $*" | tee -a $K/logs/progress.log; }
step() {  # step NAME DONE_FILE cmd...
  local name=$1 done=$2; shift 2
  if [ -n "$done" ] && [ -e "$done" ]; then log "skip  $name (done)"; return 0; fi
  log "start $name"
  if "$@" >> $K/logs/$name.log 2>&1; then log "ok    $name"; else log "FAIL  $name (see logs/$name.log)"; return 1; fi
}
wait_for() { until grep -q "$2" $K/logs/$1.log 2>/dev/null; do sleep 60; done; }

train() {  # train PRESET: up to 3 attempts; OOM before the first checkpoint -> micro-batch 4 x 16
  local p=$1 extra=""
  for attempt in 1 2 3; do
    step train_$p "" python scripts/train.py --preset $p --seed 0 --corpus $CORPUS --images $IMAGES --split $SPLIT --out $W/runs $extra && return 0
    if [ ! -e $W/runs/${p}_seed0/last_state.pt ] && grep -q "OutOfMemory\|out of memory" $K/logs/train_$p.log; then
      extra="--micro-batch 4 --grad-accum 16"; log "      $p: OOM, retrying with micro-batch 4 x 16"
    fi
    sleep 120
  done
  return 1
}

cd $K/kazvlm_clean
source $K/venv/bin/activate
log "pipeline started"
wait_for setup_env SETUP_OK; wait_for download COCO_OK

mkdir -p $W/preds_ktest $W/preds $W/qualitative
qolda() {
  [ -x $K/venv_qolda/bin/python ] || { python3 -m venv $K/venv_qolda && $K/venv_qolda/bin/pip install -q "lmdeploy>=0.9.1"; } || return 1
  $K/venv_qolda/bin/lmdeploy serve api_server issai/Qolda --server-port $QPORT --tp 1 --backend pytorch --cache-max-entry-count 0.4 > $K/logs/qolda_server.log 2>&1 &
  local srv=$!
  for i in $(seq 120); do curl -sf localhost:$QPORT/v1/models > /dev/null && break; sleep 10; done
  $K/venv/bin/python baselines/qolda_lmdeploy.py --corpus $KTEST --images $IMAGES --port $QPORT --out $W/preds_ktest/qolda.jsonl
  local rc=$?
  kill $srv; sleep 20; pkill -u $USER -f 'lmdeploy serve' ; true
  return $rc
}
# Part 2: needs the corpus and the HF token (KazLLM is gated)
if [ ! -e $CORPUS ] || [ ! -e $HF_HOME/token ]; then log "waiting for corpus ($CORPUS) and HF token ($HF_HOME/token)"; fi
until [ -e $CORPUS ] && [ -e $HF_HOME/token ]; do sleep 60; done
for i in $(seq 90); do grep -q KAZLLM_OK $K/logs/download_kazllm.log 2>/dev/null && break; sleep 60; done

step split $SPLIT python scripts/make_split.py --corpus $CORPUS --out $SPLIT
step timing_C $W/timing/C_seed0/run_info.json python scripts/train.py --preset C --seed 0 --corpus $CORPUS --images $IMAGES --split $SPLIT --out $W/timing --max-updates 20 --no-resume \
  && log "      timing: $(tail -n 1 $W/timing/C_seed0/train_log.csv)"

after_train() {  # test captions, photo captions, Karpathy-test captions for one model
  local n=$1_seed0
  [ -e $W/runs/$n/run_info.json ] || return 1
  step gen_$n $W/preds/$n.jsonl python scripts/generate.py --run $W/runs/$n --corpus $CORPUS --images $IMAGES --split $SPLIT --out $W/preds/$n.jsonl
  step qual_$n $W/qualitative/$n.jsonl python scripts/generate.py --run $W/runs/$n --image-dir $K/qualitative --out $W/qualitative/$n.jsonl
  [ -e $KTEST ] && step ktest_$n $W/preds_ktest/$n.jsonl python scripts/generate.py --run $W/runs/$n --corpus $KTEST --images $IMAGES --subset all --out $W/preds_ktest/$n.jsonl
}
preds() { local out=(); for n in "$@"; do [ -e $W/preds/$n.jsonl ] && out+=(--pred $n=$W/preds/$n.jsonl); done; echo "${out[@]}"; }

train C && after_train C
step eval_C_only $W/results/C_only/summary.json python scripts/evaluate.py $(preds C_seed0) --out $W/results/C_only --legacy
step nllb_karpathy_test $KTEST python scripts/translate_nllb.py --karpathy $K/dataset_coco.json --splits test --out $KTEST
[ -e $KTEST ] && [ -e $W/runs/C_seed0/run_info.json ] && step ktest_C_seed0 $W/preds_ktest/C_seed0.jsonl python scripts/generate.py --run $W/runs/C_seed0 --corpus $KTEST --images $IMAGES --subset all --out $W/preds_ktest/C_seed0.jsonl
train B && after_train B
step eval_BC $W/results/BC/summary.json python scripts/evaluate.py $(preds B_seed0 C_seed0) --out $W/results/BC
train A && after_train A

step eval_seed0 $W/results/seed0/summary.json python scripts/evaluate.py $(preds A_seed0 B_seed0 C_seed0) --out $W/results/seed0 --legacy
step figure2 $W/figure2.png python scripts/plot_curves.py --run "Model A (linear)=$W/runs/A_seed0" --run "Model B (abstractor)=$W/runs/B_seed0" --run "Model C (abstractor + LoRA)=$W/runs/C_seed0" --out $W/figure2.png
HE=(); for n in A B C; do [ -e $W/preds/${n}_seed0.jsonl ] && HE+=(--pred $n=$W/preds/${n}_seed0.jsonl); done
step human_eval_make $W/human_eval/key.json python scripts/human_eval.py make "${HE[@]}" --images $IMAGES --n 100 --out $W/human_eval
step translation_qa_make $W/translation_qa python scripts/translation_qa.py make --corpus $CORPUS --split $SPLIT --n 200 --out $W/translation_qa

[ -e $KTEST ] && step qolda $W/preds_ktest/.qolda_done timeout 4h bash -c "$(declare -f qolda); K=$K W=$W KTEST=$KTEST IMAGES=$IMAGES QPORT=$QPORT; cd $K/kazvlm_clean; qolda" && touch $W/preds_ktest/.qolda_done
KP=(); for n in A_seed0 B_seed0 C_seed0 qolda expansionnet; do [ -e $W/preds_ktest/$n.jsonl ] && KP+=(--pred $n=$W/preds_ktest/$n.jsonl); done
[ ${#KP[@]} -gt 0 ] && step eval_karpathy_test $W/results/karpathy_test/summary.json python scripts/evaluate.py "${KP[@]}" --out $W/results/karpathy_test

log "pipeline finished"
