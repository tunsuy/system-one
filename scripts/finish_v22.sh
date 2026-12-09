#!/bin/bash
# v2.2 finish chain: wait training -> postprocess -> evaluate -> restart server -> DI rerun.
set -u
LOG=$SLM_ROOT/v22_chain.log
PY35=$SLM_ROOT/venv35/bin/python
PYDI=$SLM_ROOT/venv_di311/bin/python
RUN=$SLM_ROOT/runs/main_v22

echo "[v22chain] $(date) waiting for training DONE..." >> $LOG
until grep -q "^DONE" $SLM_ROOT/main_v22.log 2>/dev/null; do sleep 120; done
echo "[v22chain] $(date) training done: $(grep '^DONE' $SLM_ROOT/main_v22.log)" >> $LOG
sleep 30

# free GPU7 (old server), then postprocess + evaluate
pkill -f systemone_server; sleep 5
echo "[v22chain] $(date) postprocess..." >> $LOG
cd $SLM_ROOT && CUDA_VISIBLE_DEVICES=7 $PY35 src/postprocess.py \
  --run $RUN --data_dir $SLM_ROOT/prepared_v2_full --mode full --read_layer 16 >> $LOG 2>&1
echo "[v22chain] postprocess exit=$?" >> $LOG

CUDA_VISIBLE_DEVICES=7 $PY35 src/evaluate_v2.py \
  --run $RUN/selected --data_dir $SLM_ROOT/prepared_v2_full --mode full --read_layer 16 \
  --out $RUN/eval_report.json >> $LOG 2>&1
echo "[v22chain] evaluate exit=$?" >> $LOG

# restart System One server with v2.2 selected weights
echo "[v22chain] $(date) restarting serve with v2.2 weights..." >> $LOG
cd $SLM_ROOT && setsid nohup env CUDA_VISIBLE_DEVICES=7 $PY35 src/systemone_server.py \
  --weights $RUN/selected --port 8000 > $SLM_ROOT/serve_v22.log 2>&1 < /dev/null &
for i in $(seq 1 40); do sleep 10; curl -s -m 5 http://127.0.0.1:8000/health > /dev/null && break; done
curl -s -m 5 http://127.0.0.1:8000/health >> $LOG 2>&1; echo >> $LOG

# DI rerun (suite already imported at $SLM_ROOT/di/suite-0.3)
echo "[v22chain] $(date) DI pipeline v2.2 start..." >> $LOG
cd $SLM_ROOT/di && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
  $PYDI -m decision_index pipeline \
    --engine http \
    --option base_url=http://127.0.0.1:8000 \
    --option model=decision-v2.2 \
    --no-verify \
    --out $SLM_ROOT/runs/di_v22 >> $LOG 2>&1
echo "[v22chain] DI exit=$?" >> $LOG
echo "[v22chain] V22_CHAIN_DONE $(date)" >> $LOG
