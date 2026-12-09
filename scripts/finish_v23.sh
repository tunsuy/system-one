#!/bin/bash
# v2.3 finish chain: wait training -> postprocess -> evaluate ->
# serve under KEEPALIVE (v2.2 lesson: bare server got SIGTERMed mid-DI) ->
# DI pipeline -> kill serve -> done.
set -u
LOG=$SLM_ROOT/v23_chain.log
PY35=$SLM_ROOT/venv35/bin/python
PYDI=$SLM_ROOT/venv_di311/bin/python
RUN=$SLM_ROOT/runs/main_v23

echo "[v23chain] $(date) waiting for training DONE..." >> $LOG
until grep -q "^DONE" $SLM_ROOT/main_v23.log 2>/dev/null; do sleep 120; done
echo "[v23chain] $(date) training done: $(grep '^DONE' $SLM_ROOT/main_v23.log)" >> $LOG
sleep 30

echo "[v23chain] $(date) postprocess..." >> $LOG
cd $SLM_ROOT && CUDA_VISIBLE_DEVICES=7 $PY35 src/postprocess.py \
  --run $RUN --data_dir $SLM_ROOT/prepared_v2_full --mode full --read_layer 16 >> $LOG 2>&1
echo "[v23chain] postprocess exit=$?" >> $LOG

CUDA_VISIBLE_DEVICES=7 $PY35 src/evaluate_v2.py \
  --run $RUN/selected --data_dir $SLM_ROOT/prepared_v2_full --mode full --read_layer 16 \
  --out $RUN/eval_report.json >> $LOG 2>&1
echo "[v23chain] evaluate exit=$?" >> $LOG

# keepalive-supervised server (restarts if externally killed)
cat > $SLM_ROOT/serve_keepalive_v23.sh <<'KEOF'
#!/bin/bash
cd $SLM_ROOT
while [ ! -f $SLM_ROOT/stop_keepalive_v23 ]; do
  env CUDA_VISIBLE_DEVICES=7 $SLM_ROOT/venv35/bin/python src/systemone_server.py \
    --weights $SLM_ROOT/runs/main_v23/selected --port 8000 >> $SLM_ROOT/serve_v23.log 2>&1
  echo "[keepalive] server exited $? at $(date), restart in 10s" >> $SLM_ROOT/serve_keepalive_v23.log
  sleep 10
done
KEOF
chmod +x $SLM_ROOT/serve_keepalive_v23.sh
rm -f $SLM_ROOT/stop_keepalive_v23
echo "[v23chain] $(date) starting keepalive server..." >> $LOG
setsid nohup bash $SLM_ROOT/serve_keepalive_v23.sh > /dev/null 2>&1 < /dev/null &
for i in $(seq 1 40); do sleep 10; curl -s -m 5 http://127.0.0.1:8000/health > /dev/null && break; done
curl -s -m 5 http://127.0.0.1:8000/health >> $LOG 2>&1; echo >> $LOG

echo "[v23chain] $(date) DI pipeline v2.3 start..." >> $LOG
cd $SLM_ROOT/di && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
  $PYDI -m decision_index pipeline \
    --engine http \
    --option base_url=http://127.0.0.1:8000 \
    --option model=decision-v2.3 \
    --no-verify \
    --out $SLM_ROOT/runs/di_v23 >> $LOG 2>&1
echo "[v23chain] DI exit=$?" >> $LOG

# resume-retry once if any rows errored (v2.2 lesson: transient server death)
ERRS=$($PYDI - <<'PEOF'
import json
n = 0
with open("$SLM_ROOT/runs/di_v23/results.jsonl") as f:
    for line in f:
        if '"status": "error"' in line or '"status":"error"' in line:
            n += 1
print(n)
PEOF
)
echo "[v23chain] error rows after first pass: $ERRS" >> $LOG
if [ "${ERRS:-0}" -gt 0 ]; then
  echo "[v23chain] $(date) resuming $ERRS error rows..." >> $LOG
  cd $SLM_ROOT/di && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
    $PYDI -m decision_index pipeline \
      --engine http --option base_url=http://127.0.0.1:8000 --option model=decision-v2.3 \
      --no-verify --out $SLM_ROOT/runs/di_v23 >> $LOG 2>&1
  echo "[v23chain] DI resume exit=$?" >> $LOG
fi

# stop server + keepalive
touch $SLM_ROOT/stop_keepalive_v23
pkill -f systemone_server 2>/dev/null
sleep 3
echo "[v23chain] V23_CHAIN_DONE $(date)" >> $LOG
