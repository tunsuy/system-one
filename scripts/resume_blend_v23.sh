#!/bin/bash
# Resume di_v23_blend from 2276 rows: keepalive server on GPU6 (7 is occupied
# by another tenant's flide), pipeline resumes existing out-dir automatically.
set -u
LOG=$SLM_ROOT/v23_blend_chain.log
PYDI=$SLM_ROOT/venv_di311/bin/python

echo "[blend-resume] $(date) starting keepalive server on GPU6" >> $LOG
cat > $SLM_ROOT/serve_keepalive_blend.sh <<'KEOF'
#!/bin/bash
cd $SLM_ROOT
while [ ! -f $SLM_ROOT/stop_keepalive_blend ]; do
  env CUDA_VISIBLE_DEVICES=6 $SLM_ROOT/venv35/bin/python src/systemone_server.py \
    --weights $SLM_ROOT/runs/main_v23/selected_blend --port 8000 >> $SLM_ROOT/serve_blend.log 2>&1
  echo "[keepalive] exited $? $(date)" >> $SLM_ROOT/serve_keepalive_blend.log
  sleep 10
done
KEOF
chmod +x $SLM_ROOT/serve_keepalive_blend.sh
rm -f $SLM_ROOT/stop_keepalive_blend
setsid nohup bash $SLM_ROOT/serve_keepalive_blend.sh > /dev/null 2>&1 < /dev/null &
for i in $(seq 1 40); do sleep 10; curl -s -m 5 http://127.0.0.1:8000/health > /dev/null && break; done
curl -s -m 5 http://127.0.0.1:8000/health >> $LOG 2>&1; echo >> $LOG

echo "[blend-resume] $(date) DI pipeline resume start" >> $LOG
cd $SLM_ROOT/di && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
  $PYDI -m decision_index pipeline --engine http \
  --option base_url=http://127.0.0.1:8000 --option model=decision-v2.3-blend \
  --no-verify --out $SLM_ROOT/runs/di_v23_blend >> $LOG 2>&1
echo "[blend-resume] DI exit=$?" >> $LOG

ERRS=$(python3 -c "
import json
n=0
for line in open('$SLM_ROOT/runs/di_v23_blend/results.jsonl'):
    if '\"status\": \"error\"' in line or '\"status\":\"error\"' in line: n+=1
print(n)" 2>/dev/null || echo 0)
echo "[blend-resume] error rows: $ERRS" >> $LOG
if [ "${ERRS:-0}" -gt 0 ]; then
  cd $SLM_ROOT/di && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
    $PYDI -m decision_index pipeline --engine http \
    --option base_url=http://127.0.0.1:8000 --option model=decision-v2.3-blend \
    --no-verify --out $SLM_ROOT/runs/di_v23_blend >> $LOG 2>&1
  echo "[blend-resume] resume2 exit=$? errs_after=$($PYDI -c "" 2>/dev/null; python3 -c "
import json
n=0
for line in open('$SLM_ROOT/runs/di_v23_blend/results.jsonl'):
    if '\"status\": \"error\"' in line: n+=1
print(n)" 2>/dev/null)" >> $LOG
fi

touch $SLM_ROOT/stop_keepalive_blend
pkill -f "systemone_server.py --weights $SLM_ROOT/runs/main_v23/selected_blend" 2>/dev/null
echo "[blend-resume] BLEND_RESUME_DONE $(date)" >> $LOG
