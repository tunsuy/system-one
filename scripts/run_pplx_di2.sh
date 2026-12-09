#!/bin/bash
# Restart pplx server WITH fla kernels, then resume subset + run full.
set -u
LOG=$SLM_ROOT/pplx_di.log
# kill old chain + server + pipeline by pattern that won't match this script
pkill -9 -f "run_pplx_di.sh" 2>/dev/null
pkill -9 -f "pplx_server.py" 2>/dev/null
pkill -9 -f "decision_index pipeline" 2>/dev/null
sleep 4
echo "[pplx2] $(date) restarting server with fla" >> $LOG
cd $SLM_ROOT
CUDA_VISIBLE_DEVICES=7 setsid nohup $SLM_ROOT/venv_pplx/bin/python src/pplx_server.py \
  --checkpoint $SLM_ROOT/pplx/pplx-decider-flash-v1.3 --port 8001 >> $LOG 2>&1 < /dev/null &
for i in $(seq 1 60); do sleep 10; curl -s -m 5 http://127.0.0.1:8001/health > /dev/null && break; done
curl -s -m 5 http://127.0.0.1:8001/health >> $LOG 2>&1; echo >> $LOG
grep -i "fla\|falling back" $LOG | tail -2 >> $LOG 2>/dev/null

echo "[pplx2] $(date) resume subset (12k)" >> $LOG
cd $SLM_ROOT/di && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
  $SLM_ROOT/venv_di311/bin/python -m decision_index pipeline --engine http \
  --option base_url=http://127.0.0.1:8001 --option model=pplx-flash-v1.3 \
  --suite-dir $SLM_ROOT/di/suite-0.3-sub12k --no-verify \
  --out $SLM_ROOT/runs/di_pplx_sub >> $LOG 2>&1
echo "[pplx2] subset exit=$? $(date)" >> $LOG

echo "[pplx2] $(date) FULL run start" >> $LOG
cd $SLM_ROOT/di && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
  $SLM_ROOT/venv_di311/bin/python -m decision_index pipeline --engine http \
  --option base_url=http://127.0.0.1:8001 --option model=pplx-flash-v1.3 \
  --no-verify --out $SLM_ROOT/runs/di_pplx >> $LOG 2>&1
echo "[pplx2] FULL exit=$? $(date)" >> $LOG
pkill -9 -f "pplx_server.py" 2>/dev/null
echo "[pplx2] PPLX_DI_DONE $(date)" >> $LOG
