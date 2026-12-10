#!/bin/bash
# Resume v2.4 chain from STEP3 (training was killed by external SIGTERM after
# DONE + weights saved; all checkpoints intact).
set -u
LOG=$SLM_ROOT/v24_chain.log
PY35=$SLM_ROOT/venv35/bin/python
PYDI=$SLM_ROOT/venv_di311/bin/python
RUN=$SLM_ROOT/runs/main_v24

echo "[v24r] $(date) STEP3 postprocess + evaluate (resumed)" >> $LOG
cd $SLM_ROOT && CUDA_VISIBLE_DEVICES=6 $PY35 src/postprocess.py \
  --run $RUN --data_dir $SLM_ROOT/prepared_v2_full --mode full --read_layer 16 >> $LOG 2>&1
echo "[v24r] postprocess exit=$?" >> $LOG
CUDA_VISIBLE_DEVICES=6 $PY35 src/evaluate_v2.py \
  --run $RUN/selected --data_dir $SLM_ROOT/prepared_v2_full --mode full --read_layer 16 \
  --out $RUN/eval_report.json >> $LOG 2>&1
echo "[v24r] evaluate exit=$?" >> $LOG

echo "[v24r] $(date) STEP3b build blend weights" >> $LOG
cd $SLM_ROOT && CUDA_VISIBLE_DEVICES="" $PY35 - <<'PYEOF' >> $LOG 2>&1
import torch, json, sys
from pathlib import Path
sys.path.insert(0, "$SLM_ROOT/src")
from model_v2 import DecisionModel
run = Path("$SLM_ROOT/runs/main_v24")
ref = DecisionModel("$SLM_ROOT/models/Qwen3.5-0.8B-Base", read_layer=16, dtype=torch.float32)
base = {k: v.float().cpu() for k, v in ref.model.state_dict().items()}
final = {k: v.float().cpu() for k, v in torch.load(run/"final"/"backbone_ft.pt", map_location="cpu").items()}
blend = {k: (0.3*base[k] + 0.7*final[k]) if k in base else final[k] for k in final}
out = run/"selected_blend"; out.mkdir(exist_ok=True)
torch.save(blend, out/"backbone_ft.pt")
torch.save(torch.load(run/"final"/"head.pt", map_location="cpu"), out/"head.pt")
(out/"model_config.json").write_text(json.dumps({"read_layer":16,"winner":"base_blend_0.3","mode":"full"}))
print("BLEND_SAVED")
PYEOF
echo "[v24r] blend exit=$?" >> $LOG

cat > $SLM_ROOT/serve_keepalive_v24.sh <<'KEOF'
#!/bin/bash
cd $SLM_ROOT
while [ ! -f $SLM_ROOT/stop_keepalive_v24 ]; do
  env CUDA_VISIBLE_DEVICES=6 $SLM_ROOT/venv35/bin/python src/systemone_server.py \
    --weights $SLM_ROOT/runs/main_v24/selected_blend --port 8000 >> $SLM_ROOT/serve_v24.log 2>&1
  echo "[keepalive] exited $? $(date)" >> $SLM_ROOT/serve_keepalive_v24.log
  sleep 10
done
KEOF
chmod +x $SLM_ROOT/serve_keepalive_v24.sh
rm -f $SLM_ROOT/stop_keepalive_v24
echo "[v24r] $(date) STEP4 keepalive server (blend, GPU6)" >> $LOG
setsid nohup bash $SLM_ROOT/serve_keepalive_v24.sh > /dev/null 2>&1 < /dev/null &
for i in $(seq 1 40); do sleep 10; curl -s -m 5 http://127.0.0.1:8000/health > /dev/null && break; done
curl -s -m 5 http://127.0.0.1:8000/health >> $LOG 2>&1; echo >> $LOG

echo "[v24r] $(date) STEP5 DI pipeline (blend)" >> $LOG
cd $SLM_ROOT/di && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
  $PYDI -m decision_index pipeline --engine http \
  --option base_url=http://127.0.0.1:8000 --option model=decision-v2.4-blend \
  --no-verify --out $SLM_ROOT/runs/di_v24_blend >> $LOG 2>&1
echo "[v24r] DI exit=$?" >> $LOG

ERRS=$(python3 -c "
n=0
for line in open('$SLM_ROOT/runs/di_v24_blend/results.jsonl'):
    if '\"status\": \"error\"' in line or '\"status\":\"error\"' in line: n+=1
print(n)" 2>/dev/null || echo 0)
echo "[v24r] error rows: $ERRS" >> $LOG
if [ "${ERRS:-0}" -gt 0 ]; then
  cd $SLM_ROOT/di && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
    $PYDI -m decision_index pipeline --engine http \
    --option base_url=http://127.0.0.1:8000 --option model=decision-v2.4-blend \
    --no-verify --out $SLM_ROOT/runs/di_v24_blend >> $LOG 2>&1
  echo "[v24r] resume exit=$?" >> $LOG
fi

echo "[v24r] $(date) STEP6 score" >> $LOG
cd $SLM_ROOT/di && HF_HUB_OFFLINE=1 $PYDI -m decision_index score \
  --results $SLM_ROOT/runs/di_v24_blend/results.jsonl \
  --out $SLM_ROOT/runs/di_v24_blend >> $LOG 2>&1
echo "[v24r] score exit=$?" >> $LOG

touch $SLM_ROOT/stop_keepalive_v24
pkill -f "systemone_server.py --weights $SLM_ROOT/runs/main_v24" 2>/dev/null
echo "[v24r] V24_CHAIN_DONE $(date)" >> $LOG
