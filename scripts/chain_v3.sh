#!/bin/bash
# 4B full training chain on node 04 (8x L40S free). Mirrors chain_v24 pattern.
# Data: prepared_v2_full + prepared_v24_aug (v2.4 union recipe, zero re-tokenize).
set -u
LOG=$SLM_ROOT/v3_chain.log
PY35=$SLM_ROOT/venv35/bin/python
PYDI=$SLM_ROOT/venv_di311/bin/python
RUN=$SLM_ROOT/runs/main_v3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[v3] $(date) STEP1 train (8 GPU FSDP2)" >> $LOG
cd $SLM_ROOT && CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $PY35 -m torch.distributed.run \
  --nproc_per_node=8 --master_port=29583 \
  src/train_v3.py \
  --data_dir $SLM_ROOT/prepared_v2_full \
  --base $SLM_ROOT/models/Qwen3.5-4B-Base \
  --mode full --read_layer 21 --lr 5e-6 --head_lr 1e-3 \
  --epochs 1 --token_budget 4096 --max_opts 32 --max_opts_hi 128 --prefix_cap 3072 \
  --augment $SLM_ROOT/prepared_v24_aug/aug_train.parquet \
  --augment_dev $SLM_ROOT/prepared_v24_aug/aug_dev.parquet \
  --val_every 1000 --log_every 50 --snapshots 4 --seed 31 \
  --out $RUN > $SLM_ROOT/main_v3.log 2>&1
echo "[v3] train exit=$? $(date)" >> $LOG
grep "^DONE" $SLM_ROOT/main_v3.log >> $LOG 2>/dev/null

echo "[v3] $(date) STEP2 postprocess + evaluate" >> $LOG
cd $SLM_ROOT && CUDA_VISIBLE_DEVICES=7 $PY35 src/postprocess.py \
  --run $RUN --base $SLM_ROOT/models/Qwen3.5-4B-Base \
  --data_dir $SLM_ROOT/prepared_v2_full --mode full --read_layer 21 >> $LOG 2>&1
echo "[v3] postprocess exit=$?" >> $LOG
CUDA_VISIBLE_DEVICES=7 $PY35 src/evaluate_v2.py \
  --run $RUN/selected --base $SLM_ROOT/models/Qwen3.5-4B-Base \
  --data_dir $SLM_ROOT/prepared_v2_full --mode full --read_layer 21 \
  --out $RUN/eval_report.json >> $LOG 2>&1
echo "[v3] evaluate exit=$?" >> $LOG

echo "[v3] $(date) STEP2b blend weights" >> $LOG
cd $SLM_ROOT && CUDA_VISIBLE_DEVICES="" $PY35 - <<'PYEOF' >> $LOG 2>&1
import torch, json, sys
from pathlib import Path
sys.path.insert(0, "$SLM_ROOT/src")
from model_v2 import DecisionModel
run = Path("$SLM_ROOT/runs/main_v3")
ref = DecisionModel("$SLM_ROOT/models/Qwen3.5-4B-Base", read_layer=21, dtype=torch.float32)
base = {k: v.float().cpu() for k, v in ref.model.state_dict().items()}
final = {k: v.float().cpu() for k, v in torch.load(run/"final"/"backbone_ft.pt", map_location="cpu").items()}
blend = {k: (0.3*base[k] + 0.7*final[k]) if k in base else final[k] for k in final}
out = run/"selected_blend"; out.mkdir(exist_ok=True)
torch.save(blend, out/"backbone_ft.pt")
torch.save(torch.load(run/"final"/"head.pt", map_location="cpu"), out/"head.pt")
(out/"model_config.json").write_text(json.dumps({"read_layer":21,"winner":"base_blend_0.3","mode":"full"}))
print("BLEND_SAVED")
PYEOF
echo "[v3] blend exit=$?" >> $LOG

cat > $SLM_ROOT/serve_keepalive_v3.sh <<'KEOF'
#!/bin/bash
cd $SLM_ROOT
while [ ! -f $SLM_ROOT/stop_keepalive_v3 ]; do
  env CUDA_VISIBLE_DEVICES=7 $SLM_ROOT/venv35/bin/python src/systemone_server.py \
    --base $SLM_ROOT/models/Qwen3.5-4B-Base \
    --weights $SLM_ROOT/runs/main_v3/selected_blend --read_layer 21 --port 8000 >> $SLM_ROOT/serve_v3.log 2>&1
  echo "[keepalive] exited $? $(date)" >> $SLM_ROOT/serve_keepalive_v3.log
  sleep 10
done
KEOF
chmod +x $SLM_ROOT/serve_keepalive_v3.sh
rm -f $SLM_ROOT/stop_keepalive_v3
echo "[v3] $(date) STEP3 keepalive server (blend, GPU7)" >> $LOG
setsid nohup bash $SLM_ROOT/serve_keepalive_v3.sh > /dev/null 2>&1 < /dev/null &
for i in $(seq 1 40); do sleep 10; curl -s -m 5 http://127.0.0.1:8000/health > /dev/null && break; done
curl -s -m 5 http://127.0.0.1:8000/health >> $LOG 2>&1; echo >> $LOG

echo "[v3] $(date) STEP4 DI pipeline (blend)" >> $LOG
cd $SLM_ROOT/di && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
  $PYDI -m decision_index pipeline --engine http \
  --option base_url=http://127.0.0.1:8000 --option model=decision-v3-4b-blend \
  --no-verify --out $SLM_ROOT/runs/di_v3_blend >> $LOG 2>&1
echo "[v3] DI exit=$?" >> $LOG

ERRS=$(python3 -c "
n=0
for line in open('$SLM_ROOT/runs/di_v3_blend/results.jsonl'):
    if '\"status\": \"error\"' in line or '\"status\":\"error\"' in line: n+=1
print(n)" 2>/dev/null || echo 0)
echo "[v3] error rows: $ERRS" >> $LOG
if [ "${ERRS:-0}" -gt 0 ]; then
  cd $SLM_ROOT/di && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
    $PYDI -m decision_index pipeline --engine http \
    --option base_url=http://127.0.0.1:8000 --option model=decision-v3-4b-blend \
    --no-verify --out $SLM_ROOT/runs/di_v3_blend >> $LOG 2>&1
  echo "[v3] resume exit=$?" >> $LOG
fi

echo "[v3] $(date) STEP5 score" >> $LOG
cd $SLM_ROOT/di && HF_HUB_OFFLINE=1 $PYDI -m decision_index score \
  --results $SLM_ROOT/runs/di_v3_blend/results.jsonl \
  --out $SLM_ROOT/runs/di_v3_blend >> $LOG 2>&1
echo "[v3] score exit=$?" >> $LOG

touch $SLM_ROOT/stop_keepalive_v3
pkill -f "systemone_server.py --base $SLM_ROOT/models/Qwen3.5-4B-Base" 2>/dev/null
echo "[v3] V3_CHAIN_DONE $(date)" >> $LOG
