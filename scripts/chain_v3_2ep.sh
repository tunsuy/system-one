#!/bin/bash
# Control run on 05: read_layer=21, 2 epochs (vs 04's 1 epoch). 7 GPUs (0-6).
# Disk tight (27G free) -> snapshots=2 to limit checkpoint writes.
set -u
LOG=$SLM_ROOT/v3_2ep_chain.log
PY35=$SLM_ROOT/venv35/bin/python
RUN=$SLM_ROOT/runs/main_v3_2ep
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[2ep] $(date) STEP1 train (7 GPU FSDP2, rl21, 2 epochs)" >> $LOG
cd $SLM_ROOT && CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 $PY35 -m torch.distributed.run \
  --nproc_per_node=7 --master_port=29587 \
  src/train_v3.py \
  --data_dir $SLM_ROOT/prepared_v2_full \
  --base $SLM_ROOT/models/Qwen3.5-4B-Base \
  --mode full --read_layer 21 --lr 5e-6 --head_lr 1e-3 \
  --epochs 2 --token_budget 2048 --decision_ceil 24000 --max_opts 32 --max_opts_hi 64 --prefix_cap 2048 \
  --augment $SLM_ROOT/prepared_v24_aug/aug_train.parquet \
  --augment_dev $SLM_ROOT/prepared_v24_aug/aug_dev.parquet \
  --val_every 2000 --log_every 50 --snapshots 2 --seed 33 \
  --out $RUN > $SLM_ROOT/main_v3_2ep.log 2>&1
echo "[2ep] train exit=$? $(date)" >> $LOG
grep "^DONE" $SLM_ROOT/main_v3_2ep.log >> $LOG 2>/dev/null

echo "[2ep] $(date) STEP2 postprocess + evaluate" >> $LOG
cd $SLM_ROOT && CUDA_VISIBLE_DEVICES=7 $PY35 src/postprocess.py \
  --run $RUN --base $SLM_ROOT/models/Qwen3.5-4B-Base \
  --data_dir $SLM_ROOT/prepared_v2_full --mode full --read_layer 21 >> $LOG 2>&1
echo "[2ep] postprocess exit=$?" >> $LOG
CUDA_VISIBLE_DEVICES=7 $PY35 src/evaluate_v2.py \
  --run $RUN/selected --base $SLM_ROOT/models/Qwen3.5-4B-Base \
  --data_dir $SLM_ROOT/prepared_v2_full --mode full --read_layer 21 \
  --out $RUN/eval_report.json >> $LOG 2>&1
echo "[2ep] evaluate exit=$?" >> $LOG

echo "[2ep] $(date) STEP2b blend" >> $LOG
cd $SLM_ROOT && CUDA_VISIBLE_DEVICES="" $PY35 - <<'PYEOF' >> $LOG 2>&1
import torch, json, sys
from pathlib import Path
sys.path.insert(0, "$SLM_ROOT/src")
from model_v2 import DecisionModel
run = Path("$SLM_ROOT/runs/main_v3_2ep")
ref = DecisionModel("$SLM_ROOT/models/Qwen3.5-4B-Base", read_layer=21, dtype=torch.float32)
base = {k: v.float().cpu() for k, v in ref.model.state_dict().items()}
final = {k: v.float().cpu() for k, v in torch.load(run/"final"/"backbone_ft.pt", map_location="cpu").items()}
blend = {k: (0.3*base[k] + 0.7*final[k]) if k in base else final[k] for k in final}
out = run/"selected_blend"; out.mkdir(exist_ok=True)
torch.save(blend, out/"backbone_ft.pt")
torch.save(torch.load(run/"final"/"head.pt", map_location="cpu"), out/"head.pt")
(out/"model_config.json").write_text(json.dumps({"read_layer":21,"winner":"base_blend_0.3","mode":"full","epochs":2}))
print("BLEND_SAVED")
PYEOF
echo "[2ep] blend exit=$?" >> $LOG
echo "[2ep] TWOEP_TRAIN_DONE $(date)" >> $LOG
