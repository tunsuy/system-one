#!/bin/bash
# v2.3 training: full LemonDecider + slimmed DI-train augmentation (v2.3 fixes:
# gsm8k_v3-style distractors, balanced iSarcasm, dilution-controlled volumes).
set -u
cd $SLM_ROOT
PY=$SLM_ROOT/venv35/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 setsid nohup $PY -m torch.distributed.run \
  --nproc_per_node=8 --master_port=29574 \
  src/train_v2.py \
  --data_dir $SLM_ROOT/prepared_v2_full \
  --base $SLM_ROOT/models/Qwen3.5-0.8B-Base \
  --mode full --read_layer 16 --lr 5e-6 --head_lr 1e-3 \
  --epochs 1 --token_budget 6144 --max_opts 32 --max_opts_hi 128 --prefix_cap 3072 \
  --augment $SLM_ROOT/prepared_v23_aug/aug_train.parquet \
  --augment_dev $SLM_ROOT/prepared_v23_aug/aug_dev.parquet \
  --val_every 1000 --log_every 50 --snapshots 4 --seed 24 \
  --out $SLM_ROOT/runs/main_v23 > $SLM_ROOT/main_v23.log 2>&1 &
echo "V23_LAUNCHED pid=$!"
