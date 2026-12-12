#!/bin/bash
# Pullback: pack irreplaceable assets on 01 into $SLM_ROOT/pullback/ for retrieval.
# Run ON 01. See docs/migration.md for the full plan.
set -u
P=$SLM_ROOT/pullback
mkdir -p $P
LOG=$P/pullback.log
echo "[pullback] $(date) start" > $LOG

# 1. data + DI suite (the hard-to-regenerate core, ~18GB)
tar -C $SLM_ROOT -czf $P/data_di.tar.gz \
  prepared_v2 prepared_v24_aug prepared_v23_aug prepared_v2_aug di di_work \
  >> $LOG 2>&1
echo "[pullback] data_di exit=$? $(du -sh $P/data_di.tar.gz 2>/dev/null)" >> $LOG

# 2. selected weights per version (skip snapshots)
for r in main_v2_full main_v22 main_v23 main_v24; do
  [ -d $SLM_ROOT/runs/$r ] && tar -C $SLM_ROOT/runs -czf $P/weights_$r.tar.gz \
    $r/selected $r/selected_blend $r/final $r/best \
    $r/postprocess.json $r/eval_report.json $r/metrics.json $r/run_config.json $r/train_log.json \
    >> $LOG 2>&1
  echo "[pullback] weights_$r exit=$?" >> $LOG
done

# 3. scorecards + logs (small)
tar -C $SLM_ROOT -czf $P/scores_logs.tar.gz \
  runs/di_v21 runs/di_v22 runs/di_v23 runs/di_v23_blend runs/di_v24_blend runs/di_pplx runs/di_pplx_sub \
  main_v2_full.log main_v22.log main_v23.log main_v24.log \
  v23_chain.log v24_chain.log pplx_di.log \
  --exclude='results.jsonl' >> $LOG 2>&1
echo "[pullback] scores_logs exit=$?" >> $LOG

# 4. 4B products IF finished (check markers; otherwise skip, rerun later)
grep -q RL32_TRAIN_DONE $SLM_ROOT/v3_rl32_chain.log 2>/dev/null && \
  tar -C $SLM_ROOT/runs -czf $P/weights_v3_rl32.tar.gz \
    main_v3_rl32/selected_blend main_v3_rl32/final main_v3_rl32/postprocess.json \
    main_v3_rl32/eval_report.json main_v3_rl32/metrics.json main_v3_rl32/train_log.json >> $LOG 2>&1
# 04/05 products need fetching from those nodes first (see migration.md)

echo "[pullback] $(date) PULLBACK_PACK_DONE" >> $LOG
ls -la $P >> $LOG
