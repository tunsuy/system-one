#!/bin/bash
# Set up DI kit in an ISOLATED venv (never touch venv35), then rebuild suite 0.3.
set -u
cd $SLM_ROOT

PIP_MIRROR="https://mirrors.aliyun.com/pypi/simple/"

# 1. isolated venv for the DI kit (python 3.10 system)
if [ ! -d $SLM_ROOT/venv_di ]; then
  python3 -m venv $SLM_ROOT/venv_di
fi
PY=$SLM_ROOT/venv_di/bin/python
PIP=$SLM_ROOT/venv_di/bin/pip

$PIP install -U pip -i $PIP_MIRROR 2>&1 | tail -1
# 2. install kit WITHOUT transformers extra first (we use http engine; our server lives in venv35)
cd $SLM_ROOT/di
$PIP install -e ".[rebuild]" -i $PIP_MIRROR 2>&1 | tail -3
echo "=== INSTALL DONE ==="

# 3. rebuild suite (0.3 default). HF via mirror; long-running, log to file.
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
$PY -m decision_index suite rebuild --work $SLM_ROOT/di_work 2>&1 | tail -30
echo "=== REBUILD EXIT $? ==="
ls $SLM_ROOT/di_work/artifacts/benchmark-suite/release-v2-rebuilt/ 2>/dev/null
ls $SLM_ROOT/di_work/artifacts/benchmark-suite/release-v3-rebuilt/ 2>/dev/null
