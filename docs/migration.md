# 迁移指南：把 SLM 决策模型实验环境搬到新机器

（2026-12-12 编写。背景：现集群经跳板机访问，跳板不稳定；4B 三组对照实验在 01/04/05 进行中）

## 一、资产分布与拉回清单

### 必须拉回（不可再生 / 重建代价高）

| 资产 | 位置（01:$SLM_ROOT） | 大小 | 原因 |
|---|---|---|---|
| **di_work/**（DI 套件原始数据） | di_work | **17GB** | HLE 门控需浏览器授权、HoVer 2.1GB wiki db 曾 24 路分块下载、8 个慢源 sha256 校验——重建比重新训练还痛苦 |
| **di/**（DI 0.3 套件代码，含本地补丁） | di | 106MB | rebuild byte_identical 门打过补丁，官方源没有 |
| **prepared_v2/**（106万条 tokenized） | prepared_v2 | 977MB | 重建要数小时 tokenize |
| **prepared_v24_aug / v23_aug / v2_aug** | 同名目录 | ~300MB | 配方产物，重建依赖 di_work |
| 各版 **selected / selected_blend** 权重 | runs/main_v2_full、main_v22、main_v23、main_v24 | 每版 ~1.3GB | 训练产物（v2.2/v2.4 已在 HF + 本机 /tmp，注意 /tmp 重启会丢，移持久目录） |
| 4B 产物（训练完成后） | 04:runs/main_v3、01:runs/main_v3_rl32、05:runs/main_v3_2ep | 每 checkpoint 9.4GB | 只拉 selected_blend + final + 成绩单 |
| **成绩单**：runs/di_*/{index,benchmark-summary,scores,status}.json + eval_report.json + train_log.json + main_v*.log | runs/ | KB-MB 级 | 实验记录，全部拉 |

### 不用拉（可再生）

- venv35 / venv_di311 / venv_pplx（CUDA/路径绑定，不可移植，新环境重建）
- Qwen3.5-0.8B/4B-Base 底座（HF 重下）
- PPLX 参照模型（HF 重下，51GB 那个非必需）
- di_train_src（HF train splits 可重下）
- 各版快照 snapshot_*（selected 已够复现发布；除非要重做选权重实验）
- results.jsonl（140k 行原始应答，~1-2GB/版；要复核逐题才拉）

## 二、新环境重建步骤

1. **硬件**：0.8B 全参 ≥7×48GB；4B FSDP2 ≥7×48GB。显存不同需重跑冒烟调 budget/decision_ceil（已验证安全值：4B budget 2048 / decision_ceil 24000 / max_opts_hi 64 / prefix_cap 2048）
2. **训练 venv**（Python 3.10）：
   ```bash
   pip install torch==2.14.1+cu130 transformers==5.20.2 flash-linear-attention==0.5.2 \
     pyarrow peft triton -i https://mirrors.aliyun.com/pypi/simple/
   # causal_conv1d 必装（DeltaNet 提速，勿带慢回退跑长实验）：
   # 机器 CUDA toolkit 必须与 torch CUDA 大版本一致（cu130 需 CUDA 13.x nvcc）
   # 有匹配 wheel 直接装；否则 CUDA_HOME=<匹配版本> MAX_JOBS=16 pip install --no-build-isolation causal_conv1d
   ```
3. **DI 评测 venv**：Python 3.11（uv 装 3.11.15），decision_index 套件按 docs/results.md 口径
4. **路径**：`export SLM_ROOT=/path/to/workspace`；发布版脚本已用 $SLM_ROOT 占位；venv 若路径硬编码用软链（`ln -sfn $SLM_ROOT $SLM_ROOT`）
5. **数据零改动**：prepared 数据是 token id，Qwen3.5 全系 tokenizer 一致（0.8B/4B md5 已验证相同），任何尺寸直接用
6. **底座**：HF_ENDPOINT=https://hf-mirror.com hf download Qwen/Qwen3.5-4B-Base（限速 ~1MB/s，断点续传重试循环）

## 三、一键拉回脚本

跳板恢复后在 01 上执行 `pullback.sh`（见 scripts/），把清单资产 tar 到 $SLM_ROOT/pullback/，再经跳板分段拉回本机。4B 产物等训练完成标记（V3_CHAIN_DONE / RL32_TRAIN_DONE / TWOEP_TRAIN_DONE）出现后补充打包。

## 四、当前实验状态（迁移前须知）

- 04：rl21 1ep 8卡（基准），链条全自动到 DI 出分
- 01：rl32 满深度 1ep 7卡（深度对照），链条到 blend，DI 需另起
- 05：rl21 2ep 7卡（时长对照），链条到 blend，DI 需另起；磁盘紧（28G），快照已限 2 个
- 04/05 是共享机器，**实验完成后资产必须拉走**
- 参照锚点：0.8B v2.4 = 21.76；PPLX-Flash 4B = 63.38（同本地重建套件口径）
