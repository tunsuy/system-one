# System One — 小尺寸决策模型（0.8B）

面向 agent loop 的决策小模型：工具选择、意图路由、候选打分、带校准的置信度输出。
基于 Qwen3.5-0.8B-Base，route-3 架构（训练 branch / 推理 fork），决策头读第 16 层隐状态。

- **权重**：[tsmarshal/System-One-0.8B-v2.4](https://huggingface.co/tsmarshal/System-One-0.8B-v2.4)（Hugging Face，当前最优）· [v2.2](https://huggingface.co/tsmarshal/System-One-0.8B-v2.2)（历史版本）
- **成绩**：Decision Index 0.3（本地重建套件口径）public index **21.76**，超过 JPT-0.8B（19.37）；域内 ECE **0.027**（校准第一梯队）；推理中位延迟 ~54ms
- **许可**：代码 Apache-2.0；权重跟随 Qwen3.5 底座许可

## 核心设计

| 设计 | 说明 |
|---|---|
| route-3 | 训练走 branch（每候选独立前向），推理走 fork（共享 state 前缀 + 分叉选项后缀），数学等价已验证（`src/m1_equivalence.py`） |
| 层截断 | 只跑前 16/24 层（18 DeltaNet + 6 full attention），决策不需要满深度 |
| 校准配方 | CE + 0.3×Brier；域内不缩放温度，OOD 用分类别温度表 |
| 动态选项上限 | 训练时子采样 k~U[32, eff_hi]，eff_hi=min(128, 130k//(prefix+opt))——大选项集（151 选项意图分类）不坍缩 |
| 权重融合 | 发布权重 = 0.3×底座 + 0.7×训练终点（base_blend_0.3），三版独立训练预注册选权重全胜 |

## 仓库结构

- `src/` — 训练/推理/评测代码
  - `model_v2.py` 模型定义（DecisionModel：截断 backbone + 决策头）
  - `train_v2.py` 训练入口（DDP，动态选项子采样）
  - `serialize.py` / `prepare_v2.py` / `prepare_aug*.py` 数据序列化与增强构建
  - `postprocess.py` 权重候选生成（snapshots/soup/base_blend）与预注册选择
  - `evaluate_v2.py` 域内评测（acc/NLL/ECE/risk-coverage）
  - `systemone_server.py` 推理服务（fork 路径，`POST /v1/systemone`）
  - `m1_equivalence.py` branch/fork 等价性验证
- `docs/` — 设计文档、数据集文档、完整成绩单、生态调研
  - `results.md` 各版本成绩 + DI 逐基准分数 + 回归分析
  - `architecture-v2.md` / `design-v2.md` / `strategy-v2.md` / `datasets.md`
  - `karpo-decision-research.md` 决策模型生态调研（Jev/Karpo/Sieve/GLiDE/KnowLine/PPLX-Decider 等）
- `scripts/` — 训练启动与"训练→后处理→评测→服务→DI 跑分"全链条脚本（路径用 `$SLM_ROOT` 占位）

## 快速开始

```bash
# 1. 推理服务（权重从 HF 下载后）
export SLM_ROOT=/path/to/workspace
python src/systemone_server.py \
  --base Qwen/Qwen3.5-0.8B-Base \
  --weights /path/to/System-One-0.8B-v2.4 \
  --read_layer 16 --port 8000

# 2. 请求示例
curl -s http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "用户问：帮我查一下明天北京的天气",
  "options": ["调用 weather_api(city=北京)", "调用 calendar_api()", "直接回答"],
  "instruction": "选择最合适的下一步动作"
}'
# → {"selected": 0, "probabilities": [0.93, 0.02, 0.05], ...}

# 3. 训练（8×L40S 48GB 参考配置，~10h/1.3M 决策）
bash scripts/chain_v24.sh    # 数据构建→训练→后处理→DI 全链条，需先按 docs/datasets.md 构建数据
```

## 评测口径披露

DI 0.3 分数基于**服务器本地重建套件**（行数与官方 manifest 一致；v1 rows 序列化层与官方 pin 有差异，`byte_identical=false`，以 `--no-verify` 使用）。分数仅作同口径内部对比与生态参照，**不构成官方榜单成绩**。PPLX-Decider-Flash-v1.3 参照分（63.38）同为此口径。

## 版本

| 版本 | 数据 | DI index (blend) | 说明 |
|---|---|---|---|
| v2.0 | 31.8 万 | — | 子集验证 |
| v2.1 | 106 万 | 13.65 | 全量首训 |
| v2.2 | 129 万（+DI-train 增强） | 21.27 | 首次超过 JPT-0.8B |
| v2.3 | 129 万（配方修正） | 20.94 | 瘦身减分，验证"容量非瓶颈项在增强源" |
| **v2.4** | 129 万（并集配方） | **21.76** | 当前发布版；FinEntity/SGD/GSM8K 创新高，tools 域小幅回落 |

## License

代码 Apache-2.0（见 LICENSE）。权重为 Qwen3.5-0.8B-Base 的衍生作品，许可跟随底座。
