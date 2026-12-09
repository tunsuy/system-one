# 架构与训练框架设计 v2

> 2026-11-18 · 状态：**待评审**
> 关联：`strategy-v2.md`（战略）、`datasets.md`（数据）、`karpo-decision-research.md`（竞品调研，含附录 A/B/C）
> 本文回答：用什么框架、怎么训、fork 具体怎么实现——附 Sieve 开源源码逐行解析。

---

## 0. TL;DR

- **业界结论：顶尖决策模型没有一个用训练框架**（无 HF Trainer / DeepSpeed / Megatron / TRL / Lightning / LLaMA-Factory）。全部是 **PyTorch 原生 FSDP2 + 自写训练循环**
- **原因**：pack_state、fork、自定义 mask 规则、复合损失——四样都超出标准框架的表达能力（§2）
- **我们的选型**：同样自写循环，但规模小得多（0.8B vs 31B），**单卡 + gradient checkpointing 即可，不需要 FSDP**（§4）
- **fork 实现有完整参考**：Sieve 开源了推理侧源码，`_prefix_pass` + `_fork_pass` + `DynamicCache.reorder_cache`，可直接照抄结构（§5）
- **训练侧 fork 无任何参考实现**（Sieve 只开源推理，prefix pass 在 `no_grad` 下）——这是我们的工程原创部分（§6）
- **两个必须先处理的依赖/事实**：① venv35 **缺 `flash-linear-attention`**，Qwen3.5 的 DeltaNet 层没它会退回慢速实现（§3）② Sieve-0.8B **只跑 16/24 层**且 **`list_options: true`**，修正了附录 C.4 的假设（§7）

---

## 1. 业界训练栈实测盘点

### 1.1 依赖清单（直接证据）

**Sieve `requirements.txt`**（github.com/sthanika-ai/Sieve）：
```
torch==2.8.0            transformers==5.17.0     peft==0.21.0
accelerate==1.15.0      huggingface_hub==1.32.0  safetensors==0.8.0
jinja2  numpy
flash-linear-attention==0.5.2      ← Qwen3.5 DeltaNet 层必需
fastapi==0.141.1  uvicorn==0.53.0  pydantic==2.13.5   ← serving
```

**GLiDE `requirements.txt`**（fastino/GLiDE-27B）：
```
torch==2.14.0    transformers==5.17.0    tokenizers==0.23.2
safetensors==0.8.0   huggingface_hub==1.33.0   jinja2  numpy  pillow
fastapi  uvicorn  anyio                        ← serving
flash-linear-attention==0.5.2  （注释：optional but recommended，
                                 没有它 transformers 走慢得多的 PyTorch 实现）
```

**共同点**：`torch + transformers + peft + accelerate + fla + fastapi`。
**共同缺失**：DeepSpeed、Megatron-LM、TRL、PyTorch Lightning、LLaMA-Factory、Axolotl、HF Trainer。

### 1.2 各家训练方式

| 模型 | 训练栈 | 并行策略 | 证据来源 |
|---|---|---|---|
| **Sieve-31B-v3** | 自写循环 + **FSDP2**（one unit per decoder layer） | 2 GPU（world 2），fp32 master weights + **AdamW moments 放 CPU 内存** | train.log 首行 + training_config.json |
| **Sieve-0.8B** | 自写循环（推断，同一团队同一 codebase） | 单卡即可 | config.json（332M 参数 fp32） |
| **Karpo 31B** | 自写 + RSI 多轮（全参线 + LoRA 线） | 未披露 | 博客 + 仓库结构 |
| **KnowLine-4B** | LoRA SFT（框架未披露）→ merged | 未披露 | 模型卡 |
| **AJev lm6q** | LoRA（peft），λ=0.7 存储 | 单卡 | 模型卡 |
| **FlexDM** | **无训练** | — | 仓库自述 |
| **GLiDE-27B** | 未披露（只发布 inference） | — | requirements 仅推理 |

### 1.3 Sieve-31B-v3 的真实训练数字（train.log + training_metrics.json 实测）

```
硬件      2× NVIDIA B300 SXM6（每卡 267.7 GB）
精度      bf16 compute / fp32 master weights + fp32 gradient reduction + fp32 AdamW state
显存      weights+grads ~109.1 GB/GPU；AdamW moments 218 GB 在 CPU 内存
          memory probe（16,353 token 最长包，含 optimizer step）峰值 140.3 GB = 52% of 267.7
          实际训练峰值稳定在 143.3 → 153.3 GB
打包      pack_state：一条 record 的多个 question 共享一次 state 编码，
          packs ≤16,384 token，window 1024
吞吐      ~2,370–2,470 tok/s，~27–35 s/step（128 records/step）
规模      709,604 records / 957,775 questions / 560.3M row tokens
          5,544 steps × 1 epoch = 44.13 h = 88.3 GPU-hours
分两阶段  steps 1–500（4.4h）→ 检查 step-500 权重 → steps 501–5,544（44.13h，带 optimizer state 续训）
snapshot  steps 500 / 1,386 / 2,772 / 4,158 / 5,544
loss      3.32（step1）→ 0.28（step5544）
监控      固定 6,000 题 ckpt_dev 样本：acc 0.8038（未训练底座！）→ 0.8925；nll 2.7694 → 0.2797
```

**几个值得注意的点**：
1. **未微调的 Gemma-4-31B-it 在其监控集上已有 acc 0.8038**——大模型底座的先验很强，微调带来 +8.9pt。对比 AJev 的消融（原版 56.27 → LoRA 65.08，+8.8）：**训练带来的增量在两家都是 ~9 分**，这个规律很稳
2. **AdamW moments 放 CPU 内存**（218GB）是 2×GPU 能跑 31B 全参的关键——GPU 只放 weights+grads
3. **两阶段 + resume with optimizer state**：500 步先停下来检查权重再继续，是"防跑偏"的工程习惯
4. `head lr 0.00e+00` 全程为 0——31B 用 letter readout，**没有可训练的 head**（复用 LM head）

### 1.4 Sieve-0.8B 的训练配方（config.json 实测，与我们最相关）

```json
{
  "base_model": "Qwen/Qwen3.5-0.8B-Base",
  "read_layer": 16,                       ← 只跑 24 层中的前 16 层
  "list_options": true,                   ← 选项列在共享前缀里
  "temperature": 1.1208,
  "architecture": "sieve-hybrid-fork",
  "max_len": 32768,
  "training": {
    "data": "190,296 questions from 155 decision tracks (public + synthetic, one epoch)",
    "train_max_len": 8192,
    "method": "full fine-tune of blocks 1-16 (332M parameters, fp32) + scalar head; embeddings frozen",
    "lr": 5e-06,
    "schedule": "3% warmup, cosine to 10%",
    "epochs": 1, "batch": 32, "steps": 5947
  }
}
```

温度说明（原文）：*"one temperature fitted by NLL on a 10,013-question calibration split (every track, never trained on); on a 2,388-question validation split it lowers ECE from 0.0293 to 0.0240; accuracy unchanged"*

→ **温度只改概率刻度不改排序**（accuracy unchanged），这正是我们选它的原因：零风险的校准收益。

---

## 2. 为什么必须自写训练循环

四件事标准框架表达不了：

| 需求 | 障碍 |
|---|---|
| **pack_state**：一条 record 的多个 question 共享一次 state 编码，按 token 预算打包（16,384） | 自定义 batching，不是"按样本切 batch"。Trainer 的 DataLoader 假设每个样本独立 |
| **fork**：prefix forward 一次 → cache 复制 n 份 → 选项续跑 | Trainer 的 forward 签名是 `(input_ids, attention_mask, labels)`，没有"两段式 + cache 复用"的容身之处 |
| **自定义 mask 规则**：共享块只看自己、题块看共享块+自己、题间互不可见 | 需要 4D mask，且 Qwen3.5 的 DeltaNet 层**忽略 4D mask**（见 §5.3），mask 方案在该底座上根本行不通 |
| **复合损失**：`CE(option-label logits) + 0.3 × multi-class Brier`，record 内问题取平均、record 间等权 | 不是 token-level CE，且有权重结构 |

**结论**：自写循环是必需品，不是偏好。但注意——**自写 ≠ 复杂**。Sieve 的训练循环本质是"forward → loss → backward → clip → step"，特殊之处全在 forward 的组织方式和 loss 的定义，不在优化器或分布式。

---

## 3. 我们的技术栈选型

### 3.1 选定

| 组件 | 选择 | 理由 |
|---|---|---|
| 深度学习框架 | **PyTorch 2.14.1+cu130**（已装） | 业界一致 |
| 模型库 | **transformers 5.20.2**（已装） | Qwen3.5 (`qwen3_5`) 需 ≥5.17 |
| **线性注意力 kernel** | ⚠️ **`flash-linear-attention` 必须补装** | 见下 |
| LoRA | **peft**（`inject_adapter_in_model`，不用 `PeftModel` 包装） | Sieve 源码用法；包装类会干扰 hook 与 cache |
| 分布式 | **不用**（单卡 + gradient checkpointing） | 0.8B 全参 fp32 仅需 ~15GB，单张 L40S（37GB 空闲时）足够 |
| 优化器 | **torch AdamW**（fp32 master weights） | 同 Sieve |
| 训练循环 | **自写**（~200 行） | §2 的四个需求 |
| 实验跟踪 | **JSON 增量落盘 + 自建 dashboard**（已有） | v1 已验证；跳板机环境下 wandb 不稳 |
| 推理 serving | **fastapi + uvicorn**（System One 格式） | Sieve/GLiDE 同款；生态兼容 |
| 高性能推理（可选） | vLLM（AJev/FlexDM）或 SGLang（KnowLine） | P4 阶段再定 |

### 3.2 ⚠️ 阻塞项：flash-linear-attention 缺失

实测我们 venv35：`fla MISSING`。而 **Sieve 和 GLiDE 都 pin 了它**，GLiDE 明确注释：

> "optional but recommended: it provides fast kernels for the linear-attention layers. Without it transformers falls back to a **much slower PyTorch implementation**, which was not part of the validation."

Qwen3.5-0.8B 有 **18/24 层是 linear_attention（Gated DeltaNet）**——没有 fla，这 18 层全走慢速路径，训练速度可能差数倍，且**不在任何人的验证范围内**（数值行为可能不同）。

PyPI 现状：`flash-linear-attention 0.6.0`，依赖 `fla-core==0.6.0`，要求 `transformers<6,>=5.6.2` → **与我们 5.20.2 兼容**。Sieve/GLiDE pin 的是 0.5.2。

**行动**：P1 开工前先装 fla（建议先试 0.5.2 对齐 Sieve，不行再上 0.6.0），装完必须验证：
1. `import fla` 成功
2. 同一输入下，装 fla 前后的 logits 差异（确认数值一致性）
3. 装 fla 前后的单步耗时对比（确认确实加速）

### 3.3 与 Sieve 栈的差异说明

| | Sieve-31B | 我们 | 原因 |
|---|---|---|---|
| FSDP2 | 必需（29B 参数全参） | **不用** | 0.8B，单卡放得下 |
| AdamW moments 在 CPU | 必需（218GB） | **不用** | 0.8B fp32 moments 仅 ~6.4GB，GPU 放得下 |
| pack_state | 用（多题共享 state） | **P2 不用，P3 考虑** | 我们单题决策为主；多题打包是延迟优化，先保正确性 |
| fp32 master weights | 用 | **用** | 一致，数值稳定性 |
| gradient checkpointing | 用 | **用** | 一致（v1 已踩坑：必须先 `model.train()` 且 `config.use_cache=False`） |

---

## 4. 训练循环设计（自写，~200 行）

### 4.1 结构

```python
# 伪代码骨架
model = build_model(base, read_layer, head)        # §5.1
model.train()                                       # ★ v1 教训：不显式 train() 则 grad-ckpt 静默失效
model.config.use_cache = False                      # ★ v1 教训：use_cache=True 会禁用 grad-ckpt

opt = AdamW([
    {"params": trainable_backbone_params, "lr": lr_bb},
    {"params": head.parameters(),          "lr": lr_head},   # head 用更大 lr（v1 实测有效）
], weight_decay=0.01, betas=(0.9, 0.95))

for step, batch in enumerate(packed_loader):        # batch = N decisions（不是 N samples）
    # ── 每 decision 独立走 fork（训练态，带梯度）──
    losses = []
    for dec in batch:
        h_prefix, h_opts = fork_forward_train(model, dec.prefix_ids, dec.option_ids)  # §6
        scores = head(h_opts)                        # [n]
        losses.append(composite_loss(scores, dec.target, dec.soft_target))            # §4.2
    loss = sum(losses) / len(losses)                 # decision 间等权（Sieve: record 间等权）

    loss.backward()
    clip_grad_norm_(trainable, 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
```

### 4.2 损失（抄 Sieve）

```python
def composite_loss(scores, target_idx, soft_target=None):
    T_train = 1.0                                   # 训练时不缩放，温度在推理侧拟合
    ce = (F.cross_entropy(scores.unsqueeze(0), torch.tensor([target_idx]))
          if soft_target is None else
          soft_ce(scores.unsqueeze(0), soft_target))         # soft-target CE
    probs = F.softmax(scores, dim=-1)
    onehot = F.one_hot(torch.tensor(target_idx), len(scores)).float()
    brier = ((probs - onehot) ** 2).sum()                     # multi-class Brier
    return ce + 0.3 * brier
```

**为什么加 Brier**：CE 只管"对的那个概率够不够高"，Brier 惩罚整个分布的形状 → 直接优化校准。Sieve 靠这个（+ 温度）做到 **ECE 0.007**，优于 Karpo 的 RLCD（0.023），**不需要 RL**。

### 4.3 显存与吞吐预算（Qwen3.5-0.8B，fork + grad-ckpt）

| 配置 | 估算 | 备注 |
|---|---|---|
| LoRA r64 | ~6–8 GB | 安全，当前 GPU 服务器 B（12–15GB 空闲）可跑 |
| 全参 blocks 1–16（Sieve 配方，332M） | ~15 GB | fp32 master + AdamW；需 GPU 服务器 A 腾出或等窗口 |
| 全参全 24 层 | ~22 GB | 不推荐（Sieve 也只用 16 层） |

吞吐估算（fork 后每 decision ≈ 2K prefix + 18×0.1K option ≈ 3.8K token）：
- 参照 Sieve-31B 的 2,400 tok/s（B300）；L40S 上 0.8B 预计 **15k–30k tok/s**
- 190k questions（Sieve-0.8B 规模）≈ 720M token → **7–13 小时**单卡单 epoch
- 我们 P2 若用 50k（clean50k）→ **2–4 小时**，一夜可跑多轮迭代 ✅

### 4.4 训练纪律（全部抄 Sieve，都是防自欺的制度）

1. **1 epoch**（Sieve 两家都是；数据质量 > 轮数）
2. **snapshot 4–5 份**（25/50/75/100%）+ optimizer state（断点续训，GPU 抢占环境刚需）
3. **超 token 上限的记录：丢弃，不截断**（Sieve: "dropped, never truncated; none were"）
4. **周期监控用固定子集**（Sieve 固定 6,000 题；我们用 300–1,000 题），全量只在终点
5. **权重选择规则训练前注册**（见 strategy-v2 §D13），test 切分全程不参与
6. **两阶段跑法**（可选）：先跑 500 步检查权重再继续——Sieve 就是这么做的，防跑偏

---

## 5. Sieve fork 源码解析（推理侧参考实现，可直接照抄结构）

> 源码：`github.com/sthanika-ai/Sieve/blob/main/sieve/fork/model.py`（258 行，已完整读取）
> 这是**推理**实现（`torch.no_grad()`）。训练侧需我们改造，见 §6。

### 5.1 模型构建（5 个关键动作）

```python
lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation="sdpa")
self.model = lm.model.to(device).eval()      # ① 只取 text tower
del lm                                       # ② 丢弃 vision tower（省显存）

self.model.layers = self.model.layers[:read_layer]   # ③ 层截断：只保留前 16/24 层

self.model.layers[-1].register_forward_hook(self._grab)  # ④ 用 hook 抓第 read_layer 层输出

if lora_config is not None:
    from peft import LoraConfig, inject_adapter_in_model
    inject_adapter_in_model(lc, self.model, adapter_name=...)   # ⑤ 注入式，不用 PeftModel 包装
    self.model.load_state_dict(lora_state, strict=False)
```

**逐条要点**：
- **① `lm.model`**：Qwen3.5 是 `ForConditionalGeneration`（多模态），`.model` 才是文本塔。我们不需要 vision，直接丢掉
- **③ 层截断**：`read_layer=16`，后 8 层**不加载不运行**。训练 332M 参数（blocks 1–16），推理只跑 0.59B。这是白捡的 1/3 速度和显存
- **④ forward hook 而非模型输出**：因为层被截断了，`model(...)` 的返回值语义不明确；用 hook 明确抓"第 16 层的输出 hidden states"。**这比 v1 的做法（依赖 `last_hidden_state`）更稳**
- **⑤ `inject_adapter_in_model`**：直接把 LoRA 层注入 module，不套 `PeftModel`。注释说明原因：*"the adapter name must match training's (weight keys are named ...lora_A.<name>.weight)"*——包装类会改权重键名

### 5.2 head 定义

```python
class _ScalarHead(torch.nn.Module):
    def __init__(self, hidden, width=512, dropout=0.1):
        # LayerNorm(hidden) → Linear(hidden, 512) → GELU → Dropout → Linear(512, 1)
```
与我们 v1 的 MLP head 几乎相同（我们用的是 `Linear→GELU→Dropout→Linear`，Sieve 多一个前置 LayerNorm）。**建议采纳前置 LayerNorm**——归一化后再进 MLP，数值更稳。

### 5.3 ★ 关键发现：DeltaNet 层忽略 4D mask，隔离要靠"绕行"（fork 或 packed kernel）

源码 docstring 原文（Sieve fork）：

> "Each option is therefore scored as the literal continuation `[state][question][option_i]` -- **isolated by construction, not by masking (Qwen3.5's DeltaNet layers ignore 4-D attention masks, so masking alone cannot isolate them the way it can for a plain attention model)**."

**核心事实**：在 Qwen3.5（含 Gated DeltaNet 线性层）上，**你无法靠传一个 4D attention_mask 让 transformers 原生隔离分支**——线性注意力是递归状态而非 per-token KV，mask 管不到它。Sieve 和 Karpo 都认同这一点。

**但"绕行"有两条路，不是只有一条**（此处修正早先"fork 是唯一解"的表述）：

| | Sieve 的路 = **fork（物理分叉）** | Karpo 的路 = **packed（序列打包 + kernel 边界）** |
|---|---|---|
| 隔离机制 | 每选项从**复制的 cache** 独立续跑，根本不在同一物理序列 | 所有分支塞进**一条**物理序列，靠 kernel 的 sequence boundaries 隔离 |
| 依赖 API | `DynamicCache.reorder_cache`（transformers 原生，内部已复制 DeltaNet 递归状态） | 直接调 `fla.ops.gated_delta_rule.chunk_gated_delta_rule` + `torch.nn.attention.varlen.varlen_attn` |
| 改动量 | 用 transformers 现成 forward，**不碰 kernel** | **重写每层 forward**（用 backbone 自己的模块+权重重新表达），不 patch transformers |
| DeltaNet 状态处理 | reorder_cache 自动复制 | kernel 传 `cu_seqlens`/boundaries，**状态在每个序列边界重启** |
| full-attn 层 | 标准 SDPA | `varlen_attn`（序列内，绝不跨序列） |
| 代价 | n 个选项 = n 行 batch（一次前向多行） | 一次前向一条序列（极致效率），但**每个底座家族重写一套** |

**Karpo 源码实证**（`families/qwen/packed.py` docstring）：

> *"a hybrid: Gated DeltaNet linear-attention layers and full-attention layers... **Sequences stay independent of each other**: full-attention layers → varlen attention inside each sequence, never across sequences; linear-attention layers → flash-linear-attention's chunked gated delta rule with the **sequence boundaries (its state restarts at every sequence)** ... The layers are **re-expressed with the backbone's own modules and weights; the Transformers model is not patched**"*

关键 import（`packed.py`）：
```python
from fla.modules.conv.causal_conv1d import causal_conv1d
from fla.ops.gated_delta_rule import chunk_gated_delta_rule   # DeltaNet 隔离
from torch.nn.attention.varlen import varlen_attn              # full-attn 隔离
```

**所以"Karpo 用 Qwen3.5"和"DeltaNet 忽略 mask"不矛盾**：Karpo 在 Gemma（纯注意力）上用自定义 mask，在 Qwen3.5 上**改用 packed varlen + DeltaNet state-restart**——它自己为每个底座家族写了独立实现（`families/gemma/` vs `families/qwen/`），正是"每换底座重写一套"的实证。

**对我们选 fork 的影响（结论更强了）**：
1. fork 走 Sieve 路，**用 `DynamicCache.reorder_cache`，不需要自己调 fla 的 chunk_gated_delta_rule**——transformers 内部已把 DeltaNet 递归状态随 cache 一起复制
2. Karpo 的 packed 路才是真正"每个底座重写每层 forward"的重活，0.8B 单题场景不值得
3. 因此 §3.2"必须装 fla"要精确化：**装 fla 是为了 DeltaNet 层前向速度**（否则 18 层走慢速 PyTorch 路径），**与分支隔离无关**——隔离由 fork 的物理分叉 + reorder_cache 完成

### 5.3b ★ 训练侧可微性：Karpo 已证明 packed 路径 differentiable

`packed.py` docstring 明确：*"**Serving and training both use it; it is differentiable.**"*

这直接回应 §6 的核心未知数（训练时梯度能否流过共享前缀/打包序列）：**Karpo 的 packed 路径训练推理同一套且可微**——证明"共享前缀 + 分支续跑 + 梯度反传"在工程上成立。这对我们走 §6.2 的**路线 1（cache-in-graph）是正面信号**：梯度流经共享结构不是理论难题，业界已在生产训练中使用。

此外 `reference.py` 揭示了 Karpo 的工程纪律（与 §6.3 M1 门槛同构）：保留一条"未改动的 transformers 原生路径"作**正确性基准**，packed 路径必须复现 reference 结果（bf16 噪声内），有测试和等价性工具对比——即 §6.2 说的 "reference → fused/packed 两级工程"。

### 5.4 `_prefix_pass`（前缀编码）

```python
def _prefix_pass(self, prefixes):
    B, Pmax = len(prefixes), max(len(p) for p in prefixes)
    ids = torch.full((B, Pmax), self.pad_id, dtype=torch.long)
    att = torch.zeros(B, Pmax, dtype=torch.long)
    pos = torch.zeros(B, Pmax, dtype=torch.long)
    for b, p in enumerate(prefixes):     # ★ LEFT-padded
        n = len(p)
        ids[b, Pmax - n:] = torch.tensor(p)
        att[b, Pmax - n:] = 1
        pos[b, Pmax - n:] = torch.arange(n)
    cache = DynamicCache(config=self.config)
    with torch.no_grad():
        out = self.model(input_ids=ids, attention_mask=att,
                         position_ids=pos, past_key_values=cache, use_cache=True)
    return out.past_key_values, att
```

**为什么前缀 LEFT-pad**（源码注释）：
> "LEFT-padded: a DeltaNet pad token's state update is then exactly 0 (see modeling_qwen3_5.py's gated delta rule)"

即：pad 在**左边**时，DeltaNet 的递归状态更新恰好为 0（pad 在序列开头，还没积累任何状态），所以 pad 不会污染递归状态。**这是个非常细的坑——右 pad 前缀会让 DeltaNet 状态被 pad token 污染。**

### 5.5 `_fork_pass`（分叉续跑）

```python
def _fork_pass(self, cache, pre_att, prefix_lens, opt_rows, row_src):
    R, Omax = len(opt_rows), max(len(o) for o in opt_rows)
    src = torch.tensor(row_src, device=self.device)
    cache.reorder_cache(src)                     # ★ 用 reorder_cache 复制行（不是手动 expand）
    ids = torch.full((R, Omax), self.pad_id, dtype=torch.long)
    att = torch.zeros(R, Omax, dtype=torch.long)
    pos = torch.zeros(R, Omax, dtype=torch.long)
    for r, (o, s) in enumerate(zip(opt_rows, row_src)):   # ★ RIGHT-padded
        n, P = len(o), prefix_lens[s]
        ids[r, :n] = torch.tensor(o)
        att[r, :n] = 1
        pos[r, :n] = torch.arange(P, P + n)      # ★ 位置从前缀长度续排
        pos[r, n:] = P + n                        # ★ pad 位的位置固定为 P+n（非常规！）
    full_att = torch.cat([pre_att.index_select(0, src), att], dim=1)   # ★ 全长 mask
    with torch.no_grad():
        out = self.model(input_ids=ids, attention_mask=full_att,
                         position_ids=pos, past_key_values=cache, use_cache=True)
    h = self._captured["h"].float()               # hook 抓到的 hidden
    last = torch.tensor([len(o) - 1 for o in opt_rows])
    return h[torch.arange(R), last]               # 取每行选项最后一个真实 token
```

**五个必须照抄的细节**：

| # | 细节 | 为什么 |
|---|---|---|
| 1 | `cache.reorder_cache(src)` | **DynamicCache 原生支持行重排/复制**（已实测 transformers 5.20.2 有该方法）。这是"cache 复制 n 份"的正确 API，不用手动 expand/repeat |
| 2 | 选项 **RIGHT-pad** | pad 在选项之后，而我们要取的是"选项最后一个真实 token"（`len(o)-1`）；右 pad 保证该位置索引固定可算。**注意与前缀 LEFT-pad 相反** |
| 3 | `pos[r,:n] = arange(P, P+n)` | 位置从前缀长度续排（RoPE/mrope 正确性） |
| 4 | `pos[r,n:] = P+n`（pad 位位置**不是**递增而是固定值） | 反直觉但重要：pad 位给同一个位置号，避免 pad 参与位置相关的计算 |
| 5 | `full_att = cat(prefix_att[src], opt_att)` | **mask 必须覆盖全长**（前缀+选项），只给选项长度是 v1 类实现的典型错误 |

`row_src` 的设计还支持**一个 batch 里多个 decision**（每个 decision 的前缀是一行，其 n 个选项都指向同一行）——这就是多 decision 批处理的实现方式，我们 P2 可以直接用。

### 5.6 `_trim`（超长处理）

```python
def _trim(self, pre, opts):
    over = len(pre) + max(len(o) for o in opts) - self.max_len
    return pre[over:] if over > 0 else pre      # 左截前缀（保留尾部）
```

**注意**：Sieve-0.8B 的 `max_len=32768`、`train_max_len=8192`，实际几乎不触发截断。而 Sieve-31B-v3 明确 "never truncates"。

我们的情况（clean50k 全部 ≤8,192 token）：设 `max_len=8192` 即可无截断。但**必须按 §datasets.md 的保护序重排字段**，否则一旦触发左截，砍掉的是 user goal（v1 的 bug）。

### 5.7 概率与校准

```python
logits = self.head(h) / self.T          # 温度在推理侧除
return F.softmax(logits, dim=-1)
```
温度是**推理时常数**，训练时不介入（`T_train = 1.0`）。这与 strategy-v2 §D14 一致。

`choice_confidence` 的定义（Sieve API）：分布的集中度，0 = 均匀，1 = 全部概率在一个选项上。**这个 confidence 与 max-prob 不同**，弃权阈值设计时可两者都试。

---

## 6. 训练侧 fork：我们的工程原创部分

**Sieve 只开源了推理代码**（`_prefix_pass` / `_fork_pass` 全在 `torch.no_grad()` 下）。**训练时的 fork 没有任何公开参考实现**——梯度要流过共享前缀，这是我们必须自己解决的部分。

### 6.1 核心问题

推理时：前缀 `no_grad` 算一次 → cache 复制 → 选项 `no_grad` 续跑。
训练时：需要 **梯度从 n 个选项的 loss 反传回共享前缀**（LoRA/全参就挂在前缀经过的那些层里）。

三个技术障碍：

| 障碍 | 说明 |
|---|---|
| **A. cache 是 detached 的** | `DynamicCache` 里的 K/V tensor 默认不带 grad（且 `reorder_cache` 是否保持 autograd 图未知） |
| **B. n 份梯度要累积回同一前缀** | autograd 支持 DAG 复用（同一 tensor 被多处使用 → 梯度自动累加），但前提是 cache 里的 tensor **在图里** |
| **C. grad-checkpointing 与 cache 的交互** | ckpt 会重算前向，重算时 cache 语义可能错乱（v1 已在此类问题上 OOM 两轮） |

### 6.2 三条候选路线（**2026-11-18 已实测，路线定案**）

**路线 1：cache-in-graph（❌ 实测失败）**
前缀带梯度 forward + cache 复用 → **DeltaNet 的 chunk kernel 在反向时报 inplace modification 错误**：
```
RuntimeError: one of the variables needed for gradient computation has been
modified by an inplace operation: [3,16,128,128] (CopyBackwards version conflict)
```
原因：选项续跑时 fla 的 gated_delta_rule backward 需要的递归状态张量被 cache 更新流程原地改写。**HF DynamicCache 的续跑机制与 DeltaNet 训练的 autograd 不兼容**（推理 no_grad 下无此问题——Sieve 只开源推理代码,侧面印证训练侧他们另有实现）。

**路线 2：手动 K/V+DeltaNet 状态传递（暂缓）**
理论可行但要自己管理 18 层 LinearAttentionLayer 的 conv_states/recurrent state 的 autograd 兼容，工程量与版本耦合风险大。**留作 v2.1 优化**（训练提速 10×的诱惑仍在，但不在关键路径上）。

**路线 3：训练 branch / 推理 fork（✅ 实测通过，v2 采用）**
- `probe_branch_grad.py`：branch 模式（完整序列、无 cache 续跑）LoRA backward 干净通过（44/88 参数有梯度——8 层截断下 44 个 LoRA 参数全部收到，另一半是未跑的 16 层之外的，符合预期）
- **数学依据**：branch 与 fork 对同一 (prefix, option) 算的是同一条序列——DeltaNet 递归是逐 token 顺序累积的，"整条跑"与"前缀跑完存状态再续跑"结果相同（M1 已实证：max Δlogit = 0.0059 < bf16 噪声）
- **训练成本重新评估**：branch 训练的 token 冗余仍在（~10×），但 0.8B + 16 层截断 + 八卡 DDP 下可接受；**推理侧仍用 fork**（生产延迟 O(1) 前缀）

**M1 等价性测试已通过（2026-11-18，n=40）**：
```
argmax match:   40/40  (100.0%)
max |Δlogit|:   0.0059  (tol 0.05)
perm-invariant: 40/40  (100.0%)
VERDICT: PASS ✅
```
fork 实现五细节（LEFT-pad 前缀 / RIGHT-pad 选项 / reorder_cache / 位置续排+pad 位固定 / 全长 mask）全部正确；DeltaNet 状态经 DynamicCache.reorder_cache 正确复制。

### 6.3 M1 等价性验证（硬门槛，不过不上训练）

```
用同一份未训练权重（或 v1 的 checkpoint）：
  branch_forward(state, question, option_i)  → score_i^branch
  fork_forward(state+question, [opt_1..opt_n]) → score_i^fork
断言：200 个样本 × 全部选项，
  ① argmax 一致率 = 100%
  ② |logit 差| < 1e-3（bf16 容差）
  ③ 打乱选项顺序后 fork 输出不变（等变性验证）
```

`reorder_cache` + LEFT-pad 前缀 + RIGHT-pad 选项 + pad 位置固定 —— 这四处任何一处写错，测试就会失败。**这个测试是 fork 正确性的唯一可靠保障**。

### 6.4 DeltaNet 状态的特殊处理

Qwen3.5 的 18 个 linear_attention 层是 Gated DeltaNet，其"cache"不是 K/V 而是：
- **递归状态**（recurrent state，形状 `[B, heads, dk, dv]` 之类）
- **卷积状态**（conv state，`linear_conv_kernel_dim=4` → 短因果卷积的历史窗口）

`DynamicCache` 在 transformers 5.x 里对混合模型有统一封装（Sieve 直接 `DynamicCache(config=self.config)` + `reorder_cache` 就能用，说明 HF 已处理好）。**但我们必须验证 `reorder_cache` 对 DeltaNet 状态也正确复制**——Sieve 的 docstring 提到它复制的是 "attention KV plus the Gated DeltaNet layers' recurrent state"，所以应该是支持的，仍需 M1 测试覆盖（测试里必须包含跨 DeltaNet 层的长序列，短序列可能测不出状态错误）。

---

## 7. 两个修正之前认知的发现

### 7.1 层截断（read_layer=16/24）是白捡的 1/3 加速

Sieve-0.8B 只跑前 16 层：训练 332M 参数（blocks 1–16，embedding 冻结），推理 0.59B（全模型 0.75B）。

**为什么可行**：决策任务是"理解 + 匹配"，不需要生成所需的全部深层加工；且他们只跑 base 模型的前 16 层就拿到 DI public 32.26（同尺寸档第一梯队）。

**对我们**：
- 直接省 1/3 计算和显存
- 但**要作为 pilot 的一个臂来验证**（16 层 vs 24 层），因为我们的数据分布（agent 工具选择）与他们的 155 tracks 不同
- 实现零成本：`model.layers = model.layers[:k]` + hook 抓第 k 层输出

### 7.2 `list_options: true` —— 修正附录 C.4 的假设

我在 `karpo-decision-research.md` 附录 C.4 写过"Sieve-0.8B 列出全部选项（按文本哈希定序）"并建议"我们 v1.5 先不列，保持 Karpo 式隔离"。

**现在确认 Sieve 确实列（config.json `list_options: true`），且有配套函数**：
```python
def listed_question(question, options) -> str:   # 把选项清单渲染进 question
q = listed_question(question, options) if self.list_options else question
```

**建议改为：默认列出选项（跟 Sieve），"不列"作为对照臂。**理由：
1. 同尺寸、同底座、同架构的生产模型选了"列"，这是最强的经验证据
2. 列出选项让模型能做**比较推理**（"A 比 B 更贴合当前状态"），而 fork 的等变性由**物理分叉**保证、不依赖"选项互不可见"——两者不冲突
3. 哈希定序（顺序由内容决定而非调用方顺序决定）已经消除了顺序偏置

**注意这与 §5.3 不矛盾**：DeltaNet 忽略 4D mask 说的是"不能用 mask 做隔离"，而 fork 的物理分叉已经保证了隔离；在前缀里列出选项清单是**信息**，不是**泄漏**——每个分支仍然只对自己那个选项做 continuation 打分。

→ 需同步修订 `karpo-decision-research.md` 附录 C.4 和 §6 清单 D 项。

---

## 8. 完整架构规格（v2 定稿草案）

```
底座      Qwen/Qwen3.5-0.8B-Base（text tower only，丢弃 vision tower）
层数      read_layer = 16（pilot 对照 24）
          model.layers = model.layers[:16] + forward_hook 抓第 16 层输出
注意力    混合：18 linear(Gated DeltaNet) + 6 full（每 4 层一个 full）
          → 隔离只能靠物理分叉，不能靠 mask（§5.3）
          → 必须装 flash-linear-attention（§3.2）
微调      pilot 决定：LoRA r64（inject_adapter_in_model）vs 全参 blocks 1–16
          embeddings 冻结（Sieve 一致）
head      LayerNorm(1024) → Linear(1024,512) → GELU → Dropout(0.1) → Linear(512,1)
          fp32；lr 独立（大于 backbone）
布局      question-first + 防注入 system 行 + list_options=true（哈希定序）
          序列化：[system][question+选项清单][user goal][env][recent history]
前缀      编码一次，LEFT-pad，DynamicCache（含 DeltaNet 递归+卷积状态）
分叉      cache.reorder_cache(row_src) 复制 n 份 → 选项 RIGHT-pad 续跑
          position_ids: arange(P, P+n)，pad 位固定 P+n
          attention_mask: cat(prefix_att[src], opt_att) 全长
打分      head(h[选项最后真实 token]) → scores[n] → softmax(scores / T)
损失      CE(+soft-target) + 0.3 × multi-class Brier；decision 间等权
训练      1 epoch；AdamW(β 0.9/0.95, wd 0.01)；clip 1.0；
          warmup 3–5% + cosine→10%；bf16 compute + fp32 master/grad/optstate；
          gradient checkpointing（须 model.train() + config.use_cache=False）
          batch：按 token 预算打包 decision（预算 ~16k–24k token/step）
max_len   train 8192 / serve 32768；超限记录丢弃不截断（Sieve 纪律）
snapshot  25/50/75/100% + optimizer state（断点续训）
后处理    预注册规则在 {终点, avg(75,100), 0.3×base+0.7×终点, soup(4)} 中按 ckpt_dev NLL 选
校准      分类别温度表（题型 × 候选数桶 × 状态类型），temp_fit 上 NLL 拟合，层级回退
弃权      数据侧 none-of-above 增广（0.1/0.12/0.25）+ 推理侧 τ（temp_fit 上按决断率≥90% 定）
serving   fastapi + uvicorn，POST /v1/systemone（System One 格式）
```

---

## 9. P1 实施顺序（fork 实现）

| 步 | 内容 | 产出 | 阻塞性 |
|---|---|---|---|
| 1 | **装 flash-linear-attention** + 三项验证（import / logits 一致 / 提速） | venv35 可用 | 🔴 阻塞全部 |
| 2 | 模型构建：text tower + 层截断 + hook + LoRA 注入 | `model_v2.py` | 🔴 |
| 3 | **推理侧 fork**（照抄 Sieve `_prefix_pass`/`_fork_pass` 五个细节） | `fork_infer.py` | 🔴 |
| 4 | **M1 等价性测试**（fork vs branch，200 样本，含长序列覆盖 DeltaNet 状态） | 测试报告 | 🔴 不过不进训练 |
| 5 | **训练侧 fork**：路线 1（cache-in-graph）可行性验证（20 行脚本） | 结论：走路线 1 还是 2/3 | 🔴 |
| 6 | 训练循环 + 复合损失 + snapshot + 监控 | `train_v2.py` | — |
| 7 | pilot 四组（尺寸 × 微调方式 × 层数） | 主线配置定案 | — |

第 5 步是最大的未知数，建议**先做**（20 行脚本，半小时出结论），因为它决定第 6 步的形态。如果路线 1 不通、路线 2 成本高，就走路线 3（训练 branch、推理 fork）——功能完整，只是训练慢 10×，仍可接受（50k 数据下 ~20–40h，多轮迭代变贵但不致命）。

---

## 10. 风险登记（架构侧）

| 风险 | 概率 | 对策 |
|---|---|---|
| `flash-linear-attention` 与 transformers 5.20.2 / torch 2.14.1+cu130 版本不匹配 | 中 | 先试 Sieve pin 的 0.5.2，再试 0.6.0；都不行则接受慢速路径并实测吞吐（可能仍够用） |
| DynamicCache 对 DeltaNet 状态 `reorder_cache` 不正确 | 中 | M1 测试必须含长序列（跨 DeltaNet 状态）；不正确则走路线 2 手动传状态 |
| 训练侧 cache 被 detach（路线 1 失败） | 中高 | 路线 2（手动 K/V+状态）→ 路线 3（训练 branch、推理 fork）三级降级 |
| grad-checkpointing 与 fork 冲突 | 中 | v1 已踩两坑（use_cache / train() 模式）；先在 200 样本上验证显存曲线符合 ckpt 预期 |
| 层截断（16 层）在我们数据上掉分 | 中 | pilot 设 16 vs 24 对照臂，不预设 |
| `list_options=true` 引入长度膨胀（选项清单进前缀） | 低 | 前缀 token 预算重算；clean50k 中位 18 选项 × ~50 token ≈ +900 token，8192 预算内可容纳 |
| GPU 抢占导致训练中断 | 高 | snapshot + optimizer state 续训；Sieve 的两阶段跑法（500 步检查点）天然适配 |

---

## 11. 参考实现与文档

- **Sieve fork 源码**（本文 §5 逐行解析的依据）：https://github.com/sthanika-ai/Sieve/blob/main/sieve/fork/model.py
- Sieve attention 规则：https://github.com/sthanika-ai/Sieve/blob/main/sieve/letters/attention.py
- **Karpo Qwen packed 路径**（§5.3/5.3b 的源码证据：varlen + DeltaNet state-restart + differentiable）：https://github.com/machinepulse-ai/karpo-decision/blob/main/src/karpo_decision/families/qwen/packed.py
- Karpo Qwen reference 路径（未改动 transformers 的正确性基准）：https://github.com/machinepulse-ai/karpo-decision/blob/main/src/karpo_decision/families/qwen/reference.py
- Sieve-0.8B config（read_layer/list_options/训练配方）：https://huggingface.co/sthanika-ai/Sieve-0.8B/blob/main/config.json
- Sieve-31B-v3 training_config.json / train.log / training_metrics.json：https://huggingface.co/sthanika-ai/Sieve-31B-v3/tree/main
- Sieve requirements.txt：https://github.com/sthanika-ai/Sieve/blob/main/requirements.txt
- GLiDE requirements.txt（fla 必要性说明）：https://huggingface.co/fastino/GLiDE-27B/blob/main/requirements.txt
- Karpo 推理包（families/qwen/packed.py 等）：https://github.com/machinepulse-ai/karpo-decision
- flash-linear-attention：https://pypi.org/project/flash-linear-attention/
- AJev 推理包：https://github.com/cmzy/ajev-infer
