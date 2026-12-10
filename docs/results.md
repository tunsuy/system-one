# 实验结果记录

> 按时间倒序记录每个模型的完整成绩单。评估口径以本文档为准。

---

## v2.0 — 子集模型（2026-11-19）

**配置**：Qwen3.5-0.8B-Base · 全参 blocks1-16（332M，fp32 master + AMP bf16）· read_layer=16 · scalar head（LN→512→1）· CE+0.3×Brier · lr 5e-6 cosine · 1 epoch · 6×L40S DDP · 3.8h · 131M tokens

**数据**：LemonDecider-Decision-Mix 30% 分层子集 317,933 条（260 上游数据集，choice 265,811 / noul 51,309 / score 813），NC 行已过滤

**评估**：ckpt_dev 4,000 抽样（域内）· test_ood 6,000 抽样（17 个整体留出上游数据集）· 温度为 temp_fit 6,000 条上拟合的分类别表

| 指标 | 域内 | OOD |
|---|---|---|
| acc | **0.640** | **0.547** |
| NLL（T=1 / 校准后） | 0.898 / 0.869 | 1.189 / 1.172 |
| Brier | 0.452 | 0.551 |
| **ECE（raw）** | **0.032** | **0.030** |
| choice / noul | 0.632 / 0.688 | 0.545 / 0.580 |
| 2-4 候选桶 | 0.669 | **0.642**（−2.7pt，抗跌） |
| 5-9 桶 | 0.500 | （n=12，无统计意义） |
| 10-25 桶 | 0.616 | 0.167 ⚠️ |
| 26+ 桶 | 0.497 | 0.119 ⚠️ |
| score 题型 | 0.25（n=12，未学到） | — |

**校准对照**（行业坐标）：Sieve-31B 0.007 · **我们 0.030-0.032** · KnowLine-4B 0.035-0.046 · FlexDM 0.044 · Karpo(RLCD) 0.023。首次训练即进入第一梯队区间，且 **OOD 校准不劣化**。

**risk-coverage（域内）**：覆盖率 90% 时错误率 0.320（全接 0.360）；50% 覆盖时 0.200。区分度存在但不强——escalation-aware 损失（原创方向 A）的预期收益点。

### ⚠️ OOD 口径修正（重要）

OOD 高候选桶崩溃**主要是评估集构成问题**：test_ood 的 10-25 桶 4,123/4,460 条、26+ 桶 3,257/3,803 条来自 **disrpt**（多语言话语关系解析，16+ 标签、大量非英语）——极端难且极端偏的留出域，与 agent 决策相距甚远。修正后的读法：

- **公平口径**：按 upstream×桶分层报告；主流场景（2-4 候选）OOD 0.642 才是"换域还行不行"的有效答案
- **disrpt 单列**：作为"极端陌生域"压力测试保留，不计入主指标
- 后续评估脚本需实现分层报告（待办）

### 已知短板与对应措施

| 短板 | 原因 | 措施 |
|---|---|---|
| score 题型未学到（0.25） | 子集仅 813 条（3% 上游封顶稀释） | 全量版 +813→3,203；根治靠 HelpSteer2 合并 |
| 温度缩放后 ECE 微升（0.032→0.036） | 训练侧 Brier 已把刻度做好，事后全局温度引入噪声 | 温度策略改"分类别择优应用"，不全局强加 |
| risk-coverage 区分度弱 | 未经 escalation-aware 训练 | 原创方向 A（P3） |
| OOD 报告未分层 | 评估脚本 v1 | evaluate_v2 加 upstream×桶分层 |

### 权重后处理（✅ 完成）

候选：snapshot×4 / final / best / avg_last2 / soup_all / base_blend_0.3 / base_blend_0.5，按**预注册规则**（ckpt_dev NLL 最低者胜，test_ood 不参与）选择。结果（ckpt_dev 4,000 抽样）：

| 候选 | NLL | acc | 说明 |
|---|---|---|---|
| **base_blend_0.3** 🏆 | **0.8715** | 0.639 | 0.3×底座 + 0.7×微调终点 |
| base_blend_0.5 | 0.8790 | 0.621 | 回拉过多，acc 开始掉 |
| soup_all | 0.8788 | 0.631 | 4 快照 + final 平均 |
| best | 0.8983 | 0.640 | 训练中 ckpt_dev 最优点 |
| final | 0.9036 | 0.640 | 训练终点 |
| avg_last2 | 0.9042 | 0.639 | — |
| snapshot_11048 | 0.9048 | 0.639 | — |
| snapshot_8286 | 0.9093 | 0.612 | — |
| snapshot_5524 | 0.9877 | 0.594 | — |
| snapshot_2762 | 1.1484 | 0.551 | — |

**结论**：
- 赢家 `base_blend_0.3`，NLL 较 best 降 **0.027**（0.8983→0.8715），acc 仅 −0.001——零推理成本白捡
- 独立复现 Sieve/Karpo/AJev 三家收敛的"向底座回拉"规律；0.3 回拉比例与 Sieve 公开配方一致
- model soup 有效但弱于 base blend（−0.020 vs −0.027），且 soup 把 acc 拉低 0.9pt，blend 只损失 0.1pt
- 快照 NLL 单调下降 → 1 epoch 未过拟合，全量版可考虑不止 1 epoch（待验证）
- 交付物：`runs/main_v2/selected/`（backbone_ft.pt + head.pt + model_config.json）+ `postprocess.json`

---

## v2.2 — DI 驱动修复版（训练中，2026-11-25 启动）

**动机**：DI 0.3 跑分（13.65）暴露两个系统性短板——①`max_opts=32` 训练截断导致 >32 选项基准概率坍缩（CLINC150/BANKING77 近 0 分）；②16 个基准因训练分布未覆盖得 0 分。

**两项修复**：
1. **动态选项上限**（train_v2.py `--max_opts_hi 128`）：>32 选项的决策，子采样规模 k 从 [32, eff_hi] 随机抽取；eff_hi 随 prefix 长度自动收缩（`DECISION_TOKEN_CEIL=130k` 显存上限保护：短 prefix 意图题可到 128，长 prefix 检索题自动降回 ~39）。每个 epoch 换 seed 重抽，兼作选项集增强
2. **DI-train 增强集**（prepare_aug.py，234,067 条）：镜像 DI 各基准 adapter 的**逐字面 instruction/criteria/state 格式**，但只用 train split（零测试集泄漏）：
   CLINC150 15.1k（151 选项）· BANKING77 10k（77 选项）· ANLI 40k · WinoGrande 40.4k · ESCI 60k（4类均衡）· HoVer 18.2k · VAST 13.5k · iSarcasm 9.5k（A/B/C 三风格）· Humicroedit 8.4k · ContractNLI 5.8k · GSM8K 14.9k（4/10 选项复刻 DI 生成规则）· NLI4CT 200（practice set）
   其中 >32 选项行 25,103 条，最大 151 选项——与修复①配合

**配置**：同 v2.1（full-FT blocks1-16，lr 5e-6，CE+0.3×Brier，1 epoch），数据 = LemonDecider 全量 1.06M + 增强 234k ≈ **1.29M 条**；token_budget 8192→6144（给大选项集留显存余量）；7×L40S DDP；seed 23；输出 `runs/main_v22`

**验证计划**（训练完自动）：postprocess（预注册选权重）→ evaluate_v2（自建口径对照 v2.1）→ DI pipeline 重跑（套件已建好，~5h）→ 对照预期：R&C 领域 3→30+，总分 13.65→28-32

**结果（✅ 完成 2026-11-26）**：

训练终点 acc=0.7068 nll=0.7840（监控口径含增强 dev，不与 v2.1 直接比）；postprocess **base_blend_0.3 三连冠**（nll 0.7562 vs final 0.7747）；快照 NLL 单调下降（1.067→0.954→0.822→0.775），仍未过拟合。

自建口径（与 v2.1 同 ckpt_dev/OOD）：域内 acc 0.6985（v2.1 0.7165，**−1.8pt 稀释代价**）· NLL 0.733 · ECE 0.033；OOD acc 0.5608（持平）· ECE 校准后 0.024。

**DI 0.3 public index：21.27（v2.1 13.65，+7.6）· raw 40.09 · 140,178 全答零错误**
（注：首轮跑分中服务被外部 SIGTERM 杀死致 50,076 条 error，已用 keepalive 守护 + resume 补跑修复；补跑后 errors=0）

| 领域 | v2.2 | v2.1 | Δ |
|---|---|---|---|
| Retrieval & Classification | **38.6** | 3.0 | **+35.6** |
| Language Understanding | 24.9 | 20.2 | +4.7 |
| Arts & Human Taste | 28.9 | 27.0 | +1.9 |
| Knowledge & Reasoning | 7.3 | 7.6 | −0.3 |
| Tools & Automation | 12.7 | 17.3 | **−4.6** |

**修复兑现的**（增强数据的直接目标，全部命中）：
CLINC150 **0→81.5** · BANKING77 **0→80.9**（大选项集坍缩根治，动态选项上限+同分布训练生效）· ContractNLI 0→40.7 · ESCI 0→33.0 · ANLI 0→18.3 · WinoGrande 9.6→20.4 · Humicroedit 0.4→18.0 · VAST 47.9→57.0 · HoVer 0→9.3 · NLI4CT 0→5.8 · BBH 11.0→15.5

**新增回归（三个独立原因，均可修）**：
1. **GSM8K 9.1→0.6（低于随机）**：增强数据的干扰项配方用了 0.1/0.2 时代的"数值扰动"法（gold±1,±2,±5,±10,×2,×10），而 DI 0.3 实际用 gsm8k_v3 的"其他题目的答案做干扰项"——模型学到的启发式与测试分布反相关。修复：v2.3 改用 gsm8k_v3 配方
2. **稀释伤害**（增强占 18%，挤占了未增强任务）：FinEntity 66.8→37.3 · cfcolor 20.9→10.3 · MuSR 26.9→19.7 · When2Call 14.2→2.9 · API-Bank 6.5→0.5 · ToolRet 48.2→43.5。修复：v2.3 削减增强中"已会做"的便宜源（WinoGrande 40k→10k、VAST 13k→5k、ANLI 40k→20k），或对易源降采样
3. **iSarcasm 仍 0**：train.En.csv 类别失衡（讽刺样本少）→ 模型坍缩到"全答 no" → 讽刺类 F1=0。修复：v2.3 按类均衡采样

**榜单定位**：21.27 **超过 JPT-0.8B（19.37）**，成为公开可验证的同尺寸档第二（Sieve-0.8B 32.26 仍领先，DI 0.2 口径）。距 50+ 仍需 Track B（4B）。

**v2.3 修复清单**（预期 26-30）：GSM8K 换 gsm8k_v3 配方 · iSarcasm 类均衡 · 增强瘦身防稀释 · （可选）When2Call train_sft 格式适配

---

## v2.4 — 并集配方版（✅ 完成，2026-12-10）· 当前最优 🏆

**配方假设**：v2.2 证明"增强多了稀释"，v2.3 证明"瘦身砍掉的都是净贡献"→ v2.4 取**并集不瘦身**：v2.2 全量增强容量恢复（ANLI 40k、HoVer 18k 全量、VAST 13k、WinoGrande 40k、ESCI 60k）+ v2.3 配方修正保留（gsm8k_v3 干扰项）+ iSarcasm 移除（三次尝试零迁移）。增强总量 217,080 train / 1,983 dev（>32 选项行 25,103，最大 151）。

**训练**：7×L40S（GPU7 被外部租户占用），49,758 步 ~18.5h，seed 25。DONE acc=0.7039 / nll=0.7886 / best_nll=0.7886（优于 v2.3 的 0.6981/0.7998）。链条曾在训练完成后被外部 SIGTERM 杀掉一次，权重无损，从 STEP3 续跑。

**权重选择（预注册规则）**：**base_blend_0.3 五连冠**，且优势扩大——dev NLL **0.7586** / acc **0.7015**（v2.3 soup_all 0.7828、blend 0.7857；v2.1 blend 0.7151）。blend 配方在 NLL 和 DI 双口径都稳定胜出。

**DI 0.3**（140,620 请求全答零 error，blend 权重，本地重建套件口径）：

| 版本 | index | raw | knowledge | language | retrieval | tools | arts |
|---|---|---|---|---|---|---|---|
| v2.2 blend | 21.27 | 40.09 | — | — | — | — | — |
| v2.3 blend | 20.94 | 40.13 | 0.077 | 0.242 | 0.377 | 0.132 | 0.276 |
| **v2.4 blend** | **21.76** | **40.57** | 0.081 | **0.279** | **0.380** | 0.111 | **0.282** |

**并集假设验证：定向增量成功叠加，v2.3 的瘦身回归全部收复**：

- 创新高（vs v2.2）：**FinEntity 57.4→73.6（+16.2）** · **SGD 53.8→64.8（+11.0）** · **GSM8K 17.9→26.3（+8.4）** · cfcolor +4.8 · GPQA +4.1 · HLE +3.8 · ACOS 0→3.4
- v2.3 回归收复：NLI4CT 42.4→52.1（≈v2.2 的 51.6）· ANLI 39.4→47.0（超 v2.2）· HellaSwag 51.2→54.1 · HoVer 54.6→56.0（新高）· VAST 69.8→71.6（新高）· WinoGrande 62.0（新高）· ESCI 48.4（新高）
- 但 tools 域新回归（v2.4 唯一净损失域，skill 0.132→0.111）：**RouterBench 78.9→69.7（-9.1，n=10000 显著）** · BRIGHT -5.9 · ToolRet -4.7；另有 Habermas -5.8、New Yorker -4.0、MuSR -3.2
- SimpleBench -20 为**纯噪声（n=10）**，不采信

**42 基准平均 delta vs v2.2 ≈ +0.0003——再次零和**。三版配方（v2.2 21.27 / v2.3 20.94 / v2.4 21.76）在 20.9-21.8 窄带内互换涨跌，每次"修复 A"都伴随"B 回落"。

**结论：0.8B+16 层已到配方天花板（~21-22）**。零和迁移说明限制因素是模型容量/任务干扰，不是数据配方。继续调 0.8B 配方的边际收益 < 0.5 分/轮；**资源应转向 Track B（4B）**，0.8B 线以 v2.4 收官发布。RouterBench/ToolRet/BRIGHT 的 tools 域回归可在 4B 上用同一并集配方验证是否为容量问题。

---

## v2.3 — 修复版（✅ 完成，2026-11-27 训练+DI；2026-12-09 blend 补跑）

**配置**：全量 prepared_v2_full + prepared_v23_aug（gsm8k_v3 干扰项、iSarcasm 类均衡、增强瘦身：WinoGrande 40k→10k、VAST 13k→5k、ANLI 40k→20k、回归基准补强 FinEntity/When2Call/API-Bank/ToolRet/CLadder），8×L40S，47,285 步，1 epoch。训练终点 acc=0.6981 / nll=0.8351 / best_nll=0.7998。

**权重选择（预注册规则，首次变天）**：soup_all dev NLL **0.7828** < base_blend_0.3 0.7857（acc 0.7007）→ selected=soup_all。blend 三连冠被打破（NLL 口径）。

**DI 0.3 双跑分**（140,178 请求全答零 error，本地重建套件口径）：

| 权重 | index | raw |
|---|---|---|
| soup_all（selected） | 19.24 | 38.38 |
| **base_blend_0.3** | **20.94** | 40.13 |
| （参照 v2.2 blend） | 21.27 | 40.09 |

**结论：v2.3 ≈ v2.2 打平（20.94 vs 21.27，差 0.33 在噪声边缘），未达 26-30 目标。** DI 口径上 blend 仍显著优于 soup_all（+1.7），发布权重继续用 base_blend_0.3。

**修复兑现（blend 对 v2.2）**：FinEntity 57.4→65.5（soup 71.3）· GSM8K 17.9→24.5 · GPQA 20.9→25.5 · cfcolor 56.9→60.7 · HLE 11.6→14.8 · ACOS 0→3.1 · POP909 0→3.8 · SGD 53.8→55.4 · ContractNLI 59.0→60.5

**新回归（瘦身代价）**：SimpleBench 20.0→10.0 · NLI4CT 51.6→42.4 · Habermas 55.5→46.8 · ANLI 45.5→39.4 · HellaSwag 54.8→51.2 · New Yorker 40.7→37.7 · BANKING77 81.1→78.6 · ToolRet 51.1→48.7

**诊断**：v2.2 的"稀释伤害"判断只对了一半——瘦身砍掉的 WinoGrande/VAST/ANLI 增强量本身在贡献分数（砍掉后 NLI4CT/Habermas/HellaSwag/ANLI 全线下滑），而定向补强（FinEntity/GSM8K 等）确实有效。两股力量互相抵消 → 总分原地踏步。

**v2.4 配方推论**：不做瘦身，**v2.2 全量增强 + v2.3 全部定向补强与配方修正的并集**（gsm8k_v3、iSarcasm 均衡、FinEntity/When2Call/API-Bank/ToolRet/CLadder 补强、多字段题型 Home appliance/SATA 零分项新增），预期把两组增量叠加而非互换。

## PPLX-Decider 参照评测（✅ 完成，2026-11-27）

外部 SOTA 锚点：pplx-decider-flash-v1.3（**Qwen3.5 架构同源，~4.5B**，hidden 2560，fla kernels，venv_pplx 服务 :8001）在同一本地重建 DI 0.3 套件上：

| 模型 | index | raw |
|---|---|---|
| **PPLX-Flash-v1.3** | **63.38** | 72.18 |
| 12k 子集口径 | 62.84 | 71.66 |

42 基准平均落后 0.295；差距集中在能力型（Home appliance 0→0.864、API-Bank 0.014→0.844、BFCL 0.395→0.966、GSM8K 0.222→0.712、MMLU 0.377→0.804）；我们赢/平的是偏好校准型（BPoMP 0.911 vs 0.905、Habermas、HLE、SimpleBench）→ CE+Brier 校准配方是真优势，短板是尺寸/知识/格式空白。**印证"配方比尺寸值钱，4B 是甜点位"（PPLX 4.5B 63.38 ≈ clef 61.71 / torchcast-27B 65.10 档）**。非 flash 的 pplx-decider-v1.3（51GB）已下载未跑。

---

## v2.1 — 全量模型（✅ 完成，2026-11-20）

**配置**：同 v2.0，数据换全量 1,060,114 条（train 实际喂入 ~100 万决策），7×L40S DDP，33,275 步，10.08h，389M tokens

**权重后处理**（预注册规则，ckpt_dev NLL 最低者胜）：

| 候选 | NLL | acc |
|---|---|---|
| **base_blend_0.3** 🏆 | **0.7151** | 0.7165 |
| avg_last2 | 0.7202 | 0.7127 |
| final = best | 0.7308 | 0.7170 |
| base_blend_0.5 | 0.7456 | 0.6930 |
| soup_all | 0.7474 | 0.6985 |

- **base_blend_0.3 二连冠**（v2.0 / v2.1 两次独立训练均胜出）→ 进标准发布流程
- 快照 NLL 单调下降（1.046→0.848→0.748→0.731），1 epoch 未过拟合；但末段斜率趋平（−0.017/25%步），2 epoch 收益待验证（解释 A：lr 末段太小 / 解释 B：数据信息榨干）

**训练终点**（全量 ckpt_dev 终评）：acc=0.7204 nll=0.7339

**最终评估**（selected = base_blend_0.3 权重；dev 4,000 / OOD 6,000 抽样）：

| 指标 | 域内 | OOD | v2.0 域内→v2.1 |
|---|---|---|---|
| acc | **0.7165** | **0.5617** | 0.640 → 0.717（**+7.7pt**） |
| NLL（T=1 / 校准后） | 0.715 / 0.698 | 1.169 / 1.135 | 0.898 → 0.715（**−0.18**） |
| Brier | 0.358 | 0.531 | 0.452 → 0.358 |
| **ECE（raw）** | **0.027** | 0.039→**0.025**（校准后） | 0.032 → 0.027 |
| MCE | 0.063 | 0.126→0.073 | — |

**分题型/分桶（域内）**：choice 0.706 · noul 0.781 · score 0.333（n=12，dev 抽样中 score 只有 12 条，无统计意义）；2-4 桶 **0.737** · 5-9 桶 0.602 · 10-25 桶 0.668 · 26+ 桶 **0.709**（v2.0 为 0.497，+21pt——高候选桶被全量数据显著修复）

**OOD 上游分层**（修正 disrpt 主导问题后的真实图景）：

| 上游 | acc | n |
|---|---|---|
| jigsaw_toxicity | 0.889 | 342 |
| breaking_nli | 0.861 | 439 |
| social_i_qa | 0.724 | 763 |
| oasst2_pairwise_rlhf | 0.675 | 659 |
| agent-action-safety | 0.671 | 286 |
| PARADISE | 0.537 | 380 |
| logical-entailment | 0.527 | 404 |
| help-nli | 0.512 | 336 |
| prost | 0.456 | 450 |
| **disrpt（极端域）** | **0.144** | 1,097 |

- OOD 2-4 桶 0.656（v2.0 0.642）；10-25/26+ 桶 0.167/0.159 仍被 disrpt 拖垮——**剔除 disrpt 后 OOD 聚合约 0.66**
- 与 agent 场景最相关的上游（agent-action-safety 0.671、social_i_qa 0.724）表现健康

**risk-coverage（域内）**：全覆盖错误率 0.284；90% 覆盖时 0.231（v2.0：0.360→0.320）；95% 覆盖时 0.257。区分度较 v2.0 改善。

**校准结论**：
- 域内 raw ECE **0.027**（v2.0 0.032，行业第一梯队：Sieve-31B 0.007 / Karpo 0.023 / KnowLine-4B 0.035+）
- 温度缩放域内微升（0.027→0.034，与 v2.0 同现象：训练侧 Brier 已把刻度做好）、**OOD 显著改善（0.039→0.025）**→ 落地策略确认：**域内不缩放，OOD/漂移场景启用分类别温度表**
- 数据规模收益兑现：3.3× 数据 → acc +7.7pt / NLL −0.18 / 高候选桶 +21pt / 校准同步改善

**遗留短板**：
| 短板 | 现状 | 下一步 |
|---|---|---|
| score 题型 | 训练集 3,203 条仍太稀（0.4%），dev 抽样仅 12 条无法评估 | HelpSteer2 合并（P1） |
| 2 epoch 收益未知 | 快照单调下降但斜率趋平 | 对照实验（~20h，可选） |
| disrpt 类极端域 | 0.144 | 定位为压力测试，不计主指标；多语数据增强（P3） |
| 5-9 桶 0.602 凹陷 | 训练分布中 5-9 桶占比低 | 数据配比再平衡（P2） |

### DI 公开套件跑分（Decision Index 0.3，✅ 完成 2026-11-24）

**执行方式**：服务器本地重建 0.3 套件（`apolinario/decision-index`，Python 3.11 + Unicode 14.0），System One 服务（fork 路径，`/v1/systemone`）作为 `http` 引擎跑完全部 **140,178 请求，coverage 100%，零 error/unsupported**。总耗时 5.0h（均速 7.7 req/s，中位延迟 ~54ms，最长基准 ACOS 中位 3.3s）。

**套件可信度**：v2 产物 124,971 行、added 30,419 行、gsm8k 2,638 行，**行数与官方 manifest 完全一致**；added-rows 字节级一致；v1 rows 整体 sha 与官方 pin 不同（byte_identical=false，序列化层差异），故按"本地重建套件"口径使用，import/run 加 `--no-verify`。**分数仅作内部交叉验证，不构成官方榜单成绩。**

**总分**：

| 指标 | 我们 v2.1 | 参照（0.3 榜） |
|---|---|---|
| **public index（chance-corrected）** | **13.65** | verdict 1.86 · lavoir 8.85 · **JPT-0.8B 19.37** · JPT-9B 46.96 · Kev-27B 56.69 · Jev 57.96 · clef 61.71 · torchcast-27B 65.10 |
| raw_index | 32.23 | — |
| breadth_skill | 12.30 | — |

同尺寸档对比：**低于 JPT-0.8B（19.37）**，高于 lavoir/verdict。Sieve-0.8B 的 32.26 为 DI 0.2 口径（chance-corrected），不可直接横比但量级参照有效——**我们距同档最好水平还有明显差距**。

**五领域**：

| 领域 | skill | 主要构成 |
|---|---|---|
| Arts & Human Taste | **27.0** | BPoMP 85.3（诗律偏好）、cfcolor 20.9、New Yorker 27.3 |
| Language Understanding | 20.2 | HellaSwag 41.2、VAST 47.9、MuSR 26.9、WinoGrande 9.6 |
| Tools & Automation | **17.3** | **ToolRet 48.2（nDCG@10）**、BFCL 19.4、When2Call 14.2、BRIGHT 15.8、API-Bank 6.5、SATA 0.1 |
| Knowledge & Reasoning | 7.6 | MMLU-Pro 13.0、BBH 11.0、GSM8K 9.1、GPQA 0.7、HLE 0 |
| Retrieval & Classification | **3.0** | FinEntity 66.8、RAGTruth 25.6、但 CLINC150 **0**、BANKING77 **0**、ESCI 0.05、ANLI 0、NLI4CT 0、HoVer 0 |

**关键发现——max_opts=32 训练截断的系统性代价**：

- 训练时每个决策的选项数被 cap 在 32（防 OOM 的子采样），模型从未见过 >32 选项的打分分布
- DI 的意图分类基准正好踩雷：**CLINC150（151 选项）raw=0.000、BANKING77（77 选项）raw=0.001**——不是"答得差"，是概率系统性坍缩到错误选项
- 对照证据：**ToolRet/BRIGHT 恰好是 32 候选检索**，我们分别拿 48.2/15.8（ToolRet 是全卷亮点之一）；≤32 选项的基准（BPoMP、VAST、FinEntity、HellaSwag）全部正常
- Retrieval & Classification 领域 20% 权重几乎归零，**单此一项拉低总分约 5-6 分**；修复后 index 预期 19-20+，即追平/超过 JPT-0.8B
- **修复方案（v2.2 P0）**：训练时选项子采样上限改为动态（如 4-128 随机），让 head 见过大选项集分布；推理侧无需改动（fork 天然支持 255）

**其他短板定位**：
- 知识密集型符合预期地弱（MMLU-Pro 13、GPQA 0.7、HLE 0）——0.8B base 前 16 层，无知识注入，与 Sieve 官方自述一致（"sub-1B 装不下世界知识"）
- ANLI/NLI4CT/HoVer 均在 chance 水平——NLI 类任务与 LemonDecider 训练分布距离远
- SATA-Bench/Home appliance（case exact accuracy，多字段联合）≈0——多字段决策未训练过，属能力空白而非 bug

**延迟**：全部基准中位 ~54ms（检索类 1.6s 因 32×长文档），远低于 DI 的 1000ms 上榜红线。fork 架构的速度优势成立。

---

## 基线参照表（外部数字，注意口径不同不可直接横比）

| 模型 | 尺寸 | 指标 | 备注 |
|---|---|---|---|
| Sieve-0.8B | 0.8B | DI public 32.26 | 同尺寸档参照，DI 口径（chance-corrected 37 基准） |
| mini-Jev | 0.6B | strict Choice 65.6%（n=96） | 同数据源（clean50k），小样本，工具选择窄域 |
| KnowLine-4B | 4B | Tools&Agents 87.4 | DI 分域，上一尺寸档 |
| 随机基线 | — | ~1/候选数（2-4 桶 ≈ 0.25-0.5） | 我们 2-4 桶域内 0.669 |
