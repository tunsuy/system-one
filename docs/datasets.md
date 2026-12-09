# 数据集方案：决策模型训练数据的调研、选型与工程规范

> 2026-11-18 · 状态：**P0 待执行**
> 关联：`strategy-v2.md`（战略与决策）、`karpo-decision-research.md`（架构与竞品调研）
> 本文汇总所有数据相关的讨论与调研，是数据侧的单一事实来源。

---

## 0. TL;DR

- **主线数据（2026-11-18 修订）**：**LemonDecider-Decision-Mix 1.16M（技能层主力）+ clean50k（域适配层）+ 少量 teacher 合成（只补弃权）**——三层数据战略不变，技能层大幅升级
- **重大发现（2026-11-18）**：**"typed-decisions"是已成型的原生决策数据集品类**——tasksource 开创（100 万行）→ inclusionAI LemonDecider 扩展（120 万行，287 上游数据集，choice/noul/score 三题型+soft targets+逐行许可证）→ LocalLLaMA 评测基准。此前调研漏掉它的原因：发布仅 13 天 + 只爬了"模型线"没爬"数据线"（§6.6）
- **Score 数据路径修订**：LemonDecider 自带 5,012 行 score（3/4/5/10 分制）+ HelpSteer 真人 0–4 五维评分作补充——不再是"全靠 teacher 合成"
- **已降级**：完整 jev-decisions-v1（45GB / 937 万条 value 监督）——独占资产，但 SWE 单域 + 体量大，暂不下载（§4）
- **许可纪律**：LemonDecider 总量 1,199,692，过滤掉 non-commercial 33,678 行后为 1,166,014——**逐行 license_use 字段现成，商用需求直接过滤**（§6.6）
- **工程规范**：canonicalizer（原生决策格式的数据可跳过）+ 四份数据隔离 + Sieve 增广配比 + 两轮去污染 + 数据卡披露

---

## 1. 数据需求：三种题型各自要什么标签

决策模型的接口是 `state + typed questions → probabilities`，三种题型对训练数据的要求不同：

| 题型 | 输出 | 需要的标签形态 | agent 场景用途 | 数据现状（2026-11-18 修订） |
|---|---|---|---|---|
| **Choice** | n 选 1 的概率分布 | 唯一正确候选（或有序目标集） | 工具选择、路由、下一步动作 | **充足**（LemonDecider 101 万 + clean50k 5 万） |
| **Noul** | P(true) | 布尔 + 证据 | 风险门控、"该不该执行"、完成判别 | **已解决**（LemonDecider 18.2 万行，含安全/毒性域） |
| **Score** | 有序等级上的分布 | **有序等级标注**（0–4 或 1–5） | step critic、value model、置信度分级 | **仍稀缺但可用**（LemonDecider 5,012 行 + HelpSteer2 真人 0–4；全行业空白见 §3） |

**Score 为什么最稀缺**：Choice 的标签可以从"实际执行了什么动作"自动得到（agent 轨迹里天然存在），Noul 可以从安全分类数据集转，但 **Score 需要"有序等级"这种人工判断**——执行结果只能告诉你成/败（布尔），不能告诉你"这步有几分好"。佐证：连最大的决策数据集 LemonDecider（120 万行）里 score 也只占 0.42%（§6.6）。

---

## 2. 我们现有的数据：clean50k 详解

`samatv256/jev-decisions-v1` 的 `general-clean-50k` 配置，已下载并完成 tokenize（GPU 服务器 A:`$SLM_ROOT/prepared`，369MB）。

### 2.1 记录结构（7 字段）

```
id            : 内容哈希
source        : 上游数据集 ID
state         : { system, user_goal, environment, history[{role, content}] }
question      : "Given the current state and available options,
                 which option should be selected?"（固定模板）
question_type : "choice"（本子集 100% 是 choice）
answer_options: [{type, label, description, schema_json}]  × n
target_index  : 正确选项下标
```

### 2.2 统计（已实测）

| 维度 | 值 |
|---|---|
| 总量 | 50,000 决策 |
| 来源 | Nemotron-SFT-Agentic-v2 **60.00%** · Conversational-Tool-Use-Pivot **34.43%** · Function-Calling-Pivot **5.57%** |
| 候选数 | min 9 / **median 18** / max 28（首分片实测）；全子集分布：2 个→5,388，3–4→15,733，5–8→11,451，9–16→9,000，17+→8,428 |
| token 长度 | 全部 ≤8,192（0–2048: 15,023 / 2049–4096: 20,083 / 4097–6144: 9,910 / 6145–8192: 4,984） |
| 场景域 | 客服工单、工具调用、函数路由（**单域**） |
| 脱敏 | 凭证/token 形字符串、邮箱、家目录路径已替换占位符（11,368 行被改） |
| 许可 | CC BY 4.0（上游 NVIDIA 数据集各自许可见其 SOURCE_LICENSES.md） |
| 重复 | 28 组共 60 行序列化后文本+目标相同（**保留**，为保持决策身份完整） |

### 2.3 上游筛选标准（CLEAN-50K 的入选条件，可直接复用）

- 有受支持的 Choice 训练标签
- ≥2 个不同选项
- **选项集内有唯一明确目标**（模糊的不要）
- 内容唯一（canonical content hash 去重）
- 与 val/test **按内容哈希、任务身份、轨迹身份三重零重叠**
- 每条轨迹最多贡献 **8 个决策**（防单轨迹过采样）
- 单一来源占比 ≤**60%**（防来源垄断）
- 按目标模型 tokenizer 实测长度，保护 question/候选定义/user_goal/environment/最近观测，只截早期 history

### 2.4 已知缺陷

1. **单域**：全是客服/工具选择，测不出跨域泛化
2. **无 Score、无 Noul**：100% choice
3. **无"以上都不是"样本**：每题正确答案必在选项内 → 模型学不到弃权（§7.3）
4. **val 与 train 同源随机切分**（v1 的做法）：测不到陌生域，且一份数据被多用途污染（§7.2 已修正）

---

## 3. Score 题型的行业空白（我们的突破口）

### 3.1 榜首模型也没做过

Sieve-31B-v3（DI 并列第一）模型卡 Limitations 原文：

> "**score questions.** The training data has only `choice` and `noul` questions. Score questions are answered by the same readout with the levels as options, but **the model was not trained on them**."

其他家：mini-Jev Score **25.6%**（≈随机）；KnowLine 提供 score 接口但无专门训练证据；Karpo 声称支持三题型但未披露 score 数据量。

### 3.2 数据集侧的硬证据

jev-decisions-v1 官方统计：

```
Usable canonical records      11,978,080
Choice-supervised decisions    6,214,185   ← 全行业都在用这部分
Value-supervised records       9,369,747   ← 几乎无人碰
Completion-supervised records     48,293   ← Noul 的天然监督
Score-supervised records               0   ← 空的
```

**Score-supervised = 0 不代表没有信号**：`labels` 字段里有 `value_target`、`reward`、`score`、`source_pass_rate`（float64）、`trajectory_success`（bool）——**连续 value 信号有 937 万条，只是没人把它离散化成有序等级**。

### 3.3 为什么 Score 对 agent 最值钱

| 题型 | 解决 | agent 场景 |
|---|---|---|
| Choice | 下一步做什么 | 工具路由 |
| Noul | 是/否 | 风险门控、完成判别 |
| **Score** | **这步做得如何 / 离目标多远** | **step critic、value model、重试决策、置信度分级** |

Choice/Noul 管"做什么"，Score 管"**要不要继续、要不要回退、质量如何**"——长程 agent 的核心能力，也是当前最烧大模型 token 的环节（现在都靠大模型写一段推理来判断）。

---

## 4. 完整 jev-decisions-v1：独占资产，已降级（决策记录）

### 4.1 它有什么

| 项 | 值 |
|---|---|
| 规模 | 11,978,080 条可用记录 / 45.415 GiB |
| 唯一轨迹数 | 1,066,352 |
| Choice 监督 | 6,214,185 |
| **Value 监督** | **9,369,747** |
| Completion 监督 | 48,293 |
| 上游 | Nemotron-SFT-Agentic-v2 · Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1 · Nemotron-RL-Agentic-Function-Calling-Pivot-v1 · **Open-SWE-Traces** |
| 切分 | 94/3/3，**轨迹级分组**（同轨迹不跨切分，已验证零重叠） |

### 4.2 完整 schema（比 clean50k 丰富得多）

```
id, source, decision_type(tool_choice/completion/unsupported), status,
unsupported_reason, content_hash

state: { system, user_goal, history[{role,payload_json}], environment_json }

candidates: [{ id, name, description, parameters_json, metadata_json }]
target:     { candidate_id, action_name, arguments_json, label_json }
ordered_targets: [同 target 结构]           ← 多目标有序

labels: {
  complete(bool), trajectory_success(bool),
  value_target(f64), reward(f64), score(f64), source_pass_rate(f64),
  outcome_evidence(string)
}

provenance: { dataset_id, dataset_revision, source_config, raw_split,
              source_row_index, source_identity, trajectory_id,
              step_index, decision_ordinal, adapter_version,
              license_metadata_json, source_metadata_json }

training: { choice_eligible, completion_eligible, value_eligible,
            score_eligible, boolean_eligible, arguments_eligible,
            use_for_bc, use_for_value, supervision_evidence,
            choice_ineligible_reason, quality_weight }

training_split: train/val/test
```

**关键纪律（README 明确警告）**：
> "Eligibility flags are authoritative: do not treat every row or every target as positive supervision. In particular, **do not train Choice on failed or unresolved trajectory actions. A failed trajectory alone does not prove each preceding action was wrong.**"

### 4.3 域偏置警告（官方原文）

> "The complete dataset intentionally preserves the natural source distribution and is **NOT source-balanced**. Open-SWE represents **78.22%** of usable records, 58.03% of Choice supervision, and **100% of Value supervision**. For general-purpose tool selection or routing, source-balanced or domain-balanced sampling may be preferable."

即：**Value 监督 100% 是软件工程域**。

### 4.4 SWE 域是什么（澄清）

SWE = Software Engineering。`nvidia/Open-SWE-Traces` 是用两个开源编码 agent（**OpenHands**、**SWE-agent**）在真实 GitHub 仓库上跑 issue 修复任务录下的轨迹：

```
任务: 仓库 xxx 的 issue #456「修复日期解析时区 bug」
step1: 搜索代码库 → 定位 date_parser.py
step2: 读文件（120 行）
step3: 跑测试 → 3 个失败用例
step4: 编辑代码（改 2 行）
step5: 重跑测试 → 全绿
结果: success ✓（仓库自带测试套件客观判定）
```

**为什么它的 value 信号特别值钱**：SWE 是极少数能**自动产生客观价值标签**的领域——
- `trajectory_success`：由**测试套件客观判定**，非人标非 LLM 判
- `source_pass_rate`：测试通过率（0.0–1.0 连续值），天然 value 信号
- 对比客服对话："这步好不好"要靠人标或 LLM 裁判（贵且有偏）；SWE 的"这步好不好" = **测试有没有更接近通过**，免费、客观、可批量

这就是为什么全库 value 监督 100% 来自 Open-SWE——不是作者偏心，是只有这个域能这么便宜地拿到真值。

### 4.5 降级决策（2026-11-18，用户拍板）

**决定：暂不下载，优先级放低。**

| | 说明 |
|---|---|
| 理由 | ① 45GB 体量 + 处理成本；② Value 监督 100% SWE 单域，与我们目标场景（若非编码 agent）不对口；③ 先用轻量数据把主线（架构/校准/弃权）验证通更重要 |
| 影响 | Score 题型的"独占客观数据"路线暂缓 → 改走 **真人评分数据（HelpSteer）+ teacher 合成域适配**（§5、§8） |
| 保留 | 论证、schema、eligibility 规则、域偏置数据全部记录在案；**若主线跑通后 Score 成为瓶颈，可随时重启**（数据卡已调研清楚） |

---

## 5. 顶尖模型的数据配方（横向）

### 5.1 披露深度三档

| 档位 | 代表 | 能拿到什么 |
|---|---|---|
| **全公开可复现** | mini-Jev / jev-decisions-v1 | 数据本体 12M 行 + schema + 构建规则 |
| **配方公开、数据不公开** | Sieve（training_config.json 连 SHA-256 都发布）、KnowLine | 精确的数据构成、比例、增广参数、去污染规则 |
| **只言片语** | Karpo、Jev（闭源）、FlexDM（无训练）、GLiDE、AJev | 策略方向 |

### 5.2 Sieve-31B-v3（披露最细，配方直接可抄）

**三份文件严格用途隔离**（全带 SHA-256）：

| 文件 | 规模 | 用途（官方原文） |
|---|---|---|
| train.jsonl | 709,604 records / 957,775 questions | 训练 |
| temp_fit.jsonl | 12,395 records / 17,753 questions | `"use": "calibration temperatures only"` |
| ckpt_dev.jsonl | 12,902 records / 18,600 questions | `"held-out monitor during training (6,000 questions); no weights chosen on it"` |

**增广参数精确到概率**（training_config.json 原文）：

```json
"augmentation": {
    "choice_options_permuted": true,
    "yes_no_and_rating_scale_options": "kept in their served order",
    "p_none_of_the_above_as_answer": 0.1,
    "p_none_of_the_above_as_wrong_option": 0.12,
    "p_irrelevant_distractor_option": 0.15,
    "p_none_of_the_above_minimal_pair": 0.25,
    "not_augmented": "soft targets, and questions that already offer a none/other option"
}
```

三个要点：
1. **弃权能力是配比造出来的**：10% 的题正确答案就是"都不对"。弃权是训练数据里的正样本，不是推理时加阈值能解决的
2. **0.12 那个最精妙**：若 none-of-above 出现时永远是正确答案，模型学到的是"看见这个选项就选它"的捷径（认字而非判断）。10% 对 / 12% 错，逼它真判断
3. **支持 soft targets**：标签可以是分布（非 one-hot），损失用 soft-target cross-entropy——保留 teacher 的不确定性

**损失**：`cross-entropy on option-label logits + 0.3 × multi-class Brier`；每 record 内问题取平均，record 之间等权。
**训练规模**：1 epoch、5,544 步、2×B300、~97 GPU-hours、records/step=128、packing 预算 16,384 token、超 16,384 的记录**丢弃不截断**（实测无一被丢）。

### 5.3 Sieve-0.8B（与我们最接近的尺寸）

- **190,296 题 / 155 个 decision tracks**
- 域构成：意图与主题分类、NLI、事实核查、常识与知识问答、安全与内容审核、偏好判断、工具选择与路由、检索与长文档、数学应用题、**规则合成推理**（日期/数字/政策/查询）、**合成钓鱼邮件判断**（专为此写的）
- **16.9%（32,181 题）来自 DI 测试集所在数据集的 train/dev split**，逐项披露：iSarcasmEval 6,803、HellaSwag 5,000、WinoGrande 5,000、CLINC150 3,227、GSM8K 3,167、ESCI 2,989、BANKING77 2,403、RAGTruth 1,378、HoVer 1,308、When2Call 464、ContractNLI 442。**test split 一律不用**
- 按 track 交错排列："ordered so every part of the epoch sees every track"
- lr 在 **38,060 题 pilot** 上选定（1e-5 / 5e-6 / 2.5e-6 对比，2e-5 明显更差），且与同尺寸 LoRA run 对比后才选全参

### 5.4 KnowLine-4B-Gen5（合成数据 + 最严去污染）

- 训练：1 epoch LoRA SFT（r32/α64），merged 进 bf16
- 数据：**LLM teacher 编写并标注合成任务**；诚实披露"labels were filtered, but **not all of them were checked by a human**"
- **去污染流程（值得抄）**：对照 DI 0.3 全部题目 + 自报的所有 benchmark（Intern-Decision、S1MB、JevBench、MMDM）逐行检查，**删除 ~22,000 行**：
  - 第一轮：近重复、重复其问题或 claim、包含完整 state 的
  - 第二轮（更严）：与 benchmark 条目**共享 source passage** 的也大多删除

### 5.5 Karpo / AJev

- **Karpo**：不公开。策略 = 公开数据集 + **定向合成补短板** + 自家 Personal Agent 产品（订餐厅/找活动/网页订座）真实回流；RSI 每轮按"公开 60% + 陌生域 40%"考评晋升
- **AJev lm6q**：仅一句 "Some training data carries non-commercial or attribution terms"——侧面说明大量使用带许可证的现有公开数据集，非全合成

### 5.6 横向四判断

1. **规模收敛在 20 万–100 万 questions**，不是越大越好：Sieve-31B 用 96 万题 1 epoch 登顶；Sieve-0.8B 只用 19 万题。我们 5 万题偏小，但单域够起步
2. **合成数据是标配，teacher 标注是主流**——KnowLine 全合成、Sieve 混合、Karpo 定向合成；没人在等"真实数据"
3. **域覆盖广度 > 单域深度**：155 tracks vs 我们单域 50k，这解释了综合分差距
4. **纪律比数据更值钱**：三份隔离、去污染删 2.2 万行、test split 逐项披露、增广概率精确记录、权重选择规则预先固定——头部玩家把"防自欺"做成了制度

---

## 6. 新调研：可用公开数据集清单（2026-11-18 扒取，含许可证核验）

### 6.1 Score 题型（突破口）

| 数据集 | 许可 | 规模 | 域 | 标签来源 | 价值 |
|---|---|---|---|---|---|
| ⭐ **nvidia/HelpSteer** | cc-by-4.0 | 卡报 35,331 train / 1,789 val ⚠️待核实 | 通用指令回复（MT-Bench 八类：写作/角色扮演/推理/数学/编程/信息抽取/STEM/人文） | **真人** | **5 维度 0–4 有序评分**：helpfulness / correctness / coherence / complexity / verbosity。**Score 题型本体，无需 teacher、无需分桶** |
| ⭐ **nvidia/HelpSteer2** | cc-by-4.0 | 10K–100K | 同上（Scale AI 合作） | **真人** | 后续版，训出的 reward model 达 RewardBench 94.1%。官方推荐用 v2 |
| ⭐ **prometheus-eval/Feedback-Collection** | cc-by-4.0 | 1K rubrics / 20K instructions+参考答案 / **100K responses+feedback**（1–5 分各 20K） | 通用指令 | GPT-4 | **带自定义 rubric + 每档分数的判定描述**（score1_description…score5_description）。rubric 结构与 agent step critic 高度同构 |
| openbmb/UltraFeedback | mit | 10K–100K | 通用指令 | GPT-4 | 4 维度 0–10 分 |
| berkeley-nest/Nectar | apache-2.0 | 100K–1M | 通用 prompt | GPT-4 | 7 回复**排序**，可转有序等级 |
| OpenAssistant/oasst1 | apache-2.0 | 10K–100K（~160k 消息） | 众包多域对话树 | **真人** | 带人工质量排名，可同时供 Choice/Score |

> ⚠️ **待核实**：HelpSteer 论文描述约 1,038 prompts × 5 responses（≈5,190），而 HF 卡报 35,331/1,789——两者不一致。下载后需实测行数与字段。不影响"有真人 0–4 有序评分"这一结论。

### 6.2 Choice 题型（工具选择/路由/动作）

| 数据集 | 许可 | 规模 | 域 | 备注 |
|---|---|---|---|---|
| ⭐ **Salesforce/xlam-function-calling-60k** | cc-by-4.0 | 60k | 跨域 API 调用 | APIGen 管线**执行验证过**，质量有保证。⚠️**gated** |
| **Team-ACE/ToolACE** | apache-2.0 | 26k | 工具调用 | 开放，高质量合成+校验。xlam 的替代 |
| **internlm/Agent-FLAN** | apache-2.0 | ~24k | ToolBench 工具调用 | **含 `toolbench_negative` 负样本切分**——弃权训练的现成素材 |
| **zai-org/AgentInstruct** | 未标 | **1,866** | **六环境**：os(195)/db(538)/alfworld(336)/webshop(351)/kg(324)/mind2web(122) | 域覆盖最广的 agent 集；任务派生+self-instruct；量小但精 |
| **R2E-Gym/R2E-Gym-Lite** | 未标 | 4,578 train + dev 分桶 | SWE（真实 GitHub 仓库） | 字段含 `problem_statement` / `execution_result_content` / `modified_files` / `relevant_files` / `expected_output_json`。**是环境+题目+期望执行结果，不是轨迹** |
| R2E-Gym/R2EGym-SFT-Trajectories | 未标 | — | SWE | **agent 轨迹**在这里（另有 Verifier-Trajectories、TestingAgent-SFT-Trajectories） |
| jkazdan/taubench_traces_training_data | 未标 | — | 零售+航空客服（含策略合规判断） | τ-bench 轨迹 |
| routellm/gpt4_judge_battles | apache-2.0 | 100K–1M | **模型路由**（哪个模型答得更好） | 路由决策的天然数据 |
| glaiveai/glaive-function-calling-v2 | 未标 | 10K–100K | 函数调用 | 备选 |

> ⚠️ **修正**：R2E-Gym-Lite 本身是"环境+问题+期望执行结果"，**每步动作在 `R2EGym-*-Trajectories` 系列里**。若要挖 SWE 的 step-level value，需要下轨迹仓库而非 Lite。

### 6.3 Noul 题型（风险门控/该不该动手）

| 数据集 | 许可 | 规模 | 域 | 备注 |
|---|---|---|---|---|
| ⭐ **allenai/wildguardmix** | odc-by（干净） | 10K–100K（~92k） | prompt 有害性 / 回复有害性 / **是否该拒绝** | 第三类正是 agent 的"该不该执行"门控。⚠️**gated** |
| PKU-Alignment/BeaverTails | **cc-by-nc-4.0** ⚠️ | 100K–1M（~33k） | 14 类安全标签 | 质量高但**非商业许可** |
| PKU-Alignment/PKU-SafeRLHF | **NC** ⚠️ | ~30k | 安全偏好对 | 同上 |
| internlm/Agent-FLAN `toolbench_negative` | apache-2.0 | — | 工具调用负样本 | **许可干净**，BeaverTails 的替代 |

### 6.4 域覆盖总览

```
通用指令/对话质量  HelpSteer(1,2) · UltraFeedback · Nectar · OASST1 · Feedback-Collection
软件工程/代码      R2E-Gym(+Trajectories) · Open-SWE-Traces
工具/API 调用      xlam-60k · ToolACE · Agent-FLAN · glaive-v2
多环境 agent       AgentInstruct（os/db/alfworld/webshop/kg/mind2web）
客服/业务对话      tau-bench · clean50k（已有）
安全/风险门控      wildguardmix · BeaverTails(NC) · SafeRLHF(NC)
模型路由           RouteLLM
```

### 6.5 必须说清的落差

**域覆盖很广，但"agent-loop 决策"这个精确形态的公开数据依然稀缺。**

以 Score 为例：HelpSteer 那 5 个维度打分的对象是**通用文本回复**，不是 **agent 的某一步动作**。所以：

- ✅ 它能教模型"**输出有序等级判断**"这个**技能本身**（0–4 怎么给、怎么校准）——真人标签，质量高
- ❌ 它不直接是"**这个 agent 动作对完成任务有没有帮助**"——域不对口

R2E-Gym 轨迹系列是例外（有每步动作 + 测试执行结果，能算"这步之后离成功近了还是远了"），但只有 SWE 一个域，且要下轨迹仓库。

### 6.6 ★ typed-decisions 品类发现（2026-11-18，重大修订）

**背景**：此前调研只沿"榜单 → 模型卡 → 代码仓库"的**模型线**爬，得出"竞品数据都不公开"的结论。补做**数据线**检索（HF datasets 搜 `typed-decisions` / `decision`）后发现：**"typed decisions"已是成型的数据集品类**，且有一个 120 万行、三题型齐备、逐行许可标注的公开语料可直接使用。

**谱系**：

```
tasksource/tasksource-jev-typed-decisions（开创者，~100万行，dl 21k）
   "recast 哲学"：把经典 NLP 任务批量改铸成决策格式
   configs: default / extraction（span抽取、NER）/ filtered-full / full / vision（多模态）
        ↓ 扩展
inclusionAI/LemonDecider-Decision-Mix（2026-11-05 发布，120万行，dl 仅572 → 按热度排序搜不到）
   + 预算控制配比、soft targets、逐行许可证、score 题型、完整清洗管线

LocalLLaMA/typed-decisions（独立评测基准，非训练数据）
```

**LemonDecider-Decision-Mix 核心数字**：

| 项 | 值 |
|---|---|
| 总量 | **1,199,692 行** typed decisions |
| 题型 | choice 1,012,354（84.4%）· noul 182,326（15.2%）· **score 5,012（0.42%，3/4/5/10 分制）** |
| 选项数 | 2–235 |
| soft targets | **61,057 行（5.09%）**非点质量分布（来自评分均值或 ≥5 标注者投票） |
| 上游 | **287 个数据集、864 任务标签**、40+ 家族、数十语言；per-source caps 防垄断 |
| 域 | 常识/NLI、医学科学 QA、情感、意图与路由、检索与 grounding 核查、安全与毒性、aspect 情感、程序性规划（wikihow） |
| 许可 | 逐行 `license_use`：commercial 793,739（66.2%）/ unspecified 372,275（31.0%）/ **non-commercial 33,678（2.8%）** |
| 清洗纪律 | 评测集保护指纹、跨源去重、近重复审查、监督泄漏与位置选项检查、non-train split 排除、商用许可门控——**每步清洗报告计数，"nothing is dropped silently"** |
| 体量 | train.jsonl 1.7GB + row_licenses.jsonl 294.5MB（按行序对齐，payload equality 全量验证过） |
| 格式 | `{state, question{type,instructions,criteria}, target[概率数组], weight}` —— **原生决策格式，零 canonicalizer** |

**实测三题型的具体 schema（2026-11-18，从 train.jsonl 抽样核实）**：
```
choice: {state, question:{type:"choice", instructions, criteria:{key:text,...}},
         target:[p0,p1,...]（对 criteria 各选项的概率，多为 one-hot，5% 为 soft）, label:"key"}
noul:   {state, question:{type:"noul", instructions},
         target: 1.0/0.0（标量=P(true)）, label: true/false}
score:  {state, question:{type:"score", instructions, criteria:["1(...)", "2", ...]},
         target:[p per level]（有序等级上的分布）, label: int}
```
**关键简化**：三题型都可归约为「state + instructions + 有序选项文本列表 + 选项上的目标分布」——noul 视作 2 选项 [no,yes] target=[1-p,p]，score 的 criteria 本就是有序选项列表。**fork/branch 模型对三者用同一套打分逻辑，只是选项语义不同**。选项顺序：choice 可置换（我们 fork 天然等变），noul/score 保持固定序（需靠 index 读 yes/等级）。
`row_licenses.jsonl` 单行格式：`{row, id, upstream_dataset, config, license, license_use, url}`，按 row 序对齐。
kind 分布（前 5 万行抽样）：choice 84% / noul 15% / score 0.4%，与官方一致。

**许可过滤口径（商用场景可直接采用）**：过滤掉 non-commercial 行后为 1,199,692 − 33,678 = 1,166,014 行。逐行 `license_use` 字段现成，按行序对齐 `row_licenses.jsonl` 即可过滤。是否同时过滤 unspecified（372,275 行）取决于商用风险偏好——保守起见可一并滤除，仅留 commercial 793,739 行。

**配套工程纪律（与 Sieve 一致，属行业共识）**：观察到该数据集被用于生产训练时，采用四份切分 train / development / **calibration**（独立拟温度）/ test_iid；每文件 SHA-256 manifest；逐行 lineage（sample_id、upstream_dataset、license、conversion_version、payload_sha256）；步数上限控制；qualification/recovery 前置验证。**这套方法论与我们 §7.2 的四份隔离方案互相印证。**

**LocalLLaMA/typed-decisions（评测基准）**：Apache-2.0；400 cases / 2,000 decisions；四个企业场景（agent_trace_observability / customer_service / invoice_processing / security_incidents）；**每个 state 一次问 5 个 typed 问题**（正好测多题打包）；带 leaderboard（mini-Jev 的 34% 即在此测得）；明确标注 synthetic。→ **采纳为我们第二个外部评测锚点**（第一是 DI 公开套件）。

**与既有数据集的本质区别：加工程度 + 监督来源**

| 类别 | 代表 | 形态 | 加工量 |
|---|---|---|---|
| **① 原生决策格式（新发现）** | **LemonDecider、tasksource** | System One schema 直出 | **零** |
| ② 轨迹规范化格式 | jev-decisions-v1 / clean50k | 决策格式，源自真实 agent 执行 | 零（已就位） |
| ③ 评分/偏好格式 | HelpSteer、UltraFeedback、Nectar | prompt+response+分数 | 需 canonicalizer |
| ④ SFT 对话格式 | xlam、ToolACE、Agent-FLAN、AgentInstruct | 多轮对话+工具调用 | 需 canonicalizer 提取决策点 |

监督来源差异（决定各自教会模型什么）：
- **①**：上游数据集的标注者投票/评分/gold label（recast）→ **通用决策技能广度**（287 域），但样本是"决策形状的 NLP 题"，非真实 agent 现场
- **②**：真实 agent 实际执行的动作 + 测试通过与否 → **agent loop 真实分布**
- ①②互补 = 我们三层战略的"技能层 × 域适配层"，分层设计被验证，只是技能层从"HelpSteer 单点拼装"升级为"LemonDecider 一站式"

**Score 数据路径修订**：LemonDecider 自带 5,012 行 score（现成 3/4/5/10 分制，无需自己设计分桶）+ HelpSteer2 真人 0–4 五维评分补充（其评分维度更厚实）。**注意：连最大的决策数据集里 score 也只占 0.42%——"Score 是行业空白"的判断再获印证**，上采样 + HelpSteer 补充仍是我们的差异化机会。

---

## 7. 三层数据战略

### 7.1 分层结构（2026-11-18 修订：技能层升级为 LemonDecider）

```
【技能层】学会"怎么打分 / 怎么选 / 怎么判风险"
  ★ LemonDecider 1.16M（过滤NC后）：三题型、287域、soft targets、逐行许可——一站式
  补充：HelpSteer2（真人 0-4 五维评分，补 score 的厚度）
  特点：域宽、量大、标签真、原生决策格式（零 canonicalizer）

【域适配层】把技能搬到 agent loop 场景
  clean50k(客服工具，已就位) + Agent-FLAN 负样本 + R2E-Gym 轨迹(SWE，视需要) + AgentInstruct(六环境)
  特点：域窄、贴 agent → 教"在 agent loop 里怎么用这些技能"

【teacher 合成】只补前两层都没有的缝
  none-of-above 弃权增广（LemonDecider 无此增广）+ agent step critic 域适配
  纪律：双 teacher 交叉验证 + 人工抽检 5% + 宁缺毋滥

【评测】LocalLLaMA/typed-decisions（400 case，多题打包）+ DI 公开套件 + 自建陌生域切分
```

**相比"Score 全靠 teacher 合成"的改进**：技能用真人数据学，域适配用真实 agent 轨迹补，合成只做补充。标签质量天花板从"teacher 水平"提升到"真人标注水平"。

### 7.2 四份数据隔离（Sieve 制度，防自欺）

**核心原理：每当你根据一个数字做出决定，这个数字就被污染了**——每个决策环节消耗一份独立数据。

| 切分 | 规模（clean50k 基准） | 回答的问题 | 谁动它 |
|---|---|---|---|
| **train** | ~44.7k | 模型学什么 | 梯度更新 |
| **ckpt_dev** | ~1.0k | 哪个版本的权重最好 | 训练监控 + **选权重** |
| **temp_fit** | ~1.5k | 概率刻度准不准 | **只拟合温度和弃权阈值 τ** |
| **test（陌生域）** | 2,783 | 真实泛化能力 | **只在最后摸一次** |

**为什么 ckpt_dev 与 temp_fit 必须分开**：前者在挑权重（已带轻微过拟合），后者要拟合 22 个温度参数（题型 × 候选数桶 × 状态类型）。共用一份数据时，**温度和权重会互相"配合"去讨好这批题** → 概率刻度失真 → 弃权阈值失效。而校准正是我们打差异化的核心。

**为什么 test 用另一个 source**：train/ckpt_dev/temp_fit 都来自 SFT-Agentic + Conversational-Pivot（同为客服域），而 test 是 **Function-Calling-Pivot 全部 2,783 题**（不同 source、不同出题风格，训练时一条不见）。这样才能同时报：
- **域内分**：说明"这个任务学会了"
- **陌生域分**：说明"换个场景还行不行"

两者差值 = 抗跌性。Karpo 的叙事正是这个（公开榜前十进私有盲测平均暴跌 6.8 分，它只掉 4.3 分）。

**v1 的错误**：只切 train/val 两份，val 同时用于训练监控、best checkpoint 选择、温度拟合、最终报分——**一份数据干四件事**，即使跑完，val acc 也不能当可信泛化估计（已被"选最好 checkpoint"这个动作筛过一遍，乐观偏差），且同源随机切分连陌生域维度都测不到。

**切分实现**：按内容哈希确定性分配（`sha1(id) % 10000` 落区间）——可复现、无泄漏；先按 source 分流（Function-Calling 全进 test），再在剩余 source 内部哈希切三份。

> 已知妥协：Sieve 连 ckpt_dev 都声明"不用来选权重"（比我们更严）。我们因 50k 数据量有限，D13 用 ckpt_dev 选权重，属已知让步。

### 7.3 增广配比（直接抄 Sieve，这些是调过的数字）

| 参数 | 值 | 作用 |
|---|---|---|
| choice_options_permuted | true | 选项排列。**注：fork/branch 架构下是 no-op**（构造性等变），仅当读出头引入顺序依赖时才需要 |
| p_none_of_the_above_as_answer | **0.10** | 建立"可以都不选"的概念 |
| p_none_of_the_above_as_wrong_option | **0.12** | **防走捷径**（否则模型学会"看见这个选项就选它"） |
| p_none_of_the_above_minimal_pair | **0.25** | 同题 ±none 两版本对照，强化对比学习 |
| p_irrelevant_distractor_option | **0.15** | 学会忽略明显不相关项 |
| 不增广 | soft targets + 已自带 none/other 选项的题 | 避免双重增广 |

**为什么阈值不够、必须改数据**：clean50k 每题正确答案必在选项内 → 模型学到的隐含前提是"总有一个对"，对错误答案的置信度往往很高（0.85+），事后阈值卡不住自信的错误。**根子在数据里没有"其实不该动手"的样本**。

### 7.4 去污染流程（抄 KnowLine）

对外报分前必做，两轮：
1. 对照所有 eval 切分 + 自报 benchmark，删除：近重复、重复其问题或 claim、包含完整 state 的
2. 更严：与 benchmark 条目**共享 source passage** 的也删

**删除行数必须披露**（KnowLine 删了 ~22,000 行并公开说明）。

### 7.5 数据卡（发布物）

训练完成即产出 `DATA_CARD.md`：各 source 行数、增广参数、去污染删除数、切分哈希、SHA-256、teacher 型号与过滤规则、许可证清单。对标 Sieve 的披露标准（他们连每个训练文件的 SHA-256 都发布）。

### 7.6 canonicalizer：核心工程资产

所有公开数据集格式各异，需要一次性投入写规范化器，统一成决策格式：

```
公开数据集（各种格式）
    ↓ canonicalizer（我们写，一次投入）
统一格式: state + question + options + typed label + eligibility flags
    ↓
训练集（choice/noul/score 各自按 eligibility 取用）
```

- schema 直接沿用 jev-decisions-v1 的设计（已过生产验证，见 §4.2），不自己摸索
- 保留 `provenance`（溯源）与 `training.*_eligible`（可用性标志位）
- **写一次，以后每发现好数据集就能接进来**，边际成本极低

---

## 8. P0 数据方案（可执行）

### 8.1 第一批（主线，2026-11-18 修订：LemonDecider 为技能层主力）

| 用途 | 数据集 | 许可 | 体量 | 状态 |
|---|---|---|---|---|
| **技能层主力**（三题型、287域） | **inclusionAI/LemonDecider-Decision-Mix** | other（逐行 license_use，过滤 NC 后可商用） | train.jsonl 1.7GB + row_licenses 294MB | 待下 |
| 域适配主料（agent 工具选择真实分布） | **clean50k** | CC BY 4.0 | 已就位（369MB tokenized） | ✅ |
| **Score 补充**（真人 0–4 五维，补 LemonDecider 的 5k 行 score） | **nvidia/HelpSteer2**（v1 备选） | cc-by-4.0 | 小 | 待下 |
| **Noul + 弃权负样本** | internlm/Agent-FLAN（含 negative 切分） | apache-2.0 | ~24k | 待下 |
| 多环境域适配 | zai-org/AgentInstruct | 未标（需核） | 1,866 | 待下 |
| **外部评测基准**（非训练） | LocalLLaMA/typed-decisions | apache-2.0 | 400 case / 2,000 decisions | 待下 |

第一批总量 < 2.5GB，全部非 gated。**LemonDecider 是原生决策格式，跳过 canonicalizer**（§6.6），只有 HelpSteer2/Agent-FLAN/AgentInstruct 需要转换。

### 8.2 第二批（降级/需授权，非阻塞）

| 数据集 | 障碍/原因 | 处置 |
|---|---|---|
| prometheus/Feedback-Collection | LemonDecider+HelpSteer2 已覆盖 score 需求 | **降级为备选**（其 rubric 结构若做 step critic 再启用） |
| Team-ACE/ToolACE | LemonDecider 已含意图/路由域；clean50k 覆盖工具调用 | **降级为备选** |
| allenai/wildguardmix | **gated**；LemonDecider 已含安全毒性域（noul 18 万行） | 降级；需 HF token 才考虑 |
| Salesforce/xlam-function-calling-60k | **gated** | 降级，非阻塞 |
| PKU BeaverTails / SafeRLHF | **CC-BY-NC** | 商用可能性未确认前不用 |
| R2E-Gym Trajectories 系列 | 许可未标 + 体量大 | SWE step-value 唯一来源，视 Score 域适配需求再定 |
| tasksource-jev-typed-decisions | LemonDecider 是其超集（扩展版） | 仅当需要其独有 `extraction`/`vision` config 时下载 |

### 8.3 P0 任务清单（2026-11-18 修订）

1. 下载第一批（LemonDecider 1.7GB + HelpSteer2 + Agent-FLAN + AgentInstruct + LocalLLaMA 评测集；GPU 服务器 A 当前全空，趁窗口期）
2. **LemonDecider 预处理**：按 `row_licenses.jsonl` 过滤 NC 行（商用口径，滤后 1,166,014 行）→ 按其原生 schema 直接映射到我们的统一格式（零 canonicalizer）
3. 写 canonicalizer：仅 HelpSteer2 / Agent-FLAN / AgentInstruct 三个非原生格式源需要转换（→ 统一 schema，含 eligibility 标志、provenance）
4. 序列化：question-first 布局 + 保护序 + 超限丢弃不硬截 + 防注入 system 行 + list_options 渲染（哈希定序）
5. 四份切分：train / ckpt_dev / temp_fit / test。注意 **LemonDecider 自带上游 split 信息，须按其 group_id/source 防泄漏**；陌生域 test 从 clean50k 的 Function-Calling-Pivot 留出 + LemonDecider 按 upstream_dataset 留出 1–2 个域
6. 增广管线（Sieve 配比：none-of-above 0.1/0.12/0.25 + 干扰项 0.15）
7. 数据卡骨架 + 各文件 SHA-256（含 LemonDecider 的 row_licenses 对齐验证）

---

## 9. 待办与开放问题

| # | 事项 | 状态 |
|---|---|---|
| 1 | ~~HF token（解 gated）~~ | **不再阻塞**：wildguardmix/xlam 已降级，第一批全部非 gated |
| 2 | 网络代理（huggingface.co 直连不通，目前走 hf-mirror） | hf-mirror 可下 LemonDecider（1.7GB），暂不需代理 |
| 3 | HelpSteer2 实际行数核实（论文 ~5,190 vs v1 卡报 35,331） | 下载后实测 |
| 4 | AgentInstruct 许可证核实（卡上未标） | 下载后查 LICENSE |
| 5 | 项目是否可能商用 → 决定是否过滤 LemonDecider 的 NC 行（33,678 行）与 unspecified 行（372,275 行） | 待用户确认；默认口径：只滤 NC（保守口径：NC + unspecified 全滤，仅留 commercial 793,739 行） |
| 6 | Score 等级统一：LemonDecider 是 3/4/5/10 分制混用、HelpSteer 是 0–4 —— 需统一到单一量表（建议 0–4 五级），或按源分桶各自温度 | P0 预处理时定 |
| 7 | 目标 agent 场景是否含编码/工具执行 → 决定 SWE 域数据权重 | 待用户确认 |
| 8 | 完整 jev-decisions-v1（45GB / 937 万 value）是否重启 | **已降级**，Score 成瓶颈时重启 |
| 9 | LemonDecider 的 soft targets（5.09%）在损失中的处理：soft-target CE（Sieve 支持） | P2 实现时做 |
| 10 | tasksource `vision` config：将来做 GUI agent 时启用 | 挂起 |

---

## 10. 决策记录

| 日期 | 决策 | 理由 |
|---|---|---|
| 2026-11-18 | 完整 jev-decisions-v1 **降级**，主线用 clean50k | 体量 + SWE 单域偏置；先验证主线更重要 |
| 2026-11-18 | Score 数据路线：~~45GB value 挖掘~~ → HelpSteer 真人评分打底 + teacher 合成域适配 | 真人标签质量高于 teacher；域可通过合成适配；避开 45GB 与单域偏置 |
| 2026-11-18 | 四份数据隔离（train/ckpt_dev/temp_fit/test）取代 v1 两份切分 | Sieve 制度；v1 的 val 被四用途污染，分数不可信 |
| 2026-11-18 | 增广配比直接采用 Sieve 数字（0.1/0.12/0.25/0.15） | 调过的数字，免费 |
| 2026-11-18 | NC 许可数据集（BeaverTails/SafeRLHF）暂列第二批 | 商用可能性未确认 |
| **2026-11-18** | **技能层主力改为 LemonDecider-Decision-Mix（1.16M，过滤NC）**，HelpSteer2 降为 Score 补充，ToolACE/Feedback-Collection/wildguardmix 降为备选 | 原生决策格式零加工、三题型齐、287 域、soft targets、逐行许可；已是生产级决策模型的训练语料（LemonDecider 官方定位）；此前方案是"多源拼装"，它一站式覆盖 |
| 2026-11-18 | LocalLLaMA/typed-decisions 采纳为第二外部评测锚点 | Apache-2.0、企业场景、多题打包测试、有 leaderboard 可横向 |

---

## 11. 参考链接

**竞品数据配方**
- Sieve-31B-v3 training_config.json：https://huggingface.co/sthanika-ai/Sieve-31B-v3/blob/main/training_config.json
- Sieve-0.8B 模型卡（Training 节）：https://huggingface.co/sthanika-ai/Sieve-0.8B
- KnowLine-4B-Gen5 模型卡（Disclosures 节）：https://huggingface.co/PelaAI/KnowLine-4B-Gen5

**我们已用/在用**
- ★ inclusionAI/LemonDecider-Decision-Mix（技能层主力）：https://huggingface.co/datasets/inclusionAI/LemonDecider-Decision-Mix
- ★ tasksource/tasksource-jev-typed-decisions（品类前身，含 extraction/vision config）：https://huggingface.co/datasets/tasksource/tasksource-jev-typed-decisions
- ★ LocalLLaMA/typed-decisions（评测基准）：https://huggingface.co/datasets/LocalLLaMA/typed-decisions
- jev-decisions-v1（含 clean50k）：https://huggingface.co/datasets/samatv256/jev-decisions-v1
- nvidia/Open-SWE-Traces：https://huggingface.co/datasets/nvidia/Open-SWE-Traces
- nvidia/Nemotron-SFT-Agentic-v2：https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2

**Score 题型**
- nvidia/HelpSteer：https://huggingface.co/datasets/nvidia/HelpSteer
- nvidia/HelpSteer2：https://huggingface.co/datasets/nvidia/HelpSteer2
- prometheus-eval/Feedback-Collection：https://huggingface.co/datasets/prometheus-eval/Feedback-Collection
- openbmb/UltraFeedback：https://huggingface.co/datasets/openbmb/UltraFeedback
- berkeley-nest/Nectar：https://huggingface.co/datasets/berkeley-nest/Nectar

**Choice / agent**
- Salesforce/xlam-function-calling-60k：https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k
- Team-ACE/ToolACE：https://huggingface.co/datasets/Team-ACE/ToolACE
- internlm/Agent-FLAN：https://huggingface.co/datasets/internlm/Agent-FLAN
- zai-org/AgentInstruct：https://huggingface.co/datasets/zai-org/AgentInstruct
- R2E-Gym：https://huggingface.co/R2E-Gym （Lite / SFT-Trajectories / Verifier-Trajectories）
- OpenAssistant/oasst1：https://huggingface.co/datasets/OpenAssistant/oasst1
- routellm/gpt4_judge_battles：https://huggingface.co/datasets/routellm/gpt4_judge_battles

**Noul / 安全**
- allenai/wildguardmix：https://huggingface.co/datasets/allenai/wildguardmix
- PKU-Alignment/BeaverTails：https://huggingface.co/datasets/PKU-Alignment/BeaverTails （CC-BY-NC）

**评测**
- Decision Index 套件（37 项基准清单）：https://github.com/apolinario/decision-index
