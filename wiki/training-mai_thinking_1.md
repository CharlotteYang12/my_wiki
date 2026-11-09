> MAI-Thinking-1 的核心不是“做出一个模型”，而是把模型研发做成一台 hill-climbing machine：用可复现实验、数据 ladder、训练基础设施、RL 环境、评测和安全测试，把每次模型改动都变成可测量、可迭代的爬坡过程。

# 论文概览

| 项目 | 内容 |
| --- | --- |
| 标题 | **MAI-Thinking-1: Building a Hill-Climbing Machine** |
| 作者 | The Microsoft AI Team |
| 模型 | 35B active / 1T total parameter sparse MoE |
| 本地 PDF | `raw/MAI-Thinking-1 Building a Hill-Climbing Machine.pdf` |
| PDF | <http://microsoft.ai/pdf/mai-thinking-1.pdf> |
| News | <https://microsoft.ai/news/introducing-mai-thinking-1/> |
| Model Page | <https://microsoft.ai/models/mai-thinking-1/> |
| GitHub / OpenReview | 未找到公开链接 |

MAI-Thinking-1 是 Microsoft AI 从零训练的推理模型，不使用第三方模型蒸馏，也不在预训练中使用 LLM 生成的合成数据。报告最值得读的地方，不是某个单点 architecture trick，而是它把大模型研发拆成一套持续爬坡系统：预训练阶段用 scaling ladder 和 held-out NLL 评估筛选架构与数据；后训练阶段用多个 RL climb 专攻 STEM、agentic coding、helpfulness / safety；最后通过 SFT consolidation 和 final RL climb 合并能力。

![](assets/mai_thinking1_fig1_rl_climb.png)

Fig.1 是整篇报告的主线：STEM 和 agentic coding 的 RL 不是短跑，而是能在数千步上维持 log-linear 改进的 climb。它支持了报告的核心判断：模型能力进步来自一套能持续发现可改进方向的机器，而不是一次性训练 recipe。

# 背景与动机：为什么叫 hill-climbing machine？

> 真正稀缺的不是一个强模型，而是持续把当前模型变得更强的系统能力。

传统技术报告常把重点放在模型参数、数据规模和 benchmark 结果上。MAI-Thinking-1 的写法更偏“研发系统报告”：它关心的是如何让模型研发过程不断爬坡，并且每次爬坡都能被数据、评测和基础设施支撑。

这套系统有三个设计原则：

1. **能力应该被学会，而不是继承**：不靠第三方模型蒸馏来获得推理能力，避免把别人的能力、偏差和不可控行为一起继承过来。
2. **简单 recipe 更可持续**：尽量使用清晰、可复现、可解释的训练和基础设施流程，让长期迭代可控。
3. **科学严谨避免捷径**：每个模型、数据和 RL 改动都要经过 ladder、ablation 和 evaluation，而不是凭感觉上线。

所以 hill-climbing machine 不是一个算法名，而是一套研发闭环：

```md
data pipeline
-> pre-training ladder
-> evaluation suite
-> RL environment / reward
-> safety test
-> infrastructure feedback
-> next climb
```

# 方法总览：从 base model 到 MAI-Thinking-1

> MAI-Thinking-1 的训练路径可以理解为：先用干净数据学基础能力，再用多个 RL climb 学会推理、工具使用和安全行为，最后把 specialist 合并成一个模型。

整体 pipeline：

1. **Pre-training**：训练 MAI-Base-1，一个 35B active / 1T total sparse MoE base model。
2. **Mid-training**：强化 STEM、math、coding 等推理基础，并扩展到 256K context。
3. **Specialist RL climbs**：分别训练 STEM teacher、SWE / Agentic teacher、Helpfulness & Safety teacher。
4. **Trace distillation SFT**：把多个 specialist 的 reasoning traces 合并进 consolidated model。
5. **Final RL climb**：用轻量 RL 进一步修正安全、过拒、style 和综合表现，得到 MAI-Thinking-1。

各阶段公开披露的数据与训练成本如下：

| 阶段 | 数据 | 训练成本 / 资源 |
| --- | --- | --- |
| **Pre-training** | 30T tokens；来自公开和授权的人类生成数据，包括 web、GitHub code、books、academic papers、news、多语言和领域材料；不使用第三方模型蒸馏数据，也不使用 LLM 生成的 synthetic data。 | context length 16,384；8,192 GB200 GPUs；训练 MAI-Base-1 的主体阶段。 |
| **Mid-training 1** | 3.4T tokens；强化 STEM、math、coding 等推理相关能力，为后续 RL climb 做底座。 | context length 65,536；8,192 GB200 GPUs；使用 context parallelism。 |
| **Mid-training 2** | 150B tokens；继续做 long-context extension，把最大上下文推到 256K。 | context length 262,144；4,096 GB200 GPUs；使用 ZeRO-3 / FSDP。 |
| **STEM climb** | STEM Mix 超过 5M samples，其中最难部分超过 550K 个 `(q, a)` pairs；来源包括教材、学术 PDF、论坛讨论、竞赛题和 vendor problems。 | 原文未公开总 token / FLOPs；属于 specialist RL climb，使用 Rocket + YOLO / SGLang，在数千 GPU 规模上异步 RL。 |
| **SWE / Agentic climb** | 软件工程和工具使用环境；训练信号来自测试通过、环境状态、工具调用质量、AI-feedback reward 等。 | 原文未公开总 token / FLOPs；同样运行在 Rocket 异步 RL 框架上，强调多步 tool-use rollout。 |
| **Helpfulness & Safety climb** | human preference data、rubric-guided AI judge、verifiable rewards、safety benchmarks、red teaming feedback。 | 原文未公开总 token / FLOPs；优化 helpfulness、safety、honesty、style 和过拒问题。 |
| **Trace distillation SFT** | 三个 specialist teacher 的 reasoning traces；Table 10 给出的样本权重为 STEM/Coding 56%、Agentic 11%、Helpfulness/Safety 33%；token 权重为 89%、9%、2%。 | 4 epochs；learning rate 从最大 \(1\times10^{-5}\) 衰减 2 倍。 |
| **Final RL climb** | 基于 Helpfulness & Safety climb 的配方，同时保留少量 STEM / coding 数据，避免复杂推理能力在综合 RL 中慢慢退化。 | lightweight RL；maximum sequence length 128K tokens；原文未公开总 token / FLOPs。 |

![](assets/mai_thinking1_fig12_rl_climbs.png)

Fig.12 展示的是 MAI-Thinking-1 的后训练总流程。关键不是单个万能 RL run，而是先让不同 specialist 在各自 reward 下爬坡，再把能力蒸馏到单一模型中。这样可以减少不同目标之间互相干扰，也让不同团队/不同 reward 体系可以并行推进。

# 预训练：架构、数据和 scaling ladder

> 预训练阶段的核心是建立一个可迭代的 ladder：每个架构和数据决策都要在不同规模上证明自己，而不是只在小模型上显得有效。

## 架构：35B active / 1T total sparse MoE

MAI-Base-1 是 decoder-only Transformer，架构上有几个重点：

1. **Sparse MoE**：总参数约 1T，但每 token 激活约 35B 参数；MoE 层 8 / 512 experts active。
2. **dense FFN + sparse MoE 交替**：不是每层都用 MoE，而是 interleave 高稀疏 MoE 和小 dense FFN。
3. **local / global attention 周期交替**：5 个 local attention 配 1 个 global attention，用来降低训练成本和 KV cache 压力。
4. **RMSNorm、RoPE / no-position global attention、GQA**：使用较标准、可高效实现的组件，方便和基础设施协同优化。

![](assets/mai_thinking1_fig2_architecture.png)

Fig.2 的重点是两个层面：左边展示 Transformer body 如何交替 local/global attention、dense FFN 和 Sparse MoE；右边展示 MoE 层如何从 512 个 experts 中选择 8 个激活。这个架构体现了报告的系统观：模型结构不是孤立设计，而是和训练/推理基础设施共同优化。

## Ablation：用 scaling ladder 评估设计选择

> 小模型上有效的改动，未必能在大模型上继续有效；所以每个改动都要看 scaling behavior。

报告用 scaling ladder 做 ablation：在不同模型规模上训练一组模型，比较不同架构或数据决策的 scaling curve。这样做是为了避免一个常见陷阱：某个 trick 在小模型上提升明显，但到更大 compute budget 后收益消失。

他们用 efficiency gain 衡量一个设计是否真的让训练更有效：如果新模型达到某个 eval 水平所需训练成本更低，就说明它带来有效爬坡。

原文先在 baseline ladder 上拟合一条 scaling law：

$$L=f(C)=A C^{-\alpha}+E$$

这里 \(L\) 是评估 loss，\(C\) 是训练成本，可以用 FLOPs 或 wall-clock time 表示；\(A\) 控制可下降 loss 的整体幅度，\(\alpha\) 控制 loss 随 compute 增加下降得多快，\(E\) 是不可约 loss，也就是再加 compute 也很难继续降的下限。

候选模型在成本 \(C'\) 下达到 loss \(L'\)。为了判断它有没有更高效率，先问一个反事实问题：baseline 如果也要达到同样的 \(L'\)，需要多少成本？这个成本就是 \(f^{-1}(L')\)。把上面的 scaling law 反解出来：

$$f^{-1}(L')=\left(\frac{L'-E}{A}\right)^{-\frac{1}{\alpha}}$$

然后定义 efficiency gain：

$$EG=\frac{f^{-1}(L')}{C'}$$

直觉上，\(EG\) 是“baseline 需要花的成本 / candidate 实际花的成本”。如果 \(EG=1.3\)，意思是 baseline 需要多花 30% 成本，才能达到 candidate 当前的 loss；如果 \(EG<1\)，说明 candidate 反而不如 baseline 有效率。用 FLOPs 当成本时叫 EGFLOPs，用训练时间当成本时叫 EGTime。

这里不能只看一个 compute 点。原文强调会在不同 cost budgets 下做 ablation，得到一串 **EG vs. cost**，用来判断改动是否会随着规模增加仍然有效。换句话说，真正要看的不是“candidate 在当前 FLOPs 下是否马上更好”，而是它的 scaling curve 是否更值得继续放大。

这解决了一个重要问题：有些改动可能需要更多数据或更大 compute 才显出优势。它在小模型 / 小 token budget 下可能不如 baseline，但随着 FLOPs 增加，loss 下降斜率更好，最终反超。反过来，小规模有效但大规模收益消失的 trick，不应该进入大模型 recipe。

论文没有直接给出下面这个四分类；这是基于 “在不同 cost budgets 下观察 EG vs. cost” 这个评估逻辑，对 scaling ladder 结果的一种读法：

1. **小算力差，大算力也差**：大概率没有价值。
2. **小算力好，大算力变差**：可能只是小模型 trick。
3. **小算力差，大算力变好**：可能是 scaling-friendly 改动，值得保留。
4. **小算力好，大算力更好**：最理想。

因此本文的核心验证方式不是“用更少数据一定更好”，而是看某个架构、数据混合或训练 recipe 是否能在更大 compute / token 预算下持续改善 scaling curve。

![](assets/mai_thinking1_fig3_sparsity_efficiency.png)

Fig.3 说明 sparsity 选择不是“越稀疏越好”，而是要同时看 FLOPs 和 wall-clock time。报告最终选择 interleaved dense FFN + high-sparsity MoE，是因为它在模型质量和训练效率之间更均衡。

## 数据混合：不是堆更多数据，而是优化能力 frontier

> 数据混合不是简单调比例，而是在多个能力之间找 Pareto frontier。

MAI-Base-1 预训练使用 30T tokens，数据来自公开和授权的人类生成数据，包括 web、GitHub code、books、academic papers、news、多语言和领域材料。报告强调：

- 不使用第三方模型蒸馏数据；
- 不在预训练中使用 LLM 生成的 synthetic data；
- 尽量过滤 AI-generated content；
- 自建数据处理 pipeline，并从常见 benchmark 中 decontaminate。

![](assets/mai_thinking1_fig5_data_frontier.png)

Fig.5 展示的是 data mixture frontier。不同混合比例会在 web HTML loss 和 code loss 之间形成 trade-off：提升一种能力可能损害另一种能力。因此数据混合必须先定义目标函数，而不是只问“哪个数据源更大”。

# YOLO：训练基础设施也是模型能力的一部分

> hill-climbing machine 要成立，基础设施必须让实验结果可复现、可比较、可持续推进。

YOLO 是 MAI 的内部大规模训练框架，支持 pre-training、mid-training、SFT 和 RL training。它不是简单训练脚本，而是包含模型定义、sharding、optimizer、dataloader、checkpoint、logging 和 observability 的训练系统。

基础设施的目标不是只追求 raw FLOPs，而是追求有用学习进展：

1. **训练速度**：提高 MFU 和 goodput，把 GPU 时间转化成有效 token 和梯度更新。MFU 指模型实际用上的算力占理论峰值算力的比例；goodput 指真正产出有效训练进展的吞吐，而不是只看机器忙不忙。
2. **稳定性**：减少 silent correctness failure、恢复不确定性和训练中断。silent correctness failure 指训练表面继续跑、指标也可能正常打印，但数值、数据或通信已经悄悄出错。
3. **可复现性**：让 ablation 结果可比较，避免基础设施噪声掩盖模型改动效果。否则一次改动到底是模型有效，还是随机抖动、硬件差异或数据顺序导致，很难判断。
4. **开发速度**：让模型、数据、kernel、parallelism 的改动能快速进入下一轮 ladder。kernel 是底层算子实现，parallelism 是数据并行、张量并行、流水线并行、上下文并行等分布式切分方式。

![](assets/mai_thinking1_fig11_yolo_efficiency.png)

Fig.11 展示了模型配置和基础设施优化之间的耦合：新模型改动一开始可能提高 efficiency gain 但降低 MFU，随后需要 kernel、parallelism、memory movement 等优化把 MFU 拉回来。换句话说，模型 scaling 和系统优化是一个共同爬坡过程。

# RL climb：让模型学会推理和工具使用

> 预训练给模型知识和预测能力，RL climb 让模型学会如何分配推理、使用工具、服从反馈并完成长程任务。

报告的 RL 部分不是单一 reward model 训练，而是三个 specialist climb：

1. **STEM climb**：面向数学、科学和竞争编程，主要依赖可验证答案和 judge feedback。
2. **Agentic climb**：面向 SWE、工具调用和多步环境交互。
3. **Helpfulness & Safety climb**：面向偏好、安全、诚实、风格和 instruction following。

## GRPO 目标：组内比较而不是绝对分数

RL objective 来自 GRPO。对一个 prompt \(q\)，策略采样一组 responses \(y_{1:G}\)，每个 response 得到一个标量 reward \(R_i\)。优势不是来自单独 value model，而是来自组内标准化。

这里的公式是一个便于理解的整理形式：

$$A_i = \frac{R_i - \mathrm{mean}(R_1,\ldots,R_G)}{\mathrm{std}(R_1,\ldots,R_G)}$$

其中 \(A_i\) 是第 \(i\) 个 response 的 advantage，\(R_i\) 是这个 response 的 reward，\(R_1,\ldots,R_G\) 是同一个 prompt 下采样出的整组 rewards。mean 表示组内平均 reward，std 表示组内 reward 的标准差。

直觉上，它问的是：同一个问题下，这个回答相对同组其他回答更好还是更差。这样可以减少对绝对 reward 尺度的依赖，更适合大规模 rollout 训练。

## Adaptive entropy control：防止策略太快塌缩

> RL climb 要持续几千步，关键是防止策略过早变窄或训练数值爆掉。

报告对 GRPO 做了两个关键稳定性改动：

1. **Adaptive entropy control**：动态调整上界 clipping，让 policy entropy 维持在目标附近。
2. **Outer ratio clip**：限制未裁剪分支，避免 gradient norm explosion。

![](assets/mai_thinking1_fig13_entropy_control.png)

Fig.13 展示了 adaptive entropy control 的效果：当观察到的 entropy 高于目标时，放松系数 \(k\) 会降低；当 entropy 低于目标时，\(k\) 会升高。它的作用是让策略既不要太随机，也不要过早 collapse。

## Self-distillation：数值崩溃后的重置机制

STEM climb 中，模型在长 RL 过程中会出现性能突然下跌。报告用 self-distillation 作为恢复机制：从当前或多个 checkpoint 采样正确 reasoning traces，过滤坏样本，再用 SFT 把这些 traces 蒸馏回模型。它不是第三方蒸馏，而是模型自己在爬坡过程中的 trace consolidation。

这件事的意义在于：RL 不是单调稳定的过程，持续爬坡需要“发现崩溃 -> 采样好轨迹 -> 蒸馏恢复 -> 继续 RL”的工程闭环。

# Agentic climb：工具调用和多步环境

> agentic 能力不是靠单轮问答训练出来的，而是靠模型在环境中观察、调用工具、修正计划的多步闭环。

Agentic climb 主要训练两类能力：

- SWE：在真实 repo / sandbox 环境中修改代码、运行命令、检查状态；
- general tool use：调用结构化工具完成多步任务。

![](assets/mai_thinking1_fig18_agentic_loop.png)

Fig.18 展示的是 agentic loop：policy model 生成一步响应或 tool call，tool dispatcher 执行工具，环境返回 observation，agent orchestration 再把上下文传回模型。训练信号包括可验证 reward（例如测试是否通过）和 AI-feedback reward（例如任务理解、helpfulness、trajectory quality）。

这里最重要的不是工具 schema，而是多步 credit assignment：模型需要学会在多轮中计划、执行、观察、修正，而不是只生成一次答案。

# Helpfulness & Safety climb：把“拒绝”和“帮助”放进同一条优化线

> 安全模型不能只学会拒绝，也要在安全边界内保持有用。

Helpfulness & Safety climb 处理的是难以完全用可验证 reward 定义的问题：偏好、风格、安全、诚实、过拒、敏感内容下的合规帮助。报告使用多种 reward：

- human preference reward model；
- rubric-guided AI judge；
- verifiable rewards；
- safety benchmarks；
- red teaming feedback。

它把 unsafe compliance 和 unnecessary refusal 都看成缺陷：前者是该拒不拒，后者是该帮不帮。这个 framing 很重要，因为安全和 helpfulness 不是两个互斥目标，而是同一条 policy 需要共同优化的 trade-off。

# Consolidation：三个 specialist 合并成一个模型

> 多个 specialist 可以分别爬坡，但最终产品必须把能力合并到一个模型里。

三个 specialist 的 reward 和数据分布不同，直接混训可能互相干扰。因此报告先让它们分别爬坡，再通过 trace distillation SFT 合并：

1. 从 STEM / agentic / helpfulness-safety teacher 中采样 traces；
2. 对不同 teacher 使用不同过滤和 rejection sampling；
3. 用 SFT 得到 consolidated model；
4. 再进行 final RL climb 修正安全、过拒和 style。

这个流程的好处是并行爬坡，风险是 consolidation 可能抹平 specialist 的峰值能力。因此 final climb 的作用是把合并后的模型重新推向产品形态。

# 评测结果：强在同尺寸模型，但不是全场领先

> MAI-Thinking-1 的定位是同尺寸强模型：35B active / 1T total MoE，在 STEM 和 coding 上进入 frontier 区间。

![](assets/mai_thinking1_table11_eval.png)

Table 11 展示了 MAI-Thinking-1 在 STEM 和 agentic coding benchmark 上的结果：

- AIME 2025：97.0；
- AIME 2026：94.5；
- LiveCodeBench v6：87.7；
- SWE-Bench Verified：73.5；
- SWE-Bench Pro：52.8。

报告也明确说它不是所有 benchmark 上都领先，而是整体进入 frontier range。值得注意的是，Terminal-Bench 表现并非来自专门 terminal-interaction 训练，而是从更广泛的 agentic training 泛化出来。

![](assets/mai_thinking1_fig10_base_eval.png)

Fig.10 是 base pre-training 阶段的 held-out BPB 评测，说明 MAI-Base-1 在多个内部任务上具备较强基础能力。它支持一个关键观点：后训练 climb 之前，base model 必须先有足够广的预测能力和知识底座。

# 基础设施与部署：cluster 也是 hill-climbing machine 的一部分

> 当模型研发变成持续爬坡，cluster 不只是算力，而是实验系统的一部分。

报告把 cluster environment 也写进技术报告，说明他们认为基础设施不是背景条件，而是模型研发的主动变量。训练时目标是最大化 useful FLOPs per wall-clock day，同时保持数值正确、deterministic recovery、高 MFU 和 goodput；推理时目标是最大化 useful tokens per second / watt，同时保持质量、长上下文正确性和延迟稳定。

这类系统指标很重要，因为如果基础设施不稳定，模型改动的收益就会被 noise 掩盖。hill-climbing machine 要求每一次模型、数据、reward、eval 改动都能被可靠测量，cluster 就必须支持稳定实验和快速恢复。

# 优点、不足与隐含假设

## 优点

1. **系统观强**：报告把模型、数据、RL、eval、safety、infra 放在同一个优化循环里，而不是只展示最终模型。
2. **透明度较高**：公开了架构、数据原则、RL objective、agentic loop、评测和基础设施。
3. **强调从零学习**：不依赖第三方 distillation，有利于 steerability、robustness 和能力来源可控。
4. **RL climb 经验具体**：adaptive entropy control、outer ratio clip、self-distillation 都是实际爬坡中遇到问题后的工程解法。

## 不足

1. **关键数据细节仍不可复现**：数据清洗、内部 held-out eval、reward 设计和 judge 体系无法完全外部验证。
2. **评测仍依赖内部体系**：大量决策由内部 eval suite 驱动，外部很难判断这些 eval 与真实用户价值的对应关系。
3. **distillation 与 consolidation 有损失风险**：specialist 合并成单一模型时，可能损失各自峰值能力。
4. **基础设施门槛极高**：YOLO、GB200 cluster、内部环境和 evaluator 都不是普通团队能复现的条件。

## 隐含假设

1. **clean enterprise-grade data 足以支撑从零训练**：不使用第三方蒸馏，需要数据质量和规模足够高。
2. **内部 eval 能代表真实爬坡方向**：如果 eval 有偏，hill-climbing machine 会朝错误山坡爬。
3. **多个 specialist 可以有效合并**：SFT consolidation 和 final RL 能否长期保留 specialist 能力，是关键假设。
4. **基础设施改进能持续转化为模型进步**：MFU / goodput 的提升最终仍要转化为 eval 和用户体验提升。

# 对后续研究 / 工程实践的启发

> 这篇报告最值得学的是“把模型研发变成可持续爬坡系统”，而不是复制某个单点 recipe。

研究启发：

1. **训练报告应写系统闭环**：不仅报告模型结构，也要报告数据、eval、RL、infra 如何共同驱动迭代。
2. **Ablation 要看 scaling behavior**：小模型有效不等于大模型有效，要用 ladder 看曲线。
3. **RL climb 需要恢复机制**：长 RL 训练不可避免会崩，self-distillation 这类 reset 机制很重要。
4. **Agentic RL 需要环境工程**：工具调用能力来自可执行环境、reward 和 orchestration，而不是 prompt trick。

工程启发：

1. **先建 eval ladder，再做大训练**：没有稳定 eval，爬坡方向不可信。
2. **基础设施是模型能力的一部分**：goodput、determinism、checkpoint、observability 会影响能不能长期迭代。
3. **安全和 helpfulness 要共同优化**：只优化 refusal 或只优化 compliance 都会偏。
4. **最终产品需要 consolidation**：多条 specialist climb 能并行探索，但最终要解决能力合并和风格统一。

# 总结

> MAI-Thinking-1 的技术报告真正讲的是：强模型是 hill-climbing machine 的产物，而 hill-climbing machine 是数据、架构、RL、评测、安全和基础设施共同组成的持续优化系统。

MAI-Thinking-1 本身是一个 35B active / 1T total sparse MoE reasoning model，但更重要的是它背后的研发范式：从零训练、干净数据、scaling ladder、可持续 RL climb、specialist teacher、trace distillation、final RL、基础设施闭环。它说明 frontier 模型研发越来越像一个大型实验系统工程，而不是单一模型 recipe。

## 索引信息

> 类别：论文笔记 / 大模型训练 / 后训练系统  
> 索引标签：#MAIThinking1 #HillClimbingMachine #大模型训练 #强化学习 #MoE #AgenticRL #SWE #Safety #Infrastructure
