> OPSD 让同一个模型同时扮演 student 和 teacher：student 只看题目 $x$ 采样 on-policy 轨迹，teacher 额外看到参考解答 $y^\star$ 后通过单次 prefill 隐式合理化，并在 student 轨迹上做逐 token 的全词表分布对齐。相比 GRPO，它用单条 1024-token rollout 即可获得密集 token 监督，在 100 步内显著提升 token 效率；但风格 token 的重尾 KL 必须用 pointwise clipping 压住，且训练超过 100 步容易 collapse。

# 论文概览

论文：**Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models**  
作者：Siyan Zhao、Zhihui Xie、Mengchen Liu、Jing Huang、Guan Pang、Feiyu Chen、Aditya Grover  
机构：UCLA、HKU、Meta Superintelligence Labs  
接收：ICML 2026（PMLR 306，pp. 162433–162448）

- [arXiv](https://arxiv.org/abs/2601.18734) · [PDF](https://arxiv.org/pdf/2601.18734) · [HTML](https://arxiv.org/html/2601.18734)
- [PMLR / ICML 2026](https://proceedings.mlr.press/v306/zhao26be.html)
- [GitHub](https://github.com/siyan-zhao/OPSD)
- Project Page / OpenReview：未找到独立公开链接

> **一句话核心贡献**：利用「看懂标准答案比独立做对题更容易」的不对称性，把可验证推理数据集中的参考解答 $y^\star$ 变成同一模型的 privileged context，在不引入外部更大 teacher 或 PRM 的前提下，实现了 on-policy、逐 token 的稠密自蒸馏。

适合正在比较 SFT、RLVR（GRPO）和 On-Policy Distillation（OPD）的读者。分布视角下对 OPSD 风格 token KL 偏置的讨论见 [[training-sft_rl]]；多外部教师的 on-policy 蒸馏见 [[training-mopd]]；质疑 OPD / OPSD 到底蒸馏了什么的后续对照见 [[rl-opsa]]。

# 投稿与资源信息

| 项目 | 信息 |
| --- | --- |
| arXiv 首次提交 | 2026-01-26（v1） |
| arXiv 最新版本 | 2026-11-20（v4，含 TRL template/ZeRO-2 修复与 pointwise KL clipping 更新） |
| 会议接收 | ICML 2026 Accepted（Proceedings of the 43rd ICML，PMLR 306，2026-07） |
| 代码仓库 | [siyan-zhao/OPSD](https://github.com/siyan-zhao/OPSD)（基于 TRL GOLD Trainer） |
| Project Page / OpenReview | 未找到公开链接 |

# 背景与动机：为什么需要 On-Policy Self-Distillation？

在数学推理等可验证任务的后训练中，给定包含「题目 + 参考推理与答案」的数据集 $\mathcal{S} = \{(x_i, y_i^\star)\}_{i=1}^N$，常见做法落在三条范式里，但每条都有明显断点：

| 范式 | 数据分布 | 监督粒度 | 采样开销 | 外部 Teacher | 核心瓶颈 |
| --- | --- | --- | --- | --- | --- |
| SFT / Off-Policy Distillation | Off-policy | 稠密（逐 token） | 低 | 无需（SFT）或需要 | exposure bias；在简洁答案上 SFT 反而缩短测试时推理链、导致掉点 |
| GRPO / RLVR | On-policy | 稀疏（仅序列级 0/1） | 高（多条长 rollout） | 无需 | credit assignment 粗；组内全对或全错时 reward std 为 0，梯度消失 |
| On-Policy Distillation（OPD） | On-policy | 稠密（逐 token） | 低 | **需要更大外部模型** | 依赖白盒外部强教师，且未直接利用数据集里的参考解 $y^\star$ |
| **OPSD（本文）** | **On-policy** | **稠密（逐 token）** | **低（1 条短 rollout）** | **无需** | 依赖 $y^\star$ 存在，且需要模型具备看懂参考解的基础能力 |

（对应论文 Table 1 整理）

## 两条前置数学主线

1. **自回归知识蒸馏（从 Off-Policy 到 On-Policy）**：传统监督蒸馏在固定参考序列 $(x, y) \sim \mathcal{S}$ 上最小化逐 token 散度：

$$
\mathcal{L}_{\text{Supervised Distillation}}(\theta)
=
\mathbb{E}_{(x,y)\sim\mathcal{S}}
\left[D\bigl(p_T \Vert p_S\bigr)(y \mid x)\right].
\tag{2}
$$

学生只在参考前缀 $y_{1:n-1}$ 上学，推理时一旦偏离参考轨迹就会出现 exposure bias 和误差累积。On-policy distillation（如 GKD）改为在学生自己采样的序列 $\hat{y} \sim p_S(\cdot \mid x)$ 上对齐教师分布：

$$
\mathcal{L}_{\text{On-Policy Distillation}}(\theta)
=
\mathbb{E}_{x\sim\mathcal{S}}
\left[\mathbb{E}_{\hat{y}\sim p_S(\cdot\mid x)}
\left[D\bigl(p_T \Vert p_S\bigr)(\hat{y} \mid x)\right]\right].
\tag{3}
$$

2. **GRPO 与稀疏结果奖励**：GRPO 对每个问题采样一组 $G$ 条回答 $\{o_1, \dots, o_G\}$，按二元正确性 $r_i \in \{0, 1\}$ 计算组内标准化 advantage：

$$
A_i
=
\frac{r_i - \operatorname{mean}(\{r_j\}_{j=1}^G)}{\operatorname{std}(\{r_j\}_{j=1}^G)},
\tag{4}
$$

并用 PPO 风格的 clipped surrogate 加 KL 正则更新（Eq. 5）。这导致整条回答里所有 token 共享同一个标量 $A_i$；更致命的是，当一组 rollout 全对或全错时（silent group，详见 [[rl-grpo_group_std_identity]]），$\operatorname{std}=0$，大量长采样算力被白白浪费。

# 核心问题与前置接口概念

> **问题本质**：如何在不训练 PRM、不部署外部大 teacher 的前提下，直接把推理数据集里的标准解答 $y^\star$ 转化成学生 on-policy 轨迹上的逐 token 稠密监督？  
> **技术难点**：（1）直接用 $y^\star$ 做 SFT 是 off-policy 的；（2）同一模型自我蒸馏时，更新中的 teacher 容易漂移失稳；（3）学生与教师在「语言风格连接词」上的散度远大于「数学内容词」，会淹没真正有效的梯度。  
> **解法方向**：用上下文不对称构造 privileged teacher，通过单次 prefill 隐式合理化，并用固定初始 teacher + forward KL + pointwise 词表级截断稳住训练。

在进入细节前，先钉死后文反复出现的四个接口概念：

| 接口概念 | 是什么 | 为什么需要 | 和谁配套 |
| --- | --- | --- | --- |
| Privileged Teacher $p_T(\cdot \mid x, y^\star)$ | 同一模型在 prompt 中注入题目 $x$ 与参考解 $y^\star$ 后诱导出的条件分布 | 把「生成题解」降维成更容易的「对照参考解打分 / 合理化」 | 实际训练中固定为初始 step-0 策略（通过 LoRA 开关实现） |
| Implicit Rationalization | teacher 不实际自回归生成新解法，而是在看到 $y^\star$ 后对学生轨迹 $\hat{y}$ 做一次 prefill 前向 | 避免生成 teacher 轨迹的高开销，同时在学生访问到的每个前缀上给出软分布监督 | 依赖 Teacher Prompt 引导「理解参考解后用自己的方法解答」 |
| Pointwise Divergence Clipping | 在词表维度逐项截断 $\min(\ell_{n,v}^{(f)}, \tau)$ 后再求和，而非截断求和后的 token loss | 风格词（如 `wait`、`okay`）的 KL 是数学词的 6–15 倍，会主导更新并导致 collapse | 配套全词表 forward KL 与 TM-off / TM-on 风格配对 |
| TM-off / TM-on 配对 | Qwen3 的 Thinking Mode 开关：student 关（TM-off），teacher 开（TM-on） | 四种组合中该配对在 math token 上提供最强 KL 信号且下游效果最好 | 依赖 Qwen3 chat template 的 thinking 开关控制 |

# 方法总览：OPSD 完整链路

![](assets/opsd_fig1_overview.png)

**Fig.1｜OPSD 整体框架。** 给定样本 $(x, y^\star) \sim \mathcal{S}$，同一个 LLM $p_\theta$ 通过不同 prompt 实例化为 student $p_S(\cdot \mid x)$ 与 teacher $p_T(\cdot \mid x, y^\star)$。训练只从 student 采一条 on-policy 轨迹 $\hat{y}$，再由两者在同一前缀 $\hat{y}_{1:n-1}$ 上各自前向得到下一 token 分布，最小化逐 token 散度 $D(p_T \Vert p_S)$，且梯度只回传给 student 的 logits。

从输入到参数更新的可复现步骤（对应 Algorithm 1）：

1. **构造双上下文**：从数据集采 minibatch $\mathcal{B} \subset \mathcal{S}$，每条样本 $(x, y^\star)$ 分别拼装 Student Prompt（仅含 $x$）和 Teacher Prompt（含 $x$、参考解 $y^\star$ 及「理解后用自己的方法解答」指令）。
2. **学生 on-policy 采样**：仅用当前 student 策略生成 1 条轨迹 $\hat{y} = (\hat{y}_1, \dots, \hat{y}_{\lvert \hat{y} \rvert}) \sim p_S(\cdot \mid x)$，主实验中截断长度仅 1024 tokens。
3. **双路前向估值**：把同一条 $\hat{y}$ 分别拼接到 Student Prompt 和 Teacher Prompt 之后，各做一次 teacher-forcing prefill，在每个位置 $n \in \{1, \dots, \lvert \hat{y} \rvert\}$ 得到全词表分布 $p_S(\cdot \mid x, \hat{y}_{1:n-1})$ 与 $p_T(\cdot \mid x, y^\star, \hat{y}_{1:n-1})$。
4. **逐项截断计算散度**：在每个位置 $n$ 和词表项 $v \in \mathcal{V}$ 上计算 $f$-divergence 贡献 $\ell_{n,v}^{(f)}$，逐项上界截断至 $\tau$ 后对词表求和，再沿序列取平均。
5. **仅更新学生参数**：teacher 侧 stop-gradient（主实验中直接固定为 step-0 初始权重，仅更新 student 的 LoRA adapter）。
6. **推理阶段**：完全丢弃 Teacher Prompt 和 $y^\star$，直接以 student 模型按常规方式（如开启 thinking mode）推理，零额外推理开销。

# 核心方法精读

## 1. 上下文不对称与隐式合理化（Self-Teacher）

OPSD 的基本假设是：**对已有一定推理能力的 LLM，看懂并合理化参考解（rationalization）比凭空解出答案（generation）更容易**。因此不需要更大的外部教师，只需改变同一个模型的条件上下文：

$$
p_S(\cdot \mid x) \triangleq p_\theta(\cdot \mid x),
\qquad
p_T(\cdot \mid x, y^\star) \triangleq p_\theta(\cdot \mid x, y^\star).
$$

![](assets/opsd_fig2_prompts.png)

**Fig.2｜Student Prompt 与 Teacher Prompt 构造示例。** 两者共享底座参数，区别仅在于 teacher 在 `Answer:` 前额外看到了 reference solution 与一句过渡提示（*After understanding the reference solution, please try to solve this problem using your own approach below*）。这句过渡提示的作用是让 teacher 在评估学生前缀 $\hat{y}_{1:n-1}$ 时处于「自然作答」分布，而不是把学生文本误判成对参考解的复述或评论。

关键工程分叉——**为什么主实验要固定 teacher 为初始策略，而不是同步更新的 $p_\theta$？**

- 概念公式里写成共享 $\theta$，但实现中（§4.1 与官方代码 `--fixed_teacher`）将 teacher 固定为 step-0 的初始模型，仅用 LoRA 更新 student。
- 原因是同步移动的 teacher 会引入 non-stationary target，导致训练振荡甚至 collapse；固定初始 teacher 既节省双倍全量模型显存（关闭 LoRA adapter 即可得到 teacher），又起到了隐式 KL 正则的作用，防止 student 过度偏离初始分布。

## 2. 全词表散度目标 vs. 采样 Token 策略梯度

在学生轨迹 $\hat{y}$ 的每个位置 $n$，两者都在词表 $\mathcal{V}$ 上给出完整下一 token 分布。OPSD 的核心目标是最小化轨迹平均的逐 token 散度：

$$
D\bigl(p_T \Vert p_S\bigr)(\hat{y} \mid x)
\triangleq
\frac{1}{\lvert \hat{y} \rvert}
\sum_{n=1}^{\lvert \hat{y} \rvert}
D\!\Bigl(p_T\bigl(\cdot \mid x, y^\star, \hat{y}_{1:n-1}\bigr)
\;\Big\Vert\;
p_S\bigl(\cdot \mid x, \hat{y}_{1:n-1}\bigr)\Bigr),
\tag{6}
$$

$$
\mathcal{L}(\theta)
=
\mathbb{E}_{(x, y^\star)\sim\mathcal{S}}
\left[
\mathbb{E}_{\hat{y}\sim p_S(\cdot \mid x)}
\left[D\bigl(p_T \Vert p_S\bigr)(\hat{y} \mid x)\right]
\right].
\tag{8}
$$

（注：Introduction 中 Eq. 1 写成未除以 $\lvert \hat{y} \rvert$ 的求和形式；Algorithm 1 与 Eq. 6 明确按序列长度 $\lvert \hat{y} \rvert$ 取平均。）

散度 $D$ 可取广义 Jensen-Shannon 散度 $\operatorname{JSD}_\beta$，其中混合分布 $m = \beta p_T + (1-\beta) p_S$：

$$
\operatorname{JSD}_\beta(p_T \Vert p_S)
=
\beta D_{\mathrm{KL}}(p_T \Vert m) + (1 - \beta) D_{\mathrm{KL}}(p_S \Vert m).
\tag{7}
$$

注意代码实现中 $\beta = 0$ 对应 **Forward KL** $D_{\mathrm{KL}}(p_T \Vert p_S)$，$\beta = 1$ 对应 **Reverse KL** $D_{\mathrm{KL}}(p_S \Vert p_T)$，$\beta = 0.5$ 对应对称 JSD。

论文同时给出另一种更省显存的替代目标——**采样 Token 策略梯度蒸馏**（沿用 Thinking Machines OPD 风格），只在学生实际采到的 token $\hat{y}_n$ 上取对数概率差作为 advantage（stop-gradient）：

$$
A_n(x, \hat{y})
=
\log p_T\bigl(\hat{y}_n \mid x, y^\star, \hat{y}_{1:n-1}\bigr)
-
\log p_S\bigl(\hat{y}_n \mid x, \hat{y}_{1:n-1}\bigr),
$$

$$
\mathcal{L}_{\mathrm{PG}}(\theta)
=
-\mathbb{E}_{(x, y^\star)\sim\mathcal{S}}
\left[
\mathbb{E}_{\hat{y}\sim p_S(\cdot \mid x)}
\left[
\frac{1}{\lvert \hat{y} \rvert}
\sum_{n=1}^{\lvert \hat{y} \rvert}
A_n(x, \hat{y})\log p_S\bigl(\hat{y}_n \mid x, \hat{y}_{1:n-1}\bigr)
\right]
\right].
\tag{9}
$$

| 目标变体 | 计算对象 | 显存开销 | 信号特性 | 消融结果（Table 4，Qwen3-4B，pass@8） |
| --- | --- | --- | --- | --- |
| **全词表 Logit 蒸馏（Eq. 6–8）** | 每位置整个词表 $\mathcal{V}$ 的完整 softmax 分布 | 高（需保存 $[B, L, \lvert \mathcal{V} \rvert]$ logits） | 暴露 teacher 对所有候选 token 的概率质量，支持正向 KL | AIME25 **84.1** / HMMT25 **60.0** |
| 采样 Token 策略梯度（Eq. 9） | 仅学生采样到的单个 token $\hat{y}_n$ | 低 | 等价于逐 token 稠密奖励的 reverse-KL shaping，方差更大 | AIME25 82.1 / HMMT25 57.3 |

Appendix D 进一步把 Eq. 9 和 STaR 做了对照：STaR 的梯度为 $\mathbb{E}[\mathbf{1}(y = y^\star)\nabla_\theta \log p_\theta(r, y \mid x)]$（Eq. 10–11），只有整条轨迹答对才产生相同权重的序列级梯度，全错则梯度归零；而 OPSD 的 $r_n = \log p_T - \log p_S$ 在每个 token 位置、无论最终是否答对都给出方向性反馈。

## 3. 风格 Token 偏置与 Pointwise Divergence Clipping

这是 OPSD 从「想法合理」走向「训练稳定」最关键的工程发现。

如果直接对学生轨迹算全词表 Forward KL，会发现 KL 分布极度重尾：**推理连接词和语气词（Style tokens，如 `wait`、`okay`、`maybe`、`think`、`however`）的逐 token KL 比数学关键词（Math tokens，如 `equation`、`factor`、`prime`、`integral`）高出 6–15 倍**。这与 [[training-sft_rl]] 里指出的问题完全吻合：高 KL 往往反映「teacher 看了答案后语气/行文节奏变了」，而不是核心数学推导变了。如果不加限制，梯度会被风格差异吞没，几十步内模型就 collapse。

论文因此提出 **Per-Token Pointwise Divergence Clipping**（p. 5，无编号公式）。对任意 $f$-divergence $D_f(p_T \Vert p_S)$，先定义位置 $n$、词表项 $v$ 上的单点贡献：

$$
\ell_{n,v}^{(f)}
=
p_T(v \mid \cdot)\,
f\!\left(\frac{p_S(v \mid \cdot)}{p_T(v \mid \cdot)}\right),
$$

再在**词表求和之前**逐项截断到上界 $\tau$：

$$
D_{\mathrm{clip}}^{(f)}(p_T \Vert p_S)
=
\frac{1}{\lvert \hat{y} \rvert}
\sum_{n=1}^{\lvert \hat{y} \rvert}
\sum_{v \in \mathcal{V}}
\min\!\left(\ell_{n,v}^{(f)},\, \tau\right).
$$

工程实现上需要特别注意两件事：

1. **截断发生在词表项 $v$ 级别，而不是 token 级别**：只把个别造成极端正向 KL 尖峰的词表项削平，保留其余词表项的正常分布梯度。
2. **loss 数值可能为负**：以 Forward KL 为例，$\ell_{n,v} = p_T(v)\log\frac{p_T(v)}{p_S(v)}$ 在 $p_S(v) \gt p_T(v)$ 时为负、在 $p_S(v) \lt p_T(v)$ 时为正；只给正项加了上界 $\tau$ 后，跨词表求和结果在数值上可以小于 0（代码 README 也专门提醒了这一点，并非 bug）。

## 4. 方法设计小结

| 设计选择 | 解决的问题 | 技术机制 | 实验证据 | 潜在局限 |
| --- | --- | --- | --- | --- |
| 同模型 Privileged Teacher | 外部大 teacher 成本高且未利用 $y^\star$ | Teacher Prompt 拼入参考解 $y^\star$，单次 prefill 隐式合理化 | Table 2：全尺寸优于 Base 和 SFT，匹配或超过 GRPO | 需要数据集含高质量参考解，且模型须能看懂 $y^\star$ |
| 固定 Step-0 Teacher（LoRA） | teacher 随 student 同步更新导致目标漂移 | 关闭 LoRA 得到固定初始 teacher，只更新 LoRA student | §4.1 经验发现；隐式正则稳住 100 步训练 | 上限受限于初始模型的合理化能力，无法随能力增长自我跃迁 |
| Forward KL（$\beta=0$） | Reverse KL / JSD 在本设定下增益弱或掉点 | 全词表 $D_{\mathrm{KL}}(p_T \Vert p_S)$ | Table 3（1.7B AIME25）：Step 50 达 43.9，显著高于 Reverse KL（37.5）和 JSD（36.9） | 需存储全词表 logits，峰值显存高于采样 token PG |
| TM-off Student / TM-on Teacher | 不同模式配对下数学信号强弱不一 | 关学生 thinking、开教师 thinking | Table 6：全尺寸在 math token 上 KL 最大（0.14 / 0.10 / 0.06） | 强依赖 Qwen3 的双模式模板，迁移到无显式 thinking 模式模型需重设 |
| Pointwise KL Clipping | 风格连接词 KL 为数学词 6–15 倍，主导梯度致崩溃 | 词表求和前逐项 $\min(\ell_{n,v}^{(f)}, \tau)$ | Fig.4（1.7B AIME24）：无 clipping 掉到 ~49%，加 clipping 涨到 57.2% | 阈值 $\tau$ 较敏感（如 README 中 8B 用 `1e-7`、4B/1.7B 用 `1e-6`），论文未系统调优 |

# 实验设置：先看清对比口径

| 项目 | OPSD | GRPO | SFT |
| --- | --- | --- | --- |
| 底座模型 | Qwen3-1.7B / 4B / 8B（Instruct） | 同左 | 同左 |
| 训练数据 | OpenThoughts 数学子集（至多 30K 题解对） | 同左 | 同左 |
| 参数微调方式 | LoRA（$r=64, \alpha=128$，全 attention + MLP 投影层） | 同左 | 同左 |
| 学习率 / Batch Size | $5 \times 10^{-6}$ / 32 | $5 \times 10^{-6}$ / 32 | $5 \times 10^{-6}$ / 32 |
| 每题采样数 × 最大生成长度 | **1 × 1,024** | **8 × 16,000** | 0（max seq 16,000） |
| 采样温度 / KL 系数 | 1.1 / 无显式 KL（靠固定 teacher） | 1.2 / $\beta = 0.0$ | — |
| 训练步数 | **100 steps**（仅消耗 3,200 样本） | **500 steps** | 100 steps（同 OPSD 样本数） |
| 评测设置（Table 9） | Thinking Mode 开启，max new tokens 38,912，temp 1.0，top-p 0.95，**Avg@12** | 同左 | 同左 |

> **如何读后面的结果表**：
> 1. **主指标是 Avg@12**（AIME24、AIME25、HMMT25 三个竞赛题集，每题各 30 题左右，越高越好）；**Table 4 换成了 pass@8**，不能和 Table 2 的数值直接横向比。
> 2. **盯紧 `step 100` 和 `peak` 两行**：Table 2 的 `OPSD (peak)` 是**每个 benchmark 各自在 step 25/50/75/100 里取最高点**再求平均（可由 Appendix Table 5 验证），而 GRPO 也取了 500 步内的 peak。比较时要把「固定步数 checkpoint」和「逐榜挑峰」分开看。
> 3. **单次训练 seed**：官方 README 坦承主结果基于单 seed run，AIME / HMMT 题目数较少，1–2 个点的波动需谨慎对待。

# 主要实验结果

## 结果 1：总体性能——全面优于 SFT，小模型大胜 GRPO，中大模型需区分 step 100 与 peak

（对应论文 Table 2，指标为 Thinking-mode **Avg@12 (%)**）

| 模型 | 方法 | AIME24 | AIME25 | HMMT25 | Average | 相对 Base |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** | Base (Instruct) | 75.8 | 65.6 | 43.9 | 61.8 | — |
| | + SFT | 72.3 | 64.2 | 42.9 | 59.8 | -2.0 |
| | + GRPO (peak) | 76.4 | 68.9 | **46.7** | 64.0 | +2.2 |
| | + OPSD (step 100) | **77.8** | 69.2 | 43.3 | 63.4 | +1.6 |
| | + OPSD (peak) | **77.8** | **70.8** | 45.8 | **64.8** | **+3.0** |
| **Qwen3-4B** | Base (Instruct) | 74.9 | 66.4 | 42.2 | 61.2 | — |
| | + SFT | 70.2 | 62.3 | 43.4 | 58.6 | -2.6 |
| | + GRPO (peak) | 75.6 | 68.1 | 44.4 | 62.7 | +1.5 |
| | + OPSD (step 100) | 73.6 | 66.7 | 43.9 | 61.4 | +0.2 |
| | + OPSD (peak) | **76.4** | **68.3** | **46.1** | **63.6** | **+2.4** |
| **Qwen3-1.7B** | Base (Instruct) | 51.5 | 36.7 | 23.1 | 37.1 | — |
| | + SFT | 48.4 | 36.3 | 22.7 | 35.8 | -1.3 |
| | + GRPO (peak) | 51.1 | 38.3 | 23.7 | 37.7 | +0.6 |
| | + OPSD (step 100) | **57.2** | 41.1 | **29.2** | 42.5 | +5.4 |
| | + OPSD (peak) | **57.2** | **43.9** | **29.2** | **43.4** | **+6.3** |

结合 Appendix Table 5（每 25 步的 checkpoint 轨迹）可以看清两层事实：

| 模型 | Benchmark | Base | Step 25 | Step 50 | Step 75 | Step 100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | AIME24 / AIME25 / HMMT25 | 51.5 / 36.7 / 23.1 | 51.4 / 42.5 / 24.7 | 52.8 / **43.9** / 27.8 | 54.4 / 40.6 / 26.9 | **57.2** / 41.1 / **29.2** |
| Qwen3-4B | AIME24 / AIME25 / HMMT25 | 74.9 / 66.4 / 42.2 | **76.4** / 65.3 / 42.2 | 72.5 / **68.3** / 42.2 | 74.4 / 67.8 / **46.1** | 73.6 / 66.7 / 43.9 |
| Qwen3-8B | AIME24 / AIME25 / HMMT25 | 75.8 / 65.6 / 43.9 | 76.9 / 68.6 / 43.3 | 76.1 / 68.1 / 45.3 | 76.4 / **70.8** / **45.8** | **77.8** / 69.2 / 43.3 |

1. **小模型增益最稳健**：Qwen3-1.7B 上 OPSD 哪怕只看固定 step 100 也比 Base 涨 +5.4、比 GRPO peak 高 +4.8，说明较弱但已具备基本读题能力的模型最受益于逐 token 密集信号。
2. **4B / 8B 上存在明显步数震荡与早衰**：Qwen3-4B 的 AIME24 在 step 25 见顶（76.4），到 step 100 反而跌至 73.6（低于 Base 74.9）；8B 的 HMMT25 在 step 75 见顶（45.8），step 100 回落至 43.3。论文也明确指出：**训练超过 100 步会导致性能崩溃（performance collapse）**，且未对 4B / 8B 单独调优 clipping 阈值 $\tau$。
3. **SFT 全线掉点**：在三个尺寸上 SFT 都低于 Base（-1.3 到 -2.6 点），作者归因于 OpenThoughts 的参考解偏简洁，off-policy 模仿压缩了模型测试时的推理链长度；OPSD 借助 on-policy 采样保留了学生自己的展开风格，把同一份数据变成了有效正信号。

## 结果 2：Token 效率——OPSD 为什么比 GRPO 省一个数量级？

![](assets/opsd_fig3_token_efficiency.png)

**Fig.3｜Qwen3-1.7B 上 OPSD 与 GRPO 的训练效率对比。**

- **实验问题**：验证在相同 effective batch size（32）下，OPSD 相对 GRPO 能否用远少于后者的生成 token 取得更高精度，并揭示 GRPO 停滞的直接原因。
- **横轴**：前三幅和最右幅为梯度更新步数（0–100）；第四幅（Average）为累计生成 token 数（单位 $\times 10^6$，范围 0–25M+）。
- **纵轴**：前四幅为 Avg@12 Accuracy（%，越高越好）；最右幅为 GRPO 中 **zero-reward-std batch 占比**（0.0–1.0）。
- **图例与对照**：蓝线方形为 OPSD（每题 1 rollout × 1024 tokens），红虚线圆点为 GRPO（每题 8 rollouts × 16k tokens）；最右灰线记录 GRPO 组内奖励标准差为 0 的比例。
- **可量化结论**：前 100 步内，OPSD 仅消耗约 **3M 左右生成 token**就把三榜均值从 37.1% 拉到 42.5%；GRPO 生成了超过 **25M token**（约 8× 以上开销，单步上限更是 $8\times 16\text{k} / 1024 = 128\times$），均值却在 37%–38% 徘徊。最右图给出了直接机制解释：GRPO 在该数据集上超过 **55%–95%** 的 batch 组内 reward std 为 0，不产生任何有效梯度。
- **结论边界**：这里的 GRPO 是标准未过滤实现（$\beta=0$，无 DAPO dynamic sampling 过滤 silent groups）；如果对 GRPO 加入难度筛选或动态重采样，双方差距可能会缩小。

# 消融分析：五个核心设计选择分别验证了什么？

## Q1：选哪种散度目标？（Forward KL vs. Reverse KL vs. JSD）

（对应论文 Table 3，Qwen3-1.7B，AIME25 Avg@12，均启用 pointwise clipping）

| 散度目标 | Base | Step 50 | Step 100 | 表现判断 |
| --- | ---: | ---: | ---: | --- |
| **Forward KL** $D_{\mathrm{KL}}(p_T \Vert p_S)$ | 36.7 | **43.9** | **41.1** | 增益最大，全程高于 Base |
| Reverse KL $D_{\mathrm{KL}}(p_S \Vert p_T)$ | 36.7 | 37.5 | 35.0 | 几乎无增益，后期低于 Base |
| JSD（$\beta = 0.5$） | 36.7 | 36.9 | 39.0 | 温和提升，但落后 Forward KL |

在全词表分布匹配下，mode-covering 的 Forward KL 显著优于 mode-seeking 的 Reverse KL。可能的直觉是：teacher 看了参考解后覆盖了通往正确答案的候选路径，Forward KL 强迫 student 把概率质量分给 teacher 认为合理的 token，而不是过度坍缩到 student 原本已偏好的少数模式。需要注意的是，该消融仅在 1.7B + AIME25 单榜上报告。

## Q2：Student / Teacher 的 Thinking Mode 该怎么配？风格 KL 偏置有多严重？

论文在 10 道题上把词表 token 按预定义关键词分为 `Style`（推理连接词如 `wait`、`okay`、`however`）、`Math`（数学术语如 `equation`、`prime`、`factor`）和 `Other`，统计四种模式配对下的平均逐 token Forward KL（对应 Appendix Table 6）：

| Student | Teacher | 1.7B Style / Math / Other | 4B Style / Math / Other | 8B Style / Math / Other | Style / Math 倍率（1.7B / 4B / 8B） |
| --- | --- | :---: | :---: | :---: | :---: |
| TM-off | TM-off | 0.68 / 0.12 / 0.11 | 0.61 / 0.06 / 0.10 | 0.56 / 0.05 / 0.11 | 5.7× / 10.2× / 11.2× |
| TM-on | TM-off | 0.51 / 0.10 / 0.17 | 0.41 / 0.05 / 0.18 | 0.33 / 0.05 / 0.15 | 5.1× / 8.2× / 6.6× |
| TM-on | TM-on | 0.51 / 0.09 / 0.08 | 0.50 / 0.04 / 0.09 | 0.42 / 0.04 / 0.08 | 5.7× / 12.5× / 10.5× |
| **TM-off** | **TM-on** | **0.85 / 0.14 / 0.25** | **0.92 / 0.10 / 0.29** | **0.79 / 0.06 / 0.25** | **6.1× / 9.2× / 13.2×** |

两个关键观察：

1. **为什么选 `TM-off student + TM-on teacher`**：它在全部三个模型尺寸上都给出最高的 `Math` token KL（0.14 / 0.10 / 0.06），同时下游评测表现最好。
2. **为什么必须做 clipping**：哪怕在最优配对里，`Style` token 的 KL 也高达 `Math` token 的 **6–13 倍**（模型越大倍率越高，8B 上达 13.2×）。如果不截断，每次更新几乎全在拟合连接词风格。
3. **证据边界**：该统计仅在 10 道题 + 人工关键词表上完成，且论文未给出四种配对的完整三榜下游分数表。

## Q3：Per-Token Pointwise KL Clipping 是否真的防止了崩溃？

![](assets/opsd_fig4_kl_clipping.png)

**Fig.4｜Qwen3-1.7B 在 AIME24 上有无 pointwise KL clipping 的对比。**

- **实验问题**：验证逐词表项截断 $\min(\ell_{n,v}^{(f)}, \tau)$ 能否解决风格 token 主导梯度导致的退化。
- **横轴 / 纵轴**：训练步数（0–100）vs. AIME24 Avg@12 Accuracy（%）。
- **可量化结论**：无 clipping（红虚线）仅在 step 25 小涨至 ~52.6%，随后持续下滑，step 100 跌到 **~49.2%**（低于 Base 51.5%）；加入 clipping（蓝实线）后曲线单调上升，step 100 达到 **57.2%**，相差约 8 个百分点。
- **结论边界**：论文只展示了一个模型单榜的二元开关对比，未给出 $\tau$ 的灵敏度曲线（而 README 中不同模型实际用了不同的 $\tau$，如 8B 用 `1e-7`、4B/1.7B 用 `1e-6`，说明超参并不鲁棒）。

## Q4：训练时把学生生成长度从 1024 拉长到 4096 有用吗？

![](assets/opsd_fig5_gen_length.png)

**Fig.5｜Qwen3-1.7B 上学生 rollout 截断长度 1024 vs. 4096 的对比。**

- **实验问题**：OPSD 在训练时只采 1024 tokens（远小于测试时 38k 长度）；拉长到 4096 是否能提供更多有效监督？
- **横轴 / 纵轴**：训练步数（0–100）vs. AIME25（左）与 AIME24（右）的 Avg@12 Accuracy（%）。
- **图例与对照**：蓝实线为 1024 tokens，红虚线为 4096 tokens，均采用全词表 logit 蒸馏。
- **可量化结论**：拉长到 4096 并没有稳定胜出——在 AIME24 上 4096 于 step 50 冲高到 ~58.6% 但随后回落至 ~55.6%（低于 1024 的 57.2%）；在 AIME25 上 1024 在 step 50 达到 43.9%，快于且高于 4096 的峰值（~42.8%）。
- **机制解释**：早期 token 往往对应解题路线分叉点，信息密度最高；随着前缀变长，后续 token 在长上下文条件下对 teacher 越来越可预测，散度变小、边际监督递减。因此 1024 已经能捕获大部分监督信号，同时把采样和显存成本压低 4 倍。

## Q5：全词表 Logit 蒸馏 vs. 采样 Token 策略梯度差多少？

（对应论文 Table 4，Qwen3-4B，训练 rollout 长度 2048，指标为 **pass@8 (%)**）

| 变体 | AIME25（pass@8） | HMMT25（pass@8） |
| --- | ---: | ---: |
| **OPSD w/ Full-vocabulary logit distillation**（Eq. 6–8） | **84.1** | **60.0** |
| OPSD w/ Sampled-token distillation（Eq. 9） | 82.1 | 57.3 |

全词表蒸馏在两榜上分别高出 +2.0 和 +2.7 个点。代价是必须在每个 token 位置保留完整词表维度 $\lvert \mathcal{V} \rvert$ 的 logits 与 softmax 梯度（Qwen3 词表 ~152K，1024–2048 长度下显存压力很大），这也是为什么主实验只能用 1024 长度 + LoRA。

# 优点、不足与隐含假设

## 优点

1. **极简地打通了「on-policy + 稠密监督 + 无外部教师」**：只需改 prompt，不需要额外大模型或 PRM。
2. **极高的 token 效率**：每题 1 条 1024-token rollout、100 步（3,200 样本）即可收敛，在 4×H100 上 1.7B 约 15 分钟跑完。
3. **诊断抓住了真实痛点**：定位到风格词 6–15× 的 KL 偏置，提出词表级 pointwise clipping 解决早期崩溃。
4. **对短截断长度意外友好**：训练只需 1024 长度，测试时却能泛化到 38k 长思考推理。

## 不足与风险

1. **强依赖参考解 $y^\star$**：RLVR 只要最终答案 verifier 就能训，而 OPSD 需要完整高质量参考推理（至少需要足够强的 privileged context），在只有稀疏环境回报或无标准解的任务上不可直接套用。
2. **训练寿命极短，极易过拟合崩溃**：论文明确承认超过 100 步会 collapse；4B / 8B 上不同 benchmark 的峰值出现在不同步数（25 / 50 / 75 / 100），实际部署时 checkpoint 选择困难。
3. **中大模型增益幅度有限且依赖逐榜取 peak**：在 4B 和 8B 上，固定 step-100 checkpoint 的三榜均分低于 GRPO peak（61.4 vs 62.7；63.4 vs 64.0），且未报告多 seed 方差。
4. **未验证 8B 以上规模与非数学领域**：全部实验限定在 Qwen3 1.7B/4B/8B + OpenThoughts 数学 + 3 个 30 题规模的数学竞赛集；全词表蒸馏的显存开销在大词表 / 长序列 / 全参微调下扩展性受限。
5. **超参敏感与未消融项**：pointwise clipping 阈值 $\tau$ 跨尺寸差异大且未系统调优；未把「固定 teacher」与「动态更新 / EMA teacher」放进定量消融表；未与带动态过滤的强 RLVR（如 DAPO / Dr. GRPO）做公平对比。
6. **深层机制争议**：后续工作 [[rl-opsa]] 发现 OPD / OPSD 在学生 off-policy 前缀上的 teacher logp 差带有大量噪声，真正起作用的可能很大一部分是压低学生自身的低概率 token；OPSD 并未通过「错误/无关 hint 对照」来排除纯粹自正则化或低概率压制效应。

## 隐含假设

- **理解门槛假设（Comprehension Threshold）**：如果题目超出底座模型本身的理解上限，即使把 $y^\star$ 喂给 teacher，模型也无法合理化，反而可能输出噪声分布（论文 Appendix A 明确承认）。
- **无泄漏合理化假设**：teacher 看到参考解后，其 next-token 分布应当引导推理逻辑，而不是直接剧透答案片段或把行文强行拉向参考解的表面风格。
- **短前缀充分假设**：前 1024 tokens 覆盖了决定解题成败的关键决策分叉，后半段监督可安全忽略。
- **固定教师够用假设**：整个训练过程中 step-0 初始模型作为 teacher 始终强于更新后的 student，不需要多轮迭代刷新 teacher。

# 对后续研究与工程实践的启发

## 研究启发

1. **OPSD + RLVR 混合 / 接力**：先用 50–100 步 OPSD 极低成本地热启动并把能力拉离 silent-group 区间，再切到带 verifier 的 RLVR（如 Dr. GRPO / DAPO）突破固定初始 teacher 的能力天花板。
2. **动态课程学习与理解门槛过滤**：只对「teacher 看到 $y^\star$ 后确实能显著降低困惑度 / 提高答案置信度」的样本做 OPSD，过滤掉超出模型理解上限的题。
3. **区分「真正学到推理」还是「风格/低概率压制」**：设计对照实验（例如把参考解替换为无关提示，或结合 [[rl-opsa]] 的熵加权负优势）拆解 OPSD 增益的真实来源。
4. **超越数学参考解的 Privileged Information**：同期工作 SDPO（环境反馈作为 privileged context）和 SDFT（持续学习）已经把 $y^\star$ 泛化到代码报错、执行轨迹和工具反馈。

## 工程实践启发

1. **复现最关键的三件事**：（1）必须固定 step-0 teacher（用 LoRA adapter 开关最省显存）；（2）必须用 Forward KL + **词表求和前**的 pointwise clipping；（3）核对 chat template 与 thinking mode 开关（官方曾因 TRL chat template 与 ZeRO-2 bug 导致 1.7B 掉点，修复后才复现出大涨）。
2. **显存与吞吐权衡**：全词表 logit 蒸馏在 152K 词表上极吃显存，工程上需结合 chunked cross-entropy / 局部 top-k 近似，或在长序列场景退回 sampled-token policy gradient（并为其补上 clipping）。
3. **重点监控指标**：除了验证集准确率，务必监控 `Style vs. Math` token KL 比例、被 $\tau$ 截断的词表项比例、学生生成长度变化以及每 25 步的早停验证曲线，防止超过 100 步后静默崩溃。

# 总结

OPSD 把「看答案改错」的直觉形式化为一个干净的 on-policy 自蒸馏目标：同一个模型靠是否看到参考解 $y^\star$ 分裂出 student 与 teacher，在学生自己的短 rollout 上做全词表 Forward KL 对齐，并用词表级 pointwise clipping 压制 6–15× 的风格 token 散度尖峰。它最有说服力的证据是在 Qwen3-1.7B 上以不到 GRPO 十分之一的生成 token、100 步内实现 +5.4/+6.3 个点提升，同时规避了 SFT 掉点和 GRPO 的 silent-group 梯度消失。其最大局限同样清晰：训练超过 100 步容易 collapse、在 4B/8B 上步数震荡且依赖固定初始 teacher 的理解上限。工程上它最适合作为**有参考解场景下的超快热启动或小模型精调手段**，再与 verifier 驱动的 RL 结合以突破自蒸馏天花板。

## 索引信息

> 类别：论文笔记 / 强化学习 / On-Policy Self-Distillation  
> 索引标签：#OPSD #On-Policy-Distillation #Self-Distillation #Forward-KL #LLM-Reasoning
