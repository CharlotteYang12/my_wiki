> **On-Policy Distillation（OPD）** 让学生模型自己采样 on-policy 轨迹，再由教师分布对学生走过的每个前缀给出逐 token 反馈；它同时具备 RL 的 on-policy 状态分布与蒸馏的逐 token 稠密监督，已成为大模型后训练中连接 SFT 与 RLVR 的核心范式。

# OPD 是什么

大模型后训练长期面临一个两难：SFT / 离线蒸馏信号稠密但 off-policy（容易 exposure bias、遗忘和死记硬背）；RLVR（如 GRPO）是 on-policy 的，但只有序列级 0/1 稀疏奖励（长采样贵、silent group 梯度消失）。

**OPD 的核心思路**是把「采样轨迹」和「提供监督」拆开：

1. **轨迹来自学生（on-policy）**：$\hat{y} \sim \pi_S(\cdot \mid x)$，训练分布与推理分布一致，学生直接从自己犯的错里学（类似模仿学习里的 DAgger）。
2. **监督来自教师（dense token-level）**：在学生已经生成的前缀 $\hat{y}_{1:t-1}$ 上，让教师 $\pi_T$ 给出下一 token 分布或对数概率，逐 token 纠正学生。

| 方法 | 数据分布 | 监督粒度 | 采样成本 | 依赖条件 | 典型风险 |
| --- | --- | --- | --- | --- | --- |
| SFT / Off-Policy KD | Off-policy | 稠密（逐 token） | 低 | 离线示范 / 教师数据 | exposure bias、灾难性遗忘 |
| RLVR（PPO / GRPO） | On-policy | 稀疏（序列级） | 高（多条长 rollout） | 可验证 reward | credit assignment 粗、silent group 浪费算力 |
| **OPD（外部教师）** | **On-policy** | **稠密（逐 token）** | **中低** | **白盒教师 logits（通常共享词表）** | 教师对学生前缀 off-policy 导致打分噪声 |
| **OPSD（自蒸馏）** | **On-policy** | **稠密（逐 token）** | **低（1 条短 rollout）** | **参考解 / 环境反馈等特权信息** | 风格 token 高 KL 偏置、受限底座理解上限 |

## 两条核心公式路线

OPD 在工程与论文中主要分为两种实现形态：

1. **GKD-style（全词表分布匹配）**：把学生采样 $\hat{y} \sim \operatorname{sg}[\pi_S(\cdot \mid x)]$ 当作固定前缀，在每个位置对整个词表 $\mathcal{V}$ 最小化散度 $D$（Forward KL / Reverse KL / JSD）：

$$
\mathcal{L}_{\mathrm{GKD}}(\theta)
=
\mathbb{E}_{x,\;\hat{y}\sim \operatorname{sg}[\pi_S(\cdot\mid x)]}
\left[
\frac{1}{\lvert \hat{y} \rvert}
\sum_{t=1}^{\lvert \hat{y} \rvert}
D\!\Bigl(\pi_T(\cdot \mid x, \hat{y}_{1:t-1}) \;\Big\Vert\; \pi_S(\cdot \mid x, \hat{y}_{1:t-1})\Bigr)
\right].
$$

特点：方差低、信号完整（看过全词表候选），但大词表下保存 $[B, L, \lvert \mathcal{V} \rvert]$ logits 显存开销高。代表：GKD、OPSD。

2. **PG-style（采样 Token 策略梯度）**：只取学生实际采样到的 token $\hat{y}_t$，用教师与学生的 logp 差构造逐 token advantage，直接复用 RL 框架（如 PPO / GRPO 的训练引擎）：

$$
A_t
=
\log \pi_T(\hat{y}_t \mid x, \hat{y}_{1:t-1})
-
\log \pi_S(\hat{y}_t \mid x, \hat{y}_{1:t-1}),
\qquad
\nabla_\theta \mathcal{L}_{\mathrm{PG}}
=
-\mathbb{E}_{\hat{y}\sim\pi_S}
\left[
\frac{1}{\lvert \hat{y} \rvert}
\sum_{t=1}^{\lvert \hat{y} \rvert}
A_t\,\nabla_\theta \log \pi_S(\hat{y}_t \mid x, \hat{y}_{1:t-1})
\right].
$$

特点：显存友好、极易接入现有 RL 基础设施，但只看单条采样 token，方差更高且对非 Reverse KL 散度直接 stop-gradient 会有偏。代表：MiniLLM、Thinking Machines OPD、MOPD、OPD+。

# 论文全景与 Wiki 收录状态

> 状态说明：`✅ 已收录` 表示本 wiki 已有精读页；`⬜ 未收录` 表示待补读。

| 阶段 / 方向 | 论文 / 文章 | 时间 | 状态 | 一句话定位 |
| --- | --- | --- | --- | --- |
| 奠基（PG-style） | **MiniLLM**（Gu et al., ICLR 2024，[arXiv:2306.08543](https://arxiv.org/abs/2306.08543)） | 2023-06 | ⬜ 未收录 | 提出序列级 Reverse KL 蒸馏，用 policy gradient + logprob ratio reward-to-go 强调 mode-seeking。 |
| 奠基（GKD-style） | **GKD**（Agarwal et al., ICLR 2024，[arXiv:2306.13649](https://arxiv.org/abs/2306.13649)） | 2023-06 | ⬜ 未收录 | 正式定义学生自采样前缀上的全词表 on-policy 蒸馏，支持 Forward/Reverse KL、JSD 与 off/on 混合。 |
| 工业规模化 | **Qwen3 Technical Report**（Strong-to-Weak OPD，[arXiv:2505.09388](https://arxiv.org/abs/2505.09388)） | 2025-05 | ⬜ 未收录 | 展示旗舰教师向中小尺寸学生做 on-policy 蒸馏，以远低于纯 RL 的成本恢复思考与非思考能力。 |
| 推理后训练范式 | **Thinking Machines: On-Policy Distillation**（Lu & Lab，[Blog](https://thinkingmachines.ai/blog/on-policy-distillation/)） | 2025-10 | ⬜ 未收录 | 将 OPD 极简写为采样 token 级 Reverse KL advantage（$\gamma=0$），直接跑在 RL 管线上，推动推理模型广泛采用。 |
| 工业多教师落地 | **MiMo-V2-Flash**（Xiaomi，[arXiv:2601.02780](https://arxiv.org/abs/2601.02780)） | 2026-01 | ⬜ 未收录 | 大规模 MoE 后训练中系统采用多教师 on-policy distillation（MOPD 的工业前置实践）。 |
| 自蒸馏（参考解） | **[OPSD](./training-opsd.md)**（Zhao et al., ICML 2026，[arXiv:2601.18734](https://arxiv.org/abs/2601.18734)） | 2026-01 | ✅ 已收录 | 同一模型靠是否看参考解分裂出 student 与固定初始 teacher，全词表 Forward KL + 词表级 pointwise clipping 压制风格词偏置。 |
| 自蒸馏（持续学习） | **SDFT**（Shenfeld et al.，[arXiv:2601.19897](https://arxiv.org/abs/2601.19897)） | 2026-01 | ⬜ 未收录 | 将 on-policy 自蒸馏用于持续学习，在吸收新示范时大幅缓解灾难性遗忘。 |
| 自蒸馏（环境反馈） | **SDPO**（Hübotter et al.，[arXiv:2601.20802](https://arxiv.org/abs/2601.20802)） | 2026-01 | ⬜ 未收录 | 将代码报错、测试反馈等环境信息作为 privileged context 喂给 self-teacher，把稀疏环境反馈变成逐 token 信用分配。 |
| 特权信息边界 | **$\pi$-Distill**（[arXiv:2602.04942](https://arxiv.org/abs/2602.04942)） | 2026-02 | ⬜ 未收录 | 系统研究 Privileged Information Distillation，刻画 OPSD 何时有竞争力、何时失效。 |
| 理论修正 | **OPD+**（[arXiv:2606.01039](https://arxiv.org/abs/2606.01039)） | 2026-06 | ⬜ 未收录 | 证明一般 $f$-divergence 直接 stop-gradient 会导致 advantage 有偏（仅 Reverse KL 巧合抵消），补上 $u f'(u)$ 项救活采样版 Forward KL / JSD。 |
| 多教师整合 | **[MOPD](./training-mopd.md)**（Ma et al., ICML 2026 RLxF，[arXiv:2606.30406](https://arxiv.org/abs/2606.30406)） | 2026-06 | ✅ 已收录 | 先从同源 SFT 并行训各领域 RL 专家，再按 prompt 路由做逐 token on-policy 蒸馏，解决多领域联合 RL 的 see-saw effect。 |
| 机制反思 | **[OPSA](./rl-opsa.md)**（Ding & Zhang，[arXiv:2608.31046](https://arxiv.org/abs/2608.31046)） | 2026-08 | ✅ 已收录 | 质疑 OPD / OPSD 到底在蒸馏什么：教师在学生前缀上噪声很大，真正有效的是压低最低 logp token；去掉教师只靠熵加权负优势即可反超。 |
| 分布视角综述 | **[SFT, RL, and OPD Through a Distributional Lens](./training-sft_rl.md)**（[Blog](https://nrehiew.github.io/blog/sft_rl_opd/)） | — | ✅ 已收录 | 用分布几何统一解释 SFT 遗忘、RL 保守性与 OPD 的中间位置，并分析 OPSD 的风格 token 高 KL 偏置。 |

# 已有笔记速览（推荐阅读顺序）

1. **[training-sft_rl](./training-sft_rl.md)**（直觉入口）：先建立「后训练 = 分布塑形」的心智模型，弄懂为什么同样是学答案，on-policy 与 off-policy 的遗忘特性完全不同。
2. **[training-opsd](./training-opsd.md)**（无外部教师自蒸馏）：看清全词表 Forward KL、固定初始 teacher（LoRA 开关）、风格词 6–15× KL 偏置与 pointwise clipping，以及超 100 步 collapse 的现实边界。
3. **[training-mopd](./training-mopd.md)**（多教师能力整合）：看清工业界如何用 OPD 把 Math / SWE / IF 等独立 RL 专家合并回一个模型，以及为什么「同源分布接近」比「教师绝对更强」更关键。
4. **[rl-opsa](./rl-opsa.md)**（反方视角与拆解）：在看完上面三篇后读这一篇，反思 OPD / OPSD 的教师信号里有多少是真知识迁移、有多少只是压低学生低概率错误 token。

# 待补论文优先级建议

如果要继续补齐这个目录，建议按以下顺序推进：

1. **最高优先（补齐底座）**：**GKD（2306.13649）** + **Thinking Machines OPD Blog（2025）** — 前者是全词表 OPD 源头，后者是采样 token Reverse KL 工业标准写法，补完后整个 OPD 公式谱系就闭环了。
2. **次优先（补齐理论与泛化）**：**OPD+（2606.01039）**（补齐 $f$-divergence advantage 修正）和 **SDPO（2601.20802）**（把自蒸馏从「需要标准答案」推广到「只需环境反馈」，对 Agent / Coding 场景最实用）。
3. **按需查阅**：**MiniLLM（2306.08543）**（PG-style 历史源头）、**SDFT（2601.19897）**（持续学习场景）、**Qwen3 / MiMo-V2-Flash** 的蒸馏章节。

## 索引信息

> 类别：专题索引 / On-Policy Distillation  
> 索引标签：#OPD #On-Policy-Distillation #索引 #知识地图 #后训练
