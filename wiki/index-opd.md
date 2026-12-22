> **On-Policy Distillation（OPD）** 让学生模型自己采样 on-policy 轨迹，再由教师分布对学生走过的每个前缀给出逐 token 反馈；它同时具备 RL 的 on-policy 状态分布与蒸馏的逐 token 稠密监督，已成为大模型后训练中连接 SFT 与 RLVR 的核心范式。

[OPD 是什么](#opd-是什么) · [两条公式路线](#两条核心公式路线) · [阅读清单](#分方向阅读清单) · [阅读路线](#阅读路线)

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

# 分方向阅读清单

点击「已读」看笔记，点击标题看原文。**P0** 先读 · **P1** 对照读 · **P2** 按需读。

## 蒸馏目标：看整个词表，还是只看采到的 token？

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ✅ [已读](./training-sft_rl.md) | [SFT, RL, and OPD Through a Distributional Lens](https://nrehiew.github.io/blog/sft_rl_opd/) | — | 同样是学新答案，为什么三种训练方式对旧能力的影响不同？ | P0 |
| ⬜ 待读 | [GKD](https://arxiv.org/abs/2306.13649) | 2023-06 | 让学生自己写前缀，再对齐师生对所有候选词的概率 | P0 |
| ⬜ 待读 | [Thinking Machines: On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) | 2025-10 | 只比较采到的 token，用师生对数概率差直接训练 | P0 |
| ⬜ 待读 | [OPD+](https://arxiv.org/abs/2606.01039) | 2026-06 | 把 Reverse KL 换成 Forward KL 或 JSD 后，为什么要修正梯度？ | P1 |
| ⬜ 待读 | [MiniLLM](https://arxiv.org/abs/2306.08543) | 2023-06 | 对照逐词打分，看序列级 Reverse KL 怎样计入后续生成的影响 | P2 |

## 自蒸馏：同一个模型多看了什么，才能当老师？

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ✅ [已读](./training-opsd.md) | [OPSD](https://arxiv.org/abs/2601.18734) | 2026-01 | 只给教师看参考解，怎样避免学生只学到措辞和格式？ | P0 |
| ⬜ 待读 | [SDPO](https://arxiv.org/abs/2601.20802) | 2026-01 | 没有标准答案时，能否把报错和测试结果变成逐词反馈？ | P1 |
| ⬜ 待读 | [π-Distill](https://arxiv.org/abs/2602.04942) | 2026-02 | 哪些只有教师能看到的信息，学生也能学会利用？ | P1 |
| ⬜ 待读 | [SDFT](https://arxiv.org/abs/2601.19897) | 2026-01 | 学习新示范时，自蒸馏能减少多少旧任务遗忘？ | P2 |

## 能力整合：怎样把多个专家的长处教给一个学生？

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ✅ [已读](./training-mopd.md) | [MOPD](https://arxiv.org/abs/2606.30406) | 2026-06 | 按问题选择同源专家，能否避免数学变强、代码反而变弱？ | P0 |
| ⬜ 待读 | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) | 2025-05 | 单个强教师怎样把思考和非思考能力迁移给小模型？ | P2 |
| ⬜ 待读 | [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780) | 2026-01 | 大规模 MoE 后训练怎样使用多个教师？ | P2 |

## 机制验证：学生真的学到了教师的知识吗？

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ✅ [已读](./rl-opsa.md) | [OPSA](https://arxiv.org/abs/2608.31046) | 2026-08 | 去掉教师，只压低学生自己也没把握的 token，还能获得多少提升？ | P1 |

# 阅读路线

1. **先看监督信号**：从[分布视角](./training-sft_rl.md)入门，对照 GKD 和 Thinking Machines OPD，再读 OPD+，理解省下显存的代价。
2. **再换教师**：从 [OPSD](./training-opsd.md) 到 SDPO，把参考解换成执行反馈；再读 [MOPD](./training-mopd.md)，看多个专家怎样分工。
3. **最后做反向验证**：读 [OPSA](./rl-opsa.md)。固定学生和采样预算，对比有无教师时的新任务收益、旧任务退化和训练成本。

## 索引信息

> 类别：专题索引 / On-Policy Distillation  
> 索引标签：#OPD #On-Policy-Distillation #索引 #知识地图 #后训练
