> GRPO、Dr. GRPO 与 DAPO 的共同旋钮是组内 reward 标准差 $\sigma$。对 binary reward，单个有限组的 GRPO 更新可以精确写成「正确与错误 rollout 的 score 对比」乘 $\sigma$；这同时解释了 silent group、group size 和 difficulty reweighting，但不等于完整的 DAPO 只有这一项。

# 论文概览

论文：**GRPO, Dr. GRPO, and DAPO Are Three Operations on One Number: The Group-Standard-Deviation Identity**  
作者：Yong Yi Bay、Kathleen A. Yearick  
机构：University of Illinois Urbana-Champaign  
首次公开：2026-06-30（arXiv v1）

- [arXiv](https://arxiv.org/abs/2607.00152)
- [PDF](https://arxiv.org/pdf/2607.00152)
- [Code](https://github.com/bay-yearick-lab/grpo-standard-deviation-identity)
- 未找到公开会议接收信息

这篇不是再提一个 optimizer，而是给现有方法做有限样本记账：

| 问题 | 结论 |
| --- | --- |
| 一个 sampled group 到底提供多大更新？ | binary reward 下，GRPO 更新幅度由该组 $\sigma$ 精确控制 |
| 为什么有的 prompt 不学习？ | 全对或全错时 $\sigma=0$，组内没有正负对照 |
| 一个 prompt 要采多少条？ | 越接近极难 / 极易，达到同样 gradient fidelity 所需的 $G$ 越大 |
| GRPO 与 Dr. GRPO 真正差在哪？ | 是否除 $\sigma$；均值 baseline 不是关键差异 |
| DAPO dynamic sampling 在干什么？ | 丢掉并重采 $\sigma=0$ 的 silent groups |

适合已经知道 [[rl-nord]] / Dr. GRPO，但还想弄清「除 std」在 binary verifier 下究竟改变什么的读者。原始 Dr. GRPO 的 length bias 与 base-model 分析见 [[rl-r1_zero_critical]]。

# 先钉死对象

对 prompt $x$，policy 采 $G$ 个回答：

$$
y_1,\ldots,y_G\sim\pi_\theta(\cdot\mid x),\qquad R_i\in\{0,1\}.
$$

令 $k=\sum_iR_i$，即组内正确数。binary reward 的组均值和总体标准差是

$$
\mu=\frac{k}{G},\qquad
\sigma=\sqrt{\mu(1-\mu)}
=\frac{\sqrt{k(G-k)}}{G}.
$$

| 符号 | 是什么 | 不是什么 |
| --- | --- | --- |
| $p=p_x(\theta)$ | policy 对 prompt $x$ 的真实成功概率 | 当前组的正确率 $k/G$ |
| $k$ | 当前 $G$ 次采样里正确的条数 | prompt 的固定难度 |
| $\sigma$ | 当前组 reward 的经验 std | 全数据集统一的 normalization 常数 |
| $s_i=\nabla_\theta\log\pi_\theta(y_i\mid x)$ | 第 $i$ 条 rollout 的 policy score | reward |
| silent group | $k=0$ 或 $k=G$，组内全错 / 全对 | prompt 永远没有价值 |

本文结论严格依赖 **binary verifier reward**。连续 reward 下，$\sigma$ 仍是诊断量，但后面的闭式不自动成立。

# 一张图：三个方法动同一个数

![](assets/grpo_std_fig2_method_map.png)

**Fig.2｜同一个 $\sigma$，三种操作。** GRPO 用标准化 advantage；Dr. GRPO 去掉除法；DAPO dynamic sampling 丢掉 $\sigma=0$ 的组。图中说的是共同轴，不是说完整 DAPO 只有 dynamic sampling。

对应 advantage：

$$
\widehat A_i^{\mathrm{GRPO}}=\frac{R_i-\mu}{\sigma},
\qquad
\widehat A_i^{\mathrm{Dr}}=R_i-\mu.
$$

组均值 centering 和 leave-one-out baseline 只差常数：

$$
R_i-\mu=\frac{G-1}{G}(R_i-b_i),
\qquad
b_i=\frac{1}{G-1}\sum_{j\ne i}R_j.
$$

因此，均值 baseline 可由学习率吸收；真正改变隐式目标的是后面的 $1/\sigma$。

# 核心恒等式：std 既在分母，也回到更新幅度

把正确 rollout 的平均 score 写成 $\bar s_+$，错误的写成 $\bar s_-$：

$$
\bar s_+=\frac{1}{k}\sum_{i:R_i=1}s_i,\qquad
\bar s_-=\frac{1}{G-k}\sum_{i:R_i=0}s_i.
$$

Theorem 1 给出单个 prompt、单个有限组的精确 GRPO 更新：

$$
g_{\mathrm{GRPO}}
=\frac{1}{G}\sum_i\widehat A_i s_i
=\sigma(\bar s_+-\bar s_-),
\qquad 0<k<G.
$$

这式子分两块：

1. **方向** $\bar s_+-\bar s_-$：提高正确路径、压低错误路径。
2. **幅度** $\sigma$：全对 / 全错为 0；一半对一半错最大。

若是一维 Bernoulli-logit policy，$\bar s_+-\bar s_-=1$，就得到

$$
g(k)=\sigma=\frac{\sqrt{k(G-k)}}{G}.
$$

![](assets/grpo_std_fig3_identity.png)

**Fig.3｜恒等式与有限 $G$ 衰减。** 左图 $G=8$：$k=0,8$ 无更新，$k=4$ 最大，不同 baseline 的 Monte Carlo 点重合。右图：有限组只实现大组极限的一部分；较难的 $p=0.2$ 比 $p=0.5$ 需要更大的 $G$。

一个容易混淆的点：去掉 $1/\sigma$ 后，Dr. GRPO 的 sampled-group 更新不是 $\sigma$，而是

$$
g_{\mathrm{Dr}}=\sigma^2(\bar s_+-\bar s_-).
$$

所以 binary reward 下，GRPO 相对 Dr. GRPO 会放大低 $\sigma$ 的非静默组；但真正 $\sigma=0$ 的组，两者都没有组内对照。

# 从有限组到隐式目标

令 $k\sim\mathrm{Binomial}(G,p)$。一维情形的精确期望是

$$
\mathbb E[g]
=\frac{1}{G}\sum_{k=1}^{G-1}
\binom{G}{k}p^k(1-p)^{G-k}\sqrt{k(G-k)}.
$$

当 $G\to\infty$：

$$
\mathbb E[g_{\mathrm{GRPO}}]\to\sqrt{p(1-p)},
\qquad
\mathbb E[g_{\mathrm{Dr}}]\to p(1-p).
$$

对 Bernoulli-logit，$\nabla_\theta p=p(1-p)$。因此可以反推两者对 success rate $p$ 的隐式目标：

$$
J_{\mathrm{GRPO}}(p)=2\arcsin\sqrt p,
\qquad
J_{\mathrm{Dr}}(p)=p.
$$

GRPO 对「单位 $\Delta p$」的边际权重是

$$
w(p)=\frac{\partial}{\partial p}2\arcsin\sqrt p
=\frac{1}{\sqrt{p(1-p)}}.
$$

它在 $p=0.5$ 最小，在 $p\to0$ 或 $p\to1$ 时变大；Dr. GRPO 则是平权 $w(p)=1$。这就是 question-level difficulty bias 的精确 large-group 形式。

> 「极端 prompt 权重大」和「极端 prompt 经常没梯度」同时成立：前者说非静默组一旦出现正负对照后的相对权重，后者说这种对照在有限 $G$ 下很难采到。

# Group size：不是固定 8 就够

定义有限组相对 large-group gradient 的 fidelity：

$$
\phi(G,p)=\frac{\mathbb E[g]}{\sqrt{p(1-p)}}.
$$

内点渐近展开：

$$
\phi(G,p)\approx1-\frac{1}{8Gp(1-p)}.
$$

要求 $\phi\ge1-\epsilon$，得到 group-size law：

$$
G\gtrsim G^\star(\epsilon,p)
=\frac{1}{8\epsilon p(1-p)}.
$$

![](assets/grpo_std_fig4_group_size.png)

**Fig.4｜同样 fidelity，难题更贵。** $p=0.5$ 达 95% 约需 $G=11$；$p=0.05$ 精确需要 $G=69$。右图的浴缸形说明统一 $G$ 对中等难度够用，对两端不足。

论文 Table 2 的关键数：

| $p$ | 95% fidelity 的精确 $G$ | 99% fidelity 的精确 $G$ |
| --- | ---: | ---: |
| 0.50 | 11 | 51 |
| 0.30 / 0.70 | 14 | 61 |
| 0.10 / 0.90 | 36 | 144 |
| 0.05 / 0.95 | 69 | 273 |

这条 law 是内点近似；越靠近 0 / 1，小 $G$ 时误差越大。端点 $p=0,1$ 无论把 $G$ 放多大都没有对照。

# Silent group：DAPO 丢掉的是什么

全对或全错的概率为

$$
P(\mathrm{silent}\mid p,G)=p^G+(1-p)^G.
$$

![](assets/grpo_std_fig5_silent_groups.png)

**Fig.5｜silent-group rate。** 增大 $G$ 能压低内点的静默率，但端点永远是 1。DAPO dynamic sampling 的作用就是重采这些 $\sigma=0$ 的组。

在 Big-Math 的 215,608 道题上，Llama-3.1-8B 每题 64 次 rollout 给出经验 $\hat p$：

- 4.0% 从未解出，7.2% 次次解出；
- $G=8$ 时闭式预测 44% silent，直接从日志子采样得到 43%；
- $G=64$ 仍预测 17% silent；
- 其中 $\hat p\in\{0,1\}$ 的 11.2% 对任何 $G$ 都静默。

![](assets/grpo_std_fig9_big_math.png)

**Fig.9｜真实难度分布上的重加权。** 左图不是训练轨迹，而是固定模型的 64 次 solve-rate 直方图。右图显示 large-group 下，GRPO 相对 Dr. GRPO 把更多 gradient budget 放到难度两端。

Table 3 的梯度预算：

| 难度区间 | Dr. GRPO | GRPO |
| --- | ---: | ---: |
| 极端：$\hat p<0.1$ 或 $\hat p>0.9$ | 13.9% | 24.7% |
| 中间：$0.4\le\hat p\le0.6$ | 22.8% | 17.5% |

这是 large-group 隐式目标的静态记账。有限 $G=8$ 的 controlled run 中，极端区只从 14.3% 变为 17.0%，因为 silent groups 抵消了一部分重加权。

# Controlled run：验证公式，不是 LLM 实验

论文用 6,000 个独立 Bernoulli-logit prompt、$G=8$、150 步做受控实验：

![](assets/grpo_std_fig10_dynamics.png)

**Fig.10｜闭式是否变成训练动力学。** (a) silent fraction 与闭式吻合，$R^2=0.999$；(b) gradient mass 与有限 $G$ 公式吻合；(c) 初始最难四分位上，GRPO 最终到 0.99，Dr. GRPO 到 0.88，DAPO 最快，但花了 3.5 倍 oversampling。

这证明推导能描述这个受控系统；它不是一次真实 LLM GRPO 训练，不能单靠 Fig.10 推出 GRPO 普遍优于 Dr. GRPO。

# 怎么和 Dr. GRPO / NoRD 一起读

表面上有冲突：

- [[rl-nord]]：除 std 会压低高方差驾驶场景，应去掉。
- 本文：binary reward 下，除 std 让 GRPO 相对 Dr. GRPO 更重视低方差的极难 / 极易 prompt。

实际比较对象不同：

| 情形 | std 表示什么 | 能否直接套本文恒等式 |
| --- | --- | --- |
| 本文 RLVR | 同一题 $G$ 个 0/1 verifier reward 的 Bernoulli std | 可以 |
| NoRD 驾驶 | 连续、乘性 PDM reward 的组内 dispersion | 不可以直接套 binary 闭式 |

共同结论不是「一定除」或「一定不除」，而是：**组内 std 不是无害的数值 normalization；它决定 prompt / 场景之间的训练预算。**

# 启发、不足与隐含假设

## 启发

1. **先监控再选 optimizer**：至少记录 $\sigma$、silent fraction、按 $\hat p$ 分桶的 gradient mass。
2. **$G$ 应跟难度走**：极难题需要更大组或 dynamic resampling；统一 $G=8$ 是预算习惯，不是理论最优。
3. **把两个问题分开**：$1/\sigma$ 决定非静默组的相对权重；dynamic sampling 决定静默组是否浪费算力。
4. **均值 baseline 不是争议点**：group mean、RLOO 与 baselined REINFORCE 只差常数。

## 不足

1. **binary reward 限定很强**：偏好分、PDM、reward model、process reward 都不能直接套 $\sqrt{k(G-k)}/G$。
2. **只隔离 advantage**：主定理针对 on-policy first step；clip、KL、importance ratio、token aggregation 和多步 policy drift 没进入恒等式。
3. **DAPO 被刻意缩成一项**：dynamic sampling 确实操作 $\sigma=0$，但完整 DAPO 还有 Clip-Higher、token-level loss 等工程设计。
4. **真实数据不是 live training**：Big-Math 的 $\hat p$ 是固定 Llama-3.1-8B 的 stand-in；受控训练又只是独立 Bernoulli logits。
5. **group-size law 是 fidelity to GRPO 自己的 large-group 目标**：它回答「多大 $G$ 才像 arcsine objective」，不回答这个 objective 是否是任务真正想优化的。

## 隐含假设

- verifier 的 0/1 判定可靠；
- 同一 prompt 的 rollout 可视为条件独立 Bernoulli；
- score direction $\bar s_+-\bar s_-$ 不会随 $k$ 产生破坏闭式解释的结构变化；
- 提高 raw pass@1 或 arcsine surrogate 能代表最终推理质量。

# 总结

最值得记住的不是一条新算法，而是三条诊断式：

$$
g_{\mathrm{GRPO}}=\sigma(\bar s_+-\bar s_-),\qquad
P(\mathrm{silent})=p^G+(1-p)^G,\qquad
G^\star\approx\frac{1}{8\epsilon p(1-p)}.
$$

它们把 GRPO 的 std division、DAPO 的 dynamic sampling 和 group-size 选择放进同一张有限样本地图。边界也同样清楚：这是 binary RLVR 的精确记账，不是所有连续 reward RL 的通用结论。

## 索引信息

> 类别：论文笔记 / 强化学习 / 大模型后训练 / GRPO  
> 索引标签：#GRPO #DrGRPO #DAPO #RLVR #GroupStandardDeviation #DifficultyBias #DynamicSampling
