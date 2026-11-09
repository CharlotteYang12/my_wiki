> OPD 的 teacher 在给学生自己采到的前缀打分，这些前缀对 teacher 是 off-policy。boxed 答案上的 advantage 符号经常和 verifier 对不上，而且越大的 teacher 越吵。学生却几乎不在乎这份噪声：真正拉动分数的，是给最低 logp 的那一截 token 一个负 advantage。OPSA 把这件事做干净——不要 teacher、不要 reward、不要 hint，只按熵把负信号加在最低 20% logp 上。

# 论文概览

论文：**Does On-Policy Distillation Really Distill? From Noisy Teacher to Self-Improvement**  
作者：Yi Ding、Ruqi Zhang  
机构：Purdue University  
首次公开：2026-08-31（arXiv v1）；正文日期写 2026-09-01

- [arXiv](https://arxiv.org/abs/2608.31046)
- [PDF](https://arxiv.org/pdf/2608.31046)
- [Project](https://dripnowhy.github.io/On-Policy-Self-Adaptation/)
- [Code](https://github.com/DripNowhy/On-Policy-Self-Adaptation)
- [Hugging Face](https://huggingface.co/papers/2608.31046)
- 未找到公开会议接收信息

这篇不是再设计一个更强 teacher，而是反过来问：**OPD 到底在 distill 什么？** 作者的结论是：K1 估计下的 token advantage 大多接近 0；剩下的有效更新，主要是在压学生自己采到的低 logp token。固定负 advantage 就能复现 OPD 的 AIME24 曲线，熵自适应还能超过 OPD。

分布视角下的 SFT / RL / OPD 对比见 [[training-sft_rl]]。GRPO 一类 outcome RL 的组内记账见 [[rl-r1_zero_critical]]、[[rl-grpo_group_std_identity]]。

# 投稿与资源

| | |
| --- | --- |
| 论文 | [Does On-Policy Distillation Really Distill?](https://arxiv.org/abs/2608.31046) |
| 作者 / 机构 | Yi Ding, Ruqi Zhang；Purdue |
| arXiv 首次 | 2026-08-31（v1） |
| 接收 | 未找到公开接收信息 |
| Project | [dripnowhy.github.io/On-Policy-Self-Adaptation](https://dripnowhy.github.io/On-Policy-Self-Adaptation/) |
| Code | [DripNowhy/On-Policy-Self-Adaptation](https://github.com/DripNowhy/On-Policy-Self-Adaptation) |

# 背景：四种 on-policy 更新从哪里拿 $A$

后训练都在改 $\pi_\theta(y\mid x)$。差别在 advantage 从哪来：

| 方法 | 数据从哪来 | $A$ 从哪来 | 缺什么就不转 |
| --- | --- | --- | --- |
| RLVR / GRPO | 学生 rollout，通常一组 $G$ 条 | 可验证 outcome reward，组内归一 | 没 verifier，或组内全对 / 全错 |
| OPD | 学生 rollout | teacher 与 student 的 token logp 差 | 要白盒 teacher logits，还要共享词表 |
| OPSD | 学生 rollout | 同一模型再看一遍，但带 hint / 参考答案 | 要构造 hint，有泄漏风险 |
| **OPSA** | 学生 rollout | 学生自己的 logp + 熵 | 只要 prompt；不要 label、teacher、reward |

<img src="assets/opsa_fig1_overview.png" width="720">

**Fig.1｜四种算法的 $A$ 从哪来。** 左：RLVR 用答案对错，OPD / OPSD 用 teacher logp，OPSA 只用学生内部量。右：同一套 Qwen3-1.7B，OPSA 的 AIME24 Avg@4 超过 OPD，Avg@32 / Pass@32 相对 base 翻倍以上。看的是监督来源被拿掉之后曲线还在涨，不是再画一张更大的蒸馏图。

OPD 写的是 student 轨迹上的 reverse KL，实践里用 K1 估计器（Lu & Lab, 2025）：

$$
\mathrm{KL}(\pi_s\Vert\pi_t)
=\mathbb{E}_{y\sim\pi_s(\cdot\mid x)}
\sum_{i=1}^{\lvert y\rvert}
\bigl[\log\pi_s(y_i\mid x;y_{<i})-\log\pi_t(y_i\mid x;y_{<i})\bigr].
$$

落到 policy gradient，token advantage 就是

$$
A_i=\log\frac{\pi_t(y_i\mid x;y_{<i})}{\pi_s(y_i\mid x;y_{<i})},\qquad
\mathcal{L}_{\mathrm{OPD}}
=-\mathbb{E}\Bigl[\frac{1}{\lvert y\rvert}\sum_i A_i\log\pi_s(y_i\mid x;y_{<i})\Bigr].
$$

$A_i>0$ 表示 teacher 比 student 更喜欢这个已采样 token，更新把它再抬高；$A_i<0$ 则压下去。前缀 $y_{<i}$ 来自 $\pi_s$，对 $\pi_t$ 不是 on-policy。这是后文「噪声」的来源，不是实现细节。

# 核心问题：teacher 打的分，学生用不用得上

## 噪声只钉在 boxed 答案上

推理中间步没有 per-token 真值。作者因此**只看** `\boxed{}` 里、能被 verifier 判定对错的答案 token：

- 答案对，但 $A<0$；或
- 答案错，但 $A>0$。

这叫 noisy。它是 **advantage 符号和 outcome reward 不一致**，不是「teacher 概率低」本身。中间推理 token 的对错，这篇没有定量标准。

设置：学生 Qwen3-1.7B（关 thinking）；teacher 分别是 Qwen3-4B / 30B-A3B / 235B-A22B-Instruct。DAPO-17k 里抽 500 题，每题一正一负各一条学生轨迹。

<img src="assets/opsa_fig2_noise.png" width="680">

**Fig.2｜teacher 越大，boxed 上的符号越不准。** 左：4B teacher 总噪声约 30.6%；30B-A3B 约 34.7%；235B-A22B 约 50.6%，而且几乎一律给负 $A$（正确答案 97.8% 为负，错误答案 96.6% 也为负）。右：标准 OPD、只留 noisy 轨迹、只留 clean 轨迹，AIME24 Avg@4 收敛到同一条带。

右图是 **轨迹级过滤**：一条轨迹里 boxed 处一旦出现上述符号冲突，整条算 noisy。它不证明每个噪声 token 都无害，只证明这份过滤几乎不改变训练曲线。作者据此问：OPD 的涨分还是不是「对齐 teacher」？

# 方法：先拆 OPD 的有效更新，再写成 OPSA

对象要分开：$\pi_s$ 是被更新的学生；$A$ 是标量学习信号；选哪些 token 进 loss，是另一件事。teacher $\pi_t$ 只出现在诊断实验里，OPSA 训练里不在场。

## 哪些 token 有梯度

对位置 $t$ 的 logit $z_t^v$，论文给出（Zhu et al., 2026; Jia et al., 2026）：

$$
-\frac{\partial\mathcal{L}_{\mathrm{OPD}}}{\partial z_t^v}
\propto
\begin{cases}
A_t\bigl(1-\pi_s(v\mid x;y_{<t})\bigr), & v=y_t,\\
-A_t\,\pi_s(v\mid x;y_{<t}), & v\neq y_t.
\end{cases}
$$

梯度在两个地方接近 0：$\lvert A_t\rvert$ 很小，或学生已经把采样 token 的概率推到接近 1。

<img src="assets/opsa_fig3_tokens.png" width="680">

**Fig.3｜高 logp token 几乎不提供学习信号。** (a) 29.2% 的 token $A=0$，51.7% 满足 $\lvert A\rvert\le 10^{-4}$。(b) 近零 $A$ 集中在学生高 logp 区间。(c) 只训 top-20% / top-40% 高 logp token，即使用 $[-1,1]$ 随机 $A$ 替换 teacher $A$，AIME24 也几乎不动。

能钉死的是：在这套 Qwen3-1.7B + 4B teacher 的 OPD 里，**高 logp 位置对更新不敏感**。不能外推成「高 logp token 永远不该训」——这篇没有做「只训中间档」的完整扫描。

## 什么样的 $A$ 在干活

学生轨迹对 teacher 是 off-policy，teacher 给很多已采样 token 的概率偏低，$A$ 以负值为主。作者把更新限制在**学生 logp 最低的 20% token**，然后换 $A$：

| 方案 | $A$ | 结果（AIME24 Avg@4） |
| --- | --- | --- |
| 标准 OPD（可再限到最低 20% logp） | teacher 的 $A_i$ | 稳涨，长度走到约 12k |
| 无 teacher | 固定 $A=-0.5$ | 曲线和长度都进同一条带 |
| 无 teacher | 固定 $A=+0.2$ | 前约 40 step 长度掉到接近 0，grad norm 爆炸，输出乱码 |

<img src="assets/opsa_fig4_fixed_neg.png" width="680">

**Fig.4｜负号比 teacher 排名更关键。** 黑：OPD。蓝：$A=-0.5$。橙：$A=+0.2$。看的是正 advantage 会塌，负 advantage 能复现 OPD，不是「任意常数都行」。

这只支持：**在最低 20% logp 上，teacher 的精细排名不是涨分的必要条件**。它不证明 teacher $A$ 的相对大小完全没信息，只证明换成同一个负数仍能走到相近的 Avg@4。

## 负信号该有多大：熵决定幅度

低 logp 有两种完全不同的位置：

1. 分布平，头 token 的 logp 也不高（高熵 fork）；
2. 分布尖，偶然采到尾巴（低熵 mistail）。

作者在最低 20% logp 的位置上，按**同一条 response 内部**的熵做归一：

$$
r_i=2\frac{H_i-H_{\min}}{H_{\max}-H_{\min}}-1\in[-1,1],
\qquad
A_i^{\mathrm{dyn}}=A_i^{\mathrm{fix}}-\frac{1}{4\delta}\,r_i.
$$

$H_{\min},H_{\max}$ 只在该条 response 的 $S_{\mathrm{lowest}20}$ 上算。$\delta$ 管熵和 $\lvert A\rvert$ 的相关方向：

- $\delta=1$：熵越高，负得越狠；
- $\delta=0$：退回固定负 advantage；
- $\delta=-1$：反过来，高熵反而罚得轻。

<img src="assets/opsa_fig5_entropy.png" width="680">

**Fig.5｜$\delta=1$ 超过 OPD。** $\delta=1$ 的 Avg@4 走到 50.0%，OPD 约 35.13%。$\delta=-1$ 在 350–450 step 不稳，grad norm 一直更高，最终略差于固定负数。看的是「高熵位置要更强的负信号」，不是「熵越高越好训所有 token」。

正文没有写出 $H_i$ 的展开式。按惯例它是该位置预测分布的 token 熵；实现上只要能对 $S_{\mathrm{lowest}20}$ 求 min / max 即可。词表截断、是否去掉 special token，论文没钉。

## OPSA：把上面三步收成一条 loss

取 $A^{\mathrm{fix}}=-3/4$、$\delta=1$，只对 $S_{\mathrm{lowest}20}$ 更新：

$$
\mathcal{L}_{\mathrm{OPSA}}
=-\mathbb{E}\Biggl[
\frac{1}{\lvert S_{\mathrm{lowest}20}\rvert}
\sum_{i\in S_{\mathrm{lowest}20}}
A_i^{\mathrm{dyn}}\log\pi_\theta(y_i\mid x;y_{<i})
\Biggr],
$$

$$
A_i^{\mathrm{dyn}}
=-\frac12-\frac{H_i-H_{\min}}{2(H_{\max}-H_{\min})}.
$$

$H=H_{\min}$ 时 $A=-0.5$；$H=H_{\max}$ 时 $A=-1$。GitHub README 把区间写成 $[-0.5,-1.0]$，和式 (5) 一致。

| 管什么 | 不管什么 | 输出 |
| --- | --- | --- |
| 学生自己采 $y$ | teacher 前向、verifier、hint、GT | 一条轨迹上的 token logp 与熵 |
| 按 logp 取最低 20% | 其余 80% 不进 loss | 集合 $S_{\mathrm{lowest}20}$ |
| 按条内熵缩放负 $A$ | 组内相对排名（这里 $n=1$，没有组） | $A_i^{\mathrm{dyn}}\in[-1,-0.5]$ |
| REINFORCE 式加权对数似然 | 论文目标里没有写 PPO clip / KL / 参考模型 | 更新后的 $\pi_\theta$ |

附录 Table 4 能钉死的训练接口：

- 框架 slime 0.2.4 + Megatron + SGLang；
- DAPO-17k **只用题，不用标签**；
- 关 thinking；
- **每个 prompt 只采 1 条**（`n samples per prompt = 1`），所以这不是 GRPO；
- rollout batch / global batch 都是 64；
- lr $1\times 10^{-6}$；
- 训练解码：温度 1.0，top-k 关，top-p 1.0，最长 12k；
- 选 checkpoint：验证集 Avg@4。

「最低 20%」按论文是 **该条 policy 采样 token 的 logp 排序**。代码 README 写成 valid response tokens；正文没有定义哪些 token 算 valid。

# 为什么负更新不会把分布拧死

按「该位置熵高/低 × 采到的是头/尾」分成四格。头 / 尾在 Fig.6 里是示意图（So / Wait / But 对 #，或 `1` 对 `3`），论文没有给 top-$k$ 的形式化切分。

<img src="assets/opsa_fig6_updates.png" width="680">

**Fig.6｜四格更新。** (a) 高熵采到尾：压尾，质量回到头集合（0.86→0.92）。(b) 高熵采到头：质量在头之间重分，尾巴几乎不动，多样性还在。(c) 低熵采到尾：尖分布更尖（0.91→0.97）。(d) 低熵且高置信：通常不在最低 20% logp，OPSA 跳过，不碰已经很确定的位置。

对应回式 (3)：负 $A$ 压已采样 token，把质量分给未采样 token。高熵时未采样的头 token 还在，所以是重分而不是塌成单点；低熵时未采样质量本来就在尾巴上，压采样尾等于更信头。作者把高熵位置和 `wait` / `but` 一类反思词连起来，但这是观察，不是 OPSA 显式奖励这些词。

Fork 位置被 mask 掉之后，长度和准确率的上涨基本消失，约 300 step 长度塌掉（Fig.8）。消融只支持：**这篇用来定义 fork 的那些位置（头集合里含反思词）对 OPSA 很关键**。它不是「所有高熵位置等价」。

# 实验结论

评测：关 thinking，每题 32 条，温度 0.7 / top-k 20 / top-p 0.8，最长 32k。训练域是数学题；MBPP+、GPQA-Diamond 当 OOD。

Qwen3-1.7B 上，OPSA 相对 base：

| 榜 | Avg@32 | Pass@32 |
| --- | ---: | ---: |
| AIME24 | 13.44 → 48.85（+35.41，↑263%） | 40.00 → 80.00 |
| AIME25 | 9.69 → 35.31 | 30.00 → 66.67 |
| HMMT25 | 5.73 → 23.33 | 23.33 → 50.00 |
| MBPP+ | 58.24 → 59.44（+1.20） | — |
| GPQA-D | 27.92 → 32.40（+4.48） | — |

同模型上，AIME24 Avg@32：GRPO 33.96，OPD 32.08，OPSD 33.33，OPSA 48.85。三榜平均，OPSA 比最好的 baseline 高 11.04 Avg@32 / 8.89 Pass@32。OPD 的 teacher 是 Qwen3-4B-Instruct。TTRL 在 AIME24 上做 test-time training，Pass@32 掉到 30，低于 base。

4B、Qwen3.5-9B 数学榜也涨；9B 的绝对增量更小（AIME24 +11.46），和作者自己说的「已经很尖的分布可能收益有限」一致。OOD 数字远小于数学，只能说「没有掉、略涨」，不能说 OPSA 是通用代码 / QA 方法。

<img src="assets/opsa_fig7_reflective.png" width="680">

**Fig.7｜长度、反思词和分数一起走。** 训练中 rollout 变长；`wait` / `but` / `perhaps` / `alternatively` 计数上升；AIME24 Avg@4 和回复长度正相关（1.7B $r=0.88$，4B $r=0.82$）。这是相关，不是「变长就对」。

token 比例消融（Fig.10）：只训最低 10% 明显更差，作者认为几乎全是 top-1 之外的尾巴，负更新会把熵压过头；20% / 30% / 40% 都能把 Avg@4 送到 45 以上。20% 够用，但对比例不极端敏感。

多样性：按不同回复长度看 pairwise Jaccard，长回复上 OPSA 和 base 的差距收窄。Pass@32 同时涨，用来反对「尖了就不会探索」。thinking 开着评测时，关 thinking 训出来的 OPSA 已经接近 base 开 thinking；再开 thinking 还能再涨一点。作者认为 OPSA 和原生 thinking 互补，但 thinking 模式下 Pass@k 的相对增益不大。

# 不足：躲开了什么，没解决什么

躲开了：白盒 teacher、共享词表、verifier、hint 标注、组内全对 / 全错导致的零 advantage。

没解决、正文或附录自己写下的：

- 只做到 9B，有没有放大到更大模型 / MoE，不知道；
- 主要是在**已有概率质量里重分**，不保证开拓新的探索前沿；
- 已经后训练得很尖、熵很低的模型，收益可能有限；
- 噪声分析只覆盖 boxed 答案，中间推理步的 teacher 对错仍不可测；
- 「OPD 不在 distill」是对 K1 + 这套数学实验的解释。固定负数复现 AIME24 曲线，不等于任意任务上 teacher logits 都该扔掉。

# 启发（收到接口）

1. 诊断 OPD 时，先看 $A$ 的符号是否和 outcome 一致，再看 $\lvert A\rvert$ 是否集中在学生低 logp；不要默认 teacher 越大监督越干净。
2. 若只想复现 OPD 式涨分，接口可以缩成：on-policy 采样 → 按条取最低 $p$ 分位 token → 给负 $A$，幅度跟条内熵走。
3. 这和 GRPO 不是同一条环：附录是 $n=1$，没有组均值 / 组 std。不要把 OPSA 的 $A$ 理解成组内相对排名。
4. 正 advantage 扫到低 logp token 会塌；若要和 RLVR 拼，需要另写正负样本怎么共存，这篇没给。

## 索引信息

> 类别：论文笔记 / 强化学习 / 大模型 / 后训练  
> 索引标签：#OPD #OPSA #OnPolicy #Distillation #TokenAdvantage #Entropy #RLVR #Qwen3
