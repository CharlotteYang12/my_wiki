# π∗0.6：从经验和纠错中学习的 VLA

> RECAP 不强行对 flow-based VLA 做 policy gradient；它先用 value function 判断一条动作是否优于当前 policy 的预期，再把“Advantage: positive / negative”作为条件，让 VLA 以监督学习方式从 demonstrations、rollouts 和人工纠错中提取更优行为。

论文：**π∗0.6: a VLA That Learns From Experience**  
作者 / 机构：Physical Intelligence（Ali Amin 等）  
arXiv：2511.14759v2，2025-11-19  
本地 PDF：`raw/$π^{}_{0.6}$ a VLA That Learns From Experience-with-annotations.pdf`  
资源：[arXiv](https://arxiv.org/abs/2511.14759) · [Project](https://pi.website/blog/pistar06) · [RSS 2026](https://roboticsconference.org/program/papers/87/)  
公开接收信息：Robotics: Science and Systems 2026，Paper ID 87。

> “It’s amazing what you can learn if you’re not afraid to try.”  
> —— Robert A. Heinlein, *Have Space Suit—Will Travel*

这句科幻小说引文概括了 RECAP 的出发点：机器人要从真实执行中变强，必须允许它尝试、记录失败，并在必要时接受人类纠错；单靠离线 demonstration 无法覆盖部署时才会出现的错误。

![](assets/pi06_fig1_recap_overview.png)

Fig.1 是 RECAP 的闭环：generalist VLA 在真实任务中执行，收集 autonomous rollouts 和人工纠错；value function 据此重新估计各时刻的进度与优势；VLA 再以优势条件训练。它要解决的是 imitation learning 的上限：只模仿 demonstration，策略通常无法主动修正真实部署中暴露出的慢、脆弱或错误行为。

# 背景：为什么 VLA 需要从真实经验中继续学习？

## 从 imitation learning 到真实部署

VLA policy 接收 observation $o_t$ 和语言任务 $\ell$，输出动作或 action chunk：

$$
\pi_\theta(a_t \mid o_t,\ell)
$$

传统 imitation learning 的目标是提高 demonstration 中动作的 likelihood。它能让机器人学会基本技能，却有一个自然上限：模型只会模仿数据中出现过的行为。当真实环境出现执行误差、接触不稳定、柔性物体变化或任务速度要求时，模型不会自动知道如何修正。

π∗0.6 关心的是 deployment 之后的学习：机器人是否能把自己的成功、失败和人类纠错重新变成训练信号，从而比原始 demonstration 更快、更稳地完成同一任务。

## 理解 RECAP 必须先知道的 RL 对象

一条轨迹写为：

$$
\tau = (o_0,a_0,o_1,a_1,\ldots,o_T)
$$

每一步获得 reward $r_t$，整条轨迹的 return 是：

$$
R(\tau) = \sum_{t=0}^{T} r_t
$$

value function 表示从当前 observation 出发，按某个 policy 通常还能获得多少未来回报：

$$
V^\pi(o_t)
=
\mathbb{E}_{\mathrm{future} \sim \pi}
\left[
\sum_{j=t}^{T} r_j
\;\middle|\; o_t
\right]
$$

advantage 则比较“这次实际动作的后果”与“该状态下通常能做到的水平”。若 advantage 为正，说明这次动作优于 reference policy 的预期；若为负，则说明它使轨迹变差。

这些量在本文的真实含义是：

| 数学对象 | 在机器人任务中的含义 |
| --- | --- |
| observation $o_t$ | 相机图像、机器人 proprioception、任务语言及 metadata。 |
| action $a_t$ | 连续关节 / gripper 控制，实际以 action chunk 生成和执行。 |
| reward $r_t$ | 由最终成功 / 失败和完成速度构造，不依赖稠密人工奖励。 |
| value $V(o_t)$ | 当前状态离成功还有多远，以及是否已走向失败。 |
| advantage $A(o_t,a_t)$ | 当前动作相对已有行为分布的预期，是更好还是更差。 |

## 从轨迹到 critic：$Q$、$V$ 与 n-step advantage 如何串起来？

时间索引 $t$ 是**离散控制步**，不是秒数。论文的机器人以 50 Hz 控制，因此下游 RECAP 设置的 $N=50$ 对应约 1 秒的 lookahead；若想看 5 秒后的状态，才大约需要 $N=250$。

critic model 会在一条轨迹的每个 observation 上分别输出：

$$
o_t
\longrightarrow
V_\phi(o_t,\ell)
$$

也就是说，它不是只对 episode 末尾打一次分，而是沿轨迹得到一串 value：

$$
V_\phi(o_0,\ell),
V_\phi(o_1,\ell),
\ldots,
V_\phi(o_T,\ell)
$$

原始 RL 定义中：

$$
Q^\pi(o_t,a_t)
=
\mathbb{E}_{\mathrm{future} \sim \pi}
\left[
\sum_{j=t}^{T} r_j
\;\middle|\; o_t,a_t
\right]
$$

$$
A^\pi(o_t,a_t)
=
Q^\pi(o_t,a_t)
-
V^\pi(o_t)
$$

$Q$ 的条件中固定了“当前先做 $a_t$”，但后续动作与环境转移仍是随机的，因此需要对未来轨迹取期望。

为了不必等到 episode 结束，n-step bootstrap 将完整 $Q$ 改写为：

$$
A^\pi(o_t,a_t)
=
\mathbb{E}_{\mathrm{future} \sim \pi}
\left[
\sum_{j=t}^{t+N-1} r_j
+
V^\pi(o_{t+N})
\;\middle|\; o_t,a_t
\right]
-
V^\pi(o_t)
$$

这里外层期望**确实包含** $V^\pi(o_{t+N})$：虽然给定具体 $o_{t+N}$ 后 critic 的输出是确定的，但 $o_{t+N}$ 本身会随未来动作与环境动力学改变，所以仍是随机变量。

真实训练时已有一条实际采样轨迹，因此 RECAP 使用单样本估计：

$$
\hat{A}_t
=
\sum_{j=t}^{t+N-1} r_j
+
V_\phi(o_{t+N},\ell)
-
V_\phi(o_t,\ell)
$$

本文没有折扣因子 $\gamma$。$N$ 小时更依赖 critic，方差较低但 bootstrap bias 较大；$N$ 大时更接近整条轨迹的 Monte Carlo return，bias 较低但方差较高。RECAP 在下游迭代用 $N=50$，而 generalist pre-training 用 $N=T$。

## 为什么不是直接套 PPO？

标准 policy gradient / PPO 希望利用 $\log \pi_\theta(a_t \mid o_t)$ 或其概率比，提升高 advantage 动作的概率。但 π0.6 的连续 action 由 flow matching action expert 经多步 denoising 生成，完整 action likelihood 并不容易直接计算；而真实机器人数据昂贵，也不适合每几个 gradient steps 就重新采样 on-policy data。

另一方面，真实数据并不来自单一 policy：训练集会混合 human demonstrations、旧 policy rollouts、最新 autonomous trials 和 human corrections。直接把这些数据当作同一 on-policy batch 做 PPO，既不稳定也浪费历史经验。

## Regularized / offline RL 提供的视角

在历史数据上做 policy improvement 时，目标不只是最大化 reward，还要避免策略脱离已知行为分布。若以 $\pi_{\mathrm{ref}}$ 表示收集数据的 behavior policy，KL-regularized RL 的理想改进策略可写为：

$$
\hat{\pi}(a \mid o)
\propto
\pi_{\mathrm{ref}}(a \mid o)
\exp
\left(
\frac{A^{\pi_{\mathrm{ref}}}(o,a)}{\beta}
\right)
$$

直觉是：保留像 reference policy 的动作，同时放大 advantage 更高的动作。难点是，对 flow VLA，直接把这个形式转换为可扩展的 log-probability gradient 很麻烦。

# 核心问题：如何让 flow VLA 从混合经验中提取更优行为？

RECAP 的答案是把“动作 advantage 有多大”转换为 VLA 能读懂的条件，而不让 actor 直接反传 policy gradient：

1. 用所有已有数据训练 value function，估计每一步的 progress 与 advantage。
2. 以任务相关阈值将 advantage 二值化为 `positive` / `negative`。
3. 让同一 VLA 学习普通行为分布和 positive-conditioned 行为分布；部署时请求后者。

> 核心不是让 value function 直接控制机械臂，而是让 value function 为数据打上“这个动作是否改进”的标签，再把标签交给 VLA 学习。

![](assets/pi06_fig2_tasks.png)

Fig.2 展示评估任务：折叠多种衣物、组装纸箱、制作 espresso。它们包含柔性物体、倒液体、接触丰富操作和多阶段依赖，不能只看单步成功率。

# 方法总览：RECAP 的三步循环

![](assets/pi06_algorithm1_loop.png)

Algorithm 1 可以压缩为不断重复的三件事：

1. **收集经验**：用当前 task policy 跑 autonomous trials；必要时由 human-gated DAgger 式 teleoperation 介入纠错。
2. **训练 critic**：把已有 demonstrations、rollouts、corrections 汇总，训练 value function 预测任务进度。
3. **优势条件化训练 actor**：用 critic 的 advantage 给每个 action 标注 positive / negative，训练 VLA 同时建模普通行为和优质行为。

先在大量多机器人 demonstration 上完成步骤 2、3，得到 generalist $\pi^\ast_{0.6}$；下游任务再以少量 demonstration 初始化，并进行一轮或多轮真实数据闭环。

# 方法细节：π0.6、critic 与优势条件化

## π0.6 与 π∗0.6：模型本身增加了什么？

π0.6 是 π0.5 的演进：以 Gemma 3 4B 作为 VLM backbone，action expert 从 π0.5 的 300M 扩大到 860M，并使用更多机器人平台数据。它仍保留 Knowledge Insulation：离散 FAST action token 与连续 flow action 共同训练，但 action expert 不读取离散动作 token，避免答案泄漏。

π∗0.6 是能接受 advantage 条件的 π0.6。它将文本 token：

`Advantage: positive`

或

`Advantage: negative`

插在预测的 high-level subtask 之后、离散和连续动作之前。因此该条件只调制“怎么执行动作”，不改变高层任务文本本身。

![](assets/pi06_fig3_architecture.png)

Fig.3 描述 actor 与 critic 的连接。较小的 value VLM 从同样的 observation、prompt 和 metadata 预测 value；由 value 得到的 advantage 被二值化为 indicator $I_t$，再作为 policy 的输入条件。

## 1. 分布式 value function：把成功 / 失败变成每一步的进度判断

value function 不直接回归一个标量，而是预测 $B=201$ 个 value bins 的概率分布：

$$
p_\phi(V \mid o_t, \ell)
$$

它因此是一个**分类形式的 distributional value model**：输出层是 201 类 softmax 分类，但类别不是“成功 / 失败”，而是离散化后的 return 区间。部署或计算 advantage 时，再把各 bin 的概率乘以对应 value 并求和，恢复连续标量 $V(o_t,\ell)$。

### 原理：分布式 return 预测与逐时刻监督

不只是 loss 不同，而是**预测对象、输出头和训练目标**都不同：

| | 普通 scalar value model | 本文 distributional value model |
| --- | --- | --- |
| 输出 | 一个标量 $\hat{V}(o_t,\ell)$ | 201 个 return bin 的概率分布 $p_\phi(V \mid o_t,\ell)$ |
| 监督目标 | 单个 return 数值 | return 落入哪个 bin 的类别标签 |
| 常见 loss | MSE / Huber / TD loss | 对 value-bin 的 cross-entropy |
| 可表达的信息 | 平均预期回报 | 回报的不确定性与分布形状；需要标量时再取期望 |

最后的标量 value 由分布期望得到：

$$
V(o_t,\ell)
=
\sum_{b=1}^{201}
p_\phi(V=b \mid o_t,\ell)
v(b)
$$

其中 $v(b)$ 是第 $b$ 个 bin 对应的实际 return 值。直观上，普通 critic 直接回答“预计还值多少”；distributional critic 先回答“可能落在各个进度区间的概率分别是多少”，再取平均回答前一个问题。

在 RECAP 中，这种表示尤其适合由成功 / 失败 episode 形成的高方差 return：分类目标比直接回归长程、稀疏 return 更稳定；但论文当前仍使用轨迹的 Monte Carlo return 做监督，并不是额外引入了一个复杂的 TD / Q-learning 算法。

### 一条轨迹如何变成监督标签？

对于数据集里的每个 episode、每个时刻 $t$，先计算从当前时刻到结束的 empirical return $R_t(\tau)$，再将它映射到一个 value bin $R_t^B$。训练目标是对轨迹中**每一个 observation**做 cross-entropy：

$$
\mathcal{L}_{\mathrm{value}}
=
\mathbb{E}_{\tau \sim D}
\left[
\sum_{o_t \in \tau}
H
\left(
R_t^B,
p_\phi(V \mid o_t,\ell)
\right)
\right]
$$

这是论文 Eq.1 的整理形式。一个终局成功 / 失败标签会被展开成整条轨迹上的密集监督：靠近成功终点的状态应有更高 value，早期或走向失败的状态应有更低 value。

论文先定义**每步 reward**，再计算每个时刻的 return-to-go 作为 value label：

$$
r_t =
\begin{cases}
0, & \text{任务在终点成功} \\
-C_{\mathrm{fail}}, & \text{任务在终点失败} \\
-1, & \text{其他时刻}
\end{cases}
$$

因此需要区分两种序列：

| 轨迹 | 每步 reward | 每个时刻的 return-to-go / value label |
| --- | --- | --- |
| 成功，距结束还剩 $n$ 步 | $-1, -1, \ldots, -1, 0$ | $-n, -(n-1), \ldots, -1, 0$；归一化后从接近 $-1$ 单调升至 $0$。 |
| 失败，距结束还剩 $n$ 步 | $-1, -1, \ldots, -1, -C_{\mathrm{fail}}$ | $-(n+C_{\mathrm{fail}}), \ldots, -(1+C_{\mathrm{fail}}), -C_{\mathrm{fail}}$；整条失败轨迹都会得到强负标签。 |


### 数据：从通用 demonstrations 到任务经验

| 阶段 | value model 的训练数据 | 论文披露的规模 / 做法 |
| --- | --- | --- |
| Generalist pre-training | 多任务、多机器人 demonstrations；另混入少量多模态 web 数据以减轻过拟合 | 论文描述为数万小时级 demonstration 数据。先训练 $V_{\mathrm{pre}}$，再据此训练优势条件化 generalist policy。 |
| 下游初始化 | 目标任务 demonstrations | 用目标任务数据从 $V_{\mathrm{pre}}$ 微调，建立初始 task critic。 |
| 每轮 RECAP | 目标任务迄今累计的 demonstrations、autonomous rollouts 和 human corrections | 不只使用最新一轮数据；每轮都用累计数据集重新训练 value model。 |

真实数据预算按任务不同。例如论文的多轮实验中，普通折衣每轮在 4 个机器人上收集 300 条 autonomous trajectories；纸箱组装每轮收集 600 条 autonomous trials 和 360 条 intervention trials；咖啡任务的一轮包含 414 条 autonomous 与 429 条 correction episodes。关键不是固定一套数据量，而是每个 episode 的每个时刻都会贡献 value supervision。

### 模型结构：较小的 VLM + value head

它不是从零设计的 MLP critic。论文使用与 π∗0.6 相似的多模态输入：机器人相机图像、proprioception、任务语言和 metadata；但 value model 使用更小的 **Gemma 3 670M** backbone，而非 actor 的 Gemma 3 4B backbone + 860M action expert。

$$
(o_t, \ell)
\longrightarrow
\text{670M VLM backbone}
\longrightarrow
\text{value head}
\longrightarrow
\text{201 logits}
\longrightarrow
p_\phi(V \mid o_t,\ell)
$$

value head 将 VLM 表示投影为 201 个 bin 的 logits，softmax 后得到 return distribution。它不生成 action，也不使用 action expert；只判断当前状态在给定任务下的后续进度和结局。

![](assets/pi06_fig4_value_function.png)

Fig.4 左侧成功折衣任务中，value 随进度上升；右侧失败轨迹中，撞翻滤水器时 value 明显下降。它说明 critic 提供的不只是终局成功标签，还能定位哪一段行为使任务变好或变坏。

## 2. RECAP 如何把背景中的 advantage 变成训练条件？

背景中的 $\hat{A}_t$ 是通用 n-step advantage；RECAP 的具体选择是相对 $\pi_{\mathrm{ref}}$ 计算它。$\pi_{\mathrm{ref}}$ 不是额外训练出的新 actor，而是**当前数据集的行为来源**：标准 offline RL 中，它指收集数据的 behavior policy。RECAP 的数据本来就异构，因此它更准确地是一个混合 reference distribution：

- **Generalist pre-training**：主要是人类 demonstrations 所诱导的行为分布。
- **下游 task 初始化**：目标任务 demonstrations 的行为分布。
- **后续迭代**：原 demonstrations、当前和历史 policy 的 autonomous rollouts、以及 human corrections 的混合。

因此，当前累计数据集 $D_{\pi_{\mathrm{ref}}}$ 训练出 $V^{\pi_{\mathrm{ref}}}$，而 $\hat A_t$ 判断某个已记录动作是否优于该 mixed reference 的通常预期。RECAP 这样定义 advantage，是为了复用旧 rollout 和 demonstrations：不必要求数据来自最新 actor，也不必在每次更新后立刻重新上机器人采样。

若 $\hat A_t$ 大于任务相关阈值 $\epsilon_\ell$，则：

$$
I_t
=
\mathbb{1}
\left[
A^{\pi_{\mathrm{ref}}}(o_t, a_t, \ell)
>
\epsilon_\ell
\right]
$$

这就是 advantage indicator。它将连续、带噪的 value estimate 压缩成 policy 能读取的二值条件：这一步动作是“比 reference policy 预期更好”，还是“不够好”。

人工 intervention 不按 critic 的估计处理，而是强制设为 positive。理由是人类在机器人犯错时给出的 corrective action 被视为优质示范，主要用于修复灾难性错误和扩大可探索区域。

阈值不是统一固定值：pre-training 中，每个 task 选择使约 30% demonstration 被标成 positive 的 $\epsilon_\ell$；下游 finetuning 通常选择约 40% rollout 为 positive；对已接近高成功率但仍需提速的简单折衣任务，阈值更严格，仅保留约 10% positive 样本。

## 3. 优势条件化：如何避免直接优化 flow policy 的 log probability？

RECAP 训练 policy 同时拟合无条件行为与 positive-conditioned 行为：

$$
\mathcal{L}_{\mathrm{policy}}
=
\mathbb{E}
\left[
-
\log \pi_\theta(a_t \mid o_t, \ell)
-
\alpha
\log \pi_\theta(a_t \mid I_t, o_t, \ell)
\right]
$$

这是论文 Eq.3 的简化形式。第一项让策略保持 reference data 的分布；第二项让它在 positive 条件下偏向 advantage 更高的动作。对连续 flow action，论文以 flow matching loss 近似对应的 likelihood 下界；对离散 token，仍是普通 cross-entropy。

### 连续 flow action 如何变成可训练的 likelihood 代理？

flow action chunk 没有像 Gaussian policy 那样可直接代入的 $\log \pi_\theta(a_t \mid o_t)$。RECAP 不去显式求完整 denoising ODE 的 density，而是对每个真实 action chunk $a_{t:t+H}$ 做以下变换：

1. 采样 flow 时间 $\eta \in [0,1]$ 和 Gaussian noise $\omega \sim \mathcal{N}(0,I)$。
2. 将真实动作与噪声混合，得到中间 noisy action：

   $$
   a_{t:t+H}^{\eta,\omega}
   =
   \eta a_{t:t+H}
   +
   (1-\eta)\omega
   $$

3. 将 noisy action、observation、语言、预测 subtask 和 advantage indicator 输入 action expert。它预测的目标是从真实动作指向噪声的向量 $\omega-a_{t:t+H}$。
4. 用 vector-field MSE 训练：

   $$
   \mathcal{L}_{\mathrm{flow}}
   =
   \mathbb{E}_{\eta,\omega}
   \left[
   \alpha_\eta
   \left\|
   \omega-a_{t:t+H}
   -
   f_\theta
   \left(
   a_{t:t+H}^{\eta,\omega},
   I_t,o_t,\ell,\hat{\ell}
   \right)
   \right\|_2^2
   \right]
   $$

其中 $\alpha_\eta$ 是随 noise level 变化的权重。对应论文 Eq.4 的整理形式。

论文将单步 noisy transition 视为 Gaussian，并对 $\eta,\omega$ 的随机性边缘化；由 flow matching / diffusion objective 与 ELBO 的关系，上述负 MSE 可以作为连续 action log-likelihood 的**下界代理**。因此，降低 $\mathcal{L}_{\mathrm{flow}}$ 等价于提高这个下界，而不必计算完整 flow trajectory 的精确 log probability 或 Jacobian。

最终，优势条件训练在两条输出路径上同时发生：

| 输出部分 | 如何得到 likelihood / 代理 | 如何接入 positive condition |
| --- | --- | --- |
| 离散文本与 FAST action tokens | 标准 autoregressive cross-entropy | 直接最大化 $\log p_\theta(a^\ell \mid I_t,o_t,\ell,\hat{\ell})$ |
| 连续 action chunk | 上述加权 flow matching MSE / likelihood 下界 | action expert 同样读取 $I_t$，学习 positive 与普通行为对应的不同连续动作分布 |

所以 RECAP 没有“把 flow loss 直接当作 PPO ratio”。它把 advantage 先变成条件 $I_t$，再用条件化 supervised learning 同时训练离散 token 与连续 action expert；flow loss 只承担连续动作部分的 likelihood 代理。

推理时直接输入 positive indicator，即可从优质行为条件分布采样。训练时有 30% 概率丢弃 indicator，因此也能得到无条件分布；这使模型可用 classifier-free guidance 进一步增强 positive 条件，但论文主要依靠阈值 $\epsilon_\ell$，避免高 guidance 带来的激进行为。

> 这是一种 iterated offline RL：每轮先收一批真实数据，再离线训练 actor / critic，而不是边采样边做在线 PPO。

## 4. 下游任务闭环：为什么每轮从预训练 checkpoint 再出发？

下游 task 的过程是：

1. 用 demonstrations 初始化 $D_\ell$；将所有 $I_t$ 设为 positive，得到 SFT 初始化 policy。
2. 收集 autonomous rollouts；必要时采集人工纠错。
3. 用累计数据 $D_\ell$ 从预训练 value checkpoint 微调 critic。
4. 用更新后的 indicator，从预训练 policy checkpoint 微调 actor。

论文特意不从上一轮 actor / critic 继续 finetune，而是每轮都从 pre-trained checkpoint 出发。这样能降低多轮迭代的 drift，代价是每轮需要重新训练更多步骤。

# 实验：RECAP 是否真的提高了真实任务表现？

任务包括：

- **Laundry**：普通 T-shirt / shorts，及包含衬衫、牛仔裤、毛衣等 11 类衣物的 diverse laundry。
- **Espresso**：取 portafilter、磨豆、填压、装机、取杯、萃取并端出。
- **Box assembly**：将平纸箱折成盒、贴标签并放入 crate。

核心指标有两个：

1. **Success rate**：人类标注 episode 是否按质量标准完成。
2. **Throughput**：每小时成功完成数，同时惩罚慢和失败，因此更接近真实部署价值。

![](assets/pi06_fig7_8_results.png)

Fig.7 / 8 显示 RECAP 的完整阶段均有贡献：

- RL 预训练的 $\pi^\ast_{0.6}$ 已优于纯监督预训练 π0.6。
- 离线 RL + SFT 是强起点，但加入真实 rollout 与纠错后的最终 RECAP 更强。
- 对 diverse laundry 和 espresso，最终模型的 throughput 超过离线 RL + SFT 的两倍，failure rate 约减半。
- 除 diverse laundry 外，最终模型在其余任务上的 success rate 均超过 90%；纸箱任务的所有子步骤也更稳定。

## 多轮经验是否继续有收益？

![](assets/pi06_fig9_10_iterations.png)

Fig.9 / 10 比较的不是不同算法，而是**同一 π∗0.6 policy 在 RECAP 不同迭代阶段的配置**：

| 图中标签 | 训练数据与配置 | 它回答什么 |
| --- | --- | --- |
| `π∗0.6 OfflineRL Pretrain`（绿色） | 只完成 generalist offline RL pre-training；尚未做目标任务 SFT，也未收集该任务的 on-robot experience | 通用 value / advantage 预训练本身能带来多少迁移能力。 |
| `π∗0.6 (i=0)`（浅黄色） | 从 offline-RL pretrained checkpoint 出发，只用该目标任务的 demonstrations 做 SFT；所有 demonstration 的 indicator 固定为 positive | 没有真实 rollout 经验时，task-specific imitation 初始化能达到什么水平。 |
| `π∗0.6 (i=1)`（黄色） | 在 $i=0$ policy 的真实执行数据加入累计数据集后，重新训练 critic 与 advantage-conditioned policy | 第一轮 RECAP 的增益。 |
| `π∗0.6 (i=2)`（深黄色） | 再加入第二轮经验；训练时使用 demonstrations 加上前两轮的累计数据 | 多轮经验是否继续改善。 |

两项任务的数据收集配置不同：

- **Laundry (T-shirts and Shorts)**：只用 autonomous rollouts，不进行人类纠错；每轮在 4 个机器人上收集 300 条轨迹。
- **Box Assembly**：每轮收集 600 条 autonomous trials 和 360 条 expert intervention trials，因为长程装配更需要人类处理高风险失败和探索盲区。

**Fig.9 的读法。** 横轴是上述四个训练阶段，纵轴是 throughput（每小时成功完成数）。折衣约从 16 次 / 小时提升到 33、42、60；纸箱装配约从 1.4 提升到 9.8、8.4、13.2。纸箱在 $i=1$ 的暂时下降说明新收集数据不保证单调增益，但第二轮后显著超过初始化。

**Fig.10 的读法。** 横轴同样按 pretrain、$i=0$、$i=1$、$i=2$ 分组，纵轴是 success rate。折衣在 $i=0$ 已接近 90% 成功，后两轮提升有限，因此 Fig.9 中后续主要表现为速度提升；纸箱每个组内还按“取纸板、折盒、贴标签、入箱”等子步骤分别报告成功率，多个 RECAP 迭代后各子步骤才更一致地接近高成功率。

## 为什么不用 AWR 或 PPO？

![](assets/pi06_fig11_12_extraction.png)

Fig.11 使用相同 on-robot data 比较 policy extraction：

- **AWR** 能得到可接受 success rate，但 policy 更慢，throughput 明显低。
- **PPO** 必须使用很小的 trust region 才能在 off-policy 数据上稳定，却无法带来同等改进。
- **RECAP** 的 advantage conditioning 在吞吐上最好，因为它既保留全部数据，又不要求对 flow VLA 执行高方差 / 难校准的 policy-gradient 更新。

Fig.12 展示更细粒度的能力：在故意让衣领容易朝下的严格折衣任务中，收集两轮、每轮 600 条轨迹后，RECAP 达到约 97% success。这说明它不仅能整体提高指标，也能用相对有限的数据移除特定 failure mode。

# 优点、局限与工程启发

### 优点

- **绕过 flow policy 的直接 RL 难题**：将 advantage 变为条件输入，使 policy improvement 可通过 VLA 熟悉的 supervised objective 完成。
- **用全量经验学习**：不必像筛选式 regression 那样大量丢弃低 advantage 数据；失败轨迹仍能教模型什么是 negative behavior。
- **适配真实机器人工作流**：自主 rollout 解决细节优化，人工干预修复高风险错误，二者互补。
- **优化实际吞吐而非单纯成功率**：对于真实产线或服务场景，速度与连续稳定运行同样重要。

### 局限

- reward、人工成功标注、intervention 和 reset 仍依赖人，系统尚未完全自主。
- 探索本身较贪心：主要依赖 policy 随机性和人类纠错，无法主动发现数据中从未出现过的解法。
- 是 batch 式 iterated offline update，不是实时并行的 online RL loop。
- value function 采用对 behavior policy 的 Monte Carlo 估计，简单可靠，但不如完整 off-policy Q-learning 高效。
- positive indicator 的正确性受 value error、任务阈值和人类 correction 质量影响。

### 对工程的启发

1. 先记录**完整失败轨迹**，不要只保存成功 demonstration；失败数据是优势对比的来源。
2. 让人类介入集中处理 catastrophic failure，而不是试图用人类纠正每个细节；速度和细微质量可由 rollout 数据继续优化。
3. 每个 task 要有可比较的 reward / 成功标准，并按 task length 归一化 value，避免长任务天然被判为坏。
4. 监控 throughput、success rate、value calibration、positive 样本比例和 correction 率；只看 success rate 会遗漏“变慢但更保守”的退化。

# 总结

π∗0.6 / RECAP 提供了一条面向真实机器人的务实 RL 路线：critic 先把稀疏成功 / 失败经验转为逐步 advantage，再将 advantage 变为条件，训练 VLA 在请求 positive 条件时复现更优行为。它的价值不在于证明机器人可以完全自主探索，而在于证明大型 flow VLA 能在 demonstrations、真实 rollout 与人工纠错混合的数据上，稳定地提升速度、成功率和特定失败模式。

## 索引信息

> 类别：论文笔记 / 机器人与 VLA  
> 索引标签：#Pi06 #RECAP #VLA #OfflineRL #AdvantageConditioning #FlowMatching #RobotLearning
