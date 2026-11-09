> πRL 解决的不是“如何让 VLA 再做一次 PPO”，而是 flow-based VLA 的动作本身没有可直接用于 PPO 的概率。论文通过给 denoising 过程建立随机、可计概率的中间步骤，让 π0 / π0.5 终于能从环境反馈中继续改动作。

# 论文概览

**πRL: Online RL Fine-tuning for Flow-based Vision-Language-Action Models**  
作者：Kang Chen 等  
机构：清华大学、北京大学、中科院自动化所、CMU、Infinigence AI、智源研究院  
本地 PDF：`raw/$π_texttt{RL}$ Online RL Fine-tuning for Flow-based Vision-Language-Action Models.pdf`

资源：[arXiv](https://arxiv.org/abs/2510.25889) · [PDF](https://arxiv.org/pdf/2510.25889) · [Code](https://github.com/RLinf/RLinf) · [RLinf 文档](https://rlinf.readthedocs.io/en/latest/rst_source/publications/pi_rl.html)

这篇论文讨论一个很具体的问题：π0、π0.5 这类 VLA 用 flow matching 一步步生成连续动作 chunk，表现强，却不能像自回归或 Gaussian policy 那样直接计算动作概率。因此，常规 PPO 不知道该如何计算新旧 policy 的 probability ratio。

πRL 提供两条解法：

1. **Flow-Noise**：给每个 denoising step 加上可学习噪声，将一条 action denoising path 变成显式 Gaussian transitions。
2. **Flow-SDE**：把确定性的 ODE sampler 改写为等边缘分布的 SDE，再将 denoising 和环境交互写成两层 MDP。

![](assets/pirl_fig1_overview.png)

Fig.1 概括了整条路线：预训练得到通用 VLA，目标任务少量 SFT 给出初始能力，再用 simulator 的 reward 做 RL。重点不是取代 SFT，而是让策略在已有技能上通过试错修正动作。

# 为什么 flow-based VLA 很难接 online RL？

在线 RL 的基本操作是：policy 采样动作，环境给 reward，算法提高高 advantage 动作的概率。以 PPO 为例，更新依赖新旧 policy 对同一动作的概率比。

对于自回归 action token，概率是 token conditional probability 的连乘；对于 Gaussian policy，均值和方差直接定义了连续动作密度。两者都能清楚回答：**这个动作在当前 policy 下有多大概率？**

flow-based VLA 不是直接输出动作密度，而是从动作噪声出发，经多个 denoising step 产生一段未来动作。给定 observation 和初始噪声，原始 sampler 是确定性的：

$$
dA^\tau = v^\tau d\tau
$$

其中 $A^\tau$ 是 denoising 时间 $\tau$ 的中间 action chunk，$v^\tau$ 是模型给出的速度场。ODE 没有随机采样，也没有一步可直接评估的 action likelihood。

> 瓶颈有两个：确定性 ODE 缺乏探索；最终 action 是多步积分的结果，难以稳定计算其 log-likelihood。

# 先建立正确的心智模型：VLA 在生成什么？

在环境时间 $t$，VLA 接收 observation $o_t$：多视角图像、语言指令和 proprioception。它一次预测的不是一个控制量，而是 action chunk：

$$
A_t = [a_{t,0}, a_{t,1}, \ldots, a_{t,H-1}]
$$

其中 $H$ 是动作预测 horizon。VLM 负责把视觉和语言压成条件表示，action expert 负责把 Gaussian noise 逐步变成这段动作。

Conditional Flow Matching 的训练目标是让模型的速度场接近从噪声到真实动作的目标方向：

$$
\mathcal{L}_{\mathrm{CFM}}
=
\mathbb{E}
\left[
\left\|
v_\theta(A_t^\tau, o_t)
-
u(A_t^\tau \mid A_t)
\right\|_2^2
\right]
$$

对应论文 Eq.3。这里 $A_t^\tau$ 是将真实动作与噪声线性插值后的中间状态：

$$
A_t^\tau = \tau A_t + (1-\tau)\epsilon,
\qquad
\epsilon \sim \mathcal{N}(0, I)
$$

当 $\tau=0$，它几乎是纯噪声；当 $\tau=1$，它就是目标动作。推理时从 $A_t^0$ 采样，再沿速度场走到 $A_t^1$：

$$
A_t^{\tau+\delta}
=
A_t^\tau
+
v_\theta(A_t^\tau, o_t)\delta
$$

这解释了为什么它擅长表示复杂连续动作，但也解释了为什么 PPO 不好直接用：PPO 想评估最终动作 $A_t^1$ 的概率，模型给出的却是一条确定性的生成轨迹。

# 方法总览：把 denoising 变成 RL 可处理的轨迹

![](assets/pirl_fig2_noise_injection.png)

Fig.2 的关键不是 VLM 或 action expert 的主体结构，而是 **noise injection**。πRL 不要求重新设计 VLA；它只在 action expert 的每个 denoising transition 上建立随机 Gaussian policy。

![](assets/pirl_fig3_mdp_formulations.png)

Fig.3 对应两条方案：

- **Flow-Noise / one-layer MDP**：环境 action 仍是一整条 denoising path；路径内各 step 的概率显式可算。
- **Flow-SDE / two-layer MDP**：每个 denoising step 都是 inner MDP 的 action，最终 denoised action 才进入 environment outer MDP。

两者都把原本的“黑盒采样器”改写为“有随机转移概率的 policy”，因而都可以接 PPO。

# 核心方法

## Flow-Noise：学习该加多少探索噪声

Flow-Noise 把 denoising 的一步 transition 写为 Gaussian：

$$
p(A^{\tau+\delta} \mid A^\tau, o)
=
\mathcal{N}(\mu^\tau, \Sigma^\tau)
$$

均值沿用原来 Euler 更新，方差交给额外 noise network：

$$
\mu^\tau = A^\tau + v^\tau \delta
$$

$$
\Sigma^\tau = \operatorname{diag}(\sigma_{\theta'}^2)
$$

对应论文 Eq.4。$\sigma_{\theta'}$ 的输入是当前 noisy action 和 observation；训练时它与 velocity network 一起学习，评估时被丢弃，因此最终 policy 仍可用确定性 sampler 执行。

rollout 时，下一步不是直接取均值 $\mu^\tau$，而是从这一步 Gaussian transition 实际采样：

$$
A^{\tau+\delta}
=
\mu^\tau
+
\sigma_{\theta'}(A^\tau, o)\epsilon,
\qquad
\epsilon \sim \mathcal{N}(0, I)
$$

这一步是 Flow-Noise 的探索来源：$\sigma_{\theta'}$ 越大，围绕 Euler 更新均值的探索范围越大；同时，已采样的 $A^{\tau+\delta}$ 又会进入下一步 denoising。

一旦每一步都是 Gaussian，整条轨迹的 likelihood 就可分解：

$$
\log \pi(A \mid o)
=
\log \pi(A^0 \mid o)
+
\sum_{k=0}^{K-1}
\log \pi(A^{\tau_{k+1}} \mid A^{\tau_k}, o)
$$

对应论文 Eq.5 的等价展开。这里不是估最终动作密度，而是估整条随机 denoising path 的联合概率；这正是 PPO 所需的可微 log probability。

**优点**：直接将 likelihood 问题变成若干 Gaussian likelihood。  
**代价**：需要额外 noise network，并且 one-layer MDP 为算 likelihood 仍会重算完整 denoising path。

## Flow-SDE：固定噪声、两层 MDP 与更高效的 rollout

Flow-SDE 不学习噪声，而是从 probability-flow ODE 和 SDE 的关系出发，把原本确定的 flow sampler 改成带扩散项的 sampler：

$$
dA^\tau
=
\left(
v^\tau
-
\frac{1}{2}g(\tau)^2
\nabla \log q_\tau(A^\tau)
\right)d\tau
+
g(\tau)dw
$$

对应论文 Eq.7。它的目标不是随意给 ODE 加噪声，而是构造一条**会探索、但在每个 denoising 时刻仍保持原 flow 分布**的随机轨迹。

| 变量 | 含义 | 在机器人动作生成中的直觉 |
| --- | --- | --- |
| $A^\tau$ | denoising 时间 $\tau$ 的中间 action chunk | 尚未完成的动作草稿；$\tau=0$ 时接近噪声，$\tau=1$ 时是待执行动作。 |
| $\tau$ | flow denoising 的连续时间，范围为 $[0,1]$ | 不等于环境交互时间 $t$；一次环境决策内会经历多个 $\tau$。 |
| $v^\tau$ | velocity field，简写自 $v_\theta(A^\tau,o)$ | 模型认为当前动作草稿应往哪个方向修改。 |
| $q_\tau(A^\tau)$ | 时刻 $\tau$ 的中间动作边缘概率密度 | 所有可能的动作草稿在该 denoising 时刻如何分布；论文为简洁省略了 observation $o$ 的条件。 |
| $\nabla\log q_\tau(A^\tau)$ | $q_\tau$ 的 score | 指向该分布局部高密度区域的方向，用来校正扩散噪声对总体分布的扰动。 |
| $w$ | Wiener process，也称 Brownian motion | 连续时间的标准随机过程；可把它看成持续生成随机扰动的“噪声源”。 |
| $dw$ | Wiener process 在极小时间 $d\tau$ 内的增量 | 实际加到动作上的随机量；离散时等价于 $\sqrt{\delta}\epsilon$，其中 $\epsilon$ 来自标准 Gaussian。 |
| $g(\tau)$ | diffusion coefficient / noise schedule | 控制 $dw$ 被放大多少，即当前 denoising step 的探索强度。 |

把公式拆成三部分看：

1. **$v^\tau d\tau$：原来的去噪方向。** $v^\tau$ 是 flow model 给出的速度场；如果只保留这一项，给定 $A^0$ 后每次都会沿同一条 ODE 路径走到动作。
2. **$g(\tau)dw$：探索噪声。** $g(\tau)$ 是 noise schedule，决定时间 $\tau$ 上探索有多强；$dw$ 是 Wiener process 的微小随机增量。离散成一步时，它对应 $g(\tau)\sqrt{\delta}\epsilon$，其中 $\epsilon$ 来自标准 Gaussian。因此同一个中间动作会采样到多个相近的后续动作。
3. **$-\frac{1}{2}g(\tau)^2\nabla \log q_\tau(A^\tau)d\tau$：分布修正项。** $q_\tau(A^\tau)$ 是时刻 $\tau$ 的动作中间状态分布，$\nabla \log q_\tau(A^\tau)$ 是它的 score。直接加噪会把分布无控制地扩散；这一项抵消扩散对边缘分布的影响，使 SDE 在每个 $\tau$ 的分布与原 probability-flow ODE 对齐。

因此，ODE 与 SDE 的关系是：**ODE 决定“正确分布从噪声走向动作”的主方向；SDE 在不改变该时刻总体分布的前提下，为单条轨迹加入可用于 RL 的随机探索。**

论文不直接计算 score network，而是用已训练的 velocity field 将 score 改写，并设置：

$$
\sigma_\tau
=
a\sqrt{\frac{\tau}{1-\tau}}
$$

得到实际使用的 flow SDE：

$$
dA^\tau
=
\left[
v^\tau
+
\frac{\sigma_\tau^2}{2\tau}
\left(
A^\tau + (1-\tau)v^\tau
\right)
\right]d\tau
+
\sigma_\tau dw_\tau
$$

对应论文 Eq.8。离散后，transition 仍是显式 Gaussian，因此也可计算 log probability。

### 为什么还要两层 MDP？

Flow-SDE 把状态定义为当前 observation 与当前 denoising action state 的组合：

$$
\bar{s}_t^\tau
=
(o_t, A_t^\tau)
$$

当 $\tau$ 尚未到终点时，policy 的 action 是下一个 denoised action；reward 为零，observation 不变。只有 $A_t^1$ 生成完毕时，机器人执行它、环境才转移并给 reward。

这可以理解为：

1. **inner MDP**：在固定 observation 下，逐步“写完”一个 action chunk。
2. **outer MDP**：将写完的 chunk 交给机器人，得到新 observation 和 task reward。

这样，PPO 不再面对不可解的 $\log \pi(a_t \mid s_t)$，而面对 Gaussian transition 的 $\log \pi(\bar{a}_t^\tau \mid \bar{s}_t^\tau)$。

完整 two-layer MDP 会让 horizon 乘上 denoise steps。论文的 **hybrid ODE-SDE sampling** 每次只随机挑一个 denoising time 做 SDE action，其余步骤交给确定性 ODE wrapper 完成，因而保留探索和可计概率，同时缩短训练轨迹。

## PPO、action chunk 与 critic

一个 action chunk 被视为一个 macro-step，chunk reward 是其中每个执行动作 reward 的总和：

$$
R_t
=
\sum_{j=0}^{H-1} r_{t,j}
$$

论文用 GAE 估计 advantage，并用标准 PPO clipped objective 更新。关键变化不是 PPO 本身，而是 ratio 的分子、分母改为 Flow-Noise 的完整 denoising path 或 Flow-SDE 的 Gaussian inner transition。

训练时冻结 VLM，只训练约 300M 参数的 action expert 与 critic：这样降低显存压力，也符合论文的经验——当前 RL 的主要贡献在 action-level refinement，而非重写视觉语言表征。

![](assets/pirl_fig4_critic_placement.png)

Fig.4 解释 critic placement。π0 的 proprioception 进入 action expert，critic 必须同时处理 state 与 noisy action；π0.5 将 state 融入 VLM prompt，因此 critic 可直接接 VLM output。论文发现后者的 value loss 和 explained variance 更好，但为保持 state-value 定义，π0 仍采用 action-expert-side critic。

## 设计选择总结

| 设计 | 它解决什么 | 代价 / 取舍 |
| --- | --- | --- |
| Flow-Noise | 给每个 denoising step 赋予可学习 Gaussian transition，联合 likelihood 可算 | 多一个 noise network；重算完整 path 可能不省时 |
| Flow-SDE | 固定噪声带来探索，ODE-to-SDE 给出可计概率 transition | 噪声与离散化会引入 rollout 偏差 |
| Two-layer MDP | 显式连接 denoising 与 environment reward | horizon 变长，训练更重 |
| Hybrid rollout | 缩短 two-layer MDP 的有效长度 | 只是一种简单混合策略，仍有加速空间 |
| Freeze VLM | 减少 RL 显存和优化难度 | 视觉 OOD 的适应能力受限 |

# 实验：它到底证明了什么？

论文在 LIBERO、ManiSkill、MetaWorld、CALVIN 上评估 π0 / π0.5。前两者更偏 success rate，CALVIN 同时看多子任务链的完成长度，MetaWorld 检查多 skill 范围；跨 benchmark 的绝对分数不能直接比较。

![](assets/pirl_table1_main_results.png)

Table 1 的结论非常直接：few-shot SFT 后再做 πRL，在四个 benchmark 上都有显著 ID 提升。

- π0：平均 success rate 从 51.1 提升至 80.3。
- π0.5：从 55.6 提升至 86.6（Flow-SDE）。
- LIBERO：π0.5 few-shot SFT 为 77.1，Flow-Noise 后为 98.3。
- ManiSkill：π0.5 从 40.1 提升到 90.9。

更值得看的是 LIBERO-Long：π0.5 的 few-shot SFT 是 43.9，RL 后达到 94.0；这说明 RL 特别有助于修正长程执行中的累计动作误差。

![](assets/pirl_fig5_ood_eval.png)

Fig.5 展示了 OOD 边界。CALVIN 的 ABC → D 和 ManiSkill 的视觉、执行变化中，RL 收益能部分保留；但 MetaWorld ML45 的新任务目标上，OOD 曲线不稳定。

> 论文支持的结论是“RL 提升动作层面的鲁棒性”，不是“RL 自动获得新的任务语义”。

![](assets/pirl_table9_ppo_grpo.png)

Table 9 中，PPO 在 LIBERO 上优于 GRPO：π0 平均 96.0 对 90.0，π0.5 平均 97.9 对 91.5。作者的证据指向同一个解释：长程、稀疏 reward 的 flow policy 更新里，critic 提供的 value baseline 仍然重要。

# 消融：哪些工程选择不能随便改？

![](assets/pirl_fig7_mdp_ablation.png)

**MDP 形式。** Fig.7 显示 one-layer、two-layer、hybrid two-layer 的最终成功率接近；hybrid two-layer 的 update time 是 428.6s，低于标准 two-layer 的 814.2s。one-layer 不一定更快，因为它需要回看完整 denoising path 才能计算 likelihood。

![](assets/pirl_fig8_noise_ablation.png)

**固定噪声还是可学习噪声。** Fig.8 的最终表现相近。该实验把 learnable noise 的 entropy bonus 设为零，因此说明在噪声规模被控制后，两种注入路线都可工作；核心不是“噪声是否可学”，而是探索尺度是否合适。

![](assets/pirl_table2_hyperparams.png)

![](assets/pirl_fig9_noise_level.png)

![](assets/pirl_fig10_denoise_step.png)

![](assets/pirl_fig11_chunk_size.png)

**超参数的三个结论。**

1. **噪声过小不等于更稳定。** $a=0.2$ 时探索不足且 clipped fraction 高，反而容易产生大梯度和不稳定更新；$a=0.5$、$a=0.8$ 更平衡。
2. **denoise step 太少会损坏 ODE-to-SDE 近似。** $K=1$ 时 stochastic rollout 明显变差；增大 $K$ 改善近似，却增加训练长度和计算。
3. **action chunk 不能盲目增大。** 大 chunk 可能提高 SFT 的初始表现，却减少与环境交互次数，让 reward assignment 更模糊，Fig.11 中 explained variance 随之变差。

# 工程含义与局限

论文在 RL 阶段冻结 VLM。附录中的 LoRA 实验表明，在 LIBERO 这类视觉变化有限的环境中，解冻 VLM 没有明显收益，且要用更保守配置才稳定。相应地，ManiSkill visual OOD 的收益小于 ID，也提示视觉 grounding 不是这套 action-only RL 的强项。

SIMPLER 中，π0 的平均成功率从 67.2 提升到 86.7；Real2Sim2Real 实验中，20 条 demonstration 初始化、100 次 RL 后，真实机器人 zero-shot pick-and-place 达到 40% 成功率，而 SFT baseline 未完成任务。GR00T N1.5 上，Flow-SDE + PPO 将 LIBERO 平均成功率从 52.5 提升到 89.9，说明该思路不只适用于 π0 系列。

但应保持边界感：

- **online RL 仍然样本低效**，论文当前依赖 sim-to-real，而非真实环境中大规模在线试错。
- **SDE 注噪本身有 distribution shift**，即使边缘分布理论等价，有限 denoise steps 下仍存在离散误差。
- **语义 OOD 仍弱**，模型能更稳地完成相近任务，但不能稳定迁移到新 task objective。
- **reward 与 simulator 是前提**，SFT checkpoint 若没有基本成功率，稀疏 reward 很难形成有效学习信号。

# 总结

πRL 为 flow-based VLA 补上了 online RL 的概率接口。Flow-Noise 把 denoising path 改成由可学习噪声控制的 Gaussian chain；Flow-SDE 用 ODE-to-SDE、two-layer MDP 和 hybrid rollout，让探索、log-likelihood 与环境 reward 进入同一个优化框架。

最有说服力的证据是：few-shot π0 / π0.5 在四个 benchmark 上大幅超过 SFT，且在 CALVIN 与 ManiSkill 的部分 OOD 条件下保留收益。它最大的限制也很清楚：当前主要改进动作执行与纠错，而不是解决跨任务语义泛化或真实世界 RL 的样本效率。

## 索引信息

> 类别：论文笔记 / 强化学习 / 机器人与 VLA / 在线强化学习  
> 索引标签：#VLA #机器人 #强化学习 #FlowMatching #PPO #πRL
