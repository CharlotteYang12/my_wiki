# RL 基础公式：从 Reward、Value 到 PPO 与 GRPO

> 从 MDP、return、Bellman equation 和 policy gradient 开始，逐步推到 baseline、GAE、importance ratio、PPO clipping，再说明 GRPO 如何用同题 group reward 代替 learned critic。

本文参考 Lilian Weng 的 [A (Long) Peek into Reinforcement Learning](https://lilianweng.github.io/posts/2018-02-19-rl-overview/) 组织基础概念，但把终点收窄到 PPO / GRPO：经典 DP、SARSA、DQN、A3C 只保留理解主线所需的接口。

## 从 MDP 开始统一符号

一个折扣 Markov Decision Process（MDP）写成

$$
\mathcal M=(\mathcal S,\mathcal A,P,r,\gamma,\rho_0),
$$

其中：

- $s_t\in\mathcal S$：状态；
- $a_t\in\mathcal A$：动作；
- $P(s_{t+1}\mid s_t,a_t)$：环境转移；
- $r_t=r(s_t,a_t,s_{t+1})$：即时奖励；
- $\gamma\in[0,1]$：折扣因子；
- $\rho_0$：初始状态分布；
- $\pi_\theta(a_t\mid s_t)$：参数为 $\theta$ 的策略。

### Markov 性与环境模型

Markov 性不是说“环境没有历史”，而是说当前状态已经包含预测未来所需的信息：

$$
\Pr(s_{t+1},r_t\mid s_0,a_0,\dots,s_t,a_t)
=
\Pr(s_{t+1},r_t\mid s_t,a_t).
$$

若当前 observation 没有包含足够历史，它就不一定是 Markov state；可以用 history、RNN hidden state 或 belief state 补足。

更一般地，环境可用联合核描述：

$$
p(s',r\mid s,a)
=
\Pr(s_{t+1}=s',r_t=r\mid s_t=s,a_t=a).
$$

转移核和期望奖励分别是

$$
P(s'\mid s,a)=\sum_r p(s',r\mid s,a),
$$

$$
r(s,a)
=
\mathbb E[r_t\mid s_t=s,a_t=a].
$$

本文为简洁常写 $r(s,a,s')$，可理解为给定一次转移后的确定奖励或条件期望。$\mathcal S,\mathcal A$ 用大写花体，因为它们是状态/动作**集合**；$s,a,r$ 是具体变量或函数值，所以用小写。

### 先看方法地图

| 维度 | 类型 | 学什么 | 代表 |
| --- | --- | --- | --- |
| 是否使用环境模型 | model-based | 已知或学习 $P,r$，再规划 | Dynamic Programming、MCTS、world model |
| 是否使用环境模型 | model-free | 不显式依赖完整 $P,r$ | Q-learning、PPO、GRPO |
| 直接优化对象 | value-based | 学 $V/Q$，再选高价值动作 | SARSA、Q-learning、DQN |
| 直接优化对象 | policy-based | 直接学 $\pi_\theta(a\mid s)$ | REINFORCE |
| 直接优化对象 | actor-critic | actor 学 policy，critic 学 $V/Q$ | A2C/A3C、PPO |
| 数据来自谁 | on-policy | 数据由当前或非常接近当前的策略生成 | PPO、GRPO |
| 数据来自谁 | off-policy | 可使用其他 behavior policy / replay buffer 的数据 | Q-learning、DQN、SAC |

PPO / GRPO 是 model-free、policy-gradient、近似 on-policy 方法。PPO 会对同一批 rollout 做若干 epoch 更新，但 clip / KL 正是为了防止更新后的 policy 离采样 policy 太远；这不等于可以像 DQN 一样长期复用任意旧 replay。

一条长度为 $T$ 的轨迹是

$$
\tau=(s_0,a_0,r_0,s_1,a_1,r_1,\dots,s_T).
$$

它在策略 $\pi_\theta$ 下的概率为

$$
p_\theta(\tau)
=
\rho_0(s_0)
\prod_{t=0}^{T-1}
\pi_\theta(a_t\mid s_t)
P(s_{t+1}\mid s_t,a_t).
$$

策略只控制其中的 $\pi_\theta$；环境转移 $P$ 通常不可微，也不依赖 $\theta$。

### Return 与优化目标

从时刻 $t$ 开始的折扣回报：

$$
G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k}.
$$

强化学习希望最大化期望回报：


$$
J(\theta)
=
\mathbb E_{\tau\sim\pi_\theta}[G_0].
$$

这里不是分别对每个时间步求期望，而是对策略产生的**整条轨迹** $\tau$ 求期望。更完整地写：

$$
J(\theta)
=
\mathbb E_{\tau\sim p_\theta(\tau)}[G_0]
=
\sum_\tau p_\theta(\tau)
\left(
\sum_{t=0}^{T-1}\gamma^t r_t
\right).
$$

期望覆盖初始状态、每一步策略采样的动作、环境状态转移，以及由此产生的所有可能轨迹。各时间步已经包含在

$$
G_0=\sum_{t=0}^{T-1}\gamma^t r_t
$$

的内部求和里。利用期望的线性性，也可以交换求和与期望：

$$
J(\theta)
=
\sum_{t=0}^{T-1}
\gamma^t
\mathbb E_{\tau\sim p_\theta(\tau)}[r_t].
$$

所以准确顺序是：**先在一条轨迹内部累加各时间步奖励，再对所有可能轨迹取期望。**

episodic 数学题或 LLM RLVR 常只有最终奖励 $R(\tau)$，中间 token reward 为零，此时

$$
G_t=\gamma^{T-t-1}R(\tau).
$$

若取 $\gamma=1$，同一回答内所有 token 最终看到相同的 outcome reward，但它们的 policy gradient 仍分别通过各自的 log-probability 进入更新。

## Value、Q 与 Bellman 方程

在固定策略 $\pi$ 下：

$$
V^\pi(s)
=
\mathbb E_\pi[G_t\mid s_t=s],
$$

$$
Q^\pi(s,a)
=
\mathbb E_\pi[G_t\mid s_t=s,a_t=a].
$$

因为 return 可以递归拆成

$$
G_t=r_t+\gamma G_{t+1},
$$

代入 $V^\pi$ 的定义并使用全期望公式：

$$
\begin{aligned}
V^\pi(s)
&=\mathbb E_\pi[G_t\mid s_t=s]\\
&=\mathbb E_\pi[r_t+\gamma G_{t+1}\mid s_t=s]\\
&=\mathbb E_\pi[r_t+\gamma V^\pi(s_{t+1})\mid s_t=s].
\end{aligned}
$$

这就是 Bellman equation 的核心：**当前价值 = 当前奖励 + 下一状态价值的折扣期望**。展开动作和状态的采样后，两者满足 Bellman expectation equation：

$$
V^\pi(s)
=
\mathbb E_{\substack{a\sim\pi(\cdot\mid s)\\s'\sim P(\cdot\mid s,a)}}
\left[r(s,a,s')+\gamma V^\pi(s')\right],
$$

$$
Q^\pi(s,a)
=
\mathbb E_{s'\sim P(\cdot\mid s,a)}
\left[
r(s,a,s')
+\gamma\mathbb E_{a'\sim\pi(\cdot\mid s')}Q^\pi(s',a')
\right].
$$

并且

$$
V^\pi(s)=\mathbb E_{a\sim\pi(\cdot\mid s)}[Q^\pi(s,a)].
$$

最优价值满足 Bellman optimality equation：

$$
V^\star(s)=\max_a Q^\star(s,a),
$$

$$
Q^\star(s,a)
=
\mathbb E_{s'}
\left[
r(s,a,s')
+\gamma\max_{a'}Q^\star(s',a')
\right].
$$

这条式子导向 Q-learning；PPO / GRPO 则从 policy gradient 出发。

### Advantage 为什么是 $Q-V$

定义

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
$$

由于 $V^\pi(s)$ 是当前策略在状态 $s$ 下所有动作价值的平均，

$$
\mathbb E_{a\sim\pi(\cdot\mid s)}[A^\pi(s,a)]=0.
$$

因此 advantage 只表达“动作 $a$ 相对当前策略平均动作好多少”，而不受状态本身容易拿高分还是低分影响。

## 从期望回报推导 Policy Gradient

前面的 value-based 方法先估计 $V/Q$，再从价值中选动作。Policy Gradient 改为直接参数化策略

$$
\pi_\theta(a\mid s),
$$

并用 gradient ascent 最大化它产生的期望回报。直觉上，我们希望增加“带来高回报的动作”的概率；下面的推导说明这个直觉为什么最终变成

$$
\nabla_\theta\log\pi_\theta(a\mid s)\times Q^\pi(s,a).
$$

### 1. 目标函数依赖的是整条轨迹

从初始状态出发，策略的优化目标是

$$
J(\theta)
=
\mathbb E_{\tau\sim p_\theta(\tau)}[G_0]
=
\sum_\tau p_\theta(\tau)G_0(\tau).
$$

这里 $\theta$ 不直接出现在 reward $G_0(\tau)$ 中，而是通过轨迹分布 $p_\theta(\tau)$ 改变“哪些轨迹更可能被采到”。困难在于，环境转移可能不可微，而且状态访问分布也会随策略变化。

关键做法不是对环境求导，而是对**采样概率**求导。

### 2. Likelihood-ratio trick：把概率梯度变成 log-probability 梯度

对目标求导：

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=
\sum_\tau \nabla_\theta p_\theta(\tau)G_0(\tau)\\
&=
\sum_\tau
p_\theta(\tau)
\nabla_\theta\log p_\theta(\tau)
G_0(\tau)\\
&=
\mathbb E_{\tau\sim p_\theta}
\left[
G_0(\tau)\nabla_\theta\log p_\theta(\tau)
\right].
\end{aligned}
$$

第二行使用了

$$
\nabla_\theta p_\theta(\tau)
=
p_\theta(\tau)\nabla_\theta\log p_\theta(\tau).
$$

它的价值在于：即使 reward 和环境不可微，只要策略的 log-probability 可微，就能用采样轨迹估计梯度。

### 3. 为什么梯度只剩策略项

轨迹概率可以分解为

$$
p_\theta(\tau)
=
\rho_0(s_0)
\prod_{t=0}^{T-1}
\pi_\theta(a_t\mid s_t)
P(s_{t+1}\mid s_t,a_t).
$$

取对数后，连乘变成连加：

$$
\log p_\theta(\tau)
=
\log\rho_0(s_0)
+
\sum_{t=0}^{T-1}
\left[
\log\pi_\theta(a_t\mid s_t)
+
\log P(s_{t+1}\mid s_t,a_t)
\right].
$$

初始分布 $\rho_0$ 和环境转移 $P$ 不依赖策略参数 $\theta$，所以

$$
\nabla_\theta\log p_\theta(\tau)
=
\sum_{t=0}^{T-1}
\nabla_\theta\log\pi_\theta(a_t\mid s_t).
$$

因此：

$$
\nabla_\theta J(\theta)
=
\mathbb E_\tau
\left[
G_0
\sum_{t=0}^{T-1}
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\right].
$$

这一步解释了 model-free policy gradient 为什么不需要知道 $P$：环境决定采到什么数据，但求导时不需要环境模型。

### 4. Causality：动作只应归因于它之后的奖励

上式把整条轨迹的 $G_0$ 都乘到每个动作上，会把动作发生前的奖励也算作它的贡献。但 $a_t$ 不可能改变已经发生的 $r_0,\dots,r_{t-1}$。

对任意 $k<t$，过去奖励 $r_k$ 在采样 $a_t$ 前已经确定，因此

$$
\mathbb E
\left[
\nabla_\theta\log\pi_\theta(a_t\mid s_t)r_k
\right]
=0.
$$

所以可以删掉 past rewards，只保留从 $t$ 开始的 reward-to-go。由于

$$
\sum_{k=t}^{T-1}\gamma^k r_k
=
\gamma^tG_t,
$$

得到

$$
\boxed{
\nabla_\theta J(\theta)
=
\mathbb E_\tau
\left[
\sum_{t=0}^{T-1}
\gamma^t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
G_t
\right]
}.
$$

删掉与动作无关的过去奖励不会改变期望梯度，但会减少梯度估计中的噪声。

### 5. 从采样 return 到 Policy Gradient Theorem

$G_t$ 是一次随机 rollout 的实际回报。给定当前 $(s_t,a_t)$ 后对未来取条件期望，就得到 action value：

$$
\mathbb E_\pi[G_t\mid s_t,a_t]
=
Q^\pi(s_t,a_t).
$$

因此，精确期望梯度也可写成

$$
\boxed{
\nabla_\theta J(\theta)
=
\mathbb E_\pi
\left[
\sum_{t=0}^{T-1}
\gamma^t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
Q^\pi(s_t,a_t)
\right]
}.
$$

这就是 Policy Gradient Theorem 的核心：虽然 $Q^\pi$ 和状态访问分布都间接依赖 $\theta$，最终梯度不需要显式计算 $\nabla_\theta Q^\pi$ 或状态分布的导数。

若定义归一化 discounted state-visitation distribution

$$
d_\gamma^\pi(s)
=
(1-\gamma)
\sum_{t=0}^{\infty}
\gamma^t\Pr_\pi(s_t=s),
$$

当 $0\le\gamma<1$ 时，无限 horizon 形式为

$$
\boxed{
\nabla_\theta J(\theta)
=
\frac{1}{1-\gamma}
\mathbb E_{\substack{s\sim d_\gamma^\pi\\a\sim\pi_\theta(\cdot\mid s)}}
\left[
\nabla_\theta\log\pi_\theta(a\mid s)
Q^\pi(s,a)
\right]
}.
$$

这里 $\gamma^t$ 已被吸收到 $d_\gamma^\pi$ 中。有限 horizon 不需要使用这个无限期 occupancy 公式；LLM 的 episodic RL 常直接取 $\gamma=1$，此时使用前面的有限轨迹求和式。

### 6. REINFORCE：用 Monte Carlo return 估计 $Q$

真实 $Q^\pi$ 不知道。最直接的无偏样本估计就是一次 rollout 的 $G_t$，得到 REINFORCE：

$$
\widehat g_{\mathrm{REINFORCE}}
=
\sum_{t=0}^{T-1}
\gamma^tG_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t).
$$

用 gradient ascent 更新：

$$
\theta
\leftarrow
\theta+\alpha\widehat g_{\mathrm{REINFORCE}}.
$$

如果 $G_t>0$，更新会提高本次动作的 log-probability；如果 $G_t<0$，则降低它。但 return 的绝对大小还混入了“这个状态本来就容易还是困难”，会使估计方差很大。

### 7. 为什么可以减 baseline

对任意只依赖状态、不依赖当前动作的 $b(s)$：

$$
\begin{aligned}
&\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
\left[
\nabla_\theta\log\pi_\theta(a\mid s)b(s)
\right]\\
&=
b(s)\sum_a
\pi_\theta(a\mid s)
\nabla_\theta\log\pi_\theta(a\mid s)\\
&=
b(s)\sum_a\nabla_\theta\pi_\theta(a\mid s)\\
&=
b(s)\nabla_\theta\sum_a\pi_\theta(a\mid s)
=0.
\end{aligned}
$$

所以减去 baseline 不改变期望梯度：

$$
\nabla_\theta J(\theta)
=
\mathbb E
\left[
\sum_t\gamma^t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\left(Q^\pi(s_t,a_t)-b(s_t)\right)
\right].
$$

最常用的选择是 $b(s)=V^\pi(s)$：

$$
Q^\pi(s,a)-V^\pi(s)=A^\pi(s,a).
$$

于是得到后续 PPO 使用的 advantage 形式：

$$
\boxed{
\nabla_\theta J(\theta)
=
\mathbb E
\left[
\sum_t\gamma^t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
A^\pi(s_t,a_t)
\right]
}.
$$

因此这条主线是：

$$
\text{expected return}
\rightarrow
\text{trajectory likelihood}
\rightarrow
\text{reward-to-go}
\rightarrow
Q^\pi
\rightarrow
Q^\pi-V^\pi=A^\pi.
$$

baseline 的作用是降低方差，不是修改优化目标。接下来的问题就是：真实的 $Q^\pi$ 和 $V^\pi$ 都未知，如何从 rollout 中估计 advantage。

## 如何估计 Advantage

真实 $Q^\pi,V^\pi$ 不知道，只能估计。

### Monte Carlo

$$
\widehat A_t^{\mathrm{MC}}
=
G_t-V_\phi(s_t).
$$

它使用完整轨迹，偏差小但方差大。

### TD error

$$
\delta_t
=
r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t).
$$

若 $V_\phi=V^\pi$，则

$$
\mathbb E[\delta_t\mid s_t,a_t]
=
A^\pi(s_t,a_t).
$$

TD 使用一步 bootstrap，方差较小，但 critic 不准时有偏差。

### n-step return 与 $\lambda$-return

一步 TD 和完整 Monte Carlo 不是两个孤立选项。向前看 $n$ 步再 bootstrap：

$$
G_t^{(n)}
=
\sum_{k=0}^{n-1}\gamma^k r_{t+k}
+
\gamma^nV_\phi(s_{t+n}).
$$

- $n=1$：一步 TD target；
- $n$ 增大：使用更多真实奖励，减少对 critic 的依赖；
- 到 episode 末端且 terminal value 为零：退化为 Monte Carlo return。

不同 $n$-step return 可以按几何权重混合成 $\lambda$-return：

$$
G_t^\lambda
=
(1-\lambda)
\sum_{n=1}^{\infty}
\lambda^{n-1}G_t^{(n)}.
$$

有限 episode 需要把最后一个 return 的剩余权重并入末项。$\lambda$ 越小越接近短步 bootstrap，通常方差低、对 critic 偏差更敏感；$\lambda$ 越大越接近 Monte Carlo，通常偏差低、方差高。

### GAE：在偏差与方差间插值

Generalized Advantage Estimation 是同一混合思想的 advantage 形式：

$$
\boxed{
\widehat A_t^{\mathrm{GAE}(\gamma,\lambda)}
=
\sum_{l=0}^{T-t-1}
(\gamma\lambda)^l\delta_{t+l}
}.
$$

- $\lambda=0$：$\widehat A_t=\delta_t$，接近一步 TD；
- $\lambda=1$：若 episode 末端 value 为零，则望远镜求和得到 $G_t-V_\phi(s_t)$；
- $0<\lambda<1$：远期 TD error 指数衰减，是 PPO 常用选择。

对应的 value target：

$$
\widehat V_t
=
\widehat A_t+V_\phi(s_t).
$$

critic 常用均方误差训练：

$$
L_V(\phi)
=
\mathbb E_t
\left[
\left(V_\phi(s_t)-\widehat V_t\right)^2
\right].
$$

### Actor-Critic：从 advantage estimator 接到 PPO

Actor-Critic 把两个学习问题组合起来：

- **actor** $\pi_\theta$：根据 critic 给出的 advantage 调整动作概率；
- **critic** $V_\phi$：用 TD / $\lambda$-return target 估计状态价值。

若把 actor objective 记为待最大化的 $J_{\mathrm{actor}}$，其梯度方向是

$$
\nabla_\theta J_{\mathrm{actor}}
\propto
\mathbb E_t
\left[
\widehat A_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\right],
$$

critic 则最小化上面的 $L_V(\phi)$。因此 PPO 不是脱离 Actor-Critic 的另一套算法：它通常用 critic + GAE 估计 $\widehat A_t$，再用 ratio clipping 限制 actor 的更新幅度。GRPO 保留 policy-gradient / PPO-style actor 更新，但用同一 prompt 下多个回答的相对奖励估计 advantage，从而不训练 value critic。

## 从 Policy Gradient 到 PPO

### 为什么需要 importance sampling

采样 rollout 后，数据来自旧策略 $\pi_{\theta_{\mathrm{old}}}$；但我们希望更新新策略 $\pi_\theta$。定义 token / action 级概率比：

$$
r_t(\theta)
=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}.
$$

最直接的 surrogate objective 是

$$
L^{\mathrm{PG}}(\theta)
=
\mathbb E_{t\sim\pi_{\theta_{\mathrm{old}}}}
\left[
r_t(\theta)\widehat A_t
\right].
$$

在 $\theta=\theta_{\mathrm{old}}$ 时，$r_t=1$，它与 policy-gradient 的一阶方向一致。这里的单步 ratio 修正 action distribution，但仍把状态访问分布近似为 old policy 的分布；策略一旦离旧策略太远，这个 surrogate 就不再可靠。

### 从 trust region 到 clip

TRPO 的思路是：

$$
\max_\theta
\quad
\mathbb E_t[r_t(\theta)\widehat A_t]
$$

subject to

$$
\mathbb E_t
\left[
D_{\mathrm{KL}}
\left(
\pi_{\theta_{\mathrm{old}}}(\cdot\mid s_t)
\Vert
\pi_\theta(\cdot\mid s_t)
\right)
\right]
\le\delta.
$$

PPO-Clip 不显式求解这个约束优化，而用截断 surrogate 限制单次更新：

$$
\boxed{
L^{\mathrm{CLIP}}(\theta)
=
\mathbb E_t
\left[
\min\left(
r_t(\theta)\widehat A_t,\,
\operatorname{clip}
\left(r_t(\theta),1-\epsilon,1+\epsilon\right)
\widehat A_t
\right)
\right]
}.
$$

训练通常最小化 $-L^{\mathrm{CLIP}}$。

#### `min + clip` 到底限制什么

若 $\widehat A_t>0$，动作比平均好，希望增大其概率：

$$
r_t>1+\epsilon
\quad\Rightarrow\quad
\text{收益被截在 }(1+\epsilon)\widehat A_t.
$$

若 $\widehat A_t<0$，动作比平均差，希望降低其概率：

$$
r_t<1-\epsilon
\quad\Rightarrow\quad
\text{收益被截在 }(1-\epsilon)\widehat A_t.
$$

所以 clip 阻止 optimizer 因同一批 advantage 重复更新而把概率一步推得太远。它是 trust-region 的实用近似，不保证每次更新的真实 KL 都严格小于某个值，因此实现仍会监控 `approx_kl`、clip fraction，必要时 early stop。

### PPO 的完整常见损失

actor-critic PPO 常写成

$$
L_{\mathrm{PPO}}
=
-L^{\mathrm{CLIP}}
+c_VL_V
-c_H\mathbb E_t[\mathcal H(\pi_\theta(\cdot\mid s_t))].
$$

- $L^{\mathrm{CLIP}}$：策略更新；
- $L_V$：训练 critic；
- entropy bonus $\mathcal H$：防止策略过早变得确定；
- 有些实现还加显式 KL penalty 或 target-KL early stopping。

## LLM 如何映射成 MDP

给定 prompt $x$，自回归回答 $o=(o_1,\dots,o_T)$：

| RL 概念 | LLM 中的对象 |
| --- | --- |
| 状态 $s_t$ | prompt 与已生成前缀 $(x,o_{<t})$ |
| 动作 $a_t$ | 下一个 token $o_t$ |
| 策略 | $\pi_\theta(o_t\mid x,o_{<t})$ |
| 轨迹 | 完整回答 $o$ |
| 环境转移 | 把新 token 追加到前缀，通常是确定性的 |
| 奖励 | verifier、reward model、规则、环境反馈 |

回答概率：

$$
\pi_\theta(o\mid x)
=
\prod_{t=1}^{T}
\pi_\theta(o_t\mid x,o_{<t}),
$$

所以

$$
\log\pi_\theta(o\mid x)
=
\sum_{t=1}^{T}
\log\pi_\theta(o_t\mid x,o_{<t}).
$$

只有最终 outcome reward 时，sequence-level advantage 常被广播到所有 token：

$$
\widehat A_{i,t}=\widehat A_i.
$$

但每个 token 的 ratio 不同：

$$
r_{i,t}(\theta)
=
\frac{
\pi_\theta(o_{i,t}\mid x_i,o_{i,<t})
}{
\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid x_i,o_{i,<t})
}.
$$

### old policy 与 reference policy 不同

这是 LLM PPO / GRPO 最容易混淆的两个分母：

1. **old policy** $\pi_{\theta_{\mathrm{old}}}$：生成本批 rollout 的行为策略，用来算 PPO importance ratio；
2. **reference policy** $\pi_{\mathrm{ref}}$：通常是冻结的 SFT / base model，用来约束语言分布不要漂移。

RLHF 常把 reference KL 写进 reward：

$$
r_t^{\mathrm{KL}}
=
-\beta
\log
\frac{
\pi_\theta(o_t\mid x,o_{<t})
}{
\pi_{\mathrm{ref}}(o_t\mid x,o_{<t})
},
$$

或者直接在 loss 中加

$$
\beta D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}}).
$$

$\pi_{\mathrm{old}}$ 会随训练轮次刷新；$\pi_{\mathrm{ref}}$ 通常长期冻结。二者不能互换。

## 从 PPO 到 GRPO

典型 actor-critic PPO 使用 $V_\phi(s_t)$ 估计 advantage。对 LLM 来说，critic 通常与 policy 同量级，增加显存、训练不稳定性和系统复杂度。

GRPO 的核心替换是：

> 不学习 value model；对同一个 prompt 采样一组回答，用组内 reward 的相对位置近似 advantage。

### 每道题自己的 group advantage

设 batch 有 $B$ 个 prompt，每个 prompt 采样 $G$ 个回答：

$$
o_{b,i}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid x_b),
\qquad
b=1,\dots,B,\quad i=1,\dots,G.
$$

奖励为

$$
R_{b,i}=R(x_b,o_{b,i}).
$$

对第 $b$ 道题单独计算

$$
\mu_b
=
\frac1G\sum_{i=1}^G R_{b,i},
$$

$$
\sigma_b
=
\sqrt{
\frac1G
\sum_{i=1}^G(R_{b,i}-\mu_b)^2
}.
$$

标准 GRPO advantage：

$$
\boxed{
\widehat A_{b,i}^{\mathrm{GRPO}}
=
\frac{R_{b,i}-\mu_b}{\sigma_b}
}.
$$

注意：$\mu_b,\sigma_b$ 是**每个 prompt 自己的 $G$ 个回答**算出的，不是把整个 batch 的 $BG$ 个 reward 混在一起归一化。详见 [[rl-r1_zero_critical]]。

同一回答的所有 token 通常共享这个 advantage：

$$
\widehat A_{b,i,t}=\widehat A_{b,i}.
$$

### Group baseline 和 leave-one-out baseline

定义不包含自身的 baseline：

$$
b_{b,i}^{\mathrm{LOO}}
=
\frac{1}{G-1}\sum_{j\ne i}R_{b,j}.
$$

则

$$
R_{b,i}-\mu_b
=
\frac{G-1}{G}
\left(R_{b,i}-b_{b,i}^{\mathrm{LOO}}\right).
$$

因此只减组均值与 RLOO 在每组固定 $G$ 时只差常数 $(G-1)/G$。除以 $\sigma_b$ 则不是全局常数，会按题目重新加权。

### GRPO 的 PPO-style objective

token ratio：

$$
r_{b,i,t}(\theta)
=
\frac{
\pi_\theta(o_{b,i,t}\mid x_b,o_{b,i,<t})
}{
\pi_{\theta_{\mathrm{old}}}(o_{b,i,t}\mid x_b,o_{b,i,<t})
}.
$$

一个常见的 GRPO surrogate 写法是

$$
\boxed{
L_{\mathrm{GRPO}}^{\mathrm{clip}}
=
\frac1B
\sum_{b=1}^B
\frac1G
\sum_{i=1}^G
\frac1{|o_{b,i}|}
\sum_{t=1}^{|o_{b,i}|}
\min\left(
r_{b,i,t}\widehat A_{b,i},
\operatorname{clip}(r_{b,i,t},1-\epsilon,1+\epsilon)
\widehat A_{b,i}
\right)
}.
$$

若使用 reference policy，还会加入 KL penalty：

$$
L_{\mathrm{GRPO}}
=
L_{\mathrm{GRPO}}^{\mathrm{clip}}
-\beta
\mathbb E[D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})].
$$

不同库在 KL estimator、token mask、是否除回答长度、advantage normalization 和 loss reduction 上并不完全一致，不能只看“GRPO”名字判断实际优化目标。

### 一个 $G=4$ 的数值例子

#### 两对两错

$$
R=[1,1,0,0],
\qquad
\mu=0.5,
\qquad
\sigma=0.5.
$$

所以

$$
\widehat A=[1,1,-1,-1].
$$

#### 一对三错

$$
R=[1,0,0,0],
\qquad
\mu=0.25,
\qquad
\sigma=\frac{\sqrt3}{4}\approx0.433.
$$

所以

$$
\widehat A
\approx
[1.732,-0.577,-0.577,-0.577].
$$

少数正确回答被强烈放大。若四个回答全对或全错，则 $\sigma=0$，组内也没有谁优于谁；实际实现会跳过、置零或用数值稳定项处理，但本质上该组没有相对学习信号。

### GRPO 的两个额外重加权

#### 1. 除组内 std：question-level difficulty bias

$$
\widehat A_{b,i}
=
\frac{R_{b,i}-\mu_b}{\sigma_b}.
$$

不同 prompt 的 $\sigma_b$ 不同，因此每道题得到不同的有效梯度尺度。binary reward 下的有限组精确分析、silent-group probability 和 group-size law 见 [[rl-grpo_group_std_identity]]。

#### 2. 除回答长度：response-level length bias

目标中的

$$
\frac1{|o_{b,i}|}
\sum_t(\cdots)
$$

让每条回答而不是每个 token 获得近似相等的总权重。负 advantage 的长错误会被平均到更多 token 上，可能惩罚得更轻。该问题与 std bias 是两条不同的轴，见 [[rl-r1_zero_critical]]。

## Dr. GRPO 改了什么

Dr. GRPO 去掉组内 std：

$$
\boxed{
\widehat A_{b,i}^{\mathrm{Dr}}
=
R_{b,i}-\mu_b
}.
$$

它仍然在同题组内比较，所以不是使用全 batch reward mean。它还把每条回答自己的长度归一化改成固定 generation budget $L_{\max}$：

$$
\frac1{L_{\max}}
\sum_{t=1}^{|o_{b,i}|}(\cdots).
$$

$L_{\max}$ 对所有回答相同，只改变统一尺度，不按回答长度重新分配权重。

最短区分：

| 方法 | Advantage | critic | 主要约束 |
| --- | --- | --- | --- |
| REINFORCE | return，可减 baseline | 不一定 | 无 clip |
| PPO | GAE / $Q-V$ | 通常需要 value model | old-policy ratio clip |
| GRPO | 每题组内 $(R-\mu)/\sigma$ | 不需要 | PPO clip，可加 reference KL |
| Dr. GRPO | 每题组内 $R-\mu$ | 不需要 | 去 std，并去 response-length normalization |

## PPO 与 GRPO 的完整训练链

### PPO

1. 用 $\pi_{\theta_{\mathrm{old}}}$ 与环境交互得到 rollout；
2. 用 reward 与 critic 计算 TD residual；
3. 用 GAE 得到 $\widehat A_t$ 和 value target；
4. 多轮优化 clipped policy loss、value loss、entropy bonus；
5. 监控 KL / clip fraction，更新 old policy。

### GRPO

1. 从 batch 采样 $B$ 个 prompt；
2. 每个 prompt 用 old policy 采样 $G$ 个回答；
3. verifier / reward model 给每个完整回答打分；
4. 每个 prompt 内计算 $\mu_b,\sigma_b$ 与 group advantage；
5. 把 sequence advantage 广播到该回答 token；
6. 用 PPO-style token ratio 和 clip 更新 policy；
7. 可对 reference policy 加 KL 约束；
8. 刷新 rollout policy，重复采样。

## 公式之间的关系

$$
\text{reward}
\longrightarrow
\text{return }G_t
\longrightarrow
Q^\pi,V^\pi
\longrightarrow
A^\pi=Q^\pi-V^\pi
\longrightarrow
\nabla_\theta\log\pi_\theta\,A^\pi.
$$

PPO 解决的是：

$$
\text{有 advantage 后，怎样限制 policy 一次不要走太远？}
$$

GRPO 解决的是：

$$
\text{不训练 critic 时，怎样从同题多次采样构造 advantage？}
$$

所以 GRPO 不是脱离 PPO 的另一套 policy gradient；它主要替换 advantage estimator，策略更新部分仍大量继承 PPO 的 importance ratio 与 clipping。

## 其他重要 RL 公式放在哪里

| 方法 | 核心公式 | 与 PPO / GRPO 的关系 |
| --- | --- | --- |
| Q-learning | $Q\leftarrow Q+\alpha[r+\gamma\max_{a'}Q(s',a')-Q]$ | value-based，不直接优化 stochastic policy |
| Actor-Critic | actor 用 $\nabla\log\pi\,\widehat A$，critic 拟合 $V/Q$ | PPO 的基础结构 |
| SAC | 最大化 reward 加 entropy，critic 学 soft Q | 连续控制常用，不是 on-policy clip |
| RLOO | $A_i=R_i-\frac1{G-1}\sum_{j\ne i}R_j$ | 与不除 std 的 group centering 只差常数 |
| Q-Guided Flow | 推理时使用 $\nabla_aQ(s,a)$ 改动作 | 不一定重新训练 policy |

最短总结：

```text
reward：环境当前给分
return：从现在到未来的累计 reward
V：当前状态在策略下的平均未来回报
Q：当前状态选择某动作后的平均未来回报
advantage：动作相对当前策略平均动作好多少
policy gradient：提高正 advantage 动作概率，降低负 advantage 动作概率
PPO：用 old-policy ratio + clip 限制更新
GRPO：用同题多回答的相对 reward 代替 learned critic
```

## 参考资料

- [Lilian Weng, A (Long) Peek into Reinforcement Learning](https://lilianweng.github.io/posts/2018-02-19-rl-overview/)：本文借用其 MDP、Bellman、MC / TD、Policy Gradient 与 Actor-Critic 的组织主线，并将其继续推到 PPO、GRPO 和 LLM token MDP。
- Richard S. Sutton & Andrew G. Barto, *Reinforcement Learning: An Introduction*：MDP、value function、TD、n-step 与 eligibility trace 的经典教材。

## 索引信息

> 类别：基础概念 / 强化学习  
> 索引标签：#强化学习 #Reward #Return #Value #QFunction #Advantage #PolicyGradient #GAE #PPO #ActorCritic #GRPO #DrGRPO