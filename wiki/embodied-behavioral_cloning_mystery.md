# Behavioral Cloning Mystery：真实机器人数据为何让 BC 违反常识？

> **核心判断**：这四个“谜题”——过拟合可能有益、open-loop 胜过 closed-loop、简单任务需要超大 MLP、输入缩放在无限数据下仍影响成功率——表面上互不相关，实质都在提醒同一件事：**offline loss 衡量的是示范分布上的拟合，机器人成功率取决于策略自己诱导出的 test-time state distribution。**

## 1. 文章概览

| 项目 | 信息 |
| --- | --- |
| 标题 | **Behavioral cloning mystery** |
| 作者 | Seohong Park |
| 发布时间 | 2026-08（原文未给出具体日期） |
| 类型 | 技术博客 / 受控仿真实证研究，非正式论文 |
| 研究对象 | 具有人类示范特性的机器人 behavioral cloning |
| 策略 | state-based Flow Matching + 长度 25 的 action chunk |
| 一句话贡献 | 在可控、可无限生成新数据的仿真环境中，复现四个真实机器人 BC 的经验现象，并把共同矛盾指向 test-time distribution shift 与非 Markov 示范和 Markov 策略之间的 expressivity mismatch。 |

**主要资源**

- [原文](https://seohong.me/blog/behavioral-cloning-mystery/)
- [作者主页](https://seohong.me/)
- [OGBench](https://seohong.me/projects/ogbench/)：作者此前的 offline goal-conditioned RL benchmark
- [MJWarp](https://mujoco.readthedocs.io/en/latest/mjwarp/)：本文新 benchmark 使用的 GPU 加速 MuJoCo 后端
- [DAgger 论文](https://proceedings.mlr.press/v15/ross11a.html)：BC 分布偏移的经典背景
- [ABC: Scalable Behavior Cloning](https://arxiv.org/abs/2606.27375)：原文在 Flow loss 与 Action MSE 讨论中引用
- [Is Value Learning Really the Main Bottleneck in Offline RL?](https://arxiv.org/abs/2406.09329)：原文用于支持 test-time state distribution 与 dataset distribution 的差异

截至文章发布时，新 benchmark 和 dataset **尚未公开**；作者计划在 2026 年 10 月发布。本文没有 PDF、arXiv、OpenReview、会议接收或正式 Figure 编号。

## 2. 为什么普通 benchmark 看不到这些现象？

真实机器人示范和 D4RL、OGBench 等常见 benchmark 数据并不等价。人类 teleoperation 数据通常同时具备三项性质：

| 数据性质 | 含义 | 对 BC 的影响 |
| --- | --- | --- |
| **窄分布** | 成功示范只覆盖状态空间中的细长轨迹管道 | 策略稍微偏离，便进入没有监督标签的状态 |
| **强时间相关** | 当前动作取决于此前形成的运动趋势、意图与操作者内部状态 | 即使环境状态 $s_t$ 是 Markov 的，条件分布 $p(a_t\mid s_t)$ 也未必足以表达示范 |
| **smoothly random** | 轨迹不是逐步独立噪声，而是平滑且带随机变化 | 单步 stochastic policy 每次重新采样，可能产生示范中从未出现过的模式切换 |

传统仿真 scripted policy 往往规则明确、动作变化简单，数据分布较宽或近似 Markov，因此难以显露上述问题。文章没有直接在真实机器人上做严密消融，而是先构造一个可复现的“示范数据显微镜”。

## 3. 实验平台：怎样合成接近人类的示范？

### 3.1 任务与控制接口

任务包括 block stacking、Tower of Hanoi 和 bowling。控制设置刻意对齐真实机器人：

- **动作空间**：7-DoF joint velocity；
- **控制频率**：50 Hz，即每步约 20 ms；
- **归一化**：采用标准 action normalization；
- **速度分布**：调到接近人类示范。

### 3.2 数据生成步骤

> 目标不是逼真模拟“人”，而是复现人类示范的统计性质。

1. **生成平滑骨架**：以随机分段 Hermite spline 生成连续轨迹。相邻动作由同一条曲线约束，因此天然具有时间相关性。
2. **扩大策略内部随机性**：随机化 spline 控制点、抓取角度与方向、接触点、运动速度，以及 gripper 的 yaw / roll / pitch。
3. **加入失败恢复**：scripted policy 偶尔犯错，再执行恢复动作，避免数据只有一条理想轨迹。
4. **持续在线生成**：借助 MJWarp 并行仿真，不断生成 fresh demonstration；每批数据只训练一次，随后丢弃并重新生成。

这里的 **“infinite data”不是数学意义上看完所有可能数据**，而是训练期间几乎不复用有限 replay dataset：模型持续看到同一生成分布的新样本。它能排除“数据太少导致过拟合”这一解释，但不能排除生成器覆盖范围狭窄或测试分布不同。

### 3.3 BC 模型

策略从当前 state 预测未来 25 步动作：

$$
\pi_\theta(a_{t:t+24}\mid s_t).
$$

输入是 37 维 state，不包含图像与语言；输出是 25 步 joint-velocity action chunk。生成模型采用标准 Flow Matching，backbone 是 residual MLP。

这项设置很关键：**四个现象在没有视觉 encoder、VLM 或跨模态 fusion 时已经出现**。因此不能简单归因于 VLA 架构复杂、视觉表征差或语言理解失败；至少在这些实验里，根因位于示范数据与 sequential decision making 本身。

## 4. 三个核心概念

### 4.1 Dataset distribution 与 on-policy distribution

记示范策略为 $\pi_E$，学得策略为 $\pi_\theta$：

- $d_E(s)$：专家收集数据时访问到的状态分布；
- $d_{\pi_\theta}(s)$：部署时，模型自己的动作连续作用于环境后访问到的状态分布。

普通 BC 最小化的是

$$
\mathcal{L}_{\text{offline}}
=
\mathbb{E}_{s\sim d_E,\ a\sim\pi_E(\cdot\mid s)}
\left[\ell\!\left(\pi_\theta(s),a\right)\right].
$$

真正影响部署的却更接近

$$
\mathcal{L}_{\text{on-policy}}
=
\mathbb{E}_{s\sim d_{\pi_\theta}}
\left[\ell\!\left(\pi_\theta(s),a^*(s)\right)\right].
$$

难点是：在 $d_{\pi_\theta}$ 下通常没有 expert label $a^*(s)$。因此 validation loss 很容易测得，却可能不是想优化的量。

### 4.2 Compounding error

模型在某一步产生小误差后，下一步看到的状态便和示范略有不同；在新状态上再产生误差，又会把系统推得更远。误差不只是逐步相加，还会通过动力学改变未来输入分布：

$$
s_{t+1}=f(s_t,a_t),\qquad a_t\sim\pi_\theta(\cdot\mid s_t).
$$

这就是文章所谓的 “DAgger issue”。[DAgger](https://proceedings.mlr.press/v15/ross11a.html) 的经典解法，是让 learner rollout 产生状态，再请 expert 标注并迭代聚合数据；纯 offline BC 没有这个 on-policy 纠偏通道。

### 4.3 Markov 环境不等于 Markov 示范

这里要区分两个问题：

1. **环境是否 Markov**：给定当前状态 $s_t$ 和动作 $a_t$，是否足以决定下一个状态 $s_{t+1}$；
2. **示范策略是否 Markov**：只看当前状态 $s_t$，是否足以判断操作者下一步会做什么。

环境可以完全 Markov，但人的示范仍然不是 Markov。例如机器人当前位于物体正前方，相同的 $s_t$ 下，操作者可能处于两种不同计划：

- 此前已经决定从左边抓，所以下一步继续向左；
- 此前已经决定从右边抓，所以下一步继续向右。

“走左边还是右边”没有写入当前 state，却会影响之后一整段动作。把这种隐藏计划记为 $z$，expert action 实际更接近

$$
a_t\sim\pi_E(a_t\mid s_t,z),
\qquad
z=\text{抓取方向、运动阶段或恢复计划}.
$$

$z$ 可能由更早的 state、action 和操作者内部决定，因此也可以写成

$$
a_t\sim\pi_E(a_t\mid s_{0:t},a_{0:t-1},z).
$$

但普通单步 BC 只学习 $\pi_\theta(a_t\mid s_t)$，看不到 $z$。它只能把不同隐藏计划对应的动作合并成一个条件分布：

$$
\pi_\theta(a_t\mid s_t)
\approx
\sum_z p(z\mid s_t)\,\pi_E(a_t\mid s_t,z).
$$

这就是 **Markovianize**：把“依赖历史和隐藏计划的示范”强行压成“只依赖当前 state 的策略”。具体会产生两类失败：

- **MSE policy** 可能平均左右动作，输出一条实际上不可行的中间路线；
- **stochastic / Flow policy** 虽能表示左右两种动作，但若每一步都重新采样，可能这一刻选左、下一刻选右，无法维持同一个计划。

因此这是 **expressivity mismatch**：数据生成者执行的是“带记忆、带计划”的策略，而 learner 被限制成“无记忆的单步映射”。增加数据只能更准确地学到这个混合分布，不能自动补回缺失的 $z$。Action chunk 的作用之一，就是一次生成整段动作，相当于隐式选择一次 $z$ 并在 chunk 内保持它；它缓解但没有彻底解决这个问题。

其中 $z$ 是 latent intent。若 learner 被限制为 $\pi_\theta(a_t\mid s_t)$，同一 $s_t$ 对应多种动作时，它只能将示范“Markovianize”，产生平均、随机切换或不连贯行为。这是 **expressivity mismatch**，不是简单的数据量问题。

## 5. Mystery 1：为什么 validation loss 变差，成功率反而变好？

![过拟合与成功率](./assets/bc_mystery_overfitting.png)

*原文图（无正式编号），block-double、10K episodes。横轴是 training steps；左图成功率随训练升至约 45% 后稳定，右图 training Flow loss 持续下降，而 validation Flow loss 先降后持续升高。阴影的统计定义未在博客中说明。*

标准 supervised learning 直觉是：validation loss 回升意味着过拟合，应 early stop。但此处继续训练仍提高 closed-loop task success。

更反常的是，更多同分布数据也未必更好：

![数据规模与性能](./assets/bc_mystery_dataset_size.png)

*原文图，block-single 上比较 10K 与 50K episodes。50K 的 training Flow loss 更高、validation Flow loss更低，但成功率曲线反而略低。作者使用 4 个 random seeds，并为每个 seed 独立采样 dataset；这削弱了单次抽样偶然性的解释，但仍只覆盖一个任务和生成分布。*

### 5.1 可能机制一：loss 要求动作一样，成功率只要求任务做成

同一个任务可能有多条正确轨迹，例如从左边或右边抓取物体。validation loss 会逐点比较模型动作和记录的示范动作；即使模型选择了另一条同样有效的轨迹，也会被算作误差。

训练更久后，模型可能记住并稳定执行训练集中的某条完整轨迹：

- 它与 validation set 记录的轨迹不同，所以 **validation Flow loss 上升**；
- 但这条轨迹本身可以完成任务，所以 **rollout 成功率上升**。

因此机制很直接：**loss 衡量“是否复现指定示范”，成功率衡量“是否完成任务”，两者不是同一个目标。** 这是作者对现象的假设，并不表示所有过拟合都会提高成功率；测试场景明显变化时，记忆训练轨迹仍可能失败。

### 5.2 可能机制二：Flow loss 不是行为质量指标

![Flow loss 与 Action MSE](./assets/bc_mystery_action_mse.png)

*原文图，同一 10K 数据实验。validation Flow loss 后期持续上升，但 validation Action MSE 大致保持稳定；成功率也稳定。这说明“Flow loss 恶化”至少有一部分来自 surrogate objective 与最终生成动作之间的不一致。*

Flow Matching 监督的是中间噪声层级上的 vector field，并不直接监督 rollout 成功。Action MSE 更接近最终动作，但仍在 $d_E$ 上评估，也无法捕捉：

- 多模态动作中，预测另一条同样有效的轨迹却被 MSE 惩罚；
- 单步误差如何经动力学累积；
- learner 进入 $d_E$ 之外状态后的恢复能力。

**工程结论**：不要仅凭 validation Flow loss early stop。至少同时记录 sampled action error、长程 rollout success、失败类型和 on-policy state coverage。

## 6. Mystery 2：为什么 blind execution 胜过每步重规划？

### 6.1 Open-loop 与 closed-loop 的精确定义

**open-loop / closed-loop 描述的是部署时怎样调用这个 BC 模型**。不同执行方式：

| 策略 | 条件与输出 | 执行方式 | 理论优势 | 这里的失败点 |
| --- | --- | --- | --- | --- |
| Open-loop chunk | $\pi(a_{t:t+24}\mid s_t)$ | 一次生成 25 步并全部执行，中途不重规划 | 一次采样锁定连续运动模式 | 对扰动不敏感，chunk 太长时难学习 |
| Closed-loop | $\pi(a_t\mid s_t)$ | 每步观察，再预测并执行一个动作 | 能及时响应环境变化 | 每步重新预测可能改变动作方向；当前 state 也没有记录此前选择的整段运动计划 |
| History-conditioned closed-loop | $\pi(a_t\mid s_{t-24:t})$ | 每步看 state history 后重规划 | 输入包含运动趋势 | 可能复制上一动作形成 causal confusion，且输入空间更大 |

这里的意思是：Flow policy 带有随机性。closed-loop 在 50 Hz 下每 20 ms 重新生成一次动作，这次可能选择“向左抓”，下一次又选择“向右抓”，前后动作便不连贯。与此同时，输入 $s_t$ 只描述机器人当前在哪里，并没有说明它此前已经决定走左边还是右边；这个未被 state 记录的整段运动计划就是 **latent intent**。

50 Hz 下，25 步 chunk 约对应 0.5 s。这里所谓 open-loop，是这 0.5 s 内 blind execution，不是整个 episode 都不反馈。

![Open-loop 与 closed-loop](./assets/bc_mystery_open_closed.png)

*原文图，block-single 的 fresh-data 训练。open-loop 很快达到约 75% 成功率，closed-loop 长期接近 0；因此差异不能直接解释为有限数据过拟合。*

### 6.2 两层原因

1. **重规划越频繁，误差注入机会越多**：closed-loop 每一步都重新调用 stochastic flow policy。即使每次边际动作看似合理，连续 25 次独立或弱相关采样也未必构成示范分布中的平滑轨迹。
2. **chunk 是对 latent intent 的隐式承诺**：一次生成整段动作，等价于先选择一种未来运动模式再保持它。单步 Markov policy 看不到操作者的内部计划，会在多种可行动作间反复切换。

因此，open-loop 的优势不是“反馈控制没用”，而是 **temporal commitment 暂时补偿了 policy class 对非 Markov 示范的表达不足**。文章观察到该任务的 sweet spot 约为 25 步；更长 chunk 仍会因预测难度和扰动累积而变差。

### 6.3 为什么加 history 反而更差？

![History conditioning 对比](./assets/bc_mystery_history.png)

*原文图。实线为无 history，虚线为看过去 25 个 state 的版本；蓝色为 open-loop，灰色为 closed-loop。history-conditioned 模型的 Flow loss 与 Action MSE 更低，但成功率反而下降：更好地拟合 dataset 不等于在 learner rollout 上更稳。*

两种未决解释：

- **Causal confusion**：示范非常平滑，$a_{t-1}$ 与 $a_t$ 高度相关。history model 可以靠“沿用上一动作”降低训练误差，却没有真正利用对象状态决定下一步。
- **更大的 OOD 输入空间**：单个 state 略偏离已很危险；长度 25 的 history 中只要多步偏离，整个输入窗口就可能落到训练支持之外。

文章没有实验区分这两个机制，因此不应把 causal confusion 当成已证实结论。更公平的后续实验应控制参数量，并加入 history dropout、action-history ablation、counterfactual history 和 on-policy error measurement。

## 7. Mystery 3：37 维输入为何需要 0.5B MLP？

![模型规模](./assets/bc_mystery_model_size.png)

*原文图，block-double 的 fresh-data 训练。8 层 ResMLP 从 width 512（2M）扩到 8192（541M）；小模型 Flow loss 更高且几乎无法完成任务，4096（136M）以上才获得较强成功率，8192 仍有提升。*

任务是 fixed、state-based、非 goal-conditioned，输入只有 37 维，按常见 benchmark 经验，$[512,512,512]$ MLP 本应足够。实验却显示至少需要 $[4096]\times 8$ residual MLP，最大版本约 541M 参数。

博客没有给出确定机制。可区分三种假设：

1. **动作分布本身复杂**：即使 perception 完美，策略仍需表达大量窄而多模态的 trajectory modes。
2. **大模型提供更平滑的局部泛化**：参数量可能改变 demonstration manifold 邻域中的插值方式，而不只是降低训练 loss。
3. **当前 objective / architecture 样本或参数效率低**：Flow Matching MLP 的时间条件化、action-chunk 生成方式可能需要过多容量。作者补充称 autoregressive tokenized action prediction 也呈现类似规模需求，但没有给出系统对照。

对 VLA 的直接含义是：不能默认“小 action head 足够，主要容量都应给 VLM”。即使视觉与语言已经解决，**action expert 仍可能是容量瓶颈**。但单任务仿真上的宽 MLP scaling 尚不足以证明真实 VLA 必须使用 0.5B action expert。

## 8. Mystery 4：无限数据为何消除不了 feature engineering？

![手工缩放与标准化](./assets/bc_mystery_normalization.png)

*原文图。Handcrafted 与 Standardized 输入包含完全相同的信息，Flow loss 和 Action MSE 几乎重合，但前者成功率约 50%，后者约 35%。*

标准化是可逆缩放，理论上没有丢失信息。在无限数据、模型足够大时，常见直觉是网络应自行学回最佳尺度。然而 optimizer、finite compute 和网络的 inductive bias 都对输入尺度敏感；更重要的是，多个 dataset-risk 近似相同的函数，可以在训练支持之外产生完全不同的外推。

![对象与 gripper xyz 缩放](./assets/bc_mystery_feature_scaling.png)

*原文图。在 standardized feature 上，把 object 与 gripper 的 $xyz$ 额外乘 0.1 或 10。四组 offline 指标几乎相同；放大 $xyz$ 的版本成功率接近 handcrafted，缩小 $xyz$ 的版本几乎失败。*

输入缩放改变了模型“更容易对哪些方向敏感”的几何偏置。对于 manipulation，object / gripper 相对位置往往比内部 joint angle 更直接决定纠偏动作；放大 $xyz$ 会让梯度与函数变化更多地聚焦这些维度。它未增加信息，却改变了 **OOD 状态附近的函数延拓方式**。

这项实验支持“feature scale 影响 test-time generalization”，但尚未直接测量 $d_{\pi_\theta}$ 下的 oracle action error，所以“因为更关注 object”仍带有机制推断成分。

## 9. 四个谜题如何统一？

| 现象 | Offline 指标告诉我们什么 | Rollout 真正需要什么 | 统一解释 |
| --- | --- | --- | --- |
| 过拟合可能有益 | 对 held-out $d_E$ 的 Flow vector field 拟合变差 | 在已见轨迹邻域稳定执行 | validation Flow loss 与 trajectory success 不同构 |
| 执行时Open-loop 胜过 closed-loop | 单步动作可以拟合 | 连续动作必须共享 intent、保持平滑 | 高频采样 + Markovianization 造成复合偏移 |
| 大模型才成功 | 更大模型有更低 Flow loss | 在窄流形附近表达复杂动作模式并稳定插值 | action modeling 本身可能需要高容量 |
| 缩放影响无限数据训练 | 同信息、近似同 offline loss | 在 learner-induced OOD state 上正确纠偏 | feature geometry 决定流形外延拓 |

可以把 BC 成功率粗略写成三个缺口的组合：

$$
\text{Failure}
\approx
\underbrace{\text{error on }d_E}_{\text{dataset fitting}}
+
\underbrace{\text{shift}(d_E,d_{\pi_\theta})}_{\text{coverage}}
+
\underbrace{\text{policy/data mismatch}}_{\text{temporal expressivity}}.
$$

这是理解用的整理式，不是原文定理。常见 train / validation loss 主要测第一项，四个谜题则大量来自后两项。

## 10. 如何正确读取这些实验？

### 10.1 指标层级

1. **Flow loss**：训练 surrogate；适合检查优化是否正常，不应直接等同于 action quality。
2. **Action MSE**：对生成 action 与 target action 的距离；比 Flow loss 更接近最终输出，但仍受多模态和 $d_E$ 限制。
3. **Success rate**：closed-loop rollout 的任务完成率，是本文最重要指标；但只对特定 task、reset distribution 和 scripted-demo generator 有效。
4. **理想但通常缺失的指标**：让模型实际执行，收集它自己到达的状态 $s\sim d_{\pi_\theta}$；再请 expert / oracle 给出这些状态下的正确动作，并与模型动作比较。确定性动作可测 MSE；若有多种正确动作，则比较模型与 expert 的动作分布。

例如模型抓取时向左偏了一点，进入训练示范从未出现过的状态。普通 validation set 没有这个状态及其正确动作，因此无法判断模型能否恢复；理想指标会在这个偏移状态上重新询问 expert：“现在应该怎么纠正？”再计算模型的误差。

这里 **oracle** 指能为任意状态提供正确动作的专家，例如仿真中的 scripted policy；**distributional distance** 指不只比较一个动作，而是比较两边“各种可行动作及其概率”是否接近。真实机器人上很难为模型遇到的所有新状态重新取得专家标注，所以该指标通常缺失。

### 10.2 证据边界

- 博客图多数未完整交代 evaluation episode 数、阴影定义、超参数、置信区间与显著性检验。
- “真实世界现象的 reproduction”不等于已经证明真实机器人上的因果机制相同。
- 所有输入均为 simulator state，绕过了视觉噪声、遮挡、语言歧义和 calibration drift。
- 任务、动作空间与数据生成器仍由作者设计；“human-like properties”是近似，而非真实 teleoperation 分布的统计检验。
- fresh-data setting 排除了有限 dataset memorization，却没有消除 narrow support、optimizer bias、finite compute 与 model misspecification。

因此最稳妥的结论是：**这些反常现象真实地存在于该受控 benchmark 中，distribution shift 是能统一解释它们的强候选；但各具体因果链仍需针对性实验。**

## 11. 对 VLA 与机器人训练的启发

### 11.1 研究侧

1. **建立 on-policy diagnostic**：在仿真中保留 oracle scripted policy（仿真中的规则专家），对 learner rollout 的每个 state 重新标注 action，直接比较 $d_E$ 与 $d_{\pi}$ 下的 error。这里的 **oracle scripted policy** 不是另一个学出来的模型，而是仿真器中可查询的“参考专家”：它可以读取物体精确位姿、接触状态等 privileged state，并通过人工规则、状态机、轨迹规划器或控制器，为训练轨迹之外的偏移状态也给出合理恢复动作。
2. **分开研究 coverage 与 expressivity**：用更宽 reset / recovery data 测 coverage；用 latent-plan、autoregressive history policy 或 hierarchical policy 测 temporal mismatch。
3. **做 chunk horizon scaling**：联合扫描 chunk length、replan frequency、stochastic sampling correlation 与 inference latency，而不是只比较 1 和 25。
4. **验证 action expert scaling law**：固定数据、训练 FLOPs 与 optimizer，比较 width、depth、MoE、Transformer、diffusion / flow / autoregressive tokenization。
5. **研究 representation-space coverage**：作者推测 LLM 因 internet-scale data 而让测试文本在 learned representation 中近似 in-distribution；这是观点，不是本文实验证明的机器人 scaling law。

#### On-policy diagnostic 具体怎么做？

假设训练好的 BC policy 是 $\pi_\theta$，仿真中的参考专家是 $\pi_{\mathrm{oracle}}$。诊断过程如下：

1. **先保留原始示范误差作为基线**：在 held-out expert trajectories 上计算

   $$
   E_{\mathrm{demo}}
   =
   \mathbb{E}_{s\sim d_E}
   \left[
   \ell\!\left(\pi_\theta(s),\pi_{\mathrm{oracle}}(s)\right)
   \right].
   $$

   这仍然只测模型在 expert 经常到达的状态上是否会模仿。

2. **让 learner 自己完整 rollout**：从与评估相同的 reset distribution 启动环境，只执行 $\pi_\theta$ 的动作。每一步保存

   $$
   (s_t,\;o_t,\;\hat a_t),\qquad
   \hat a_t\sim\pi_\theta(\cdot\mid o_t).
   $$

   这里不能在主 rollout 中偷偷执行 oracle action，否则后续状态就不再来自 $d_{\pi_\theta}$。

3. **在同一个 learner state 上查询 oracle**：不推进环境，只把当前 simulator state $s_t$ 复制给 scripted policy，得到参考动作

   $$
   a_t^*=\pi_{\mathrm{oracle}}(s_t).
   $$

   例如 stacking 中，learner 抓偏了方块。Oracle 能读取方块和夹爪的精确位姿，判断现在应先回撤、重新对准再抓，而不是机械复现 expert trajectory 在相同时刻的原动作。

4. **计算 on-policy action error**：

   $$
   E_{\mathrm{on}}
   =
   \mathbb{E}_{s\sim d_{\pi_\theta}}
   \left[
   \ell(\hat a,\pi_{\mathrm{oracle}}(s))
   \right].
   $$

   如果 $E_{\mathrm{demo}}$ 很低、$E_{\mathrm{on}}$ 很高，说明模型在示范轨迹附近拟合良好，但一旦自己的误差把它带到偏移状态，就不知道如何恢复。这比只看 validation loss 更直接地暴露 distribution shift。

5. **按偏移程度分桶**：不要只报一个均值。可按 object / EE 与最近 expert state 的距离、episode timestep、接触阶段、是否已发生第一次错误分桶，画出

   $$
   E_{\mathrm{on}}(\text{distance to demo manifold}).
   $$

   若误差随“离示范轨迹距离”迅速上升，证据比单纯看到 rollout 失败更强。

6. **验证 oracle 标注真的能恢复**：从保存的同一个 $s_t$ fork 两份 simulator state：一份继续执行 learner，另一份执行 oracle 若干步。若 oracle 分支回到正常轨迹并成功，而 learner 分支持续偏离，才能确认这里测到的是 learner 的恢复能力缺失，而不是任务已经不可恢复。

7. **区分诊断与再训练**：只记录 $a_t^*$ 并计算误差叫 on-policy diagnostic；把 $(o_t,a_t^*)$ 加回 dataset 再训练，就变成 DAgger / recovery-data augmentation。后者会改变 policy，不能再当作纯测量。

最简单的实现逻辑是：

```text
for each evaluation episode:
    reset simulator
    while not done:
        save current simulator state s_t
        a_hat = learner(observation(s_t))
        a_star = oracle(copy(s_t))       # 只查询，不改变主环境
        log(s_t, a_hat, a_star, phase)
        simulator.step(a_hat)            # 主轨迹始终执行 learner

E_demo = error on held-out demonstrations
E_on   = error on learner-visited states
report E_on - E_demo and errors by distance / phase
```

这个方法成立的前提是 oracle 对偏移状态也可靠。如果同一状态存在多种同样正确的动作，直接对单个 $a_t^*$ 做 MSE 会误罚其他可行方案；此时应让 oracle 输出动作分布、比较短期 rollout outcome，或从同一 $s_t$ 分支执行不同动作并比较最终 success。

### 11.2 工程侧

- **模型选择看 rollout，不只看 val loss**：checkpoint sweep 应用真实或高保真 closed-loop evaluation 决策。
- **数据要收 recovery**：只收成功轨迹会制造极窄支持；人工纠错、干预片段和策略失败后的恢复数据更有价值。
- **谨慎添加 history**：history 并非免费增益，需要检查是否只复制 previous action，并做 history corruption 测试。
- **动作 chunk 是 temporal commitment 工具**：它既降低 policy query 频率，也在随机生成策略中维持模式一致性；部署时还需与 RTC、temporal ensemble 或异步 replanning 结合，处理延迟与外部扰动。
- **把 feature scale 当作 policy prior**：监控 object-centric feature sensitivity，不要认为标准化后各维度自然同等合理。
- **action head 容量需要单独消融**：VLM backbone 大不代表动作模块表达能力足够。

## 12. 作者提出的两个长期方向

1. **把 test-time state 尽量变成 in-distribution**：依靠更大、更广的数据和更稳健的 representation，缩小 $d_E$ 与 $d_\pi$ 的差距。作者把 LLM 视为该路线的类比，但机器人连续控制的物理状态空间是否也能靠规模覆盖，仍是开放问题。
2. **闭合 temporal expressivity gap**：
   - fully history-conditioned autoregressive policy：显式建模完整历史与 action dependency；
   - hierarchical policy：高层先输出详细 plan，消除低层动作的 multimodality，再让低层 policy 接近 Markov。

这两条路线分别处理 **state coverage** 与 **policy class mismatch**，不能相互替代。

## 13. 总结

这篇博客最重要的价值，不是给出四条可直接套用的训练秘诀，而是证明：在具有人类示范统计特性的受控数据中，**dataset fitting 与 sequential control performance 可以系统性脱钩**。

- 更低 validation Flow loss 不保证更高成功率；
- 更频繁反馈不保证更稳定，因为每次重采样都可能破坏 temporal intent；
- perception 很简单不代表 action modeling 很简单；
- 信息等价的输入表示，也会形成不同的 OOD 行为。

后续研究的关键不应只是继续压低 offline loss，而是显式测量和控制 learner-induced state distribution、recovery coverage、时间相关结构与 action expert 的表达能力。

---

## 附录：解析与图表自检

- 原文 HTML、章节、公式、8 张结果图与视频结构均已成功读取；原始网页已保存至 `raw/Behavioral cloning mystery - Seohong Park.html`。
- 8 张原始结果图已保存为 `wiki/assets/bc_mystery_*.png`，保留完整坐标轴、图例和关键文字；正文按论证位置嵌入全部 8 张。
- 原文无 Table；概念、实验设置与统一解释使用 Markdown 表格复刻整理。
- 原文视频未复制到 wiki；其定性信息只用于理解任务与 open/closed-loop 行为，避免引入大体积媒体。
- MathJax 公式已使用 `$...$` / `$$...$$`，并检查括号、下标与渲染边界。
- 未找到本文对应的 PDF、arXiv、GitHub、OpenReview、Conference 或公开接收信息；benchmark 尚待作者计划中的正式发布。
