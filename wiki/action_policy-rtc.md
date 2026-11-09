> Real-Time Chunking（RTC）把高延迟 VLA 的异步执行写成 flow inpainting：机器人执行当前 action chunk 的同时生成下一 chunk，把推理结束前必然执行的动作“冻结”为硬约束，对更远的重叠动作施加逐渐减弱的软约束，再生成全新的尾部动作，从而同时保持连续性与闭环反应能力。

# 论文概览

来源：`raw/Real-Time Execution of Action Chunking Flow Policies.pdf`

论文：**Real-Time Execution of Action Chunking Flow Policies**  
作者：Kevin Black, Manuel Y. Galliker, Sergey Levine  
机构：Physical Intelligence、UC Berkeley  
首次公开：2025-06-09（arXiv v1）  
最新版本：2025-12-05（arXiv v2）  
会议：**NeurIPS 2025 Poster**，Submission #26221

- [Project Page / Videos](https://pi.website/research/real_time_chunking)
- [arXiv](https://arxiv.org/abs/2506.07339)
- [PDF](https://arxiv.org/pdf/2506.07339)
- [OpenReview](https://openreview.net/forum?id=UkR2zO5uww)
- [NeurIPS Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/300ccb2187dedd4edcc07f7e76d8e553-Abstract-Conference.html)
- [Kinetix 仿真代码](https://github.com/Physical-Intelligence/real-time-chunking-kinetix)

公开仓库覆盖 Kinetix 仿真实验；真实机器人 runtime 和 $\pi_{0.5}$ 训练数据未公开。

**一句话贡献**：无需重新训练 policy，RTC 在执行旧 action chunk 时异步调用 flow / diffusion VLA，并通过 inference-time guidance 让新 chunk 与已经承诺执行的旧动作连续，避免同步等待造成停顿，也避免 naive async 在 chunk 边界突然跳到另一种动作策略。

**主要结果**：

- 在 12 个动态 Kinetix 环境中，RTC 对 inference delay 最鲁棒，并优于 naive async、temporal ensembling（TE）和计算更贵的 Bidirectional Decoding（BID）；
- 在 6 个真实双臂任务、480 个 episodes、28 小时执行中，RTC 在所有延迟设置下 task throughput 最高；
- 给 $\pi_{0.5}$ 额外注入 100 / 200 ms 延迟时，RTC 基本不退化，而两种 TE 均因剧烈振荡触发机器人 protective stop；
- match lighting 等精细任务在 300 ms 以上总延迟下仍可执行；
- 代价是 RTC 需要每个 denoising step 反向传播，使 $\pi_{0.5}$ 的模型推理从 76 ms 增至 97 ms。

![](assets/rtc_fig1_overview.png)

**Fig.1｜真实机器人动机与效果。** 上方是双臂点火柴过程；下方比较同一肩关节的位置、速度、加速度。RTC 的位置轨迹保持任务动作，同时速度 / 加速度明显比 synchronous 和 TE 平滑，并将同一动作完成时间缩短约 20%。该图说明 RTC 优化的不只是“没有停顿”，也包括 chunk 边界的动力学连续性。

# 背景：Action Chunking 为什么仍然不够实时？

Action chunking policy 每次根据观察 $o_t$ 预测未来 $H$ 步动作：

$$
\pi(A_t\mid o_t),\qquad
A_t=[a_{t\mid t},a_{t+1\mid t},\ldots,a_{t+H-1\mid t}].
$$

下标 $a_{t'\mid t}$ 表示：在控制时刻 $t$ 观察环境后，对未来时刻 $t'$ 给出的动作。系统通常只执行其中前 $s$ 步，再重新观察和预测：

- $H$：prediction horizon，模型一次预测多远；
- $s$：execution horizon，每次真正执行多少步；
- $\Delta t$：控制器 sampling period；
- $\delta$：一次 policy inference 的墙钟时间。

Chunking 的基本 trade-off 是：

| 设置 | 优点 | 失败模式 |
| --- | --- | --- |
| $s$ 大 | 同一个 chunk 内动作连贯 | 很久不看新观察，反应慢 |
| $s$ 小 | 更频繁闭环纠错 | 相邻 chunk 可能来自不同 mode，边界跳变 |
| synchronous | chunk 边界不会并发读写 | 每次推理都停住，改变真实动力学 |
| naive async | 执行与推理并行，没有停顿 | 新 chunk 基于过时观察，切换时可能不连续 |
| temporal ensembling | 平均多个 chunk 的重叠动作 | 多模态动作的平均值可能两种策略都不是 |

例如绕障时，旧 chunk 决定从障碍上方通过，新观察生成的 chunk 却决定走下方。两者单独都可能合理，但若推理完成后直接从旧轨迹跳到新轨迹，就会产生极大的速度 / 加速度突变。

![](assets/rtc_fig2_chunk_bifurcation.png)

**Fig.2｜Chunk bifurcation。** 黑色旧 chunk 走障碍上方，红色新 chunk 走下方；推理延迟 $d=7$ 步后，新动作才可用。naive async 从 $a_{10}$ 跳到 $a'_{11}$ 会制造 OOD 加速度；TE 的棕色平均轨迹虽然平滑，却撞向障碍。它直观说明“连续性”和“动作有效性”不能靠线性平均同时解决。

# 核心问题与关键术语

## “实时”不是推理必须小于一帧

论文采用 real-time system 的标准定义：系统必须在固定 deadline 内持续给控制器动作。若

$$
\delta \leq \Delta t,
$$

一次完整推理能塞进相邻控制帧，问题很简单；但现代 VLA 通常做不到。例如 $\pi_0$ 目标控制频率为 50 Hz，即 $\Delta t=20$ ms，而 RTX 4090 上仅 KV-cache prefill 就需 46 ms。

RTC 不要求模型在 20 ms 内完成，而是要求 **控制器每 20 ms 都有动作可取**：旧 chunk 继续供给控制信号，新 chunk 在后台生成。

## Inference delay $d$：延迟换算成多少个控制步

$$
d\coloneqq \left\lfloor \frac{\delta}{\Delta t}\right\rfloor.
$$

如果推理需要约 100 ms、控制周期为 20 ms，则 $d\approx5$。它不是 flow denoising step 数 $n$，而是机器人在一次推理期间已经向前执行了多少个 controller steps。

## 三段动作区域

新 chunk 的 $H$ 个位置按可修改程度分成三段：

| 区域 | 索引范围 | 推理完成时的状态 | Guidance weight |
| --- | --- | --- | ---: |
| Frozen prefix | $0\leq i\lt d$ | 已经执行或必然会执行，不能再改 | 1 |
| Intermediate overlap | $d\leq i\lt H-s$ | 旧 chunk 有计划，但新结果赶得上执行，可调整 | 从 1 附近衰减到 0 |
| Fresh suffix | $H-s\leq i\lt H$ | 超出旧 chunk，没有旧动作可参考 | 0 |

其中 $s$ 是从上次 inference 开始后已经执行的步数，也是本轮实际 execution horizon。可行范围为：

$$
d\leq s\leq H-d.
$$

右侧不等式保证新 inference 能在旧 chunk 用完前完成；左侧保证至少留出一次 inference delay 的并发执行空间。

![](assets/rtc_fig3_soft_mask_pipeline.png)

**Fig.3｜RTC 的时间轴。** 示例中 $H=16,d=4,s=5$。$a_{0:3}$ 是不可更改的 frozen prefix；$a_{4:10}$ 仍可修正，但越远越少依赖旧计划；$a_{11:15}$ 完全由新观察生成。上方蓝线就是 soft mask $W$，它把“承诺程度”编码成逐位置 guidance strength。

# 方法总览

RTC 是纯 inference-time wrapper，不改变 flow policy 的训练：

1. **前台持续执行**：controller 每隔 $\Delta t$ 从当前 chunk 取一个动作，同时提交最新观察。
2. **后台提前启动 inference**：旧 chunk 尚未执行完时，background thread 就保存当前观察和旧 chunk 剩余动作。
3. **保守估计下一次延迟**：取最近 delay buffer 中最大值作为 $d$，避免低估导致动作断供。
4. **构造 soft mask**：冻结推理期间必然执行的前 $d$ 步；对后续重叠动作施加衰减约束；尾部不约束。
5. **Guided flow inference**：从高斯噪声生成新 chunk，每个 denoising step 都用 vector-Jacobian product 把样本拉向与旧 chunk 兼容的区域。
6. **原子切换 chunk**：推理完成后立即替换当前 chunk；controller 无需停顿。
7. **记录实际 delay**：更新 delay buffer，为下一轮调度提供保守预测。

> RTC 的本质接近“没有显式动力学模型的 receding-horizon control”：旧 chunk 提供局部连续性约束，最新观察提供纠错信息，flow model 则负责补全一个仍位于 learned action distribution 内的新计划。

# 核心方法精读

## 1. Flow policy 的基础采样

Flow policy 从标准高斯噪声 $A_t^0$ 开始，用 $n$ 个 Euler steps 积分 learned velocity field（Equation 1）：

$$
A_t^{\tau+\frac{1}{n}}
=A_t^\tau+\frac{1}{n}
v_\pi(A_t^\tau,o_t,\tau),
\qquad \tau\in[0,1).
\tag{1}
$$

- $A_t^\tau\in\mathbb{R}^{H\times M}$：flow time 为 $\tau$ 时的 action chunk；
- $M$：每步动作维度；
- $v_\pi$：由 observation 条件化的速度场；
- $n$：denoising / integration steps，论文仿真与真实机器人均取 5。

普通采样只关心新观察 $o_t$，不知道旧 chunk 已承诺的动作。RTC 在每个 integration step 给 $v_\pi$ 加一个 inpainting guidance。

## 2. 把跨 chunk 连续性写成 inpainting

目标 $Y$ 是旧 chunk 中仍可用于约束的动作，右侧补齐到长度 $H$。mask $W\in[0,1]^{H}$ 表示每个时间位置应该多强地匹配 $Y$。

首先用当前 noisy sample 估计最终干净动作（Equation 3）：

$$
\widehat A_t^1
=A_t^\tau+(1-\tau)v_\pi(A_t^\tau,o_t,\tau).
\tag{3}
$$

再计算 ΠGDM guidance 修正（Equation 2）：

$$
\begin{aligned}
v_{\mathrm{RTC}}(A_t^\tau,o_t,\tau)
=\;&v_\pi(A_t^\tau,o_t,\tau)\\
&+\min\left(
\beta,\frac{1-\tau}{\tau r_\tau^2}
\right)
\left(Y-\widehat A_t^1\right)^\top
\operatorname{diag}(W)
\frac{\partial \widehat A_t^1}{\partial A_t^\tau},
\end{aligned}
\tag{2}
$$

其中（Equation 4）：

$$
r_\tau^2
=\frac{(1-\tau)^2}
{\tau^2+(1-\tau)^2}.
\tag{4}
$$

公式可以按三步理解：

1. $Y-\widehat A_t^1$：预测的新动作与旧计划之间的误差；
2. $\operatorname{diag}(W)$：只惩罚需要连续的位置，并按承诺程度加权；
3. $\partial\widehat A_t^1/\partial A_t^\tau$：通过 denoising 网络反向传播，把“最终动作误差”转成当前 noisy action 应如何移动。

最后一项是 vector-Jacobian product，可用 reverse-mode autodiff 计算。与直接覆盖动作相比，它让生成结果在满足旧 chunk 约束的同时，尽量沿着 flow policy 学到的动作流形移动。

### 为什么必须裁剪 guidance weight？

当 $\tau=0$ 时，$(1-\tau)/(\tau r_\tau^2)$ 发散；图像 diffusion 常用约 100 个 denoising steps，而机器人 policy 只用 5 步，过强的单步修正很容易把 action chunk 推崩。RTC 增加：

$$
\min\left(\beta,\frac{1-\tau}{\tau r_\tau^2}\right),
$$

并取 $\beta=5$。

![](assets/rtc_fig7_beta_ablation.png)

**Fig.7｜Guidance clipping 消融。** 左上显示未裁剪权重在 $\tau=0,1$ 附近急剧增大；右上显示 $\beta$ 从 1 增到 5 有收益，之后几乎饱和；下方显示在 5-step denoising 下，过大的 $\beta$ 会让 chunk 偏离，而最大 acceleration 随 $\beta$ 明显上升。该消融支持 $\beta=5$ 是稳定性选择，而非单纯调大 guidance。

## 3. Soft masking：不是只有“冻结 / 不冻结”

只把前 $d$ 步设为 1、其余位置设为 0，称为 hard masking。它的问题是：当 $d$ 小时，约束只覆盖很短的前缀，新 chunk 仍可能在前缀之后切换到另一个动作 mode。

RTC 使用 Equation 5 的 exponential soft mask：

$$
W_i=
\begin{cases}
1, & i\lt d,\\[4pt]
c_i\dfrac{e^{c_i}-1}{e-1},
& d\leq i\lt H-s,\\[8pt]
0, & i\geq H-s,
\end{cases}
\qquad
c_i=\frac{H-s-i}{H-s-d+1}.
\tag{5}
$$

逐步解释：

1. **Frozen prefix**：新 chunk 可用时这些动作已经发生，因此必须与旧 chunk 完全一致；
2. **Intermediate region**：越靠近现在，旧计划可信度越高；越远则新观察应拥有更大修改权；
3. **Fresh suffix**：旧 chunk 没有对应动作，强行约束会阻止新 plan 延伸。

![](assets/rtc_fig4_hard_vs_soft.png)

**Fig.4｜Hard vs. soft masking。** 黑色是旧 chunk，蓝色 hard-mask samples 虽在极短前缀受约束，随后很快分叉；绿色 soft-mask samples 更贴合旧轨迹并平滑转向。该图说明完整重叠区的弱 guidance 比只冻结前缀更能锁定同一动作策略。

附录比较了 exponential、linear、no decay 与 immediate decay：

![](assets/rtc_fig8_mask_ablation.png)

**Fig.8｜Mask schedule 与 inpainting 方法。** 左侧 exponential decay 总体最佳，linear 很接近；不衰减会过度束缚远期动作，immediate decay 即 hard mask 则连续性不足。右侧直接覆盖动作的 Diffuser-style inpainting 虽便宜且优于 naive async，但仍弱于 gradient guidance，说明“满足约束的同时留在 policy distribution 上”确有价值。

## 4. 双线程实时执行：每一步具体发生什么？

### 前台 `GETACTION`

每隔 $\Delta t$ 被 controller 调用：

1. 时间索引 $t\leftarrow t+1$；
2. 写入最新观察 $o_{\mathrm{cur}}$；
3. 通知后台 inference loop；
4. 立即返回当前 chunk 的 $A_{\mathrm{cur}}[t-1]$。

前台不等待神经网络，因此只要当前 chunk 尚未耗尽，就能满足控制 deadline。

### 后台 `INFERENCELOOP`

1. 等待从上次 inference 启动以来至少执行 $s_{\min}$ 步；
2. 记录当前已执行步数 $s=t$；
3. 丢弃旧 chunk 已执行的前 $s$ 步，保留 $A_{\mathrm{prev}}$；
4. 快照最新观察 $o=o_{\mathrm{cur}}$；
5. 取最近 $b$ 次实际 delay 的最大值 $d=\max(Q)$；
6. 释放 mutex，在 controller 继续执行时完成 guided inference；
7. 新 chunk 就绪后原子替换 $A_{\mathrm{cur}}$；
8. 把并发 inference 期间新增的 controller steps 保留为新 chunk 内索引，并将实测 delay 放入 $Q$。

真实机器人设置为 $H=50$、$s_{\min}=25$、$b=10$。使用历史最大 delay 而非均值，是因为低估会导致旧 chunk 已耗尽而新 chunk 尚未完成；高估只会多冻结几步、降低一点反应性。

### `GUIDEDINFERENCE`

1. 根据 $H,d,s$ 计算 $W$；
2. 把 $A_{\mathrm{prev}}$ 右侧补齐到长度 $H$，得到 $Y$；
3. 初始化 $A^0\sim\mathcal N(0,I)$；
4. 对每个 flow time $\tau$：
   - 用 Equation 3 估计 $\widehat A^1$；
   - 计算 weighted error；
   - 通过 autodiff 得到 vector-Jacobian product；
   - 用 Equation 1–2 的 guided velocity 更新 $A^\tau$；
5. 返回 $A^1$ 并切换执行。

## 方法设计小结

| 设计选择 | 解决的问题 | 技术机制 | 实验证据 | 潜在局限 |
| --- | --- | --- | --- | --- |
| 异步执行 | synchronous chunk 边界停顿 | 前台执行、后台生成 | Fig.1 / Fig.6 提高 throughput | 需要正确线程同步与 chunk buffer |
| Frozen prefix | 新结果与已经发生的动作冲突 | 前 $d$ 步 $W=1$ | naive async 随 delay 快速退化 | $d$ 估计过大时反应性下降 |
| Soft overlap | 短 hard prefix 无法锁定动作 mode | 重叠区 exponential decay | Fig.4 / Fig.5 / Fig.8 | decay schedule 仍是手工设计 |
| ΠGDM guidance | 直接平均 / 覆盖会离开有效动作分布 | 每步用 VJP 引导 clean-action estimate | Fig.8 优于 Diffuser overwrite | 每个 denoising step 都需 backward |
| $\beta$ clipping | 少步 denoising 时 guidance 发散 | 权重上限 $\beta=5$ | Fig.7 中超过 5 无收益且更 jerk | 不同 policy 可能需重新调节 |
| 最大历史 delay | 网络 / GPU latency 抖动导致动作断供 | $d=\max(Q)$ | 真实系统在注入延迟下稳定 | 突发延迟超过 buffer 历史仍可能失败 |

# 与其他执行策略的关系

| 方法 | 如何处理延迟 | 如何处理 chunk 连续性 | 主要问题 |
| --- | --- | --- | --- |
| Synchronous | 推理时暂停机器人 | 沿旧 chunk 执行完再换 | 慢，停顿改变动力学 |
| Naive async | 提前生成，完成即切换 | 不约束新旧 chunk | mode jump、jerk |
| Temporal ensembling | 并行生成并平均重叠动作 | action-space averaging | 多模态均值可能无效甚至危险 |
| BID | rejection sampling 选兼容 chunk | 从多批 samples 中筛选 | 计算和延迟高 |
| Diffuser overwrite | denoising 时直接覆盖固定区域 | 硬保持部分旧动作 | 便宜，但不如 gradient guidance |
| **RTC** | 旧 chunk 执行时后台生成 | frozen prefix + soft overlap + guided inpainting | 仅支持 flow / diffusion，backward 有开销 |

RTC 与 MPC 也有相似性：都做 receding horizon、让执行与规划并行、用旧 plan warm-start 新 plan。区别是 RTC 没有显式 dynamics / cost model，而是用预训练 generative policy 与 inpainting guidance 隐式保证动作合理性。

# 实验设置

## 动态 Kinetix benchmark

- 12 个 throwing、catching、balancing、locomotion 动态任务；
- force-based control，不能用“停止并保持位置”掩盖推理延迟；
- 每个环境训练 6 个 RPO experts，按 episode 随机选择 expert，采集 1M transitions；
- flow policy：prediction horizon $H=8$，4-layer MLP-Mixer，训练 32 epochs；
- 给 action 添加 Gaussian noise，使 closed-loop correction 必不可少；
- 每个数据点 2048 rollouts，报告 binary solve rate 与 95% Wilson interval；
- 模拟 $d=0$ 到 4，$H=8$ 时 4 是最大可支持 delay。

## 真实双臂任务

基础 policy 是 [[embodied-pi_0_5|$\pi_{0.5}$]]：

- 两个 6-DoF arms + parallel jaw grippers；
- $H=50$、50 Hz，因此 $\Delta t=20$ ms；
- 5 个 denoising steps；
- RTC model latency 97 ms，LAN 增加 10–20 ms，初始 $d\approx6$；
- 额外测试 +100 / +200 ms injected latency，对应 $d\approx11/16$；
- 6 个任务：light candle、plug ethernet、mobile bed making、shirt folding、batch folding、mobile dishes in sink；
- 每个 method / task / delay 做 10 trials，共 480 episodes、28 小时纯机器人执行。

**指标怎么读**：

- **Solve rate / task progress** 越高越好，衡量任务完成度；
- **Controller steps vs. progress** 排除了 synchronous pause，用于判断动作质量与重试次数；
- **Wall-clock time vs. progress** 同时包含速度和任务表现；
- **Average throughput（tasks/min）** 是完成比例除以 episode duration，再对 episodes 平均，是论文最综合的真实机器人指标；
- Kinetix solve rate 与真实任务 throughput 定义不同，不能直接横向比较数值。

# 主要实验结果

## 结果 1：RTC 能把更短 execution horizon 变成真正的闭环收益

![](assets/rtc_fig5_kinetix_results.png)

**Fig.5｜Kinetix 结果。** 左下横轴为 execution horizon $s$，固定 $d=1$；$s$ 越小，观察更新越频繁。只有 RTC 与 BID 在 $s$ 变短时持续变好，RTC 整体最高；naive async 因 chunk 边界频繁跳变，短 horizon 反而更差。右侧横轴为 inference delay $d=0\ldots4$，RTC 平均 solve rate 在所有 delay 下最高，且与 baseline 的差距随 delay 扩大。每点 2048 trials，阴影为 95% Wilson interval。

TE 即使在 $d=0$ 也很差，说明这些动态任务确实包含多模态动作：多个有效 chunk 的逐元素平均并不一定是有效控制。BID 接近但弱于 RTC，且仿真设置需同时从 strong / weak policies 采样共 64 个 chunks。

## 结果 2：Soft mask 在 delay 小、更新频繁时尤其重要

Fig.5 中 RTC hard masking 在较小 $d$ 时弱于完整 RTC。原因并非 delay 越大越容易，而是小 $d$ 只给 hard mask 很短的约束前缀，恰好最容易在前缀后切换 mode；soft mask 利用全部 $H-s$ 个重叠位置补强连续性。

附录 Fig.8 进一步显示 exponential decay 略优于 linear，明显优于 no decay / immediate decay。它验证了两端需求都不能丢：

- 近期动作必须连续；
- 远期动作必须逐渐释放给最新观察。

## 结果 3：真实机器人 throughput 对大延迟基本不退化

![](assets/rtc_fig6_real_results.png)

**Fig.6｜真实双臂结果。**

- **上排**：横轴 controller steps，排除 inference pause；RTC 在 bed making、dishes、light candle 等任务更早取得进展，说明收益不只是“不等待”，也包括更少失败与重试；
- **左下**：横轴为含停顿的 wall-clock time（log scale），RTC 聚合进度最快；
- **右下**：横轴为 +0 / +100 / +200 ms injected delay，纵轴为 average throughput；RTC 大致维持在 0.8–0.9 tasks/min，synchronous 随延迟近线性下降；
- sparse / dense TE 在 +100 / +200 ms 时振荡过大，触发 protective stop，throughput 为 0。

Light candle 是唯一不允许通过重试挽回的精细任务，RTC 最终进度优势明显；这说明平滑 chunk transition 直接影响一次性成功率。其余任务即使 synchronous 最终能靠反复尝试接近相同 score，RTC 也通常更早完成更多步骤。

## 结果 4：RTC 增加单次 inference 成本，但仍比 BID 便宜

论文 Appendix Table 1–3：

| 方法 | GPU inference latency |
| --- | ---: |
| Vanilla $\pi_{0.5}$ | 76 ms |
| **RTC** | **97 ms** |
| BID $N=16$，无 forward model | 115 ms |
| BID $N=16$，shared backbone | 169 ms |
| BID $N=16$，完整 | 223 ms |

RTC 的额外 21 ms 来自每个 denoising step 的 backpropagation：

| 组件 | Vanilla | RTC |
| --- | ---: | ---: |
| SigLIP image encoders | 18 ms | 18 ms |
| Gemma 2B prefill | 44 ms | 44 ms |
| 5 个 denoising steps | 14 ms | 35 ms |
| **总计** | **76 ms** | **97 ms** |

因此 RTC 不是“让模型更快”，而是用额外计算换取 **控制循环不等待且切换连续**。真实端到端 latency 还包括网络和 image resize：mobile 为 $138.98\pm6.71$ ms，non-mobile 为 $108.76\pm2.34$ ms。

# 优点、不足与隐含假设

## 优点

1. **无需重训**：可作为已有 flow / diffusion VLA 的 inference-time wrapper。
2. **系统目标正确**：优化的是 deadline、动力学连续性和 closed-loop reactivity，而非只报神经网络 latency。
3. **避免 action averaging**：在 generative policy 的流形上寻找兼容 chunk，适合多模态动作。
4. **过程可复现**：给出完整双线程 Algorithm 1、mask 公式、guidance 公式与真实 latency breakdown。
5. **评测覆盖延迟压力**：动态 force-control 仿真和真实高精度双臂任务都显式注入 delay。

## 不足

1. **仅支持 flow / diffusion policy**：AR token policy、普通 deterministic regression head 不能直接套用。
2. **反向传播开销明显**：每个 denoising step 都需 VJP，$\pi_{0.5}$ denoising 从 14 ms 增至 35 ms。
3. **真实机器人基线有限**：BID 因成本高只在仿真比较，真实实验没有其它 learned asynchronous controller。
4. **延迟预测仍可能失效**：历史最大值只能防近期 jitter，遇到从未出现的 latency spike 仍可能耗尽 chunk。
5. **Sub-timestep 同步被忽略**：分析假设 observation 到达与上一 action 被消费严格同步，现实网络和控制器会有 fractional-step jitter。
6. **位置 / 动作连续不等于安全**：guidance 没有显式碰撞、关节极限或 force constraint。
7. **真实动态任务覆盖不足**：真实评测仍以家庭双臂 manipulation 为主，没有验证真实 legged locomotion。

## 隐含假设

- 旧 chunk 的近期计划仍然合理，值得作为新 chunk 的 continuity anchor；
- flow model 的 conditional action distribution 覆盖“满足旧前缀且响应新观察”的轨迹；
- $d\leq H-s$，即 prediction horizon 足够覆盖最坏 inference delay；
- 旧新 observation 之间环境变化没有大到必须立即推翻 frozen prefix；
- 低 acceleration / jerk 与训练分布内动作和硬件安全大体正相关。

# 对研究与工程的启发

1. **模型 latency 与控制实时性分开看**：100 ms 模型仍可服务 50 Hz controller，前提是有可证明不断供的异步 action buffer。
2. **不要默认 temporal ensemble 安全**：在绕障、接触和多模态任务中，两个正确动作的均值可能是错误动作。
3. **统一监控 delay 的 controller-step 表示**：运行时应持续记录 $\delta$、$d$、buffer 剩余长度、最大 acceleration、protective stop。
4. **H 必须按最坏 latency 设计**：若 $d_{\max}$ 太接近 $H/2$，可行的 execution horizon 区间会消失；这时应增大 $H$、降低控制频率或优化模型。
5. **Guidance 可加入更多约束**：同一框架可把 collision、force、joint limit 或 safety model 写进 weighted guidance，但需防止多个梯度冲突。
6. **与 action tokenizer 路线互补**：[[action_policy-oat]] / [[action_policy-action_codec]] 缩短或稳定动作预测，RTC 则处理“预测仍比控制周期慢”时的执行连续性；前者减少 $\delta$，后者容忍剩余 $\delta$。

# 总结

RTC 解决的是 VLA 部署中容易被 benchmark 掩盖的系统断点：action chunking policy 在计算下一 chunk 时，真实世界不会暂停。同步执行会停顿，naive async 会跳变，temporal ensemble 又可能平均出无效动作。

它的解法是把 chunk transition 变成 flow inpainting：前 $d$ 步冻结，中间重叠区软约束，尾部自由生成；再用 ΠGDM-style guidance 在每个 denoising step 中寻找与旧动作兼容、又能响应新观察的 chunk。最有说服力的证据是 RTC 在 +100 / +200 ms 注入延迟下真实 task throughput 基本不退化，而 TE 直接触发 protective stop。

最大代价是适用范围限于 diffusion / flow policy，并需要 denoising 反向传播。它不是免费的加速方法，而是一种用计算换取 wall-clock 连续控制与动力学稳定性的执行层。

## 索引信息

> 类别：论文笔记 / 机器人与 VLA / Flow Policy 实时执行  
> 索引标签：#RTC #RealTimeChunking #ActionChunking #FlowPolicy #DiffusionPolicy #VLA #Inpainting #AsynchronousInference #Pi05
