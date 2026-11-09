# Embodied Harness VLA：把冻结 VLA 变成可重试的接触操作 primitive

> Harness VLA 利用已有的冻结 VLA 和 Claude Code / Codex 等 agentic planner，在固定 primitive 库中编排 `VLA_ACT` 与解析式 primitive。它不在部署时新增技能或更新 VLA 权重，而是通过目标重绑定、空间 staging、失败重试和记忆复用，提高长程任务成功率。

论文：**Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents**  
作者：Yixian Zhang 等  
机构：清华大学、Striding AI、Purdue、CASIA、Infinigence AI、HKUST、智源研究院  
首次公开：arXiv:2607.08448，2026-07-09；本地 PDF 为 v3，2026-07-15  
本地 PDF：`raw/Harness VLA Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents.pdf`  
资源：[arXiv](https://arxiv.org/abs/2607.08448) · [Project](https://harnessvla.github.io/)  
OpenReview / 代码 / 公开接收信息：未找到官方公开项。

![](assets/harness_vla_fig1_overview.png)

Fig.1 给出系统结构。planner 接收任务文本、RGB-D 和 robot state，不直接输出 joint action，而是从固定 primitive library 选择结构化 JSON 调用。库中只有一个 learned primitive：`VLA_ACT`；其余是解析控制 primitive，如 `MOVE_TO`、`ROTATE`、`SET_GRIPPER`。右侧柱图展示该 harness 相对强 baseline 的 benchmark 增益，底部展示一次 rollout 如何在稀疏 VLA 调用与解析控制之间切换。

# 背景：冻结 VLA 解决什么，没解决什么？

VLA 把语言和视觉直接映射为 action chunk，在接触丰富的局部操作上很强：不规则物体抓取、狭窄空间放置、按钮 / 抽屉 / 水龙头操作等，都难以只靠解析控制实现。

但 end-to-end VLA 通常从 in-distribution trajectory imitation 学得。部署中出现下列变化时，单体 policy 容易失败：

1. **semantic retargeting**：场景相近，但语言要求从“拿 A”改成“拿 B”。
2. **goal re-binding**：目标位置或目标 predicate 改变，模型却复用训练时的熟悉轨迹。
3. **spatial-layout shift**：物体交换位置、视角或 pre-contact pose 改变。
4. **局部接触失败**：一次空抓或不稳抓取会被单体长程 rollout 放大，缺少显式恢复接口。

相反，LLM coding agent 擅长语言解析、空间目标绑定、工具编排和失败后重试；但纯解析 primitive 对不规则抓取、受约束放置和 articulation 操作又不够可靠。

> 这篇论文的建模假设是：VLA 和 analytic controller 不该竞争同一职责。前者负责局部接触，后者负责把机器人带到“VLA 适合开始工作”的状态。

# 核心问题：如何在不微调 VLA 的前提下跨越部署扰动？

环境在每个 planner turn 提供：

$$
o_t
=
\left(
I_t^{\mathrm{rgb}},
I_t^{\mathrm{depth}},
q_t
\right)
$$

任务由自然语言 $\ell$ 和只在终点可见的二值 success predicate $G$ 定义。planner 根据当前 observation、任务和记忆选择一个 primitive $c_t$；该 primitive 自行执行到内部 post-condition，再返回新 observation。

关键是：planner 从不直接发 torque、joint target 或 VLA action chunk。它只能调用固定 primitive vocabulary，因此训练 / 探索的对象不是“发明更多技能”，而是学习现有技能的 operating range：什么时候该用解析控制重定位，什么时候可以调用 VLA，失败后应如何重新 staging。

![](assets/harness_vla_fig2_composition.png)

Fig.2 将逻辑画成路径。蓝色区域是部署扰动扩大的任务空间；橙色圈表示冻结 VLA 的 in-distribution contact-rich region。直接 VLA rollout 试图穿越整个扰动空间，常在到达目标前失败。Harness VLA 用绿色 analytic primitives 处理 perception、re-grounding 和运动，把机器人带到橙色局部区域后才调用 `VLA_ACT`。

# 方法总览：固定接口、两类记忆、两阶段执行

## 完整执行链：从观察到重试

Harness VLA 的运行是一个每执行一个 primitive 就回到 planner 的闭环：

1. **观察与规划**：Planner 读取任务语言、RGB-D、robot state 和 memory，重绑定当前目标，并输出一个 JSON primitive call。
2. **解析式 staging**：对可预测的非接触阶段，调用解析式 primitives 完成定位、自由空间移动、调姿、运输、导航、夹爪控制或释放，将机器人带到合适的 pre-contact 状态。
3. **`VLA_ACT` 接触操作**：对抓取、插入、按键、受约束放置或 fixture 操作等接触丰富阶段，调用冻结 VLA 生成有限 action chunks。
4. **反馈与循环**：primitive 结束后返回新的 RGB-D、proprioception 和执行状态；成功则进入下一子任务，失败则重新定位 / 调姿、重试 `VLA_ACT` 或重新规划。

## 解析式原语和相关术语：用机器人能“确定做到”的动作包住 VLA

这里的 **primitive（原语）** 可以理解为机器人可被 Planner 调用的一个“小工具”或“动作函数”。Planner 不必直接控制每个关节，而是先决定调用哪个工具，例如“把手移动到这里”“转一下手腕”“闭合夹爪”或“让 VLA 尝试抓取”。

**analytic primitive（解析式原语）** 指基于已知机器人结构、几何关系和环境控制器的确定性工具，不是从 demonstration 里学出的 neural policy。它们的特点是：给定明确目标，通常能稳定重复执行同一类运动。

| 术语 | 更好理解的中文 | 在 Harness VLA 里的例子 |
| --- | --- | --- |
| Planner / Agentic Planner | 高层“调度员” | 看任务、RGB-D 和 memory，决定先移动、再抓取，还是重新尝试。 |
| primitive | 可调用的小工具 / 动作函数 | `MOVE_TO`、`SET_GRIPPER`、`VLA_ACT`。 |
| analytic primitive | 规则和几何驱动的小工具 | 将机械臂移到明确坐标、将手腕转到指定角度、打开夹爪。 |
| contact-rich operation | 接触结果难以仅靠几何预测的操作 | 抓不规则物体、插入、按按钮、开抽屉、拧水龙头。 |
| end effector | 机械臂最末端真正干活的部分 | 夹爪、吸盘或手。 |
| Cartesian target | 世界坐标中的目标位置 | “把夹爪移动到桌面上杯子上方的 $(x,y,z)$”。 |
| end-effector pose | 末端的位置加朝向 | 不只到杯子上方，还要让夹爪以合适角度对准杯子。 |
| pre-contact staging | 接触前的准备动作 | 先把夹爪移到物体附近、调好手腕和视角，再尝试抓取。 |
| IK / inverse kinematics | 逆运动学：把“手要到哪里”换成“每个关节转多少” | `MOVE_TO` 不直接猜关节角，而是由 solver 算出关节目标。 |
| operational-space controller | 直接在“手在空间里怎么动”的层面控制机械臂 | 让末端沿直线接近目标，而不是只命令单个关节。 |
| set-point controller | 把某个量调到指定值的控制器 | 将手腕 yaw 调到某角度、夹爪调为闭合。 |
| post-condition | primitive 结束的判定条件 | 已到目标位置、夹爪已张开、达到最大步数或执行失败。 |

一次典型调用可以理解为：

1. Planner 根据 RGB-D 找到杯子和桌面坐标。
2. `MOVE_TO` 用 IK / 控制器把夹爪移动到杯子附近，并调整到合适抓取姿态。
3. `VLA_ACT` 根据视觉尝试真正的接触动作，例如贴近、闭合夹爪、微调。
4. 若抓稳，`MOVE_TO` 负责把杯子搬到目标位置，`RELEASE` 负责松手；若没抓稳，Planner 看到新图像后重新 staging，再次调用 `VLA_ACT`。

因此，解析式原语适合自由空间移动、姿态调整、运输、导航和释放，因为这些阶段目标清晰、可用几何描述；它们不擅长摩擦不确定、不规则抓取、柔性物体、插入或 articulation 等接触丰富操作，这些才交给 `VLA_ACT`。

这里的 “analytic” 不要求每一步都有闭式解，更准确地说是 **基于模型、规则和确定性控制器的动作**，与从数据学习 action chunk 的冻结 VLA 相对。

## 1. 统一 primitive interface

| primitive | 类型 | 负责什么 |
| --- | --- | --- |
| `MOVE_TO` | composite analytic | 用环境内 solver 将末端移到 world-frame Cartesian target。 |
| `MOVE_POSE` | composite analytic | 移动末端时协同调整 pitch 等 pose。 |
| `ROTATE_WRIST` / `ROTATE_PITCH` | atomic analytic | 保持位置、单独调整手腕方向。 |
| `SET_GRIPPER` / `RELEASE` | atomic analytic | 开闭夹爪与满足 release 条件后的释放。 |
| `NAVIGATE_TO` / `MOVE_BASE` | analytic，RoboCasa365 专用 | 大范围移动底盘与局部微调。 |
| `VLA_ACT` | learned primitive | 调用冻结 VLA 的短 action chunks，处理接触丰富操作。 |

planner 通过 JSON 提交调用，例如 `MOVE_TO(x,y,z)` 或 `VLA_ACT(prompt,max_chunks,stop)`。primitive 执行完毕才将控制权返回 planner，因此每次物理操作之后都能重新观察和诊断。

## 2. 为什么 `VLA_ACT` 是“可重试的局部尝试”？

`VLA_ACT` 不是连续运行到任务结束的黑盒。planner 先用解析 primitive 完成目标定位、接近、姿态调节和 pre-contact staging；再调用 VLA 处理抓取、按键、插入或 fixture actuation。执行后检查结果：

1. 接触成功：解析 primitive 负责搬运、释放、后退或进入下一阶段。
2. 接触失败 / 不稳定：planner 读取新 RGB-D，重新 staging，再调用 VLA。
3. 任务语义或布局已变化：planner 重绑定目标和空间参数，不强迫 VLA 沿旧 trajectory 前进。

这相当于把 VLA 从“整条任务 policy”改成“有明确输入分布边界的 contact specialist”。

## 3. Task Specific Memory 与 Global Memory

Harness VLA 的 memory 不是原始 observation replay：

- **Task Specific Memory**：在一个 reference seed 上探索出成功 primitive trace，写为参数化 JSONL。具体坐标被替换为基于当前 RGB-D 的 symbolic perception query，因此能在新布局中重新 grounding。
- **Global Memory**：跨任务积累 success rules 与 failure models，例如避免空抓、警惕 false success、何时应重试 VLA。

> 成功率的主要增益不来自新增 primitive，也不来自修改冻结 VLA 的权重。所有 primitive 都只是 Planner 可调用的工具；`VLA_ACT` 也只是被放到更合适的 pre-contact 状态后再次执行。真正变化的是 **任务编排**：大模型 Planner 决定当前该处理哪个目标、先调用什么工具、给工具绑定什么参数、何时调用 VLA、失败后如何重新 staging 和重试。Harness 学到的是固定工具库的使用方式，而不是新的低层技能。

执行分两阶段：

1. **Bootstrapping**：允许 `RESET`、较长预算与试错；成功后写入两类 memory。
2. **Deployment evaluation**：禁用 `RESET`、预算更严格；在未见扰动中检索 trace，结合实时 observation 重新绑定参数。

这也是论文 few-shot 与 zero-shot 的区别：few-shot 可以使用目标任务的 Task Specific Memory；zero-shot 则禁止检索该任务的两类记忆，只测试 planner 与固定 primitive interface 自身的迁移。

# 实验设置：测的是冻结 VLA 的可控泛化

| benchmark | 测试重点 | 冻结 VLA backend |
| --- | --- | --- |
| LIBERO | 标准 manipulation suite，检查 harness 是否损害 ID 能力 | πRLinf 发布的 π0.5-SFT |
| LIBERO-Pro | instruction redirection（T）与 position swap（S）扰动 | 同一 πRLinf checkpoint |
| RoboCasa365 | 移动厨房、fixture、长程 household manipulation | 冻结 RLDX-1 |
| RoboTwin C2R | clean-to-randomized 双臂操作迁移 | 冻结 LingBot-VLA |

所有评测中 primitive vocabulary 固定；planner 不能在 deployment 时创造新 primitive。Harness VLA (Codex) 与 Harness VLA (CC) 的差异仅是 planner backbone（Codex / Claude Code），而不是 primitive、memory、VLA 或评测协议不同。

# 主要结果

## 结果 1：会不会为了泛化而牺牲标准任务能力？

![](assets/harness_vla_table2_libero.png)

**Table 2 在比什么？** 在没有额外扰动的标准 LIBERO 任务上，对比直接运行冻结 VLA 和加上 Harness 后的成功率。  
**结果是什么？** 冻结 πRLinf VLA 是 95.3%，Harness VLA 是 96.0%。  
**说明什么？** Harness 没有把原来会做的标准任务弄坏。

## 结果 2：面对语义重定向和位置交换，planner 是否真能重新 grounding？

![](assets/harness_vla_table3_liberopro.png)

**Table 3 在比什么？** 在任务被故意改写的 LIBERO-Pro 上，对比冻结 VLA 和 Harness VLA。`T` 是“指令改了”，`S` 是“物体或目标位置换了”；每个数字都是 100 次试验中的 success rate。  
**结果是什么？** 直接冻结 VLA 的平均成功率是 50.0%；Harness VLA + Codex 是 72.1%；Harness VLA + Claude Code 是 **82.4%**。  
**说明什么？** VLA 本身不变，但 Planner 先根据新指令和新位置重新安排移动、调姿和抓取时机，因此能避免冻结 VLA 机械复用旧轨迹。

注：RATS 的 43.8% 只覆盖前六类任务，不能与 Harness 的 8 类任务 overall 完全直接比较。

![](assets/harness_vla_table4_robocasa.png)

RoboCasa365 的 Table 4 中，列是 Atomic-Seen、Composite-Seen、Composite-Unseen。冻结 RLDX-1 的 task-weighted overall 为 30.0%，Harness VLA (Codex) 为 55.4%，提升 25.4 points。增益最大在长程 Composite-Seen（21.3% 到 56.3%）；Composite-Unseen 仍然较低（13.8% / 15.0%），因此结果并不表示未知组合已被完全解决。

## 结果 3：VLA 需要连续控制，还是少量、可重试的调用？

![](assets/harness_vla_fig4_invocation.png)

Fig.4 的横轴是每 episode 最多允许调用 `VLA_ACT` 的次数 $k$，纵轴是 cumulative task success。三个子图对应 LIBERO-Pro、RoboCasa365、RoboTwin C2R。蓝色虚线是直接冻结 VLA baseline；灰色虚线是允许所有 planner-selected invocations 的完整 Harness VLA。

三组任务都在前几次 VLA 调用后快速超过蓝线，再逐渐趋近灰线：LIBERO-Pro 从 3%（$k=0$）到 52%（$k=1$）并在 $k=6$ 到 80%，RoboCasa365 从 0% 到 21%（$k=3$）并在 $k=10$ 到 39%，RoboTwin 从 0% 到 42%（$k=2$）并在 $k=8$ 到 58%。这说明 VLA 应被稀疏地反复调用，而不是持续接管所有控制步骤。

![](assets/harness_vla_fig7_decomposition.png)

Fig.7 给出两条 rollout：上方先 VLA 尝试抓取，再由 `MOVE_TO` 发现未抓住目标、返回重试 `VLA_ACT`，最终解析控制负责搬运和 release；下方在厨房任务中，VLA 负责抓碗和放碗入微波炉，解析 primitive 负责定位、推入、关门和移动。

## 结果 4：解析 primitive 和 VLA primitive 的分工是否符合设计？

![](assets/harness_vla_fig6_attribution.png)

Fig.6 的纵轴是成功 rollout 中，最终 success predicate 在哪一类 primitive 后触发的比例。蓝色是 analytic primitive finish，橙色是 VLA primitive finish。

LIBERO 的 Spatial / Object / Goal / LIBERO-10 中，72%–84% 的成功在解析 primitive 后完成：VLA 先建立稳定接触，之后 `MOVE_TO`、`RELEASE` 等完成搬运或放置。RoboCasa365 的 Composite-Unseen / Atomic 中，83% / 86% 成功在 VLA primitive 后完成；RoboTwin 也有 66% 如此。原因是这些任务的 terminal predicate 更依赖 fixture actuation、受约束放置或双臂接触。

这张图不比较哪个 primitive “更强”，而是验证职责划分：解析控制围绕接触操作组织任务；VLA 保留最难手工建模的接触阶段。

# 局限与工程启发

## 局限

- **尚非闭环学习系统**：planner 与冻结 VLA 之间没有 joint fine-tuning，也不利用环境 reward 或人类偏好更新 VLA。
- **记忆建立仍需探索**：few-shot 成功依赖 reference-seed bootstrapping；zero-shot 面对 spatial swap 的表现明显下降。
- **高层 feedback 不够细**：缺少 fine-grained image captioning 时，复杂 clutter 中的结构推理受限。
- **固定库可能不够**：当任务反复暴露现有 primitive 无法表达的抽象时，仍需未来的 skill discovery / primitive expansion。
- **依赖环境接口**：解析 primitive、RGB-D、world-frame 坐标与 benchmark success predicate 都需要可靠可用。

## 工程启发

1. 冻结 VLA 不意味着只能端到端 rollout；可先把它封装成参数受控、可停止、可重试的局部工具。
2. 先用可靠解析 primitive 降低空间 / 姿态分布偏移，再让 VLA 做接触丰富操作，常比让 VLA 独自承受全任务分布变化更稳。
3. 记忆应保存可重绑定的程序结构与失败规则，而不只是原始轨迹或文本总结。
4. 评测 frozen-policy harness 时，必须区分 few-shot memory、zero-shot transfer、planner backbone 与 VLA backend；否则容易把记忆、agent 或 VLA 的贡献混为一谈。

# 总结

Harness VLA 把冻结 VLA 的角色缩小为 `VLA_ACT`：一个局部、可重试的 contact-rich primitive。agentic planner 通过固定 analytic primitives 完成语言 grounding、空间 staging、运输、释放和失败恢复；Task Specific Memory 复用成功 primitive trace，Global Memory 避免重复失败。实验显示，这种 harness 能保持标准 LIBERO 能力，并显著改善语义重定向、位置交换和长程厨房任务；但它仍依赖环境提供的解析接口与 bootstrapping memory，尚未让 VLA 本身从奖励中继续学习。

## 索引信息

> 类别：论文笔记 / 机器人与 VLA / Agentic Manipulation  
> 索引标签：#VLA #Agent #Memory #FrozenPolicy #RobotManipulation #HarnessVLA
