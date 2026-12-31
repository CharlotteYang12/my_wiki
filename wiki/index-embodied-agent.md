# Robot-Use Agent（RUA）

> Robot-Use Agent 研究通用大模型如何操控机器人完成任务。核心难点是把对指令和场景的理解转化为行动，并根据执行结果持续修正计划。

[VLA](./index-embodied.md) 侧重从视觉和语言生成动作，RUA 更关注如何通过[多轮观察与决策](./agent-react.md)完成整个任务。两者可以结合：Agent 负责规划和纠错，VLA 负责执行。

# 研究方向

| 技术路线 | 核心研究问题 | 代表工作 |
| --- | --- | --- |
| [Harness Engineering](#harness-engineering) | 固定模型，工具与系统设计能把能力提升到什么程度？ | Astranomy、OpenRUA、JustRUA、AMP1、uni-robot-agent、X-Harness、Skydive |
| [Native Robot Intelligence](#native-robot-intelligence) | 如何通过后训练让模型获得可迁移的机器人操作能力？ | PEAR、Neso、Fast-RUA、Unified-RUA、Ora |
| [Self-Improving Agent](#self-improving-agent) | 不更新权重，Agent 能否利用执行反馈持续改进自身？ | Robota-RSI |
| [Inference & System Scaling](#inference--system-scaling) | 如何在保持任务成功率的同时，降低决策延迟和计算成本？ | SpecRUA、RUAcc-3D、Fast-RUA |

前三条路线研究**能力从哪里来**：人工设计的系统、训练得到的模型，或 Agent 自己积累的经验。第四条研究**使用这些能力的代价**，贯穿前三条路线。

[评估方法](#benchmark-与评估方法) · [阅读清单](#分方向阅读清单) · [论文对比](#论文对比) · [下一篇读什么](#阅读建议)

# 团队工作
| 优先级 | 调研方向 | 核心假设 | 代表论文 |
|---|---|---|---|
| **P0** | 原生 Agent 闭环 RL | 物理交互可以进一步激发模型智能 | PEAR、Neso |
| **P0** | 大模型生成仿真环境（Environment Scaling） | 大模型可以自主构建闭环训练环境，通过扩大环境规模提升智能 | [RoMA](./embodied-roma.md)、RoboGen |
| **P0** | 通用大模型＋工具 | 大模型已有的智能可以解决大量操作问题 | JustRUA、Fast-RUA |
| **P0** | VLM＋已有 VLA 协同 | 通用推理能力可以补足现有运动策略 | X-Harness |
| **P1** | 推理与动作统一建模 | 一个模型可以兼顾推理和实时控制 | Unified-RUA、Ora |
| **P1** | Agent 自主进化 | 环境反馈可以持续改善工具和技能 | Robota-RSI |

# Benchmark 与评估方法

[具身任务 Benchmark 图解](./embodied-rua-benchmarks.md) 介绍 14 个评测集的任务、规模和平台。看 Astra 如何做[桌面抓放](./embodied-rua-benchmarks.md#桌面操作与泛化)、[记忆任务](./embodied-rua-benchmarks.md#记忆与长任务)和[双臂操作](./embodied-rua-benchmarks.md#综合操作)，再对照[主要榜单前五与方法](./embodied-rua-benchmarks.md#主要榜单前五)。

- **单项能力**：[场景理解](./embodied-rua-benchmarks.md#场景理解) · [桌面操作与泛化](./embodied-rua-benchmarks.md#桌面操作与泛化) · [精细操作与双臂协作](./embodied-rua-benchmarks.md#精细操作与双臂协作) · [记忆与长任务](./embodied-rua-benchmarks.md#记忆与长任务)
- **综合能力**：[RoboDojo](./embodied-rua-benchmarks.md#综合操作) 在双臂平台上换任务，[RobotWorld](./embodied-rua-benchmarks.md#跨本体控制) 还换机器人，覆盖机械臂、车辆和无人机。

# 分方向阅读清单

点击「已读」看笔记，点击标题看原文。**P0** 先读 · **P1** 对照读 · **P2** 按需读。

## Harness Engineering

保持模型不变，逐项替换感知工具、记忆和动作接口，才能分清哪些能力来自模型，哪些依赖外部系统。

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ✅ [已读](./embodied-astranomy.md) | [Astranomy](https://research.nvidia.com/labs/srl/projects/astranomy/) | 2026-10-14 | 同一个 Astra 直控、持续交互或监督专用策略，为什么持续交互成功率最高也最贵？ | P0 |
| ⬜ 待读 | [JustRUA](https://arxiv.org/abs/2611.16009) | 2026-11-11 | 分别测试记忆、动作接口和几何信息 | P0 |
| ✅ [已读](./embodied-x_harness.md) | [X-Harness](https://google-research.github.io/x-as-policies/) · [论文：Toward Agentic Robotics](https://arxiv.org/abs/2611.34778) | 2026-11-25 | 提前写好检查和重试逻辑，卡住后再请大模型补救 | P0 |
| ⬜ 待读 | [Skydive](https://openai.com/index/meet-skydive/) · [Tutor 真机演示报道](https://www.tokenpost.com/news/technology/75414) | 2026-12-14（产品） | 桌面 Agent 看四路实时画面，点击遥控按钮把积木放进盒子 | P1 |
| ✅ [已读](./embodied-harness_vla.md) | [Harness VLA](https://arxiv.org/abs/2607.08448) | 2026-07-09 | 冻结 VLA，用记忆和重试挽回失败 | P1 |
| ⬜ 待读 | [OpenRUA](https://arxiv.org/abs/2610.02459) | 2026-10-01 | Coding Agent 写代码操作 ROS 2 | P1 |
| ⬜ 待读 | [uni-robot-agent](https://arxiv.org/abs/2611.01560) | 2026-11-01 | 不同模型和机器人共用一套工具接口 | P1 |
| ⬜ 待读 | [AMP1](https://arxiv.org/abs/2611.09892) | 2026-11-06 | 用代码控制单臂、双臂和移动机器人 | P1 |

## Native Robot Intelligence

通过示范、环境试错或蒸馏训练模型。关键看换了任务、场景或机器人之后，学到的能力还能保留多少。

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ✅ [已读](./embodied-pear.md) | [PEAR](https://arxiv.org/abs/2611.18562) | 2026-11-13 | 不给示范，只靠仿真试错学控臂 | P0 |
| ✅ [已读](./embodied-roma.md) | [RoMA（NTU S-Lab）](https://arxiv.org/abs/2611.41797) | 2026-11-30 | Coding Agent 合成 5,000 个带反例校验 `check()` 的环境，加标定射线算术怎样零样本跨引擎/真机并快 PEAR 8.9×？ | P0 |
| ✅ [已读](./embodied-fast_rua.md) | [Fast-RUA](https://arxiv.org/abs/2612.06021) | 2026-12-03 | 三维工具和短示范各省了多少算力？单轮决策快，整项任务也快吗？ | P0 |
| ⬜ 待读 | [Neso](https://arxiv.org/abs/2612.02557) | 2026-12-01 | 用中间进度训练，再把能力蒸馏到 4B | P0 |
| ⬜ 待读 | [Unified-RUA](https://arxiv.org/abs/2612.16356) | 2026-12-10 | 同一模型何时推理、何时直接生成轨迹？ | P1 |
| ✅ [已读](./embodied-ora.md) | [Ora（Amazon FAR）](https://ora-omni.github.io/) | 2026-12-15 | 不外挂动作专家、不调工具，5 个 FSQ 离散 token + 混合注意力 KV 淘汰 + Dr. GRPO 怎样把推理与 30 Hz 双臂控制放进同一条 1M 流？ | P0 |

## Self-Improving Agent

区别于人工设计工具，这条路线让 Agent 自己分析执行记录，把有效的纠错方法写成可跨任务复用的程序。

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ⬜ 待读 | [Robota-RSI](https://arxiv.org/abs/2612.13193) · [项目页](https://robota-ai.github.io/robota-rsi/) | 2026-12-08 | 根据失败记录改写程序，把纠错步骤变成技能 | P0 |

## Inference & System Scaling

减少生成量、并行执行和硬件加速解决的是不同瓶颈。[Fast-RUA 与 Astranomy 的效率对比](./embodied-fast_rua.md#部署一轮不到一秒整项任务呢)把单次决策、调用次数和整项耗时分开看；[动作执行与衔接](./action_policy-rtc.md)还会影响机械臂能否连续运动。

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ⬜ 待读 | [SpecRUA](https://arxiv.org/abs/2612.14929) | 2026-12-09 | 提前执行查询，减少等待 | P1 |
| ⬜ 待读 | [PyRUA-Coder 1.0](https://arxiv.org/abs/2612.17172) | 2026-12-10 | 用代码和短注释代替长推理 | P1 |
| ⬜ 待读 | [RUAcc-3D](https://arxiv.org/abs/2612.11103) | 2026-12-07 | 芯片和工具协同加速，区分仿真与实测 | P2 |

## 评测与直控基础读物

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ⬜ 待读 | [GPT-6 Direct Robot Control](https://arxiv.org/abs/2610.28259) | 2026-10-20 | 为什么看得懂却抓不准？ | P0 |
| ⬜ 待读 | [Astra on RoboMME](https://arxiv.org/abs/2610.17350) | 2026-10-12 | 失败是因为忘了，还是做错了？ | P0 |
| ⬜ 待读 | [LIBERO-Agent](https://arxiv.org/abs/2609.39507) | 2026-09-30 | 长短任务的成功率和耗时 | P1 |
| ⬜ 待读 | [RobotWorld](https://arxiv.org/abs/2610.10409) | 2026-10-07 | 换机器人后还能否完成任务 | P1 |
| ⬜ 待读 | [Gemini Robotics / Robotics-ER](https://arxiv.org/abs/2503.20020) | 2025-03-25 | 场景理解与动作执行如何分工 | P1 |
| ⬜ 待读 | [ERQA-Plus](https://arxiv.org/abs/2606.17639) | 2026-06-16 | 哪类空间推理最容易错 | P2 |
| ⬜ 待读 | [RoboBench](https://arxiv.org/abs/2510.17801) | 2025-10-20 | 规划和失败诊断能力 | P2 |
| ⬜ 待读 | [VSI-Bench](https://arxiv.org/abs/2412.14171) | 2024-12-18 | 看视频记位置、估距离 | P2 |

# 论文对比

| 问题 | 对照阅读 | 关键区别 |
| --- | --- | --- |
| 工具作用 | [Astranomy](./embodied-astranomy.md#4-持续会话的价值在记忆还是工具) × [Fast-RUA](./embodied-fast_rua.md#2-相比-pear为什么要引入-3d-工具) | 给模型 Python 自己算，和直接提供三维测量接口，分别省了谁的工作？ |
| 能力来源 | PEAR × JustRUA | 训练模型与改进外部系统，各自能解决什么问题？ |
| 空间推理 | PEAR × Fast-RUA | 哪些几何关系值得模型学习，哪些适合交给工具计算？ |
| 模型规模 | PEAR × Neso | 大模型学到的操作能力，能否蒸馏到小模型？ |
| 经验积累 | PEAR × Robota-RSI | 经验存入权重或写成程序，哪种方式更容易迁移？ |
| 调用时机 | [Fast-RUA](./embodied-fast_rua.md) × [X-Harness](./embodied-x_harness.md#卡住再问为什么有时比一直问更划算) | 每轮快速生成短程序，还是复用已有程序、失败后再问？ |
| 实时性 | Fast-RUA × SpecRUA | 缩短推理与并行执行，分别能减少哪部分延迟？ |
| 架构选择 | Harness VLA × Unified-RUA × [Ora](./embodied-ora.md) | 推理与动作应该分层协作、切模式生成，还是直接放进同一条离散动作—推理 Token 流做端到端 RL？ |
| 环境规模与几何迁移 | [PEAR](./embodied-pear.md) × [RoMA](./embodied-roma.md) | 手写仿真学隐式像素比例，还是 Coding Agent 批量合成可验证环境 + 显式相机标定射线算术？ |

**会用工具，不等于会少想。** [PEAR](./embodied-pear.md#每一步都要长推理能不能少想一点) 直接降低推理预算，成功率明显下降。[Fast-RUA 的消融](./embodied-fast_rua.md#5-核心消融为什么-rl-训练能省这么多算力)显示，加上几何工具后直接做 RL，模型仍然每轮写四千多个 token；先学简短示范再试错，每轮只需约一百个。

# 阅读建议

- **入门**：先读 [Astranomy](./embodied-astranomy.md)，分清记住上次尝试和调用工具各有什么用；再读 JustRUA 和 [X-Harness 的七组实验](./embodied-x_harness.md#七组实验给出的设计选择)，看哪些动作适合交给 VLA，哪些判断可以提前写进程序。
- **读完 PEAR 和 Fast-RUA**：接着读 [Neso](https://arxiv.org/abs/2612.02557)，看缩短推理之外，能否把操作能力蒸馏到小模型；再读 [Robota-RSI](https://arxiv.org/abs/2612.13193)，看纠错经验能否直接写成可复用的程序。
- **值得验证**：用改进后的程序收集成功轨迹，再训练模型。拿掉新工具、换个场景，模型还能自己纠错吗？

## 索引信息

> 类别：专题索引 / 机器人与 VLA / Robot-Use Agent
> 索引标签：#RUA #RobotUseAgent #EmbodiedAI #Harness #RL #SelfImprovement #GPT6-Astra #Benchmark #索引
