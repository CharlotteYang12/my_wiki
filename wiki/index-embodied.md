> 具身智能（Embodied AI）不是单一模型赛道，而是从**高层大脑推理（通用多模态大模型 / Agent）**、**中层视语动策略（VLA / WAM / Action Policy）**到**底层高频物理执行（人形全身控制 / 动作跟踪）**的完整技术栈。本页梳理具身论文的核心分类、**具身 VLA 与 GPT-6 Astra / Gemini 4 Argon 等通用大模型的本质区别与榜单体系**，并盘点本 wiki 已收录与待补论文。

# 一、具身智能的六大论文类别

按「控制频率从低到高、抽象程度从高到低」的栈式视角，具身论文可归为六条主线：

| 类别 | 核心在解决什么问题 | 典型输入 → 输出 | 控制频率 | 代表工作 |
| --- | --- | --- | --- | --- |
| **1. 具身大脑 / 通用大模型直控** | 靠通识、空间理解、长上下文记忆与工具调用做长程规划，甚至零样本直接输出末端 waypoint 控臂 | 多图/视频 + 复杂指令 + 历史记忆 → 问答 / 计划 / 代码 / 末端位姿 | 0.1–2 Hz（慢思考） | GPT-6 Astra、Gemini 4 Argon / Gemini Robotics-ER、Claude Opus 5.5 |
| **2. VLA 架构与动作表示** | 把 VLM 的语义泛化和机器人连续精细操作拼在一起：怎么表示动作（Flow / Diffusion vs 离散 Token）、怎么兼顾快慢系统与实时推理 | 多视角图像 + 指令 + 本体状态 → 动作块（Action Chunk） | 10–50 Hz（快直觉） | $\pi_0$、$\pi_{0.5}$、OpenVLA、GR00T N1、Galaxea G0.5、RTC、ActionCodec、OAT |
| **3. 具身数据、预训练与世界模型** | 真机遥操数据太贵不够 scale：怎么低成本采数、怎么借百万小时人类视频预训练、怎么用「先预测未来世界再出动作」的 WAM 提升跨本体迁移 | 野外手持示教 / 人类第一视角视频 / 异构机器人数据 → 通用表征或视频+动作联合生成 | 离线预训练 / 10–50 Hz | ALOHA、UMI、EgoMimic、EmbodiedMidtrain、Dyna-2（WAM）、V-JEPA 2 |
| **4. 具身 RL、后训练与 BC 机理** | 纯模仿学习（BC）有演示上限且怕分布偏移：怎么让机器人从失败、纠错和在线试错里越练越强，以及 BC 反常现象的理论根因 | 策略 rollout + 价值/奖励/人工干预 → 更新后的更稳策略 | 训练期迭代 / 推理期引导 | $\pi^*_{0.6}$（RECAP）、$\pi$RL、Flow Policy 推理期梯度引导、BC Mystery |
| **5. 人形全身控制与动作跟踪（WBC）** | 29+ 自由度浮基人形如何在重力、力矩和间断地面接触下站稳、行走、翻滚、后空翻并 Sim-to-Real | 关节编码器 + IMU 历史 + 参考动作 / 速度指令 → 50 Hz 关节目标角/力矩 | 50 Hz（物理硬实时） | ExBody2、ASAP、BeyondMimic、SONIC、SuperMimic |
| **6. 长程编排与 Agent Harness** | 单个 VLA 擅长局部接触操作但不会全局纠错：把冻结 VLA 当底层工具，用大模型 Planner + 记忆 + 解析运动控制串联长程任务 | 任务流 + 观测记忆 → 调用解析移动 / 冻结 VLA 原语 / 失败重试 | 分层混合 | Embodied Harness VLA |

> **一句话串起六大类**：**类别 5** 保证机器人「站得稳、动得像人」，**类别 2** 保证手眼协调「抓得准、做得细」，**类别 3** 解决「数据从哪来、怎么 scale」，**类别 4** 解决「怎么越用越强、不卡在模仿上限」，**类别 1 & 6** 解决「能不能听懂复杂要求、记住前因后果、失败了会换办法」。

---

# 二、核心辨析：具身 VLA 和 GPT-6 Astra 等通用大模型有什么区别？

2026 年具身领域最热的分歧之一是：**既然 GPT-6 Astra、Gemini 4 Argon、Claude Opus 5.5 这类前沿通用多模态大模型越来越强，甚至能零样本直接输出末端动作控制机械臂，还需要专门训练 VLA 吗？**

## 1. 本质区别：聪明但笨手的指挥官 vs 麻利但健忘的熟练工

| 对比维度 | 通用前沿大模型（GPT-6 Astra / Gemini 4 Argon / Opus 5.5） | 专用具身 VLA（$\pi_{0.5}$ / $\pi^*_{0.6}$ / G0.5 / GR00T N1） |
| --- | --- | --- |
| **定位与角色** | **System 2 大脑 / 通用 Agent**：可做高层推理与规划，也可通过轻框架直接发低频 waypoint 控臂 | **System 1 运动策略（或双系统融合）**：专职把实时视觉 + 本体状态映射成高频连续动作块 |
| **数据与训练** | 互联网万亿级图文/视频/代码/工具交互；几乎不针对特定机械臂做动作微调 | 大规模真机遥操 + 人类视频 + 具身共训，端到端拟合动作分布 |
| **控制接口与延迟** | 输出离散关键点（waypoint）、抓取坐标或 Python 控制代码；单步推理秒级甚至分钟级，**难做 50 Hz 闭环** | 直接输出 10–50 Hz 连续关节/末端动作块（配合 RTC 可低延迟异步闭环） |
| **最强能力** | **长上下文记忆、开放世界语义、多步逻辑规划、写代码调分割/深度工具、零样本跨任务** | **高接触精细操作（叠衣、插孔、柔性物体）、力/速度平滑协调、低延迟抗干扰** |
| **致命短板** | **「看得懂 ≠ 做得到」**：几何对齐差、难以预判物理接触后果、安全边界弱、推理太慢 | **「做得细 ≠ 想得深」**：长程记忆短、复杂语言重绑定弱、换新场景或任务逻辑容易懵 |

### 2026 年实证给我们的清晰边界

- **GPT-6 Astra 直接当策略，强在哪、断在哪？**
  - **记忆与规划类任务出现惊人反超**：在考时序/空间/物体/程序记忆的 **RoboMME** 上，冻结的 GPT-6 Astra 把整段历史塞进上下文直接输出末端 waypoint，零样本拿到 **92.1%**，不仅远超专用训练榜首（60.8%），甚至超过带技能接口的人类基线（90.5%）；在双臂 **RoboTwin 2.0** 上也达到 **76.0%**。
  - **一到精确物理与复杂接触立刻露馅**：在强调精确位姿对齐与物理后果预测的 **LIBERO-GeoMotion** 上，GPT-6 Astra 零样本只有 **11.1%**；在覆盖操作/移动/足式/驾驶/飞行的多本体综合榜 **RobotWorld（84 项）** 上，Astra 只完成 **19.0%**（16/84，Opus 5.5 为 15.5%）；在 **LIBERO-Agent** 上简单短程 100%，但困难短程掉到 40%、困难长程仅 22%，且单任务平均耗时 **11.5 分钟**（消耗 1.38M tokens）。真机上能完成简单抓取放置，但精密插装与接触安全依然薄弱。
- **Gemini 4 Argon / Gemini Robotics-ER 的分层路线**：
  - Google DeepMind 明确把 **ER（Embodied Reasoning）** 定位为「围绕 VLA 的大脑，而非取代 VLA」——ER 负责看懂场景、多步规划、指向/轨迹预测甚至单图 Real2Sim 造仿真数据，再把 50 Hz 精细控制交给底层 VLA（类似 [[embodied-harness_vla]] 的分层思路）。

> **一句话判断**：前沿大模型已经开始吞掉「高层规划、长程记忆、简单稀疏 waypoint 操控」的地盘，但在**高频连续接触操作、精密几何力控、毫秒级实时闭环与全身动态平衡**上，专用 VLA / WAM / WBC 依然不可替代；未来主流是 **「前沿 VLM 当大脑/编排层 + 专用 VLA/WBC 当小脑执行层」** 的深度协同。

## 2. 榜单地图：各类榜单到底在测什么能力？（别把刷榜混为一谈）

看具身论文时最容易踩的坑，是把**“看图做选择题的分数”**和**“真机闭环成功率”**混成一回事。当前主流榜单必须按**四个层级**分开看：

| 榜单层级 | 代表 Benchmark | 测什么能力 | 是否有物理闭环执行 | 读榜防坑提示 |
| --- | --- | --- | :---: | --- |
| **一、具身推理问答榜（测“大脑”懂不懂）** | **ERQA**（400 题）、**ERQA-Plus**（1,766 题）、**VSI-Bench**（5,000+ 视频空间题）、**RoboBench**（6,092 题五维大脑评测） | 空间关系、3D 尺度、多视角对应、轨迹/可供性预测、失败诊断 | ✗（纯图文/视频 QA） | **高分 ≠ 机器人能做好**。例如 Gemini 4 Argon 在 ERQA 拿到 87%（Opus 5.5 82.3%、Astra 81.0%），测的是看懂物理场景的能力，不含任何机械臂控制。 |
| **二、Agent 直控与记忆操作榜（测大模型下场控臂）** | **RoboMME**（16 类记忆操作）、**LIBERO-Agent**（200 任务 Agent 原生交互）、**RobotWorld**（84 任务 5 大本体） | 长上下文记忆保持、自主看图/调工具、从失败反馈中纠偏、跨本体泛化 | ✓（低频/工具闭环） | 极度利好长上下文前沿 VLM，但往往允许分钟级推理与高 token 消耗，不能直接拿去和 50 Hz 实时 VLA 比部署可用性。 |
| **三、经典 VLA 操作仿真榜（测高频闭环策略）** | **LIBERO** 及抗扰动变体（**LIBERO-Plus / Pro / GeoMotion**）、**SimplerEnv**、**CALVIN**（长程指令链）、**RoboTwin 2.0**（双臂）、**RoboDojo** | 视觉-语言到高频动作块的映射、桌面接触操作、多步指令串联、抗扰动与 Sim-to-Real 排序一致性 | ✓（高频闭环） | 老榜（如原版 LIBERO）已接近饱和；看新结果要重点盯 **LIBERO-Pro / GeoMotion、RoboTwin 2.0、RoboDojo** 以及跨榜 Elo 标定。 |
| **四、人形全身控制与跟踪榜（测动力学平衡）** | **LAFAN1**、**AMASS**、**BONES-SEED**（129k 动作库）、**推搡恢复测试 & 真机 Unitree G1 实测** | 浮基全身动力学平衡、高速接触切换、海量动作覆盖、抗外扰与真机 Sim-to-Real | ✓（50 Hz 强物理） | 必须区分**训练集覆盖度**（如 SuperMimic 129k 零失败）与**未见动作 OOD 泛化**，以及是纯平地还是复杂地形/物体交互。 |

---

# 三、本 Wiki 已收录全景（我们现在有什么）

截至目前，本 wiki 已沉淀 **22 篇具身相关笔记**（覆盖 `机器人与 VLA`、`Action Policy`、`强化学习（具身域）` 与 `RL 世界模型`），按六大类别盘点如下：

### 1. 具身大脑 / 通用大模型直控（0 篇 — ⚠️ 当前最大空白）
- 暂无收录（GPT-6 Astra 直控系列、Gemini Robotics-ER、ERQA/RoboBench 均待补）。

### 2. VLA 架构与动作表示（8 篇 — ✅ 积累最扎实）
| 页面 | 时间 | 一句话定位 |
| --- | --- | --- |
| [embodied-pi_0_5](./embodied-pi_0_5.md) | 2025-04 | **$\pi_{0.5}$**：异构共训 + 高层语义子任务预测 + Flow Action Expert，打开开放世界家庭泛化。 |
| [embodied-galaxea_g_0_5](./embodied-galaxea_g_0_5.md) | 2026-06 | **Galaxea G0.5**：统一自回归 VLA（单 decoder 同时出 CoT 与 ActionCodec token）+ 视觉记忆。 |
| [action_policy-rtc](./action_policy-rtc.md) | 2025-06 | **Real-Time Chunking**：把高延迟 VLA 的异步 chunk 切换写成 flow inpainting，无痛保实时闭环。 |
| [action_policy-oat](./action_policy-oat.md) | 2026-02 | **OAT**：有序可前缀解码的动作 tokenizer，支持随时截断（anytime）生成。 |
| [action_policy-action_codec](./action_policy-action_codec.md) | 2026-02 | **ActionCodec**：从 VLA 可学习性而非重构误差出发，提出高重叠率/跨模态对齐/token 独立四大分词原则。 |
| [action_policy-action_chunking_why](./action_policy-action_chunking_why.md) | 2026-08 | **Why Action Chunking**：拆解 chunking 收益来自非马尔可夫表达、旧观测隔离误差与隐式集成。 |
| [action_policy-flow_matching_5min](./action_policy-flow_matching_5min.md) | — | **Flow Matching 5 分钟直觉**：速度场插值入门，VLA 连续动作头前置基础。 |
| [action_policy-ar_decoding](./action_policy-ar_decoding.md) | — | **AR 解码笔记**：离散动作头的采样与 greedy 默认选择。 |

### 3. 具身数据、预训练与世界模型（7 篇 — ✅ 脉络完整）
| 页面 | 时间 | 一句话定位 |
| --- | --- | --- |
| [embodied-aloha](./embodied-aloha.md) | 2023-04 | **ALOHA + ACT**：低成本双臂遥操硬件 + Action Chunking + CVAE，开启轻量精细操作范式。 |
| [embodied-umi](./embodied-umi.md) | 2024-02 | **UMI**：脱离机器人的手持 GoPro 夹爪野外示教 + 相对末端轨迹 + Diffusion Policy。 |
| [embodied-ego_mimic](./embodied-ego_mimic.md) | 2024-10 | **EgoMimic**：第一视角人类手部 3D 轨迹与机器人数据统一表征共训 ACT。 |
| [embodied-midtrain](./embodied-midtrain.md) | 2026-04 | **EmbodiedMidtrain**：用轻量分类器从通用 VLM 数据中筛出亲和 VLA 分布的子集做中段训练。 |
| [embodied-dyna_2](./embodied-dyna_2.md) | 2026-08 | **Dyna-2（WAM）**：百万小时人类第一视角视频预训练世界-动作模型，给出 human→robot scaling law。 |
| [world_model-jepa](./world_model-jepa.md) | 2025-06 | **V-JEPA 2 / H-JEPA**：隐空间视频预测世界模型 + action-conditioned MPC 与分层规划。 |
| [world_model-dreamer_v4](./world_model-dreamer_v4.md) | 2025-09 | **DreamerV4**：可扩展离线世界模型与想象 RL（通用底座，常用于对照具身世界模型）。 |

### 4. 具身 RL、后训练与 BC 机理（4 篇 — ✅ 深度很够）
| 页面 | 时间 | 一句话定位 |
| --- | --- | --- |
| [embodied-pi_0_6](./embodied-pi_0_6.md) | 2025-11 | **$\pi^*_{0.6}$（RECAP）**：分布式价值函数转优势条件 + 自主 rollout + 人工纠错迭代拔高真机 VLA。 |
| [rl-pirl](./rl-pirl.md) | 2025-10 | **$\pi$RL**：给 Flow-based VLA 补齐 SDE 探索与可算对数似然，用在线 PPO 超越 few-shot SFT。 |
| [rl-test_time_gradient_guidance_flow_policies](./rl-test_time_gradient_guidance_flow_policies.md) | 2026-06 | **推理期梯度引导 Flow Policy**：测试时用 Q 函数梯度拉偏去噪轨迹，提升离线 RL 动作质量。 |
| [embodied-behavioral_cloning_mystery](./embodied-behavioral_cloning_mystery.md) | 2026-08 | **BC Mystery**：fresh-data 仿真拆穿 BC 过拟合、开环反胜、大动作头等四大反常现象的根因。 |

### 5. 人形全身控制与动作跟踪（2 篇 — 🟡 已有最新高点，缺上游对照）
| 页面 | 时间 | 一句话定位 |
| --- | --- | --- |
| [embodied-super_mimic](./embodied-super_mimic.md) | 2026-10 | **SuperMimic**：单个确定性可微 MLP 世界模型 + 短视界 BPTT/Critic，单卡 3 小时反超百卡 SONIC，2 卡 129k 动作 0 失败并上真机 G1 后空翻。 |
| [embodied-bfm_zero](./embodied-bfm_zero.md) | — | **Unitree G1 自由度与观测速查**：29-DoF 分布与本体历史维度计算笔记。 |

### 6. 长程编排与 Agent Harness（1 篇）
| 页面 | 时间 | 一句话定位 |
| --- | --- | --- |
| [embodied-harness_vla](./embodied-harness_vla.md) | 2026-07 | **Embodied Harness VLA**：冻结 VLA 做接触原语，大模型 Planner + 记忆 + 解析原语管重绑定与失败恢复。 |

> **现状诊断**：我们在 **Action Policy / Tokenization、VLA 后训练 RL、人类视频 WAM、以及最新单卡人形世界模型** 上已经有很强的纵深；但有**三块明显短板**：① 2026 前沿通用大模型直控与具身大脑评测（完全空白）；② VLA 奠基几大里程碑（Diffusion Policy / OpenVLA / $\pi_0$ / GR00T N1）；③ 人形全身控制的前置标杆（BeyondMimic / SONIC / ASAP）。

---

# 四、我们还需要读什么？（待补论文清单）

> 状态说明：`⬜ 未收录` 表示待补读；按研究主线分组，优先挑**定义范式或划清能力边界**的高杠杆论文。

## 方向 A：前沿大模型直控 vs 具身 VLA（补齐最大空白）

| 论文 / 报告 | 时间 | 状态 | 为什么值得读 |
| --- | --- | --- | --- |
| **Can a Frontier VLM Serve as a Robot Policy for Memory-Dependent Manipulation?**（GPT-6 Astra on RoboMME，[arXiv:2610.17350](https://arxiv.org/abs/2610.17350)） | 2026-10 | ⬜ 未收录 | 直接看冻结 GPT-6 Astra 如何零样本靠全上下文记忆在 RoboMME 拿到 92.1% 反超人类与专用策略，以及剩下 63 个失败卡在哪。 |
| **Large Multimodal Models for Direct Robot Control: GPT-6 as a Beginning**（[arXiv:2610.28259](https://arxiv.org/abs/2610.28259)） | 2026-10 | ⬜ 未收录 | 最系统的 GPT-6 Astra 闭环直控体检报告：测深度/ICL/触觉 + 五大操作榜 + 提出 **LIBERO-GeoMotion**（11.1%）精准暴露「语义理解 ≠ 物理执行」。 |
| **RobotWorld**（[arXiv:2610.10409](https://arxiv.org/abs/2610.10409)） | 2026-10 | ⬜ 未收录 | 84 任务跨操作/移动/足式/驾驶/飞行多本体 Agent 评测，对比 Astra（19.0%）与 Opus 5.5（15.5%）的互补能力与真实失败轨迹。 |
| **LIBERO-Agent**（[arXiv:2609.39507](https://arxiv.org/abs/2609.39507)） | 2026-09 | ⬜ 未收录 | 把感知、短程、长程彻底拆开测原生 Agent 控臂，揭示 Astra 等大模型在长程与 token/时间成本上的硬瓶颈。 |
| **Gemini Robotics & Gemini Robotics-ER（ERQA）**（Google DeepMind，[arXiv:2503.20020](https://arxiv.org/abs/2503.20020)） | 2025-03 | ⬜ 未收录 | 理解「ER 具身大脑 + VLA 动作层」分层范式的源头论文，并看清 ERQA 评测到底怎么设计。 |
| **ERQA-Plus**（[arXiv:2606.17639](https://arxiv.org/abs/2606.17639)） / **RoboBench**（[arXiv:2510.17801](https://arxiv.org/abs/2510.17801)） | 2025–2026 | ⬜ 未收录 | 细粒度拆解具身大脑在时序推理、路径规划与失败诊断上的短板，建立评判 VLM 具身榜单的眼光。 |

## 方向 B：VLA 与 Action Policy 奠基坐标（补齐上游演化）

| 论文 / 报告 | 时间 | 状态 | 为什么值得读 |
| --- | --- | --- | --- |
| **Diffusion Policy**（Chi et al., RSS 2023，[arXiv:2303.04137](https://arxiv.org/abs/2303.04137)） | 2023-03 | ⬜ 未收录 | 把动作预测从回归变成条件生成（解决多模态动作平均化），现代生成式动作策略的真正起点。 |
| **OpenVLA**（Kim et al., CoRL 2024，[arXiv:2406.09246](https://arxiv.org/abs/2406.09246)） | 2024-06 | ⬜ 未收录 | 开源 VLA 基石（DINOv2+SigLIP 双视觉塔 + 离散动作 token），理解离散 VLA 路线与后续 ActionCodec 改进的对照原点。 |
| **$\pi_0$**（Physical Intelligence，[arXiv:2410.24164](https://arxiv.org/abs/2410.24164)） | 2024-10 | ⬜ 未收录 | 定义了「VLM 主干 + Flow Matching Action Expert」的现代 VLA 标准形态，补完后与已有的 $\pi_{0.5}$ / $\pi^*_{0.6}$ 构成完整三部曲。 |
| **GR00T N1**（NVIDIA GEAR，[arXiv:2503.14734](https://arxiv.org/abs/2503.14734)） | 2025-03 | ⬜ 未收录 | 开源双系统（System 2 VLM + System 1 DiT）人形 VLA 与「人类视频 + 合成数据 + 真机遥操」数据金字塔范式。 |

## 方向 C：人形全身控制与动作跟踪脉络（补齐 SuperMimic 的前世今生）

| 论文 / 报告 | 时间 | 状态 | 为什么值得读 |
| --- | --- | --- | --- |
| **BeyondMimic**（Liao et al., Science Robotics 2026 / 2025，[DOI](https://www.science.org/doi/10.1126/scirobotics.adx8924)） | 2025–2026 | ⬜ 未收录 | SuperMimic 奖励函数、动作接口与低增益 PD 控制的直接前身，理解「模仿跟踪 + 扩散引导下游控制」的经典管线。 |
| **SONIC**（NVIDIA，[arXiv:2511.07820](https://arxiv.org/abs/2511.07820)） | 2025-11 | ⬜ 未收录 | 百卡集群级 model-free PPO 大规模跟踪标杆（700h 动捕、42M 参数 scaling），作为 SuperMimic 的核心对照基准。 |
| **ASAP**（He et al., RSS 2025，[arXiv:2502.01143](https://arxiv.org/abs/2502.01143)） | 2025-02 | ⬜ 未收录 | 用真机轨迹训残差动力学对齐仿真与现实（Real-to-Sim），正好补齐 SuperMimic「纯仿真世界模型未接真机数据」这一局限的对照视角。 |
| **ExBody2**（Ji et al.，[arXiv:2412.13196](https://arxiv.org/abs/2412.13196)） | 2024-12 | ⬜ 未收录 | 表达性人形全身跟踪经典基线，看清早期全身跟踪在准静态与高动态之间的分水岭。 |

## 方向 D：跨榜标定与空间智能基础

| 论文 / 报告 | 时间 | 状态 | 为什么值得读 |
| --- | --- | --- | --- |
| **How Much Has Embodied AI Progressed?**（[arXiv:2611.37509](https://arxiv.org/abs/2611.37509)） | 2026-11 | ⬜ 未收录 | 用教育测量的 Elo 标定法把 44 个 VLA / WAM / LLM Agent 在 LIBERO、SimplerEnv、RoboTwin 2.0、RoboDojo 上的 39 万次试验统一到一把尺子上，极具全局校准价值。 |
| **VSI-Bench（Thinking in Space）**（NYU） | 2024-12 | ⬜ 未收录 | 视频空间智能评测基石，揭示为什么普通语言 CoT 救不了空间距离估计，而认知地图可以。 |

---

# 五、建议补读顺序（高杠杆 3 步走）

1. **P0（立刻补清「通用大模型 vs VLA」认知边界）**：先读 **GPT-6 Direct Robot Control（2610.28259）** + **Astra on RoboMME（2610.17350）** + **Elo 跨榜元分析（2611.37509）**——三篇读完，对 2026 年底「VLM 直控 vs VLA vs WAM 谁强在哪、榜单怎么看」就能建立极其清醒的坐标。
2. **P1（把已有 VLA 笔记连成完整主线）**：补 **$\pi_0$（2410.24164）** + **GR00T N1（2503.14734）** + **Gemini Robotics（2503.20020）**——和我们已有的 $\pi_{0.5}$、$\pi^*_{0.6}$、Galaxea G0.5、Dyna-2、Harness VLA 彻底贯通。
3. **P2（补齐人形运动控制对照组）**：补 **BeyondMimic** + **SONIC（2511.07820）** + **ASAP（2502.01143）**——看清人形 WBC 从「集群 PPO + 蒸馏」到「Real2Sim 残差对齐」再到「单卡可微世界模型 SuperMimic」的完整演进。

## 索引信息

> 类别：专题索引 / 机器人与 VLA / 具身智能  
> 索引标签：#EmbodiedAI #VLA #WorldActionModel #Humanoid #Benchmark #GPT6-Astra #索引 #知识地图
