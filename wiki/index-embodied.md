# VLA 与具身基础

> 把红杯子拿起来，夹爪要从哪边靠近、什么时候合拢、抓偏了怎么调整？这页关注**机器人怎样学会把动作做准、做稳**。

[研究方向](#研究方向) · [榜单怎么看](#榜单怎么看) · [阅读清单](#分方向阅读清单) · [阅读路线](#阅读路线)

# 研究方向

VLA（Vision-Language-Action）把图像、语言指令和机器人自身状态转成动作。比如输入相机画面、指令「拿起红杯子」和当前关节角，模型可以输出接下来一小段时间里夹爪的位置、朝向和开合指令，也可以直接输出一串关节目标角。

| 方向 | 核心问题 | 典型输入 → 输出 | 代表工作 |
| --- | --- | --- | --- |
| **1. VLA 架构与动作表示** | 怎样把「抓住杯子」变成一段连贯动作？连续生成和离散 token 各有什么代价？ | 图像、语言、本体状态 → 动作块（Action Chunk） | OpenVLA、$\pi_0$、$\pi_{0.5}$、GR00T N1、Galaxea G0.5、RTC、ActionCodec、OAT |
| **2. 具身数据、预训练与世界模型** | 真机示范有限，能从人类视频、换一台机器人采的数据里学到什么？ | 遥操作轨迹、第一视角视频 → 可迁移的表征、未来画面或动作 | ALOHA、UMI、EgoMimic、EmbodiedMidtrain、Dyna-2、π₁、V-JEPA 2 |
| **3. 具身 RL、后训练与 BC 机理** | 只模仿成功示范，抓偏后怎么办？怎样利用失败和人工纠错改进策略？ | 执行轨迹、奖励、纠错 → 更新策略或调整推理时选出的动作 | $\pi^*_{0.6}$（RECAP）、$\pi$RL、Flow Policy 梯度引导、BC Mystery |
| **4. 人形全身控制与动作跟踪** | 伸手时重心也会变。怎样跟上参考动作，又不失去平衡？ | 参考动作、关节状态、IMU 历史 → 关节目标角或力矩 | ExBody2、BeyondMimic、SONIC、ASAP、SuperMimic |

前三条分别研究动作怎么表示、训练数据从哪来、策略如何改进。第四条是运动控制基础：即使没有语言指令，也可以单独训练和评估动作跟踪。

如果关心的是**谁来决定下一步、何时换技能或重新规划**，见 [Robot-Use Agent](./index-embodied-agent.md)。

# 榜单怎么看

各评测集的任务、规模和平台见[具身任务 Benchmark 图解](./embodied-rua-benchmarks.md)。比较策略时可直接看 [RoboTwin 双臂泛化](./embodied-rua-benchmarks.md#精细操作与双臂协作-robotwin-20)和 [RoboDojo 仿真与真机前五](./embodied-rua-benchmarks.md#综合操作-robodojo-仿真与真机)。

| 要验证什么 | 常用评测或数据 | 读结果时先看什么 |
| --- | --- | --- |
| 桌面操作能否做准 | LIBERO、SimplerEnv、RoboTwin 2.0（双臂）、RoboDojo | 看完整任务成功率，核对相机、动作接口和允许的执行步数。仿真成功不保证真机成功。 |
| 换场景或连续执行还能否做对 | LIBERO-Plus / Pro / GeoMotion、CALVIN | 分清是换了背景、物体位置、接触要求，还是要连续完成多条指令。单次抓取成功和整条任务链成功是两种指标。 |
| 能应付多长的真实任务 | [π₁ 的物理任务时域](./embodied-pi_1.md#主要实验结果) | 横轴是专家遥操作耗时。§4 写的是完成过半步骤的概率，图 7 标的是任务进度，复现时应分开统计；两者都不是全程成功率。 |
| 人形能否跟上动作并保持平衡 | LAFAN1、AMASS、BONES-SEED 动作库，推搡恢复测试、Unitree G1 真机实测 | 看跟踪误差、摔倒率和未见动作表现。SuperMimic 在约 12.9 万条训练动作上零失败，说明训练集覆盖好，不能推断未见动作也零失败。 |

**动作频率不等于模型推理频率。** 假设 VLA 一次给出 10 个动作，每个动作执行 20 毫秒，机器人按 50 Hz 执行，这一段就能覆盖 0.2 秒。如果全部执行完才重新看图，模型每秒只更新 5 次。读实时控制论文时，要看新观测最早能改变哪个动作。

# 分方向阅读清单

点击「已读」或「笔记」看本地内容，点击标题看原文。**P0** 先读 · **P1** 对照读 · **P2** 按需读。

## 1. VLA 架构与动作表示

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ⬜ 待读 | [Diffusion Policy](https://arxiv.org/abs/2303.04137) | 2023-03 | 左右两边都能抓，怎样避免把两种动作平均成一个错误动作？ | P0 |
| ⬜ 待读 | [OpenVLA](https://arxiv.org/abs/2406.09246) | 2024-06 | 把连续动作离散成 token，让语言模型直接预测 | P0 |
| ✅ [已读](./action_policy-flow_matching_5min.md) | [Flow Matching in 5 Minutes](https://nrehiew.github.io/blog/flow_matching/) | — | 怎样沿着学到的速度场，从噪声生成一段动作？ | P0 |
| ⬜ 待读 | [π₀](https://arxiv.org/abs/2410.24164) | 2024-10 | 视觉语言模型理解指令，动作专家怎样生成连续动作？ | P0 |
| ✅ [已读](./embodied-pi_0_5.md) | [π₀.₅](https://arxiv.org/abs/2504.16054) | 2025-04 | 混合多种数据、先预测子任务，怎样帮助机器人适应新家庭？ | P0 |
| ⬜ 待读 | [GR00T N1](https://arxiv.org/abs/2503.14734) | 2025-03 | 人形机器人的慢速理解和快速动作生成怎样分工？ | P1 |
| ✅ [已读](./embodied-galaxea_g_0_5.md) | [Galaxea G0.5](https://opengalaxea.github.io/G05/) | 2026-06 | 同一个解码器怎样结合视觉记忆，生成推理和动作？ | P1 |
| ✅ [已读](./action_policy-action_codec.md) | [ActionCodec](https://arxiv.org/abs/2602.15397) | 2026-02 | 能还原原始动作的 token，为什么不一定容易预测？ | P1 |
| ✅ [已读](./action_policy-oat.md) | [OAT](https://ordered-action-tokenization.github.io/) | 2026-02 | 动作从粗到细编码，只生成前几个 token 也能执行 | P1 |
| ✅ [已读](./action_policy-action_chunking_why.md) | [Why Action Chunking](https://arxiv.org/abs/2608.02547) | 2026-08 | 一次预测一段动作，为什么可能比逐步预测更稳？ | P1 |
| ✅ [已读](./action_policy-rtc.md) | [Real-Time Chunking](https://arxiv.org/abs/2506.07339) | 2025-06 | 模型还在推理，机器人已经动了，新旧动作怎样衔接？ | P1 |
| 📘 [笔记](./action_policy-ar_decoding.md) | AR 解码 | — | 离散动作头怎样在贪心解码、采样和束搜索之间选择？ | P2 |

## 2. 具身数据、预训练与世界模型

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ✅ [已读](./embodied-aloha.md) | [ALOHA + ACT](https://arxiv.org/abs/2304.13705) | 2023-04 | 用低成本双臂遥操作采集示范，再让模型学习整段动作 | P0 |
| ✅ [已读](./embodied-umi.md) | [UMI](https://arxiv.org/abs/2402.10329) | 2024-02 | 不带机器人出门，手持夹爪采集的轨迹怎样迁移到真机？ | P0 |
| ✅ [已读](./embodied-ego_mimic.md) | [EgoMimic](https://arxiv.org/abs/2410.24221) | 2024-10 | 把人手和机器人夹爪的轨迹表示成同一种数据 | P0 |
| ✅ [已读](./embodied-dyna_2.md) | [Dyna-2](https://www.dyna.co/dyna-2) | 2026-08 | 预训练用的人类视频越多，真机示范能省多少？ | P0 |
| ✅ [已读](./embodied-pi_1.md) | [π₁](https://www.pi.website/download/pi1.pdf) | 2026-12-16 | 同一条轨迹怎样给视觉、语言和动作提供监督？[分布式 V/Q 与优势条件](./embodied-pi_1.md#3-分布式-vq-价值专家与连续优势条件对比-grpo)怎样帮助动作生成？ | P0 |
| ✅ [已读](./embodied-midtrain.md) | [EmbodiedMidtrain](https://arxiv.org/abs/2604.20012) | 2026-04 | 怎样从通用图文数据中筛出更适合机器人任务的样本？ | P1 |
| ✅ [已读](./world_model-jepa.md) | [V-JEPA 2](https://arxiv.org/abs/2506.09985) → [2.1](https://arxiv.org/abs/2603.14482) → [H-JEPA](https://arxiv.org/abs/2610.06805) | 2025-06 起 | 不预测每个像素，怎样学到空间关系并分层规划？ | P1 |
| ✅ [已读](./world_model-dreamer_v4.md) | [DreamerV4](https://arxiv.org/abs/2509.24527) | 2025-09 | 用离线数据学世界模型，再让策略在模型里试错 | P2 |

## 3. 具身 RL、后训练与 BC 机理

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ✅ [已读](./embodied-behavioral_cloning_mystery.md) | [Behavioral Cloning Mystery](https://seohong.me/blog/behavioral-cloning-mystery/) | 2026-08 | 模仿示范的误差更小，为什么实际成功率反而更低？ | P0 |
| ✅ [已读](./embodied-pi_0_6.md) | [π*₀.₆（RECAP）](https://arxiv.org/abs/2511.14759) | 2025-11 | 怎样从自主执行和人工纠错中挑出值得模仿的动作？ | P0 |
| ✅ [已读](./rl-pirl.md) | [πRL](https://arxiv.org/abs/2510.25889) | 2025-10 | 怎样让 Flow 策略主动探索，再用在线 PPO 更新？ | P0 |
| ✅ [已读](./rl-test_time_gradient_guidance_flow_policies.md) | [Flow Policy 推理期梯度引导](https://arxiv.org/abs/2606.11087) | 2026-06 | 不重训策略，能否用 Q 函数引导模型生成更好的动作？ | P1 |

## 4. 人形全身控制与动作跟踪

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ⬜ 待读 | [BeyondMimic](https://www.science.org/doi/10.1126/scirobotics.adx8924) | 2025–2026 | 跟踪奖励、关节目标角和低增益 PD 控制怎样配合？ | P0 |
| ⬜ 待读 | [SONIC](https://arxiv.org/abs/2511.07820) | 2025-11 | 扩大动捕数据和 PPO 训练规模，能覆盖多少种动作？ | P0 |
| ✅ [已读](./embodied-super_mimic.md) | [SuperMimic](https://arxiv.org/abs/2610.28480) | 2026-10 | 可微世界模型怎样减少试错？仿真里学到的动作为什么能上真机？ | P0 |
| ⬜ 待读 | [ASAP](https://arxiv.org/abs/2502.01143) | 2025-02 | 用真机轨迹修正仿真动力学，对照 SuperMimic 的纯仿真训练 | P1 |
| ⬜ 待读 | [ExBody2](https://arxiv.org/abs/2412.13196) | 2024-12 | 从缓慢姿态变化到快速全身运动，跟踪难在哪里？ | P1 |
| 📘 [笔记](./embodied-bfm_zero.md) | Unitree G1 自由度与观测速查 | — | 29 个自由度怎样分布？多帧本体观测有多少维？ | P2 |

## 跨榜比较

| 阅读状态 | 论文 / 资料 | 首次公开 | 重点看什么 | 优先级 |
| --- | --- | --- | --- | --- |
| ⬜ 待读 | [How Much Has Embodied AI Progressed?](https://arxiv.org/abs/2611.37509) | 2026-11 | 用 Elo 标定 44 个模型在四个榜单上的表现，哪些差异来自任务难度？ | P1 |

# 阅读路线

1. **动作怎样生成？** 从 [ALOHA / ACT](./embodied-aloha.md) 理解动作块，再对照 Diffusion Policy、OpenVLA 和 $\pi_0$，最后看 [RTC](./action_policy-rtc.md) 怎样衔接相邻两段动作。
2. **数据怎样扩展？** [UMI](./embodied-umi.md) → [EgoMimic](./embodied-ego_mimic.md) → [Dyna-2](./embodied-dyna_2.md) → [π₁](./embodied-pi_1.md)。先看[训练数据如何获取与制造](./embodied-pi_1.md#1-训练数据如何获取与制造)，再看[动作与未来视频联合流匹配](./embodied-pi_1.md#4-动作与未来视频世界模型联合流匹配)。对照 π₁ 的图 16 和[图 17 消融](./embodied-pi_1.md#消融分析)，区分视觉特征更有用和整套策略做得更好。
3. **模仿之后怎样继续学？** [π0.5](./embodied-pi_0_5.md) → [BC Mystery](./embodied-behavioral_cloning_mystery.md) → [RECAP](./embodied-pi_0_6.md) 与 [πRL](./rl-pirl.md)。先看策略为什么偏离示范，再比较人工纠错和在线试错。
4. **人形怎样从仿真走到真机？** BeyondMimic → SONIC → ASAP → [SuperMimic](./embodied-super_mimic.md)。分别看跟踪目标、大规模试错、用真机数据修正仿真，以及用可微世界模型训练控制器。

## 索引信息

> 类别：专题索引 / 机器人与 VLA / VLA 与具身基础
> 索引标签：#EmbodiedAI #VLA #ActionPolicy #WorldActionModel #RL #Humanoid #Benchmark #索引
