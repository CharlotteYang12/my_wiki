# Wiki 索引

> 各表内按**发布时间**升序；无明确论文/文章日期的记为 `—`，排在该表末尾。日期优先取首次 arXiv / 官网公开日。

## 大模型训练系统与优化

| 论文 | 发布时间 | 摘要 |
| --- | --- | --- |
| [training-linear_attention_fundamentals](./training-linear_attention_fundamentals.md) | 2024-07-09 | **Linear Attention Fundamentals**：从 kernel feature map、matrix-valued recurrent state 到 chunkwise parallel form，解释线性注意力如何压缩 KV 历史及其硬件与记忆容量 trade-off。 |
| [training-muon_scalable](./training-muon_scalable.md) | 2025-02-24 | **Muon is Scalable for LLM Training**：Moonshot AI 技术报告，说明 Muon 通过 weight decay、update RMS 校准和分布式实现扩展到 LLM 预训练。 |
| [training-muon_not_special](./training-muon_not_special.md) | 2026-05-11 | **Muon is Not That Special**：用 Freon 和 Kaon 反驳 Muon 的精确谱几何叙事，指出优化效果更依赖 alignment、descent potential 与学习率稳定性。 |
| [training-mai_thinking_1](./training-mai_thinking_1.md) | 2026-06-02 | **MAI-Thinking-1: Building a Hill-Climbing Machine**：Microsoft AI 技术报告，整理从零训练、MoE 架构、数据 ladder、RL climbs、agentic loop、安全训练和基础设施闭环。 |
| [training-glm_inference_infrastructure](./training-glm_inference_infrastructure.md) | 2026-09-17 | **How GLM Built Its Own Inference Infrastructure**：用 correctness、system behavior、performance 三层 dense feedback，让 Infra Agent 在两周内完成国产加速卡推理适配并把端到端吞吐提高约 3 倍。 |
| [training-hnet](./training-hnet.md) | 2026-10-28 | **From Tokens to Bytes I / H-Net**：把固定 BPE 改成端到端动态 chunking；受控 scaling ladder、两阶段 SmolLM3 对照与 DNA 实验显示 learned tokenization 在 code 和 OOD 分布上的计算效率优势。 |

## 强化学习

| 页面 | 发布时间 | 域 | 摘要 |
| --- | --- | --- | --- |
| [rl-basic](./rl-basic.md) | — | 理论 | **RL 基础公式：从 Reward、Value 到 PPO 与 GRPO**：沿 MDP、Bellman、MC / TD / $\lambda$-return、Actor-Critic 与 policy gradient 主线推导 PPO clipping 和 GRPO group advantage。 |
| [rl-vineppo](./rl-vineppo.md) | 2024-10-02 | 大模型 | **VinePPO**：从中间推理状态分叉采样 continuation，以 Monte Carlo 成功率替代 PPO critic 做 reasoning-step credit assignment，用更多生成计算换取更准确、收敛更快的更新。 |
| [rl-unsupervised_rl_1000layer](./rl-unsupervised_rl_1000layer.md) | 2025-03 | 理论 | **Unsupervised RL with 1000 Layers**：用对比式 goal-conditioned RL 和残差网络把自监督 RL 扩展到 1000 层，展示深度缩放带来的探索、表征和泛化能力。 |
| [rl-r1_zero_critical](./rl-r1_zero_critical.md) | 2025-03-26 | 大模型 | **Understanding R1-Zero-Like Training（Dr. GRPO）**：拆开 base model / template 的预训练贡献与 GRPO 的 response-length、question-std 两种偏置，并提出 Dr. GRPO。 |
| [rl-flow_grpo](./rl-flow_grpo.md) | 2025-05 | 大模型 | **Flow-GRPO**：把 flow matching 采样改造成可探索的 SDE 过程，并用 GRPO 在线优化图像生成 reward。 |
| [rl-pirl](./rl-pirl.md) | 2025-10 | 具身 | **πRL**：为 flow-based VLA 补上在线 RL 所需的可探索 denoising 与可计算 log-likelihood，使 π0 / π0.5 能用 PPO 在多机器人 benchmark 上超过 few-shot SFT。 |
| [rl-deepseekmath_v2](./rl-deepseekmath_v2.md) | 2025-11-27 | 大模型 | **DeepSeekMath-V2**：没有 final answer reward 时，用 LLM proof verifier 当 reward model；meta-verification 防编造问题，generator 被迫按同一 rubric 自评。 |
| [rl-nord](./rl-nord.md) | 2026-02-24 | 自动驾驶 | **NoRD**：弱 SFT + 无 CoT 时标准 GRPO 几乎不动；Dr. GRPO 去掉组内 std，把 NAVSIM PDMS 从 76.7 拉到 85.6。 |
| [training-gft](./training-gft.md) | 2026-04 | 大模型 | **GFT: From Imitation to Reward Fine-Tuning**：把 SFT 解释为退化 policy gradient，并用 group advantage 与动态系数修正兼顾知识注入、训练稳定和后续 RL 探索空间。 |
| [training-tempo](./training-tempo.md) | 2026-04-21 | 大模型 | **TEMPO: Scaling Test-time Training for Large Reasoning Models**：把 TTT 写成 EM 式 actor-critic 过程，通过周期性 critic 校准解决 self-reward drift 和 diversity collapse。 |
| [rl-test_time_gradient_guidance_flow_policies](./rl-test_time_gradient_guidance_flow_policies.md) | 2026-06 | 具身 | **Test-Time Gradient Guidance of Flow Policies in Reinforcement Learning**：在推理时用 Q 函数梯度引导 flow policy 的 denoising 过程，提高离线 RL 动作质量。 |
| [rl-grpo_group_std_identity](./rl-grpo_group_std_identity.md) | 2026-06-30 | 大模型 | **Group-Standard-Deviation Identity**：对 binary reward 给出 GRPO 有限组更新、silent-group rate 与 group-size law，统一解释 Dr. GRPO 的去 std 和 DAPO 的动态重采样。 |
| [rl-selfplay](./rl-selfplay.md) | — | 自动驾驶 | **GIGAFLOW / nuPlan self-play**：整理自动驾驶自我博弈、大规模仿真、优势过滤，以及 PDM-Hybrid、Diffusion-ES 等 nuPlan 方法对比。 |
| [rl-environment-scale](./rl-environment-scale.md) | — | 自动驾驶 | **Environment Scaling for Closed-loop RL**：面向自动驾驶闭环 RL 的环境规模化方案；按推进顺序先复用外部编排场景打通 3DGS 渲染与一致性，再依次推进资产管理、场景编排、RSI 闭环、五层自动质检，最后在全链路走通后升级动态交互。 |

## On-Policy Distillation（OPD）

| 论文 | 发布时间 | 摘要 |
| --- | --- | --- |
| [index-opd](./index-opd.md) | — | **OPD**：从全词表与采样两种蒸馏方法，读到自蒸馏、多教师整合和机制验证。[阅读清单](./index-opd.md#分方向阅读清单) |
| [training-opsd](./training-opsd.md) | 2026-01-26 | **OPSD（On-Policy Self-Distillation）**：同一模型凭是否看到参考解分裂出 student 与固定初始 teacher，在短 on-policy rollout 上用全词表 Forward KL 加词表级 pointwise clipping 压制风格词偏置并提升 token 效率。 |
| [training-mopd](./training-mopd.md) | 2026-06-29 | **MOPD**：先并行训练同源领域 RL teacher，再在 student 自己的 rollout 上按 prompt 路由逐 token 蒸馏，把多领域 teacher 的能力整合进一个模型。 |
| [rl-opsa](./rl-opsa.md) | 2026-08-31 | **On-Policy Self-Adaptation**：OPD 的有效更新集中在最低 logp token 的负 advantage；OPSA 去掉 teacher，用条内熵缩放负信号。 |
| [training-sft_rl](./training-sft_rl.md) | — | **SFT, RL, and On-Policy Distillation Through a Distributional Lens**：从分布塑形角度比较 SFT、RL 和 OPD，解释 on-policy 数据为什么能减少遗忘。 |

## RL 世界模型

| 论文 | 发布时间 | 摘要 |
| --- | --- | --- |
| [world_model-ad_world_models](./world_model-ad_world_models.md) | 2025-03-26 | **GAIA-2 / AD-R1 / DreamerAD**：可控视频生成；occupancy 想象后用规则算分；把 NavSim 闭环分数蒸馏成 latent reward model。 |
| [world_model-jepa](./world_model-jepa.md) | 2025-06-11 | **JEPA / V-JEPA 2 / V-JEPA 2.1 / H-JEPA**：从 latent prediction 基础出发，串联百万小时视频预训练、dense feature 修复、action-conditioned MPC 与多时间尺度分层规划。 |
| [world_model-dreamer_v4](./world_model-dreamer_v4.md) | 2025-09-29 | **Training Agents Inside of Scalable World Models**：DreamerV4 的世界模型、离线强化学习、想象训练、PMPO、value head / actor head 和 Shortcut Models。 |

## 生成世界模型

| 论文 | 发布时间 | 摘要 |
| --- | --- | --- |
| [vision_generation-3dgs](./vision_generation-3dgs.md) | 2023-08 | **3D Gaussian Splatting（基础原理）**：从各向异性三维高斯核与 59 维参数出发，梳理 Tile-based 可微光栅化渲染管线、自适应密度控制训练闭环，以及面向自动驾驶闭环 RL 的几何与吞吐结论。 |
| [world_model-generation_persist](./world_model-generation_persist.md) | 2026-03-03 | **Generation PERSIST**：每步更新动态 latent 3D world-frame，再按相机位姿投影并生成画面，使互动世界模型持续保存空间结构与屏外动态。 |
| [vision_generation-fd_loss](./vision_generation-fd_loss.md) | 2026-04-29 | **Visual Generation FD Loss**：把 FD 从评价指标改造成后训练 loss，通过大样本统计和小 batch 梯度解耦，让一步生成模型在 FD / FID 上显著提升。 |

## 机器人与 VLA

| 论文 | 发布时间 | 摘要 |
| --- | --- | --- |
| [index-embodied](./index-embodied.md) | — | **VLA 与具身基础**：从动作表示、数据与预训练、策略后训练、全身控制四个方向，整理机器人怎样学会把动作做准、做稳。[阅读清单](./index-embodied.md#分方向阅读清单) |
| [具身任务 Benchmark 图解](./embodied-rua-benchmarks.md) | — | 按能力图解 14 个评测集，结合各榜任务介绍 VLA、WAM 和 Astra 的表现，附[主要榜单前五与方法](./embodied-rua-benchmarks.md#主要榜单前五)。 |
| [embodied-aloha](./embodied-aloha.md) | 2023-04-23 | **ALOHA + ACT**：<$20k 双臂 joint-space 遥操采集示范，用 action chunking、temporal ensemble 与 CVAE 在 10 分钟 demo 内学会毫米级真实操作。 |
| [embodied-umi](./embodied-umi.md) | 2024-02 | **UMI**：手持 GoPro 夹爪野外示教，relative EE trajectory + latency matching + Diffusion Policy，无需 robot 采集即可跨平台部署并 zero-shot 泛化。 |
| [embodied-ego_mimic](./embodied-ego_mimic.md) | 2024-10-31 | **EgoMimic**：将第一视角人类视频、3D hand tracks 与遥操作机器人数据对齐后共同训练 ACT 策略，提升真实操作的泛化与数据效率。 |
| [embodied-pi_0_5](./embodied-pi_0_5.md) | 2025-04-22 | **π0.5: Open-World Generalization**：用异构数据 co-training、语义子任务与 flow action expert，在未见家庭中完成长程移动操作。 |
| [embodied-pi_0_6](./embodied-pi_0_6.md) | 2025-11-19 | **π∗0.6 / RECAP**：用分布式 value function 将经验转成优势条件，结合自主 rollout 与人工纠错迭代提升真实机器人 VLA。 |
| [embodied-pi_1](./embodied-pi_1.md) | 2026-12-16 | **π₁**：从纯文本 Qwen3-8B 与从零训练的 ViT-g/16 出发，按数据制造、动作原生预训练、分布式 V/Q 优势条件与视频世界模型联合流匹配四条主线拆解，并梳理 6 分 53 秒真机时域与跨本体迁移结果。 |
| [embodied-midtrain](./embodied-midtrain.md) | 2026-04-21 | **EmbodiedMidtrain**：通过轻量分类器从 VLM 数据中筛选更接近 VLA 分布的数据，用中段训练提升机器人任务表现。 |
| [embodied-galaxea_g_0_5](./embodied-galaxea_g_0_5.md) | 2026-06-01 | **Galaxea G0.5**：统一自回归 VLA，让单个 decoder 同时生成 CoT 和 action tokens，并通过 ActionCodec、visual memory 支持跨机器人控制。 |
| [embodied-dyna_2](./embodied-dyna_2.md) | 2026-08 | **Dyna-2**：百万小时 egocentric human video 上的 World-Action Model，展示 human→robot transfer scaling law；视频 co-train 是跨 embodiment 主轴。 |
| [embodied-behavioral_cloning_mystery](./embodied-behavioral_cloning_mystery.md) | 2026-08 | **Behavioral Cloning Mystery**：在 fresh-data 仿真中复现过拟合、open-loop、超大 action expert 与 feature scaling 四个反常现象，统一指向 test-time distribution shift 和 temporal expressivity mismatch。 |
| [embodied-super_mimic](./embodied-super_mimic.md) | 2026-10-20 | **SuperMimic**：用单个确定性可微 MLP 世界模型摊销人形刚体与接触动力学，在短视界想象（$H=32$）中做 BPTT + GAE critic；单卡 H100 3 小时超百卡 SONIC，2 卡 9.8 小时在 129,514 条动作 0 失败并迁移真机 Unitree G1。 |
| [embodied-bfm_zero](./embodied-bfm_zero.md) | — | 机器人运动控制笔记：Unitree G1 的自由度分布、当前观测维度和历史观测维度计算。 |

### RUA（Robot-Use Agent）

| 页面 | 发布时间 | 摘要 |
| --- | --- | --- |
| [index-embodied-agent](./index-embodied-agent.md) | — | **Robot-Use Agent**：从[系统设计](./index-embodied-agent.md#harness-engineering)、模型后训练、自我改进和推理效率四个方向，梳理机器人操作能力的来源与代价。[阅读清单](./index-embodied-agent.md#分方向阅读清单) |
| [embodied-harness_vla](./embodied-harness_vla.md) | 2026-07-09 | **Embodied Harness VLA**：冻结 VLA，让它负责接触操作，由上层 Agent 根据记忆和执行反馈调整目标、安排动作并重试。 |
| [embodied-astranomy](./embodied-astranomy.md) | 2026-10-14 | **Astranomy**：同一个 GPT-6 Astra 直控、持续交互或监督专用策略，对比相机标定、动作表示和交互历史对抓放成功率及耗时的影响。 |
| [embodied-pear](./embodied-pear.md) | 2026-11-13 | **PEAR**：在仿真中由易到难地训练，把[整个回合的成败转成逐 token 的学习信号](./embodied-pear.md#只有最终的-0-和-1怎样教会模型中间几十步)，让模型学会在熟悉场景中按新目标改变动作。 |
| [embodied-x_harness](./embodied-x_harness.md) | 2026-11-25 | **X-Harness**：让大模型提前写好并反复验证控制程序，机器人根据现场反馈自行检查和重试，卡住时再请大模型介入。 |
| [embodied-roma](./embodied-roma.md) | 2026-11-30 | **RoMA（NTU S-Lab）**：用 VLM Coding Agent 零示范合成 5,000 个经反例验证的 SAPIEN 环境，结合数值相机标定射线算术、恢复分支 SFT 与 GRPO，实现跨 MuJoCo/Isaac Sim/真机零样本迁移并零显著损失通用智力。 |
| [embodied-fast_rua](./embodied-fast_rua.md) | 2026-12-03 | **Fast-RUA**：用三维工具和短示范降低 RL 开销，把单轮决策缩短到一秒以内；[对比 PEAR 与 Astranomy](./embodied-fast_rua.md#5-核心消融为什么-rl-训练能省这么多算力)，区分训练算力、单次响应与整项任务耗时。 |
| [embodied-ora](./embodied-ora.md) | 2026-12-15 | **Ora（Amazon FAR, ROMA）**：在 Qwen3.5-9B 词表新增 4,096 个 5-token FSQ 离散动作码，配合混合注意力选择性 KV 淘汰、Agentic DAgger、端到端 Dr. GRPO 与 DFlash2，在单条 1M-token 流中实现 30 Hz 双臂实时控制与推理。 |

## Action Policy

| 论文 | 发布时间 | 摘要 |
| --- | --- | --- |
| [action_policy-rtc](./action_policy-rtc.md) | 2025-06-09 | **Real-Time Chunking**：将高延迟 flow / diffusion VLA 的异步 action-chunk 切换写成 inpainting，用冻结前缀与 soft mask 保持实时闭环和跨 chunk 连续性。 |
| [action_policy-oat](./action_policy-oat.md) | 2026-02-04 | **OAT: Ordered Action Tokenization**：为自回归机器人策略设计有序、可解码、可前缀生成的动作 token，支持 anytime action generation。 |
| [action_policy-action_codec](./action_policy-action_codec.md) | 2026-02-17 | **ActionCodec**：从 VLA 优化而非单纯重构出发，提出高 overlap、适度容量、跨模态对齐与 token independence 四项 action tokenizer 原则。 |
| [action_policy-action_chunking_why](./action_policy-action_chunking_why.md) | 2026-08-03 | **Why Does Action Chunking Improve BC?**：将 chunking 的收益拆为 non-Markov expressivity、基于旧 observation 的 compounding-error 隔离与 implicit ensemble，并用 randomized delay ensemble 复现其性能。 |
| [action_policy-flow_matching_5min](./action_policy-flow_matching_5min.md) | — | **Flow Matching in 5 Minutes**：用二维线性插值解释 Flow Matching 的核心直觉，即学习从 source distribution 到 target distribution 的速度场。 |
| [action_policy-ar_decoding](./action_policy-ar_decoding.md) | — | **AR 解码**：softmax 给下一步 token 分布，top-k / top-p 裁当前步候选，beam search 养多条序列；机器人 action head 默认 greedy。 |

## 自动驾驶与安全

| 页面 | 发布时间 | 摘要 |
| --- | --- | --- |
| [ad-gssm](./ad-gssm.md) | 2025-05 | **GSSM**：用条件概率分布和极值思想把交通间距转化为风险等级，用轻量神经网络预测环境相关安全标准。 |
| [ad-wam](./ad-wam.md) | — | WAM 轨迹规划 prompt 草稿，整理 BEV、ego state、导航、车道和红灯信息如何组织给模型。 |


## Agent

| 页面 | 发布时间 | 摘要 |
| --- | --- | --- |
| [agent-react](./agent-react.md) | 2022-10 | **ReAct: Synergizing Reasoning and Acting in Language Models**：把推理和行动放进 `Thought -> Action -> Observation` 循环，并结合 CoT-SC 提升回答。 |
| [agent-memory_in_the_age_of_ai_agents](./agent-memory_in_the_age_of_ai_agents.md) | 2025-12 | **Memory in the Age of AI Agents: A Survey**：Agent 记忆综述入口，目前正文待补充。 |
| [agent-overview](./agent-overview.md) | — | Agent 技术总览：基本架构、规划、工具调用、记忆、反思、多智能体，以及 OpenClaw / Hermes / Cursor 对比。 |

## 研究方法与资料

| 页面 | 发布时间 | 摘要 |
| --- | --- | --- |
| [essay-on_keeping_a_notebook](./essay-on_keeping_a_notebook.md) | 1966 | **On Keeping a Notebook**：Joan Didion 关于私人笔记的散文，强调笔记不是客观记录，而是和过去的自己保持联系。 |
| [research-how_to_actually_do_research](./research-how_to_actually_do_research.md) | — | **How to actually do research**：把研究能力拆成选题、taste 校准、输入升级、研究日志、反馈回路和失败案例分析等可训练技能。 |
| [industry-ai_company_financing](./industry-ai_company_financing.md) | — | 大模型公司与具身智能公司的估值、融资阶段、商业数据、技术路线和主要产品。 |
| [industry-autonomous_driving_companies](./industry-autonomous_driving_companies.md) | 2026-09-16 | 国内外自动驾驶公司的市值、销量、智驾路线与供应链关系；重点拆解华为供应商模式与比亚迪整车自研模式的结构差异。 |
| [log](./log.md) | — | Wiki 摄取、整理和维护日志。 |
