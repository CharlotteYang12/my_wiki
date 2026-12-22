# 具身任务 Benchmark 图解

> 同样是「把笔放进杯子」，问模型笔尖是否对准杯口，测的是看图判断；让它自己把笔放进去，测的是控制；中途碰歪杯子，看它能不能发现并重新对准，才测到闭环纠错。

## 具身能力怎么测

- **离线问答**：模型看预先录好的图像或视频，回答空间关系、动作顺序等问题。测的是理解和判断，模型的回答不会改变场景。
- **仿真闭环**：模型发出动作，仿真器更新物体和机器人状态，再把新观测交给模型。可以反复改变初始布局、光照或视角，观察哪些变化会让任务失败。
- **真机闭环**：动作由真实机器人执行。相机误差、控制延迟、接触和摩擦都会影响结果，因此要说明机器人型号、硬件配置和实际试验次数。

**规模有三种常见单位。** 任务数指有多少种目标，场景变体数指这些目标在多少种环境或初始条件下测试，回合数指实际尝试了多少次。示范轨迹则记录机器人怎样完成任务，通常用作训练数据。

下面按主要能力整理 14 个常用评测集，以机器人操作为主，兼顾空间理解、移动和跨本体控制。

[场景理解](#场景理解) · [桌面操作与泛化](#桌面操作与泛化) · [精细操作与双臂协作](#精细操作与双臂协作) · [记忆与长任务](#记忆与长任务) · [综合操作](#综合操作) · [跨本体控制](#跨本体控制) · [主要榜单前五](#主要榜单前五)

## 场景理解

这四个评测集都采用离线问答。ERQA 和 ERQA-Plus 覆盖多种具身推理问题，VSI-Bench 侧重从连续画面还原空间布局，RoboBench 侧重理解机器人操作过程。

| Benchmark | 数据规模 | 数据来源与场景 | 典型题目 |
| --- | --- | --- | --- |
| [ERQA](https://arxiv.org/abs/2503.20020) | **400 道选择题**，28% 含多张图 | 日常物体、机器人操作、同一场景的不同视角 | 跨视角找出同一物体、判断夹爪运动轨迹或物体状态。 |
| [ERQA-Plus](https://arxiv.org/abs/2606.17639) | **711 张图、1,766 道题** | 630 张图来自 ERQA，另 81 张来自 COIN 和 ScanNet，包含操作过程和室内环境 | 判断下一步动作是否可行、人的意图、通行路线和环境限制。 |
| [VSI-Bench](https://arxiv.org/abs/2412.14171) | **288 段真实视频**，[完整版 5,130 道题](https://huggingface.co/datasets/nyu-visionx/VSI-Bench) | ScanNet、ScanNet++、ARKitScenes 的第一视角室内视频，覆盖住宅、办公室、实验室和厂房 | 估算家具尺寸、房间面积和物体间距，回忆物体出现顺序，规划房间内路线。 |
| [RoboBench](https://arxiv.org/abs/2510.17801) | **4,336 个样本、6,092 道题**，25 类任务 | 真实单臂、双臂、移动操作记录及人类示范 | 指出可抓取位置、安排操作步骤、判断哪一步失败。 |

这四个榜主要测**视觉语言模型（VLM）**。比如在 RoboBench 上，模型只要指出应该抓哪里，不需要真的把物体拿起来。

## 桌面操作与泛化

![](assets/rua_libero_camera.png)

*同一张桌子，三个相机视角。左图中碗在盘子正上方，中图里却到了右上方。图源：[LIBERO-Plus，Fig. 12](https://arxiv.org/abs/2510.13626)，节选。*

**挪相机，抓取点没变；挪碗，夹爪就得跟着改。** LIBERO-Plus 把视角、光照等干扰逐项加进去，看机器人最怕哪种变化。LIBERO-Pro 里尤其值得看的是交换物体位置：如果机器人仍伸向老地方，就会抓错。

| Benchmark | 规模 | 仿真平台与机器人 | 场景设计 |
| --- | --- | --- | --- |
| [LIBERO](https://arxiv.org/abs/2306.03310) | **130 个任务**，常测 40 个；每项 50 条遥操作示范 | robosuite / MuJoCo，Franka Panda 单臂 | 厨房、客厅、书房里的日常操作，如收纳餐具、开抽屉、开炉灶。 |
| [LIBERO-Plus](https://arxiv.org/abs/2510.13626) | 40 个基础任务，**10,030 个测试变体** | LIBERO / MuJoCo，Franka 单臂 | 7 类扰动：视角、光照、背景、传感器噪声、措辞、物体布局、机械臂初态。 |
| [LIBERO-Pro](https://arxiv.org/abs/2510.03827) | 基于常测的 **40 个任务**，4 类扰动，原论文每项测 50 回合 | LIBERO / MuJoCo，Franka 单臂 | 改物体、初始位置、指令或环境。比如保持桌面不动，只改指令让机器人拿另一件。 |
| [RoboLab-120](https://research.nvidia.com/labs/srl/projects/robolab/) | **120 个任务**，每项平均 9 个物体、2.02 个子任务 | [Isaac Lab / Isaac Sim](https://arxiv.org/abs/2604.09860)，Franka Panda + Robotiq 2F-85 夹爪 | 在杂物桌面上按描述选择物品。同一场景给出「把洋葱放进木碗」或「把蔬菜放进木碗」，改变指令的具体程度。 |

**LIBERO 常测哪 40 项？** Spatial 靠位置区分两个相同的碗，Object 换抓取对象，Goal 保持布局但换目标，Long 要连续做完几步。四组各 10 项，另有 90 个短任务用于预训练。论文里常见的 2,000 是这 40 项各跑 50 次的测试回合数。

**LIBERO** 常用来测 OpenVLA、π0.5 等视觉语言动作模型（VLA）：根据画面和机器人状态预测一段动作，再看[换视角或初态后还能不能做成](#桌面操作与泛化-libero-plus)。[PEAR](./embodied-pear.md) 和 [Fast-RUA](./embodied-fast_rua.md) 则用 LIBERO 做强化学习，再到 RoboLab-120 测迁移。Fast-RUA 里 Astra 负责生成示范，参评的是训练后的 Qwen。

**[RoboLab-120](#桌面操作与泛化-robolab-120)** 把通用大模型、机器人基础模型和组合系统分榜。比如让机器人从杂物中找出酸奶放进碗里，[Astranomy](./embodied-astranomy.md) 分别让 GPT-6 Astra 直接发动作、保留对话历史再决策，或审核 Cosmos 的动作。三种方案全套成功率依次为 **66.3%、74.8%、66.5%**，每项测 5 次，推理时仿真暂停。

## 精细操作与双臂协作

![](assets/rua_geomotion_goals.png)

*绿色虚线是目标姿态，右上角是完成后的样子。左：长条要转过来才能穿过窄口；中：书要竖着插进槽；右：瓶子要躺下，瓶盖朝向开口。图源：[LIBERO-GeoMotion，Fig. 16](https://arxiv.org/abs/2610.28259)，节选。*

**抓稳了，也可能放不进去。** 如果夹爪捏住书的下半段，书还没插到底，夹爪就会先撞上槽壁。GeoMotion 考的是抓取方式能否满足后面的摆放要求；RoboTwin 还要两只手配合，比如交接时一只手得等另一只接稳再松开。

| Benchmark | 规模 | 仿真平台与机器人 | 典型任务 |
| --- | --- | --- | --- |
| [LIBERO-GeoMotion](https://arxiv.org/abs/2610.28259) | **9 类任务、36 个固定场景**，附 6 条专家示范 | [robosuite / MuJoCo](https://huggingface.co/datasets/uooon/LIBERO-GeoMotion)，Franka Panda 单臂 | 竖放书本、让瓶盖朝向架子开口、按指定方向摆好杯柄再关门。 |
| [RoboTwin 2.0](https://arxiv.org/abs/2506.18088) | 公开数据覆盖 **50 个双臂任务**、超过 10 万条轨迹；物体库 147 类、731 个实例 | SAPIEN；支持 Aloha-AgileX、Piper、Franka、UR5、ARX-X5 双臂配置 | 双手交接积木、叠碗、挂杯子。可随机改变桌面纹理、光照和干扰物。 |

[RoboTwin 2.0](#精细操作与双臂协作-robotwin-20) 上，VLA 直接预测双臂动作，世界动作模型（WAM）还会学习动作怎样改变画面。两者都按任务成败计分，比如交接积木时，右手有没有在左手松开前接稳。

## 记忆与长任务

![](assets/rua_robomme_highlight.png)

*先只看第三帧：三个绿方块，该拿哪一个？回看第二帧，左边方块下面短暂亮起了白圈。等夹爪去抓时，提示已经消失。图源：[RoboMME，PickHighlight](https://arxiv.org/abs/2603.04639)。*

**记忆任务可以只抓一次，长任务也未必需要记忆。** 方块亮过这件事只能从过去找；开抽屉、放碗、关抽屉虽然有三步，但看当前画面往往就能判断下一步。

| Benchmark | 规模 | 仿真平台与机器人 | 典型任务 |
| --- | --- | --- | --- |
| [RoboMME](https://arxiv.org/abs/2603.04639) | **16 个任务**，1,600 条示范；每项测 50 回合，共 800 回合 | ManiSkill，Franka Panda 单臂，正面和腕部相机 | 记住动作次数、追踪被遮挡后换位的物体、找回高亮方块、复现演示轨迹。 |
| [LIBERO-Agent](https://arxiv.org/abs/2609.39507) | 任务池 **200 个**，主测 30 个；感知、短操作、长任务各 10 个，每项 3 回合 | MuJoCo，Franka Panda 单臂 | Agent 自选观测、处理图像、控制夹爪。从辨认目标、转旋钮，做到连续倾倒、按目标图还原桌面。 |

**[RoboMME](#记忆与长任务-robomme)** 既测带记忆的 VLA，也测能回看历史的 Agent。[GPT-6 Astra](https://arxiv.org/abs/2610.17350) 保留整个回合的记录，给出夹爪路径点，由运动规划器执行。每项测 50 次，抓刚才亮过的方块成功率 **98%**，遮挡换位后找目标 **96%**，按时停住移动方块只有 **54%**。

**LIBERO-Agent** 让大模型自己决定何时观察、调用哪些工具、失败后怎么重试。看长任务时，除了成功率，还可以比较调用次数和总耗时。

## 综合操作

[RoboDojo](https://arxiv.org/abs/2607.04434) 在同一套双臂仿真环境中测试泛化、记忆、长任务、精细操作和开放任务，另设真机评测。

![](assets/rua_robodojo_skills.png)

*RoboDojo，Fig. 3 节选。从左到右：抓取、双手交接、插入、折叠。交接要配合松手时机，插入要对准孔位，折叠时布料还会随动作变形。*

| Benchmark | 规模 | 评测平台与机器人 | 任务构成 |
| --- | --- | --- | --- |
| RoboDojo 仿真 | **42 个任务，54 种测试设置** | Isaac Lab / Isaac Sim，ARX X5 双臂 | 泛化 12 项（各测标准和随机两种场景）、记忆 6 项、长任务 8 项、精细操作 8 项、开放任务 8 项。 |
| RoboDojo 真机 | **18 个任务**，每种机器人 6 项 | RoboDojo-RealEval，ARX X5、Piper、Piper X 双臂 | 覆盖长任务、精细操作、记忆与泛化，任务独立设计，不与仿真任务一一对应。 |

**[RoboDojo](#综合操作-robodojo-仿真与真机)** 把 VLA、WAM 等常规策略和大模型 Agent 分榜。同一台双臂机器人既测目标理解，也测操作精度，能看出两种能力的差距。

例如[原论文 Table 2](https://arxiv.org/abs/2609.24170) 让 GPT-6 Astra 看三路图像和双臂状态，自己指定两只手的位置、朝向和夹爪开合，不能直接调用抓取技能。每项测 50 次，**把数字排成最大数成功率 60%，按指令堆积木 40%，搭塔 2%，插管 0%**。

## 跨本体控制

「本体」指机器人的物理载体。跨本体评测考察同一套系统能否适应不同的传感器、动作接口和运动约束。移动机械臂需要先停在伸手够得到目标的位置，无人机则要在跟踪目标的同时保持飞行稳定。

[RobotWorld](https://arxiv.org/abs/2610.10409) 汇集 **20 个项目的 84 个仿真任务**，各自保留原有环境和控制接口，包括 Isaac Lab、RoboCasa、OmniDrones 等。

| 固定机械臂与灵巧手 | 移动操作 | 行走与平衡 | 驾驶 | 飞行 |
| --- | --- | --- | --- | --- |
| 38 项：插接、整理 | 20 项：导航后取放 | 11 项：越障、恢复平衡 | 11 项：过弯、泊车 | 4 项：悬停、追踪 |

对使用工具的通用大模型，RobotWorld 测的是换了机器人之后，能否根据新的观测和控制接口重新安排动作。比如同样是靠近目标，机械臂要移动夹爪，移动机器人得先规划行驶路线。

## 2026-12-16前主要榜单前五

**2026-12-16 核对。** 选取有公开结果的五组闭环评测，按各榜口径列前五。**SR** 是完整成功率；**Score** 还会给做到一半的任务计分。名次属于整套参评方案，包括模型、工具和控制器。

[RoboDojo：综合操作](#综合操作-robodojo-仿真与真机) · [RoboLab：桌面抓放](#桌面操作与泛化-robolab-120) · [RoboMME：记忆](#记忆与长任务-robomme) · [RoboTwin：双臂](#精细操作与双臂协作-robotwin-20) · [LIBERO-Plus：抗干扰](#桌面操作与泛化-libero-plus)

### 综合操作： RoboDojo 仿真与真机

[官方数据，12 月 15 日](https://robodojo-benchmark.com/data/leaderboard.generated.json)。三个榜都按 **Score** 排，SR 单列。只列正式排名，带星号、规则不同的提交不参与排序。

| 名次 | [仿真 Agent 榜](https://robodojo-benchmark.com/leaderboard?bench=sim&mountain=agent) | 公司 | 方法 | 基座大模型 | Score | 总 SR | 精细操作 SR | 记忆 SR |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | HERON-WorldRUA | SCALABOT | RUA | GPT-6.2 Astra | 85.87 | 82.81% | 79.25% | 98.00% |
| 2 | [SOLVE-Base](https://serenos.github.io/solve-website/) | NVIDIA | RUA + 运动规划 | GPT-6.2 Astra | 74.78 | 69.52% | 59.00% | 92.67% |
| 3 | GPT-6 Astra | OpenAI | RUA 直控 | GPT-6 Astra | 27.63 | 20.36% | 4.00% | 38.67% |
| 4 | DeepSeek V4.1 Flash | DeepSeek | RUA 直控 | DeepSeek V4.1 Flash | 2.12 | 0.83% | 0.00% | 1.67% |
| 5 | GPT-5.5 | OpenAI | RUA 直控 | GPT-5.5 | 0.70 | 0.42% | 0.00% | 1.67% |

公司列前两行指系统开发方，后三行指模型提供方。后三项由 RoboDojo 团队统一测试，两款 GPT 每项测 50 次，DeepSeek 每项测 10 次。

**RUA 直控**指大模型看三路图像，自己给出双臂目标位姿，没有现成的抓取技能。SOLVE 系列则可按需查询深度，只需给出关键位姿，规划器会补齐中间动作。HERON 的具体工具配置未核实。

**为什么 Astra 有两个成功率？** [原论文](https://arxiv.org/abs/2609.24170)把开放任务也算进去，五类平均 **22.48%**。Agent 榜只对泛化、精细操作、长任务和记忆四类取平均，得到 **20.36%**。前两名还换了模型版本和系统，不能把差距全归给工具。

| 名次 | [仿真常规策略榜](https://robodojo-benchmark.com/leaderboard?bench=sim) | 公司 | Score | SR | 方法 | 记忆 SR | 开放任务 SR |
| ---: | --- | --- | ---: | ---: | --- | ---: | ---: |
| 1 | [PhysBrain-1.5-VLA-3B](https://huggingface.co/DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo) | DeepCybo | 50.47 | 45.78% | VLA 根据指令、图像和机器人状态预测双臂关节角与夹爪开度 | 64.00% | 27.83% |
| 2 | [Logic-S0.5](https://www.qbitai.com/2026/12/517316.html) | LogicOrigin | 48.40 | 42.35% | WAM 对比自己的成功与失败轨迹，挑出关键片段反复训练 | 67.00% | 23.17% |
| 3 | [GigaBrain-0.8-WAM-Preview](https://zhidx.com/p/618885.html) | GigaAI | 45.38 | 39.43% | WAM 记住首帧、预测子目标画面，左右臂动作分开建模 | 55.11% | 23.08% |
| 4 | [WALL-WM-2.0-Preview](https://huggingface.co/x-square-robot/wall-wm-2.0-robodojo) | X Square Robot | 44.80 | 38.51% | WAM 结合首帧和历史画面，预测双臂末端如何移动、旋转和开合夹爪 | 69.33% | 4.75% |
| 5 | [Era0](https://huggingface.co/roboterax/Era0-5B-RoboDojo) | RobotEra | 43.80 | 38.58% | VLA 控制双臂末端；正式版与 Preview 的架构差异未核实 | 56.33% | 19.17% |

常规策略榜计入开放任务。比如 WALL-WM 在这五个模型里记忆最好，但开放任务只做成 **4.75%**。想比较 Agent 和动作策略，应挑两边都有的同一类任务。

| 名次 | [真机榜](https://robodojo-benchmark.com/leaderboard?bench=real) | 公司 / 团队 | Score | SR | 方法 |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | [SLA-Preview](https://arxiv.org/abs/2611.08373) | 港科大（广州）与 OLA | 42.33 | 33.89% | 用三维感知模型教 π0.5 识别空间关系，真机版还会回看历史图像 |
| 2 | [MWA-Phoenix](https://arxiv.org/abs/2611.24938) | Anyverse 与 OpenPhoenix | 41.61 | 30.00% | WAM 向两个教师模型分别学习场景几何和运动变化，再联合预测场景与动作 |
| 3 | [InternW0-Δ](https://arxiv.org/abs/2609.31394) | 上海人工智能实验室 | 38.90 | 31.70% | WAM 训练时把未来画面中的运动信息教给动作专家，执行时无需先生成视频 |
| 4 | [OpenWAM-α](https://openwam-official.github.io/) | OpenWAM Team | 37.60 | 24.40% | WAM 用人类和机器人操作数据预训练，生成未来画面和动作时让两者互相修正 |
| 5 | π0.5（Pi-05） | Physical Intelligence 开发，RoboDojo 团队评测 | 22.90 | 12.80% | VLA，动作专家生成连续动作段 |

真机总分第一不代表每台机器人都第一。SLA-Preview 在 Piper 上成功率 **55%**，在 Piper X 上只有 **10%**，低于 MWA-Phoenix 的 **25%**。两台机器测的任务也不同，不能只看硬件解释差距。

### 桌面操作与泛化： RoboLab-120

[NVIDIA 官方榜](https://research.nvidia.com/labs/srl/projects/robolab/leaderboard.html) · [12 月 15 日数据](https://research.nvidia.com/labs/srl/projects/robolab/static/data/leaderboard.json)。取默认指令，按各赛道 SR 排序。每项测 5、10 或 25 次。**先看同一个模型在不同位置能做什么**：Astra 自己发动作、保留会话、审核专用策略，分属三个条目。

| 赛道内名次 | LM：通用模型直接决定动作 | 公司 / 团队 | SR | 方法 |
| ---: | --- | --- | ---: | --- |
| 1 | silos-0 | TabTabTab | 89.2% | GPT-6.1 Sol 调双目定位、逆运动学和夹爪工具；提交注明改过夹爪物理参数 |
| 2 | [AMP1](https://arxiv.org/abs/2611.09892) | Apple | 86.0% | Gemini 4 Argon 用深度信息维护场景模型，写程序执行轨迹 |
| 3 | [Astranomy Agentic](./embodied-astranomy.md) | NVIDIA SRL 与 Cosmos | 74.8% | GPT-6 Astra 在持续会话里记住之前的操作，每次发一个目标 |
| 4 | Astranomy Direct | NVIDIA SRL 与 Cosmos | 66.3% | 同一 Astra 每次看最近三个时刻，直接输出一串末端位姿，不保留对话 |
| 5 | SenseNova RoboRSI | 南洋理工大学 | 57.1% | Astra 在 Codex 里结合双视角和对话历史，每次输出 15 个末端目标 |

| 赛道内名次 | RFM：机器人基础模型 | 公司 / 团队 | SR | 方法 |
| ---: | --- | --- | ---: | --- |
| 1 | TG-WGI-RSI | X-Humanoid | 61.0% | Qwen3-VL 视觉语言主干接动作专家；微调数据中约 3.1% 来自 RoboLab |
| 2 | FLUX-mimic-x | mimic robotics AG | 54.6% | 从 FLUX 3 视频模型出发，联合训练视频与多种机器人动作 |
| 3 | Lakeside | PrI | 51.0% | 从头训练潜在世界模型，在压缩的状态空间中建模环境变化 |
| 4 | BiMind v0.5 | Bicameral Robotics | 49.2% | 带长时记忆的 VLA，用过去的观测辅助当前动作 |
| 5 | Praxis-1 | Runway | 46.2% | 用 DROID 的真实操作示范微调世界动作模型 |

| 赛道内名次 | Systems：组合系统 | 公司 / 团队 | SR | 方法 |
| ---: | --- | --- | ---: | --- |
| 1 | Astranomy Orchestrated | NVIDIA SRL 与 Cosmos | 66.5% | Cosmos 先提动作，Astra 审核、修改或接管 |
| 2 | [Cosmic](https://www.geodesicos.com/technology.html) | Geodesic | 42.3% | 基础模型配合任务与运动规划器，不用 DROID 示范微调 |
| 3 | [Atomic-WAM](https://ssj9596.github.io/Atomic-WAM-project/) | 浙江大学 APRIL 与 ACE Robotics | 39.6% | VLM 把指令拆成基本动作描述，再交给 WAM 执行 |
| 4 | OASIS WAM | 中国科大与 Synkrotron | 39.0% | VLM 同时看当前和预测画面，在执行期间规划下一子目标 |
| 5 | Phoenix | Geodesic | 34.4% | 输入彩色图、深度和机械臂状态，由任务与运动规划器给关节目标 |

[PEAR 的 37.3%](./embodied-pear.md#换了仿真器和机器人哪些能力能带走) 和 [Fast-RUA 的 50.8%](./embodied-fast_rua.md#未见仿真环境robolab-120) 是各自论文的结果，未插入官方排名。比较零样本迁移时，还要看训练是否用过 RoboLab 数据。

### 记忆与长任务： RoboMME

[官方榜，12 月 14 日](https://robomme.github.io/leaderboard.html)。取原版 16 项任务、标准数据，不混入额外训练数据、人工给出正确子目标的 Oracle 或 RoboMME-Plus。下表按各赛道的 16 项平均成功率排序。

| 名次 | [Agentic](https://robomme.github.io/leaderboard.html?track=agentic) | 公司 / 团队 | SR | 怎样记住任务进度 |
| ---: | --- | --- | ---: | --- |
| 1 | Code-as-Memory | RoboMME 团队 | 99.38% | 开发时让 Opus 5.5 写 Python 策略，测试时固定程序自行记录进度，不再调用大模型 |
| 2 | [Astra-Guide](https://legend717.github.io/astra-guide-vla-website/) | 中山大学与 TengenX | 97.13% | Astra 根据历史给 VLA 分配子目标，按事件或步数触发复查，跨回合修订经验 |
| 3 | [MEMI-Astra-Act](https://memi-robot.github.io/) | 斯坦福、首尔大学、密歇根大学、哈佛 | 97.00% | 从示范决策反推必须记住什么，迭代修正记忆提示，Astra 自己给路径点 |
| 4 | [Embodied-Astra](https://embodied-astra.github.io/) | 哈佛大学 | 92.13% | 保留全回合上下文，直接输出夹爪路径点和开合指令 |
| 5 | [3-tier Astra](https://bingaochen.github.io/Astra-on-RoboMME/) | 斯坦福大学 | 79.13% | Astra 定子目标，Qwen3-VL 检查是否完成，π0.5 执行 |

| 名次 | [Non-Agentic](https://robomme.github.io/leaderboard.html?track=standard) | 公司 / 团队 | SR | 怎样记住任务进度 |
| ---: | --- | --- | ---: | --- |
| 1 | [SimpleMemVLA](https://arxiv.org/abs/2609.05533) | 华中科大、清华、面壁智能等 | 79.83% | 给历史视频帧加时间标记，让模型直接回看 |
| 2 | [GPS-VLA](https://kumarmanas.github.io/GPS-VLA/) | 达姆施塔特工业大学 | 77.71% | 压缩画面保留轨迹细节，另用记录表追踪物体、事件和剩余目标 |
| 3 | [PonderPounce-WM](https://worv-ai.github.io/ponderpounce-wm/) | MAUM.AI 与首尔大学 | 67.42% | 训练时额外预测未来视觉变化，让历史摘要更有助于决策 |
| 4 | [PonderPounce](https://worv-ai.github.io/ponderpounce/) | MAUM.AI 与首尔大学 | 60.83% | Qwen3.5-9B 读示范和执行历史，压缩成一个向量交给快速动作模型 |
| 5 | [T²Mem](https://arxiv.org/abs/2609.36720) | 斯坦福、NVIDIA、密歇根大学 | 56.83% | 执行时用新观测更新一小组权重，把历史存进权重，免去逐帧回看 |

SimpleMemVLA 和 T²Mem 的成绩由 RoboMME 团队提交，表中列的是论文研发团队。

**记住了什么，比记了多久更有用。** 遮挡换位时，GPS-VLA 的空间记忆组达到 92.00%，高于 SimpleMemVLA 的 67.33%；换成照着示范复现动作，后者以 84.83% 对 51.83% 领先。追踪物体身份和还原运动细节需要不同的记忆。

### 精细操作与双臂协作： RoboTwin 2.0

[官方榜](https://robotwin-platform.github.io/leaderboard) · [12 月 2 日数据](https://robotwin-platform.github.io/data/robotwin_leaderboard.json)。前五都用同一策略联合训练 50 个双臂任务。每项提供 50 条标准场景示范，在标准和随机场景各测 100 次，两列成功率等权平均。

| 名次 | 模型 | 公司 / 团队 | 平均 SR | 标准 | 随机 | 方法与输入 |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | [Noe-0-Preview](https://lab.noematrix.ai/blog/1-noe-0-research-preview/) | Noematrix | 90.87% | 94.30% | 87.44% | 先用人类头部与双腕视频预训练，再用 [2,419 条示范](https://huggingface.co/NoematrixTeam/Noe-0-Preview-RoboTwin2.0#training)适配双臂，联合预测画面和动作 |
| 2 | [HumanWAM-Goal](https://arxiv.org/abs/2611.06817) | 北京大学 DAGroup | 89.58% | 92.66% | 86.50% | 联合学习人和机器人操作，额外用目标图像引导动作 |
| 3 | [CloudRobo-WM](https://huaweicloud.atomgit.com/articles/1379) | CloudRobo 团队 | 88.98% | 95.28% | 82.68% | 训练时用深度辅助，执行时只用三路 RGB、双臂状态和指令，一次生成 32 步关节动作 |
| 4 | [Motubrain 2.0](https://www.motubrain.cn/zh/blog/motubrain-2/) | Motubrain | 87.29% | 91.42% | 83.16% | 把人和机器人的动作都换算到相机坐标系；前五中唯一在推理时用深度图的方案 |
| 5 | Awomo-0.6 | Awomo 团队 | 86.47% | 88.16% | 84.78% | 多任务联合训练，推理不用深度图；未查到 0.6 版架构说明 |

**关心换场景后还能不能做，就看随机列。** CloudRobo-WM 在标准场景最高，换成随机场景下降 12.60 个百分点，在这五个方案里排到最后。

### 桌面操作与泛化： LIBERO-Plus

[项目组公开对照表](https://github.com/sylvestf/LIBERO-plus#-libero-plus-benchmark-leaderboard) · [论文 Table 2](https://arxiv.org/abs/2510.13626)。按表中 11 个配置的总成功率排序，**只代表作者收录的基线，不是所有新论文的实时排名**。另列两种扰动，方便看模型到底怕什么。

| 名次 | 模型 | 公司 / 团队 | 总 SR | 换相机 | 换机械臂初态 | 方法 |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | OpenVLA-OFT+ | LIBERO-Plus 团队 | 79.6% | 92.8% | 30.3% | 加入 LIBERO-Plus 扰动示范混合微调 |
| 2 | [OpenVLA-OFT](https://openvla-oft.github.io/) | 斯坦福大学 | 69.6% | 56.4% | 31.9% | 从多视角图像并行回归一段连续动作 |
| 3 | [RIPT-VLA](https://arxiv.org/abs/2505.17016) | 得州大学奥斯汀分校与南开大学 | 68.4% | 55.2% | 31.2% | 监督微调后在仿真中采样动作，按执行结果继续做 RL |
| 4 | OpenVLA-OFT_m | LIBERO-Plus 团队 | 67.9% | 55.6% | 21.7% | 把原版四个任务套件混合微调 |
| 5 | π0-FAST | Physical Intelligence | 61.6% | 65.1% | 21.6% | 把动作序列压缩成离散 token，再自回归生成 |

LIBERO-Plus 团队来自新加坡国立大学、复旦大学、同济大学和上海创智学院。OFT+ 和 OFT_m 是基于斯坦福 OpenVLA-OFT 的两种微调配置。

OFT+ 相比 OFT，换相机时提高 **36.4 个百分点**，换机械臂初态却低了 **1.6 个百分点**。训练时多看不同角度，不能保证手从另一个位置出发也抓得准。

相关专题：[VLA 与具身基础](./index-embodied.md) · [Robot-Use Agent](./index-embodied-agent.md)

## 索引信息

> 类别：基础资料 / 机器人与 VLA / 具身任务评测
> 索引标签：#EmbodiedAI #Benchmark #VLA #RUA #机器人仿真
