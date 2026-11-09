> Dyna-2：机器人 foundation model 的预训练数据主轴应是 **可规模化的 egocentric human video**，而不是昂贵的 teleop；用 **World-Action Model（WAM）** 联合学未来视频与动作，可在百万小时尺度上得到 **human→robot transfer scaling law**，再靠少量 robot post-training 落到多 embodiment。

# Embodied Dyna-2：百万小时人类视频上的 World-Action Model scaling law

论文 / 技术报告：**Dyna-2: A 1-Million-Hour Scaling Law for World-Action Models**  
作者 / 机构：Dyna Robotics  
首次公开：2026-08（公司 Research 页）  
资源：[Project / 正文](https://www.dyna.co/dyna-2) · [公司站](https://www.dyna.co/)  
公开 arXiv / PDF / GitHub / 会议接收信息：未找到。  
本地原文：`raw/Dyna-2_A_1-Million-Hour_Scaling_Law_for_World-Action_Models.md`

![](assets/dyna2_system_stack.png)

**总览｜DYNA 三层控制栈。** 任务提示（如 Fold these towels）自上而下：`System 2` **DYNA-VLM**（~1 Hz，高层 agentic 推理）→ `System 1` **DYNA-2**（~10 Hz，中层任务级灵巧 / WAM）→ `System 0`（~1 kHz，底层全身控制）。右侧 **DYNA-SAUR** 提供 vision / tactile / proprioception，传感器流回灌 VLM 与 DYNA-2。本文精读的是中间层 DYNA-2：如何用百万小时人类视频把这一层 scale 起来。

![](assets/dyna2_fig2.png)

**Fig.2｜1k→1M 小时 ladder 总览。** 上排：人类 hold-out；下排：预训练未见过的 robot 数据 zero-shot。两条线都随人类小时单调，说明跨 embodiment 不是单点巧合。

# 背景：teleop 扩不动时，预训练数据从哪来？

机器人 foundation model 想 scale，先得回答三连问：

1. 预训练数据的正确来源是什么？
2. 扩这个来源，会不会在 **robot 指标** 上出现 scaling law？
3. 要出现这条律，模型和目标必须怎样选？

常见来源是 **teleop** 与 **专用采集设备**（UMI、手套等）。它们有显式 action，但每小时都要人故意生产，天花板低。Dyna-2 的第一性原理是：通用机器人最终要做人类已在做的经济任务 → 预训练应优先吃 **人类做这些任务时的 sensorized 记录（视频）**——规模近乎无界，且直接编码场景演化、接触响应、手–物交互。

代价是 **embodiment gap**。作者赌的是：若能证明「人类数据上的 scaling ⇒ 未见过的 robot 数据上也 scaling」，后续路径就清晰——继续堆人类数据，同时把机器人形态做成人。

# 核心问题

| 项 | 内容 |
| --- | --- |
| 输入 | egocentric human video（+ 可过检的 3D hand pose → 伪动作）；post-train 时少量 robot demo |
| 输出 | 未来 video latent 速度场 + action chunk 速度场；部署时主要用 **reactive action** |
| Baseline 失败 | 只扩 teleop 不够 scale；只做 action imitation 难跨 embodiment；VLA 与 WAM 缺 matched 对照 |
| 建模假设 | 人类腕部位姿 / 抓握可作伪 EE 监督；未来视频预测是跨 embodiment 表征的关键；可不做 human–robot 视觉对齐也能靠 scale 出 transfer |

> **问题本质**：怎样用近乎无限的人类视频，训出能跨到机器人的 manipulation foundation model。  
> **技术难点**：人类≠机器人；多数视频无可靠 action 标注；要证明的是 **cross-embodiment scaling law**，不是单点 demo。  
> **解法方向**：WAM（视频+动作联合 flow）+ 百万小时嵌套子集 ladder + 固定 robot 评测；消融证明 **video co-training** 才是跨机 transfer 的主轴。

## 关键术语

| 概念 | 是什么 | 为什么需要 | 和谁配套 |
| --- | --- | --- | --- |
| **WAM（World-Action Model）** | 同一生成模型，可联合或分别 denoise **未来视频**与 **未来动作** | 逼模型先“想象世界怎么动”，再出动作；相对纯 VLA 多一条物理/场景监督 | video DiT + action DiT，flow matching |
| **伪动作（pseudo-action）** | 从 3D hand pose 导出：腕部 SE(3) 作 EE 轨迹 + 拇指–食指开口作 continuous grasp | 人类视频没有 robot joint；要给 action 流监督 | hand-pose 质检过线的子集 |
| **嵌套小时子集** | 精确 1k / 10k / 100k / 1M 小时，各源比例固定，只增加不替换 | 排除「更大集合换了分布」的伪 scaling | 固定 100h human hold-out；robot 评测集也不进预训练 |


# 方法总览

```text
百万小时 egocentric human video
        │
        ├─ hand-pose 质检通过 → 伪 EE + grasp  → action 流监督
        └─ 大量无可靠 pose     → 仅 video 流监督（co-train）
        │
        ▼
Dyna-2 WAM（MoT：video DiT + action DiT，flow matching）
        │
        ├─ 离线：held-out human / zero-shot robot 指标 → scaling 曲线
        └─ 在线：少量 robot-only post-train → 多臂 / 灵巧手 / 半人形
```

相对 teleop-only 或纯 VLA：预训练 **零 robot 数据**；刻意 **不做** human–robot 对齐与共训（作者承认共训可能更强，但本报告要隔离「预训练规模」的贡献）。

# 核心方法

## 1. 数据：伪动作怎么来

1. 头戴第一视角日常操作（做饭、整理、折叠、组装等），合作方 + 内部采集。
2. 清洗 → hand-pose 抽取 → 校验 → 过滤。
3. 过线样本：3D hand track → **腕部 pose = EE 轨迹**；**拇指–食指开口 = grasp**。
4. **不做** 视觉/运动学上的 human↔robot gap 缩小处理——只研究 scale 本身。
5. 嵌套子集：1k→1M 小时，各源比例相同；另留 100h 人类验证集，全 ladder 共用。

**Fig.4（官网）**：36 段随机 egocentric 双人操作 mosaic，强调厨房 / 工坊 / 客厅双手同框。

## 2. 架构与目标（Fig.3）

![](assets/dyna2_fig3.png)

**Fig.3｜Dyna-2 架构。** 左：指令经 text encoder cross-attn 进视频流；中：context frames + noised future video $z_t$；右：proprio + noised action chunk $a_t$。重点看 action 接 context / predicted future 的路径，以及 scaling 实验用 reactive（action 不依赖滚出来的未来帧）的设定。

- **结构**：Mixture-of-Transformers；video / action 各自 tokenize + 各自 DiT；可互相关注。
- **Proprioception**：tokenize进 action transformer。
- **掩码**：video causal；action **双向** self-attn，并看 context 视频 token。
- **语言**：video token cross-attend text；**text 不直接进 action token**（语言经世界建模间接影响策略）。
- **深度**：早期探测发现时序推理多在 video 浅层 → action transformer **故意更浅**，只在早期层接入 video，换实时延迟。

Flow matching：令 $c$ 为条件（过往帧、proprio、语言），$z$ 未来视频 latent，$a$ 未来 action chunk：

$$
z_t = t z + (1-t)\varepsilon_z,\quad
a_t = t a + (1-t)\varepsilon_a,\quad
\varepsilon_z,\varepsilon_a\sim\mathcal{N}(0,I).
$$

Scaling 实验用的 **co-train 边际目标**（两路速度场共享 trunk，但 action 不吃 $z_t$）：

$$
\mathcal{L}_{\mathrm{co}}(\theta)
=
\mathbb{E}\big\|u_\theta^{\mathrm{vid}}(z_t;t,c)-(z-\varepsilon_z)\big\|^2
+
\lambda\,\mathbb{E}\big\|u_\theta^{\mathrm{act}}(a_t;t,c)-(a-\varepsilon_a)\big\|^2.
$$

含义：视频 loss 塑造共享表征；推理时策略保持 **reactive**，不必先滚未来视频。

## 3. 评测指标（防假 emergence）

对预测 chunk $\hat a$ 与真值 $a$：MSE、L1（维×时间平均）；accuracy@$\tau$（归一化空间内 $|{\hat a}-a|<\tau$ 的维比例），报 $\tau=0.5$（运动意图 / 跨机）与 $\tau=0.1$（精度 / 人类域内）。晚期窗口 10 个 checkpoint 取均值±方差，减 checkpoint 偏置。

# 实验：四条 scaling 问题

## Q1. 人类数据上有没有 WAM scaling law？

![](assets/dyna2_fig5.png)

**Fig.5｜人类 hold-out scaling。** 四指标全单调；acc@0.1 沿 ladder 升约 **51%**，MSE 约 **12%**——阈值指标更敏感。结论：WAM 能吃到百万小时仍在涨。

## Q2. 人类 scaling 是否意味着 robot scaling？（首次跨 embodiment）

同一批 checkpoint，**预训练从未见 robot**，在 39 个静止双臂 YAM 任务上 zero-shot 离线评（12 内部 + 27 xdof ABC）。

![](assets/dyna2_fig7.png)

**Fig.7｜Human→robot transfer scaling law。** Robot MSE↓、acc@0.5↑ 随人类小时单调；约在 **10k→100k** 出现拐点——覆盖够了，跨机知识才「冒出来」。

> 据作者所知，这是首次在「评测 embodiment 完全 hold-out、无适配」设定下展示的 human→robot transfer scaling law。

## Q3. 离线律是否落到真机 post-train？

四档预训练 checkpoint，用 **同一套** 14 任务、每任务 ≤10h **仅 robot** 数据 post-train；无对齐、无 human–robot 共训。  
平台：11× YAM 双臂平行夹爪；2× 同臂 + WUJI-2 20DoF 灵巧手；1× 半人形语言取物。

![](assets/dyna2_fig8.png)

**Fig.8｜Post-train 真机仍随预训练规模爬升。** 顶栏 mean normalized：20% → 28% → 45% → **53%**；Lockbox 到 100k 仍 0%、1M 达 **90%**；Bottle Cap 仅约 **10 分钟** teleop 仍随预训练从 10% → 40–50%。

## Q4. 跨机 scaling 靠什么冒出来？

固定有 hand-pose 的 action 小时（5k / 50k / 100k），三种配方：

| 配方 | 内容 | 结果（Fig.10，39-task zero-shot） |
| --- | --- | --- |
| Action-only | 只有 action loss | 全尺度最差；随数据扩大过拟合、不可预测 |
| Joint | 同集上 video + action | 39/39 任务全面赢 action-only；但 **不随数据再涨** |
| **+ Video co-train** | joint + 等量无 action 纯视频 | **唯一**随 action 规模单调变好的配方；小规模（5k）未必赚，大规模差距拉大 |

![](assets/dyna2_fig10.png)

**Fig.10｜世界建模是跨机 scaling 的必要条件。** Joint 全面压过 action-only；只有再加 video co-train，曲线才随 action 规模继续涨。

![](assets/dyna2_fig11.png)

**Fig.11｜Video is the new scaling axis。** 固定 action 小时（50k / 250k），只扩无标注视频，robot zero-shot 仍单调变好。人类域内几乎不涨——跨 embodiment 才吃视频红利。

> **Key takeaway**：Future prediction（世界建模）是跨 embodiment transfer scaling 的必要条件；**Video is the new scaling axis.**

# 附加能力（生产配方，非纯 scaling ladder）

## WAM vs VLA（对 Dyna-1）

Matched 数据与超参；早期 Dyna-2（尚无 1M、且曾整网 action-only——对 WAM **不公平**）vs Dyna-1（Qwen3-VL-4B 初始化的 VLA MoT）。

![](assets/dyna2_fig13.png)

**Fig.13｜WAM vs VLA 真机对照（相对 VLA=1）。** 成功率约 **1.55×**，grade **1.12×**；head-to-head 胜 65% / 负 29% / 平 6%。定性上切芹菜更匀，抗光照 / 遮相机 / 人为干扰更强。

## Zero-shot 客户现场

同 post-train、未见部署站数据：室内验收两者都近 100%；客户站生产验收 **Dyna-1 46% vs Dyna-2 87%**（+41 pt）。

![](assets/dyna2_fig14.png)

**Fig.14｜客户站 zero-shot。** 室内都满分；现场才拉开——完成率≠质量/吞吐/可靠，Dyna-2 把后三者一起拉过线。

## 语言跟随（经世界建模）

反事实：同场景换指令（推/拉积木、五物 kitting、红黄堆叠、餐巾多动词）。

![](assets/dyna2_fig15.png)

**Fig.15｜语言跟随。** Action-only 0.35 → early video co-train 0.67 → 全量 Dyna-2 **0.96**。视频目标给语言提供「物体/动作在物理世界意味什么」的监督。

## One-step 视频蒸馏（摘要）

把多步 video generator 蒸成一步学生：约 **90×** 加速（H100 上 3s 三视角 ~10203 ms → ~110 ms）。直接一步回归会糊、DMD 类一步易出支持外；作者用「学生可追随的移动 target 路径」控制式匹配。质量：一步学生 FVD 121、flicker 近真实，运动幅度约真实 75%，仍低于满步教师。

# 与 UMI / EgoMimic / π 的对照

| | UMI | EgoMimic | π 系列 VLA | **Dyna-2 WAM** |
| --- | --- | --- | --- | --- |
| 人类数据接口 | 手持夹爪 + 腕部相机 | Aria 头戴 + hand track | 多为 robot / 混合 | 海量头戴视频 + 伪 EE |
| 预训练是否要 robot | 否（部署装同构夹爪） | 常与 robot 共训 | 强依赖 robot 数据 | **预训练零 robot** |
| 动作表示 | relative EE | pose + joint 双头 | 连续 joint 等 | 伪 EE / robot EE chunk |
| 是否预测未来视频 | 否 | 否 | 通常否 | **是（WAM 核心）** |
| 主叙事 | 采集接口同构 | 对齐后共训 ACT | 通用 VLA + 后训练 | **百万小时 scaling law** |

# 局限与隐含假设

1. 公开形态是公司技术报告，非同行评审论文；无开源权重 / 完整数据卡。  
2. 伪动作质量依赖 hand-pose 管线；过不了质检的视频只能进 video 流。  
3. Scaling ladder 固定模型规模与算力，未同时扫 model-size。  
4. 刻意不做 human–robot 对齐，报告的是「纯预训练规模」下界，不是最强系统配方。  
5. 客户站 87% 等数字来自内部验收口径，外部难复现。  
6. Reactive 变体推理不滚视频——世界建模收益主要在表征，不在 test-time imagination。

# 对 VLA / 数据工程的启发

1. **人类视频可以是主缩放轴**，不必等 teleop 堆到百万小时。  
2. **有 action 的子集 + 大量无标注视频 co-train**，比死磕全量 hand-pose 更现实。  
3. 跨机 transfer 要用 **hold-out robot 指标** 验证，不能只看人类 hold-out。  
4. WAM vs VLA：在 matched、甚至对 WAM 不公平设定下仍可赢——世界建模值得作为一等公民，而不只是辅助预训练。  
5. Post-train 仍需要 robot 数据，但小时数可以极低（分钟级灵巧任务）——预训练质量决定天花板。

# 总结

Dyna-2 把「通用操作模型怎么 scale」收成可证伪命题，并用 1k→1M 嵌套人类数据给出证据链：

$$
\text{human video (+ pseudo EE)}
\rightarrow
\text{WAM flow (video + action)}
\rightarrow
\text{zero-shot robot offline scaling}
\rightarrow
\text{few-hour robot post-train}.
$$

最硬的结论不是又一个 demo，而是：**世界建模 + 视频规模** 让 human→robot transfer 出现可拟合的 scaling law；纯 action imitation 做不到。

## 索引信息

> 类别：论文笔记 / 机器人与 VLA / World-Action Model / 人类视频预训练 / Scaling Law  
> 索引标签：#Dyna2 #WAM #WorldActionModel #HumanVideo #ScalingLaw #EmbodiedAI #VLA #FlowMatching #CrossEmbodiment
