# Embodied ALOHA：低成本双臂遥操 + ACT，让廉价硬件学会精细操作

> ALOHA 用 **WidowX leader → ViperX follower **的 joint-space 双臂遥操采集示范，再用ACT把 4 路 RGB 和关节状态映射为未来 joint action chunk。整套系统预算低于 2 万美元，却能在 10 分钟示范内学会开 condiment cup、插电池等毫米级双臂任务，成功率 80–90%。

论文：**Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware**  
作者：Tony Z. Zhao, Vikash Kumar, Sergey Levine, Chelsea Finn  
机构：Stanford University、UC Berkeley、Meta  
首次公开：arXiv:2304.13705，2023-04-23  
资源：[arXiv](https://arxiv.org/abs/2304.13705) · [Project](https://tonyzhaozh.github.io/aloha/)  
GitHub / OpenReview / 公开接收信息：论文指向 project website 上的开源硬件、软件与教程；未在 PDF 中查到官方 GitHub 或会议接收页链接。

本地 PDF：`raw/Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware.pdf`

![](assets/aloha_fig1_overview.png)

**Fig.1｜ALOHA 系统概览。** 左侧：操作者 backdrive 较小的 leader 臂，follower 臂实时镜像 joint 动作。右侧：系统可遥操并学习精确、接触丰富、动态的双臂技能。重点看“低成本硬件 + 闭环视觉策略”这一组合，而不是依赖 Franka 级精度和外部 MoCap。

# 背景：精细操作为什么难，学习为什么是出路？

精细操作（threading zip tie、slot battery、撬 condiment cup lid）需要：

1. **毫米级精度**：几毫米误差就会导致失败。
2. **闭环视觉反馈**：物体位置、形变、接触状态每步都在变。
3. **双臂协调**：一只手固定、另一只手插入、 mid-air handover 等。

传统做法依赖高端机器人、精确传感器和仔细标定。ALOHA 反过来问：**如果硬件便宜且不精确，能否用 end-to-end imitation learning 从 RGB 直接学动作，像人一样靠视觉补偿误差？**

常见 pixel-to-action pipeline 是：

$$
o_t = (\text{4 RGB images}, q_t)
\longmapsto
a_t \in \mathbb{R}^{14},
$$

其中 $q_t$ 是 follower 当前 joint positions，$a_t$ 是 leader 记录的 target joint positions（14 维：左右臂各 7 DoF，含夹爪）。低层 Dynamixel PID 以 50 Hz 跟踪 $a_t$。

BC 在精细操作上的核心失败模式是 **compounding error**：单步预测误差累积，策略很快偏离示范分布。人类示范还有 **non-stationary confounders**（中途停顿、同一状态多种可行轨迹），Markov 单步 policy 很难建模。

> 问题本质：需要高频、闭环、双臂、接触丰富的 manipulation，但硬件预算和精度有限。  
> 技术难点：compounding error + 人类示范的多模态性。  
> 解法方向：先造能采高质量示范的 teleop 系统，再用 ACT（CVAE + chunking + temporal ensemble）学 policy；**后继 ALOHA 2 改用 diffusion/flow 直接建模 $p(a \mid o)$**。

# 核心问题：如何用 <$20k 硬件学会毫米级双臂技能？

| 模块 | 输入 | 输出 | 关键约束 |
| --- | --- | --- | --- |
| ALOHA 遥操 | 人手 backdrive leader joints | follower 镜像 joint 动作 | 50 Hz；joint-space 映射；无需 IK |
| 数据采集 | teleop 轨迹 | 50 demos / task，约 10–20 min | 动作用 leader joints，观察用 follower joints + 4 cameras |
| ACT 训练 | $o_t$ | $\hat a_{t:t+k}$ | chunk size $k$；CVAE 建模 human 多模态 |
| 部署 | $o_t$ | 经 temporal ensemble 的 $a_t$ | 1 Hz 推理也可；50 Hz 低层跟踪 |

# 方法总览

1. **ALOHA 硬件**：2×ViperX follower + 2×WidowX leader + 4×Logitech C922x + 3D 打印夹爪与手柄。
2. **示范采集**：记录 leader joint positions 为 action，follower joints + 4 RGB 为 observation。
3. **ACT 训练**：输入 **follower** 关节 + 4 RGB；监督 **leader** 未来 $k$ 步 joint targets（CVAE encoder 另用 leader chunk + follower 本体感受，无图像）。
4. **ACT 推理**：读 **follower** 关节 + 4 RGB → 预测 leader 式 target joints → temporal ensemble → **follower** PID @ 50 Hz 执行。
5. **评估**：6 个真实任务 + 2 个 MuJoCo 仿真任务，对比 BC-ConvMLP、BeT、RT-1、VINN。

# ALOHA：低成本双臂遥操系统

![](assets/aloha_fig3_hardware.png)

**Fig.3｜ALOHA 硬件。** 左：front / top / 双 wrist 四个相机视角与双臂工作空间。中：leader 上的 handle + scissor 机构与透明夹爪。右：ViperX follower 规格（6+gripper DoF、repeatability 1 mm、accuracy 5–8 mm、payload 750 g）。

## WidowX leader → ViperX follower 与 joint-space

系统各配一对 **leader–follower** 臂：

- **Leader（WidowX 250）**：较轻的小臂，操作者用手 **backdrive** 拨动关节，充当示教臂。
- **Follower（ViperX 300）**：6 DoF + 夹爪的执行臂，以 50 Hz **镜像 leader 各关节角**，真正接触物体。

**joint-space** 指示范与策略都使用 **关节角**（每臂 7 维，含夹爪），而非末端 XYZ+姿态的 Cartesian 命令。Leader 各关节转多少度，follower 就跟多少度，**不经过逆运动学（IK）**——精细任务常在奇异点附近，这比 VR / task-space 映射更稳、带宽更高。

## 设计原则

1. **Low-cost**：整机 <$20k，单臂约 \$5.6k。
2. **Versatile**：parallel-jaw 双夹爪，覆盖 contact-rich / dynamic 任务。
3. **User-friendly**：joint-space backdriving，比 VR task-space 映射更稳。
4. **Repairable**：Dynamixel 模块化，易更换。
5. **Easy-to-build**：现货机器人 + 少量 3D 打印件，约 2 小时组装。

## 为什么用 joint-space leader-follower，而不是 VR / task-space？

精细操作经常在 6 DoF 臂的 **singularities** 附近。off-the-shelf IK 易失败；joint-space 映射保证高带宽、低延迟，并在 joint limits 内稳定控制。leader 臂重量还起到 **阻尼和限速** 作用，比 VR 手柄更适合毫米级任务。

## 关键机械与传感设计

- **透明 see-through 夹爪 + grip tape**：便于观察接触，能抓 thin plastic film。
- **handle + scissor 机构**：降低 backdrive 力，支持 **连续夹爪宽度** 控制，而非开/关二元动作。
- **rubber band 负载平衡**：减轻 leader 重力，支持 >30 min 采集。
- **4 路 480×640 RGB @ 50 Hz**：top、front、双 wrist；front 相机旋转 90° 以覆盖垂直空间。
- **记录动作取 leader joints**：leader 与 follower 的差值隐含了操作者施加的力，通过 PID 低层控制器体现。

### 示范与 GT：leader 作标签，follower 作观察

遥操采集时，**GT action 来自 leader（teacher / 示教臂），observation 来自 follower（执行臂 + 相机）**——二者 deliberately 分开：

| 对象 | 采集自 | 内容 | 作用 |
| --- | --- | --- | --- |
| **Observation** $o_t$ | **Follower** + 4 相机 | follower 当前关节 $q_t$（14 维）+ 4×480×640 RGB @ 50 Hz | 策略输入；与部署时一致 |
| **Action / GT** $a_t$ | **Leader** | leader 当前关节角（14 维 **绝对** target positions） | 监督标签；ACT 学「人接下来想让臂去哪」 |
| **Chunk GT** $a_{t:t+k}$ | **Leader** 未来 $k$ 步 | 示范轨迹上截取的未来 leader joints | CVAE 重建 + action chunking 的直接监督 |

论文 Section IV 明确：**不用 follower 关节当 action label**。原因：

1. **Leader = 操作者意图**：人 backdrive 的是 leader；follower 只是 PID 跟踪 leader 目标，有滞后与 tracking error。
2. **力/接触隐含在 leader–follower 误差里**：follower 为追上 leader 目标，电机输出力矩正比于二者关节差——示范里的「施力大小」已通过 leader 轨迹 + 低层 PID 间接编码。
3. **部署接口一致**：推理时 policy 输出 **target joint positions** → 同样交给 Dynamixel PID 跟踪——与 demo 里 leader 的角色相同，不是模仿 follower 的实际轨迹。

单条 transition 可写成：

$$
\underbrace{o_t = (\text{4 RGB},\; q_t^{\mathrm{follower}})}_{\text{观察}}
\;\;\longmapsto\;\;
\underbrace{a_t = q_t^{\mathrm{leader}}}_{\text{GT action}}.
$$

仿真任务 additionally 用 **scripted policy** 采 50 demos（Table I 中 scripted | human 两列）；真实任务全是 **人类 teleop**，GT 仍取 leader joints。

ALOHA 能遥操的任务类型包括：

- **精确**：穿 zip tie、从钱包抽信用卡、开 ziploc。
- **接触丰富**：插 288-pin RAM、翻书页、NIST board #2 链条组装。
- **动态**：乒乓球颠球、空中甩开口袋。

# ACT：Action Chunking with Transformers

![](assets/aloha_fig4_act_architecture.png)

**Fig.4｜ACT 架构。** 左：CVAE encoder 把 proprioception + action sequence 压成 style variable $z$；训练时用，推理时丢弃。右：decoder（policy）用 ResNet-18 编码 4 路图像，经 transformer encoder-decoder 预测 action chunk；推理时 $z=0$。

## 1. Action Chunking：缩短有效 horizon

Policy 建模：

$$
\pi_\theta(a_{t:t+k} \mid s_t)
\quad\text{而非}\quad
\pi_\theta(a_t \mid s_t).
$$

每 $k$ 步接收观察、生成 $k$ 个 future joint targets、顺序执行。这样：

- compounding error 的有效 horizon 缩短约 $k$ 倍；
- chunk 内的 pause、非 Markov 行为可被整段 action 序列吸收。

论文默认 **$k=100$**（Table III），在 50 Hz 下约 2 s 的 action horizon。

## 2. Temporal Ensemble：重叠 chunk 的平滑融合

<img src="assets/aloha_fig5_chunking_ensemble.png" width="500">

**Fig.5｜Action Chunking + Temporal Ensemble。** 每 $k$ 步观察一次并预测 $k$ 步动作，有效 horizon 缩短 $k$ 倍；同时 **每步都 query policy**，对同一时刻来自不同 chunk 的预测做指数加权平均，避免 motion jerk。

每步都调用 policy，会把 $\hat a_{t:t+k}$ 写入 FIFO buffer。时刻 $t$ 可能对多个 chunk 都有预测。融合公式：

$$
a_t = \frac{\sum_i w_i A_t[i]}{\sum_i w_i},
\qquad
w_i = \exp(-m \cdot i),
$$

$i=0$ 为最旧预测。$m$ 越小，新观察融入越快。与相邻 timestep 平滑不同，这里平均的是 **同一时刻的不同预测**，不引入额外训练成本。越新的预测通常越可信、权重越大。

ACT 的运动平滑主要来自三层：

1. Action Chunking
一次生成一段连续动作，动作之间具有时间结构，不是每一步独立预测。

2. Temporal Ensembling
对同一实际时刻的多个预测做加权平均，减少预测抖动。

3. 底层 PID 控制器
ACT 输出的是目标关节位置，Dynamixel 电机内部的高频 PID 控制器负责追踪这些目标位置


## 3. CVAE：建模人类示范的多模态性

同一观察下，人类可走不同轨迹。ACT 把 policy 训成 **Conditional VAE**；**CVAE encoder 只在训练时用，推理时整路丢弃**（Fig.4 左）。

### 训练时：Encoder + Decoder 两路

**CVAE Encoder**（BERT-like transformer encoder，附录 Fig.11）

- **目的**：**仅训练用**。读当前 batch 的 GT 未来动作，推断这条 human demo 的 **style $z$**（走哪条轨迹模式），喂给 decoder；推理时没有 GT，整路丢弃。
- **结构**：
  - 输入：**[CLS] + 当前关节 + GT action chunk** $a_{t:t+k}$，序列长 $k+2$。
  - **不含图像**：为加速，只 conditioning 于 **本体感受** $\tilde o_t$（去掉 4 路 RGB）。
  - 输出：[CLS] 预测 $z$ 的 mean / variance（对角高斯，$z \in \mathbb{R}^{32}$），reparameterization 采样 $z$。

> 现代 **diffusion/flow policy** 的一个重要优势，就是它更直接地处理了 $p(A\mid o)$ 的多模态性 aloha2就是这么做的

**CVAE Decoder（即 deploy 的 policy）**

- **目的**：**真正执行的控制网络**。
- **结构**：
  - 输入：**4 路 RGB + 当前关节 + $z$**（训练时来自 encoder 采样，推理时 $z=\mathbf{0}$）。
  - ResNet-18 编码图像 → transformer encoder（4 层 self-attention）融合多视角与 $z$ → transformer decoder（7 层 cross-attention，query 为固定 position embedding）→ MLP 输出 $\hat a_{t:t+k}$。

**Loss**（Algorithm 1；实现用 **L1** 重建优于 L2）：

$$
L = L_{\mathrm{reconst}} + \beta \cdot D_{\mathrm{KL}}(q_\phi \| \mathcal N(0,I)), \qquad \beta=10.
$$

- **$L_{\mathrm{reconst}}$（重建 loss）**：$\hat a_{t:t+k}$ 与 leader GT chunk 的 L1 距离。
- **$D_{\mathrm{KL}}$**：把 $q_\phi(z \mid \cdot)$ 拉向 $\mathcal N(0,I)$，$\beta=10$ 限制 $z$ 信息量。

### 推理时：只剩 Decoder，$z=0$

- **Encoder 不参与**；设 **$z=\mathbf{0}$**，decoder 输出 deterministic chunk。
- CVAE 为何需要、去掉会怎样——见消融 **Q3**。

### 本文 ACT 的局限与 ALOHA 2 的演进

本文 ACT 用 **32 维 $z$ + CVAE** 在训练期分流 human 多模态，**推理固定 $z=0$**——不能从 $p(a \mid o)$ 在线采样，多模态表达相对间接；以今天标准看，**ResNet-18 + transformer + CVAE 的 policy 头偏「土」**。

现代 **diffusion / flow policy** 的重要优势，是 **更直接地处理 $p(a \mid o)$ 的多模态性**：对整段 action chunk 加噪再去噪（或 flow match），推理仍可按噪声得到不同合理轨迹。

**[ALOHA 2](https://arxiv.org/abs/2405.02292) 体系就是这么做的**：保留 joint teleop + action chunking 底座，**policy 头改用 Diffusion Policy / flow matching**（如 [ALOHA Unleashed](https://arxiv.org/abs/2410.13126)），不再走 ACT 的 CVAE + $z=0$ 路线。

## 4. 网络与张量流

| 对象 | 形状 / 含义 |
| --- | --- |
| 输入图像 | 4 × $480 \times 640 \times 3$ |
| ResNet-18 特征 | 每张图 $15 \times 20 \times 512$ → flatten 为 $300 \times 512$ |
| 4 图合计 | $1200 \times 512$ visual tokens |
| proprio + $z$ | 各 linear 投影到 512，拼成 $1202 \times 512$ encoder 输入 |
| decoder query | 固定 position embedding，$k \times 512$ |
| decoder 输出 | $k \times 512 \rightarrow \text{MLP} \rightarrow k \times 14$ |
| action | **绝对 joint positions**，不是 delta；重建用 **L1** |

模型约 **80M** 参数；单卡 RTX 2080 Ti 训练约 5 h，单次 forward 约 0.01 s。

### 训练 vs 推理：结构与前向差异

| 维度 | 训练 | 推理 |
| --- | --- | --- |
| **CVAE encoder** | 启用：joints + GT $a_{t:t+k}$ → 采样 $z$ | **丢弃** |
| **视觉输入** | 仅 decoder 使用 4 路 RGB | decoder 使用 4 路 RGB |
| **$z$** | $q_\phi(z \mid a_{t:t+k}, \tilde o_t)$ 采样 | **固定 $\mathbf{0}$** |
| **Policy 网络** | decoder $\pi_\theta(\hat a_{t:t+k} \mid o_t, z)$ | 同一 decoder |
| **监督信号** | GT action chunk + L1 重建 + KL | 无 GT；输出送 temporal ensemble |
| **Query 频率** | 随机采样 $t$，每 step 一次 forward | **每 control step 都 query**（Algorithm 2） |
| **Temporal ensemble** | 不启用 | FIFO buffer + 指数加权融合同一 $t$ 的 overlapping 预测 |
| **执行** | — | ensemble 后的 $a_t$ → Dynamixel PID @ 50 Hz |

```text
训练：  (õ_t, a_{t:t+k}) ──encoder──► z ──► decoder(o_t, z) ──► L1 + KL
推理：  o_t ──► decoder(o_t, z=0) ──► â_{t:t+k} ──► ensemble ──► a_t ──► PID
```

附录 **Fig.11** 把两阶段画在同一张图里：Training 含 Step 1–3（sample → infer $z$ → predict）；Testing 只有 incoming observations → predict，无 dataset action 回传。

# 实验：8 个精细双臂任务

![](assets/aloha_fig6_real_tasks.png)

**Fig.6｜6 个真实任务。** 包括 Slide Ziploc、Slot Battery、Open Cup、Thread Velcro、Prep Tape、Put On Shoe。每个任务有随机初始化（15 cm 白线）和多阶段 subtask；例如 Open Cup 需 Tip Over → Grasp → Pry Lid，Thread Velcro 需在 3 mm 级 loop 中 mid-air 插入。

![](assets/aloha_fig7_sim_tasks_table1.png)

**Fig.7 + Table I–II｜仿真任务与主结果。** 上：Cube Transfer、Bimanual Insertion。下：ACT 在 2 sim + 2 real 任务上大幅超过 BC-ConvMLP、BeT、RT-1、VINN；Table II 显示在 Open Cup / Thread Velcro / Prep Tape / Put On Shoe 上 BeT 最终成功率为 0，ACT 仍可达 84% / 20% / 64% / 92%。

## 如何读这些指标

- **Success rate (%) ↑**：完整任务成功比例；sim 任务报 [scripted data | human data]，各 3 seed × 50 eval；real 任务 1 seed × 25 eval。
- **Subtask 列**：诊断 compounding error 在哪一阶段爆发；prior methods 常在后期 subtask 归零。
- **Thread Velcro 20%**：最难 perception 任务之一——黑色 tie 在黑色桌面上对比度低，占像素少，mid-air 误差会级联。

## 数据采集

- 每 task **50 demos**（Thread Velcro 100），episode 8–14 s，约 400–700 steps @ 50 Hz。
- **GT action = leader joints，observation = follower joints + 4 RGB**（见上文「示范与 GT」）。
- 总采集量约 **10–20 min demo / task**；含复位和失误约 30–60 min wall-clock。
- 仿真 **Cube Transfer / Bimanual Insertion** 各采两类 demo 各 50 条：**scripted policy**（程序自动跑）或 **human teleop**（leader 控仿真机器人）；见消融 **Q3**。

## 结果 1：ACT 全面超过 prior IL methods

**Table I（节选）｜2 sim + 2 real，success rate %**

| 方法 | Cube Transfer | Bimanual Insertion | Slide Ziploc | Slot Battery |
| --- | ---: | ---: | ---: | ---: |
| BC-ConvMLP | 34 \| 3 | 17 \| 1 | 1 | 5 |
| BeT | 60 \| 16 | 51 \| 13 | 27 | 21 |
| RT-1 | 44 \| 4 | 33 \| 2 | 2 | 2 |
| VINN | 13 \| 17 | 9 \| 11 | 3 | 6 |
| **ACT** | **97 \| 82** | **90 \| 60** | **86** | **93** |

ACT 在 sim human data 上比最强 baseline 高 **20%–59%**；real 任务 Slide Ziploc / Slot Battery 达 **86% / 93%**，而其他方法过不了第一阶段。prior methods 的典型失败是 episode 末段停滞或 pause——正是 chunking 针对的 non-Markov 行为。

## 结果 2：剩余真实任务

**Table II｜success rate %（subtask → final）**

| 任务 | ACT 最终 | BeT 最终 | 说明 |
| --- | ---: | ---: | --- |
| Open Cup | 84 | 0 | Tip 100% / Grasp 96% / Open Lid 84% |
| Thread Velcro | 20 | 0 | 92→40→20，perception + mid-air 精度瓶颈 |
| Prep Tape | 64 | 0 | 多阶段 handover + hang |
| Put On Shoe | 92 | 0 | 紧配合 insert + velcro secure |

# 消融

![](assets/aloha_fig8_ablations.png)

**Fig.8｜消融与用户研究。** (a) chunk size $k$ 对 ACT / BC / VINN 的影响；(b) temporal ensemble；(c) CVAE；(d) 50 Hz vs 5 Hz 遥操耗时。

#### Q1：Action chunking 是否关键？

Fig.8(a)：平均成功率从 $k=1$ 的 **1%** 升到 $k=100$ 的 **44%**，$k=200,400$ 略降——过长 chunk 失去闭环反应。给 BC-ConvMLP 和 VINN 加 chunking 也显著提升，说明 chunking 是 **general IL technique**，不只 ACT 独有；但 ACT 仍领先一截。

#### Q2：Temporal ensemble 是否值得？

Fig.8(b)：ACT **+3.3%**，BC-ConvMLP **+4%**；VINN **-20%**（检索 GT action，不需要平滑建模误差）。

#### Q3：CVAE 对人类数据是否必要？

**Fig.8(c) 比的是什么？**

只在 **MuJoCo 仿真** 的两个任务上测：**Cube Transfer**（右臂抓红块交给左臂）、**Bimanual Insertion**（双臂 mid-air 插 peg）。每个任务各采 **50 条成功 demo**，用 ACT 训练，再 rollout 测 **任务 success rate**；Fig.8(c) 右柱是 **human demo 训练、3 seed 平均** 后的总成功率。

**两种训练数据来源**（仅仿真两任务；Table I 写作 `scripted | human`）：

| 训练数据 | 来源 | 特点 |
| --- | --- | --- |
| **Scripted demo** | 仿真里 **scripted policy** 自动跑轨迹，录 50 条成功 episode | 程序生成，轨迹 **近似确定**：同一 $o_t$ 基本对应同一条 $a_t$ |
| **Human demo** | 同仿真环境，操作者用 ALOHA **leader 遥操** 屏幕中的机器人，录 50 条 | **人类采集**，同一 $o_t$ 可有多条合法 $a_t$（pause、路径、交接点等差异） |

6 个 **真实任务** 的训练数据 **只有 human demo**（ALOHA 遥操），没有 scripted 列。

**35.3% 和 2% 分别是什么？**

| 数字 | 条件 |
| --- | --- |
| **35.3%** | 用 **human demo** 训练 ACT，**保留 CVAE**（encoder 抽 $z$）→ 两仿真任务平均 success |
| **2%** | 同样 **human demo**，**去掉 CVAE**（$z$ 恒 0，普通 BC）→ 平均 success 几乎学不会 |
| **scripted 几乎无差** | 用 **scripted demo** 训练时，有无 CVAE 柱高差不多（约 −1%）——数据本身几乎 **单峰**，BC 够用 |

**为啥 human 训练 35%→2%，scripted 训练几乎不变？**

Human demo 作训练集时，同一 $o_t$ 常有多条合法 future chunk；去掉 CVAE 后 BC 会把它们 **平均成折中动作**，success 掉到 2%。Scripted demo 作训练集时，$o_t \rightarrow a_t$ 近似一一对应，去掉 CVAE 影响很小（约 −1%）。

> encoder/$z$ 只在 **训练** 时用；推理 $z=0$。human demo 训练不能省 CVAE（35.3%→2%）。**后继 ALOHA 2 改用 diffusion/flow 直接建模 $p(a \mid o)$**——见 §3「本文 ACT 的局限与 ALOHA 2 的演进」。

#### Q4：50 Hz 遥操是否必要？

Fig.8(d)：穿 zip tie 从 33 s（5 Hz）降到 20 s（50 Hz）；分 cups 16 s → 10 s；总体 **62% slowdown**。Repeated measures $p<0.001$。

# 优点、不足与隐含假设

## 优点

- **硬件可复现**：<$20k、开源 BOM 与教程，降低 fine manipulation 研究门槛。
- **软件有效**：ACT 在 8 个任务上系统性击败 BeT / RT-1 / VINN 等 strong baselines。
- **工程闭环完整**：从 teleop → demo → train → 50 Hz deploy 全链路可用。
- **影响深远**：joint teleop + action chunking 底座被 EgoMimic、Mobile ALOHA、ALOHA 2 等继承；**policy 头**在 ALOHA 2 体系已换为 diffusion/flow。

## 不足（论文 Appendix F）

**硬件**：

- 无法做双手多指协作（如 child-proof pill bottle）。
- 低成本电机 torque 不足：重物、拧紧瓶盖、硬 marker cap。
- 需要指甲的操作难做（如揭胶带、开易拉罐）。

**策略头（相对今天）**：

- 本文 ACT+CVAE 在 2023 年有效，但推理 $z=0$、不能对 $p(a \mid o)$ 采样——详见 §3「本文 ACT 的局限与 ALOHA 2 的演进」。
- unwrap candy、button shirt 等仍暴露 perception / DoF 上限（Appendix F）。

## 隐含假设

- Leader joint = 理想 action label；follower tracking error 足够小。
- 4 路 web camera + joint proprio 对任务足够；不依赖 depth / force torque。
- 每 task 单独 from-scratch 训练 80M 模型；无 cross-task 或 language 条件。
- Sim-to-real 不是重点；真实 success 依赖 ALOHA 自身 demo 分布。

# 对 VLA 与工程实践的启发

1. **Fine manipulation 先解决 data + horizon，再堆模型**：ALOHA 证明 teleop 频率和 action chunking 与 backbone 选择同样重要。
2. **Joint-space demo 是可靠 low-level 监督**：后续系统（EgoMimic、UMI 的 robot 部署端）仍常回到 joint / EEF tracking。
3. **CVAE 是本文对 human 多模态的权宜之计**：Fig.8(c) 证明 human demo 离不开它；ALOHA 2 则用 diffusion/flow **更直接**建模 $p(a \mid o)$。
4. **Temporal ensemble 是 cheap inference trick**：对 parametric policy 几乎总是正收益。
5. **Teleop + chunking 可长期保留，policy 头可换**：EgoMimic 等仍用 ACT 结构扩展 data；ALOHA 2 已用 Diffusion Policy 替代 CVAE 头。

# 总结

ALOHA + ACT 的执行链是：

$$
\text{50 Hz joint teleop demos}
\rightarrow
\text{4 RGB + proprio}
\rightarrow
\text{CVAE transformer predicts } \hat a_{t:t+k}
\rightarrow
\text{temporal ensemble}
\rightarrow
\text{Dynamixel PID tracking}.
$$

它用 **<$20k 开源硬件** 和 **action chunking + CVAE** 让 cheap robots 在真实世界学会毫米级双臂操作。Table I–II 和 Fig.8 证明 chunking、ensemble、CVAE 在 **本文架构内** 各有量化贡献；**policy 头**后继由 ALOHA 2 的 diffusion/flow 承接。作为 VLA 栈底座，本文价值在 **teleop + chunking 接口**，而非 CVAE 本身不可替换。

## 索引信息

> 类别：论文笔记 / 机器人与 VLA / 模仿学习 / 双臂遥操 / ACT  
> 索引标签：#ALOHA #ACT #ImitationLearning #BimanualManipulation #Teleoperation #ActionChunking #CVAE #VLA
