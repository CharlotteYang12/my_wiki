> EgoMimic 把 Aria 第一视角手部轨迹与遥操数据对齐后 **共训同一 ACT**——人类提供 pose 级 action 监督，遥操提供关节与夹爪监督，而非分层规划。相较只用遥操的 ACT，真实双臂任务表现显著提升，人类数据中的场景与物体变化可迁移至机器人。

# Embodied EgoMimic：把第一视角人类操作数据直接变成机器人模仿学习监督

论文：**EgoMimic: Scaling Imitation Learning via Egocentric Video**  
作者：Simar Kareer, Dhruv Patel, Ryan Punamiya, Pranay Mathur, Shuo Cheng, Chen Wang, Judy Hoffman, Danfei Xu  
机构：Georgia Institute of Technology、Stanford University  
首次公开：arXiv:2410.24221，2024-10-31  
资源：[arXiv](https://arxiv.org/abs/2410.24221) · [Project](https://egomimic.github.io/) · [Code](https://github.com/GaTech-RL2/EgoVerse)  
公开接收信息：未找到公开接收信息。  
本地 PDF：`raw/EgoMimic Scaling Imitation Learning via Egocentric Video-with-annotations.pdf`

# 背景：模仿学习的数据瓶颈在哪里？

机器人模仿学习通常从遥操作轨迹学习：

$$
\text{observation}_t
\longmapsto
\text{robot action}_{t:t+h}.
$$

每条轨迹需要机器人、传感器、操作者和安全空间同时可用。数据量受硬件数量、人工成本和复位时间限制。RT-1 一类工作需要 17 个月、13 台机器人才能凑够规模。

另一条路线是用人类视频扩数据。常见做法是：

1. 用互联网视频预训练视觉表征；
2. 预测 point track、affordance 或中间像素 状态；
3. 用 hand trajectory 作为高层 planner，再单独训练 robot low-level policy。

这些路线往往把 human data 和 robot data 拆成两个模块。human 侧提供意图或轨迹，robot 侧才真正输出可执行动作；low-level policy 无法直接吃到大规模 human demonstration 的 action supervision。

EgoMimic 的建模对象是 **跨 embodiment 的 action chunk**。它假设：如果能把人类 hand pose 和机器人 end-effector pose 对齐到同一观察坐标系、同一数值分布、同一视觉线索，那么 human data 就可以和 robot teleoperation data 一样，直接进入 end-to-end imitation learning。

![](assets/egomimic_fig1_overview.png)

**Fig.1｜EgoMimic 的数据来源。** 左侧是佩戴 Aria glasses 的人类操作：第一视角图像和 3D 手部轨迹组成 human embodiment data。右侧是双臂机器人的第一视角、腕部相机和机器人动作。中间的统一训练集让同一策略同时学习两类示范。重点看中间的对齐箭头：论文不是把 human video 当预训练，而是把两类数据放进同一个 policy 训练循环。

# 核心问题：如何把 human embodiment data 变成 robot policy 能用的监督？

| 对象 | 人类数据 $D_H$ | 机器人数据 $D_R$ | EgoMimic 的处理 |
| --- | --- | --- | --- |
| 观察 | Aria 第一视角 RGB | Aria 主视角 + 两枚 wrist RGB | 机器人主相机也用 Aria，缩小 FOV / 曝光差异 |
| proprioception | 左右手 3D pose $H p_t \in SE(3)\times SE(3)$ | 末端 pose $R p_t$ + joint $R q_t$ | 共享 transformer，输入头分别映射 |
| action chunk | 未来 hand pose $H a^p_{t:t+h}$ | 未来 EEF pose $R a^p_{t:t+h}$ + joint $R a^q_{t:t+h}$ | pose head 共训；joint head 只训 robot |
| 坐标系 | 相机随头部移动，每帧 $F_i$ 不同 | 相机或基座通常固定 | 全部重投影到当前观察相机 $F_t$ |
| 视觉外观 | 人手、衣物可见 | 机械臂、夹爪可见 | SAM2 mask + red line |
| 时间尺度 | 动作更快 | 动作更慢 | 人类 1 s chunk，机器人 4 s chunk，都采样 100 步 |

> 问题本质：human data 规模大，但和 robot 在坐标、数值、视觉、执行接口上都不一致。  
> 技术难点：不能只做高层 planner，还要让 shared representation 真正从 human action 中获益。  
> 解法方向：full-stack 对齐 human / robot 数据，再用 unified ACT 共训。

# 方法总览：从采集到 joint control 的完整链路

1. **人类采集**：佩戴 Aria glasses，MPS 输出 SLAM pose 和 3D hand tracking，无需机器人。
2. **机器人采集**：两台 ViperX follower + WidowX leader 遥操，主视角同样用 Aria glasses。
3. **动作对齐**：把 future hand / EEF trajectory 重投影到当前相机坐标系；human / robot 各自 Z-score normalization。
4. **视觉对齐**：SAM2 抹掉 hand / arm，再画 red line 表示末端方向。
5. **联合训练**：shared ResNet-18 + ACT transformer；human batch 监督 pose head，robot batch 同时监督 pose 和 joint head。
6. **部署执行**：1 Hz 推理、25 Hz 控制；预测 4 s joint chunk，执行前 1 s 后重规划。

![](assets/egomimic_fig2_hardware.png)

**Fig.2｜硬件与相机对齐。** 人类侧用 Aria 采集 egocentric RGB、SLAM 和 hand tracking。机器人侧是两台 ViperX follower、RealSense D405 wrist cameras、WidowX leader 遥操；主传感器仍是 Aria glasses，安装在接近人眼的位置。重点看“相同主相机硬件”这一设计：它把 observation gap 从软件对齐前移到采集阶段。

# 核心方法

## 1. 数据采集：人类和机器人各自提供什么

### 人类轨迹 $D_H$

每个时间步包含：

- RGB 图像 $I_t$：Aria 前向 wide-FOV camera。
- 手部 proprioception $H p_t$：左右手 3D pose。
- pose action chunk $H a^p_{t:t+h}$：从当前时刻开始的未来手部轨迹。
- device pose：Aria SLAM 输出，用于跨帧坐标变换。

MPS 把原始传感器流处理成时间戳对齐的 SLAM pose 和 hand tracking，再写成 robomimic 可训练的 HDF5。

### 机器人轨迹 $D_R$

每个时间步包含：

- 图像：Aria 主视角 + 两个 wrist views。
- proprioception：末端 pose $R p_t$ 与 2 个 7-DoF 关节位置 $R q_t$（含夹爪）。
- pose action chunk $R a^p_{t:t+h}$ 与 joint action chunk $R a^q_{t:t+h}$。

硬件是两台 6-DoF ViperX 300 follower arms，配套 WidowX leader arms 采集遥操作示范——即 [ALOHA](./embodied-aloha.md) 同款 **leader–follower** 栈：人 backdrive 小臂，大臂镜像关节角。控制使用 **joint-space action**（直接预测各关节目标角，不经 IK）：ViperX 在 Cartesian IK 下容易遇到 singularity 或不连续解，joint action 可以直接交给 Dynamixel PID 控制器。

### 时间尺度对齐

人类动作通常比机器人快。论文把人类轨迹按 4 倍慢放处理（做法沿用 MimicPlay）：

- 机器人 action chunk 覆盖 4 s；
- 人类 action chunk 覆盖 1 s；
- 两类 chunk 都输出 100 个均匀采样的未来动作；
- 原始录制频率分别为人类 30 Hz、机器人 50 Hz。

这样两个数据源共享 action token 数和 decoder 结构，transformer 看到的是同长度的 future action 序列。

### 人类与机器人数据比例（Table II）

论文在三项任务上分别采集 human / robot 示范，**条数比例与 wall-clock 比例并不相同**：

| 任务 | 人类 # | 人类 min | #/min | 机器人 # | 机器人 min | #/min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Object-in-Bowl | 1,400 | 60 | 23 | 270 | 120 | 2 |
| Groceries | 160 | 80 | 2 | 300 | 300 | 1 |
| Laundry | 590 | 100 | 6 | 430 | 300 | 1 |
| **三项合计** | **2,150** | **240** | **~9** | **1,000** | **720** | **~1.4** |

- **按 demo 条数**：人类约占 **68%**，机器人约占 **32%**（2,150 : 1,000）。人类侧密度通常高一个数量级（Object-in-Bowl 可达 23 条/min vs robot 2 条/min）。
- **按采集 wall-clock**：人类仅占 **25%** 时间（240 min），机器人占 **75%**（720 min）。Groceries 等复位慢的任务，人类侧 #/min 也会掉到与 robot 同级。
- **训练时的 batch 比例 ≠ 数据集条数比例**：附录写明每 iteration **各采 1 个 human batch + 1 个 robot batch**，global batch 128，优化 $L = L_{\mathrm{robot}} + L_{\mathrm{hand}}$。也就是说，**每个训练步对两域的 exposure 是 50:50**；人类 demo 虽在磁盘上占约 2/3，shared trunk 仍与 robot 等权更新。
- **Fig.8 的有效小时配比**（Object-in-Bowl 额外采集）：1 h 人类 ≈ 1,400 条 vs 1 h 机器人 ≈ 135 条（约 **10:1** demo 密度）。最优组合是 **2 h robot + 1 h human → 128 Pts**，超过 **3 h robot-only ACT → 74 Pts**——在已有足够 robot 底座后，加 1 h 人类比再加 1 h 遥操更划算。

> 读比例时要分清三个量：**存储/demo 条数**（人类多）、**采集时间**（机器人多）、**训练步 exposure**（batch 50:50）。robot data 仍决定 joint action 和夹爪监督从哪里来；human data 的价值主要在 demo 密度与 scene/object 覆盖。

## 2. 动作对齐：把 future trajectory 变成当前相机坐标下的监督

人类第 $i$ 帧手的位置 $p_i^{F_i}$ 以该帧相机坐标系 $F_i$ 表示。由于人会转头，$F_i$ 随时间变化。EgoMimic 使用当前观察时刻 $t$ 的相机坐标系 $F_t$ 重投影未来手部位置：

$$
H a_i^p
=
\left[
\left(T_{F_t}^{W}\right)^{-1}
T_{F_i}^{W}
p_i^{F_i}
\right]_{i=t}^{t+h}.
$$

$T_{F_i}^{W}$ 是第 $i$ 帧相机到世界坐标的 SLAM 变换。输出含义是：“未来第 $i$ 步的手，相对于当前相机 $F_t$ 在哪里”。机器人末端轨迹通过 hand-eye calibration 变到同一形式。

这一步把人和机器人示范都变成“从当前第一视角出发，未来末端怎么移动”。policy 预测时只依赖当前观察，不需要预测未来头部朝向。

接着对两个数据源分别做 Z-score normalization：

$$
\operatorname{norm}(x)
=
\frac{x-\mu_x}{\sigma_x}.
$$

人手与机器人末端的 $y$ 坐标分布、速度和测量噪声差异很大。分域 normalization 让 shared transformer 接收对齐后的运动模式，而不是绝对尺度差异。

![](assets/egomimic_fig3_alignment.png)

**Fig.3｜动作与外观对齐。** 左：hand 和 robot 的原始 $y$ 坐标分布不同；单独 normalization 后在归一化空间重叠。右：SAM2 把 hand / arm 遮成黑色，再画 red line 表示末端方向。左图支持 action normalization 消融（Table IV 去掉后 -49 Pts）；右图支持 visual masking 消融（mask + red line 合计 -33 Pts）。

## 3. 视觉对齐：让 encoder 看到相同的操作线索

SAM2 使用 hand pose 或 robot forward kinematics 投影得到的 image-space keypoints 作为 prompt，分割图中的人手或机器人臂。处理后图像包含：

1. 黑色 mask：去掉 hand / arm 的外观、材质和形状差异。
2. 红色 line：连接 hand 轮廓方向，或从 gripper 指向 elbow；保留末端位置和运动方向。

训练和部署都执行这一步。部署时 SAM2 在桌面端实时运行，机器人观测也经过同样的 mask 和 red-line overlay。

## 4. 统一 ACT 策略：共享 trunk，保留 robot 执行头

![](assets/egomimic_fig4_policy.png)

**Fig.4｜联合策略**

算法初始化了三个网络：
1. $f_{\mathrm{enc}}$：共享 Transformer 编码器；
2. $f_p$：姿态动作解码器，预测未来的手部或机器人末端姿态；
3. $f_q$：关节动作解码器，预测机器人的关节和夹爪动作。



训练时分两路 batch（每步 human : robot = **1 : 1**，见上文 Table II 比例说明）：

$$
\hat H a^p_{t:t+h}
=
f^p\bigl(f_{\mathrm{enc}}(I_t,H p_t)\bigr),
\qquad
L_H^p
=
\operatorname{MSE}\left(
\hat H a^p_{t:t+h},
H a^p_{t:t+h}
\right).
$$

$$
\hat R a^p_{t:t+h},
\hat R a^q_{t:t+h}
=
f^p,f^q\bigl(f_{\mathrm{enc}}(I_t,R p_t,R q_t)\bigr).
$$

Algorithm 1 写成 $L = L_H^p + L_R^p + L_R^q$。附录 ACT 实现使用 $L1$ action reconstruction 和 CVAE 的 $KL$ regularizer：

$$
L_{\mathrm{robot}}
=
L1\left(\hat R a^p,R a^p\right)
+
L1\left(\hat R a^q,R a^q\right)
+
KL,
\qquad
L_{\mathrm{hand}}
=
L1\left(\hat H a^p,H a^p\right)
+
KL.
$$

human data 只记录 hand pose，没有 grasp width；夹爪开合监督完全来自 robot joint loss $L1(\hat R a^q, R a^q)$。pose head 和 joint head 之间只隔一层 linear decoder，因此 robot batch 会迫使 shared trunk 学到 cross-embodiment 的 pose 表征。

### 方法设计小结

| 设计选择 | 解决的问题 | 技术机制 | 实验证据 | 潜在局限 |
| --- | --- | --- | --- | --- |
| 当前相机坐标 action chunk | 移动头部导致 $F_i$ 不一致 | SLAM 重投影到 $F_t$ | 共训有效 | 依赖 MPS / SLAM 质量 |
| 分域 Z-score normalization | hand / robot 数值分布不同 | 各自 $\mu,\sigma$ 标准化 | 去掉后 -49 Pts | 换 robot 需重估统计量 |
| SAM2 mask + red line | 人手 / 机械臂外观差异 | 去外观、留几何方向 | 去掉后 -33 Pts | 部署需实时 SAM2 |
| pose + joint 双头 | ViperX 不适合 Cartesian 控制 | pose 共训、joint 仅 robot | Table III 全面领先 ACT | 更强 robot 可能只需 EEF 控制 |
| unified co-training | hierarchical 方法吃不到 human action | 单 ACT 共训 | 优于 MimicPlay | 仍需 robot data 提供 joint 监督 |

# 与遥操、UMI 的对比：三种数据路线各自解决什么

EgoMimic 论文在 Related Work 里把现有数据采集分成三类：**传统遥操**、**手持夹爪式野外示教（UMI）**、**可穿戴第一视角采集（本文）**。理解这三条路线的差异，有助于判断什么时候该共训 human + robot，什么时候该走 UMI 式“纯人类示范直接部署”。

## 1. 传统机器人遥操

EgoMimic 的 robot 分支来自 **WidowX leader → ViperX follower** 的 ALOHA 风格双臂遥操（见 [embodied-aloha](./embodied-aloha.md)）。在本文里它的角色很窄：**joint / gripper 监督的唯一来源**，human data 不替代这条链路。

## 2. UMI

[UMI (RSS 2024)](https://arxiv.org/abs/2402.10329) 走 **单数据源**：把 handheld gripper + GoPro 的示范 interface 设计得尽量贴近 deploy policy，直接训 Diffusion Policy。论文里的代表性任务是 dynamic tossing、bimanual folding、dish washing 等需要野外多样性和精确夹爪时序的场景。

## 3. EgoMimic

EgoMimic 选 **Project Aria glasses** 而不是 handheld gripper，trade-off 是更易 passive scale、可接入 Project Aria 生态；代价是 human/robot 观察与动作仍异质，必须共训并做 SLAM 重投影、normalization、SAM2 等对齐（细节见上文方法节）。Related Work 认为 UMI 信息更丰富，但 **ergonomic 差、难长期被动采集**。

## 4. 三者对照表

| 维度 | 传统遥操（ALOHA / WidowX） | UMI（handheld gripper） | EgoMimic（Aria + co-training） |
| --- | --- | --- | --- |
| 采集是否需要 robot | 需要 | 不需要 | human 不需要；robot 仍需要 |
| 示教接口 | leader-follower 双臂 | 手持平行夹爪 + GoPro | 佩戴 Aria glasses |
| 主要观察 | 固定 / 腕部 / 实验台相机 | 腕部 fisheye + side mirrors | 头部第一视角 Aria；robot 也用 Aria |
| 动作表示 | robot joint / EEF | relative EE trajectory + gripper width | camera-frame pose chunk；robot 另加 joint chunk |
| 时间对齐 | 单一 embodiment，无需跨域对齐 | inference-time latency matching | human 1 s vs robot 4 s chunk，都取 100 步 |
| 策略结构 | 单一 BC / ACT / Diffusion | Diffusion Policy | unified ACT，human+robot 共训 |
| 数据效率 | 低（~1–2 demos/min） | 高，零 setup 野外采集 | human ~6–23 demos/min；robot 仍低 |
| 直接可部署性 | 高 | 高（同一 policy interface 跨 robot） | 中（joint action 仍依赖 robot data） |
| 泛化来源 | robot demo 覆盖范围 | 野外环境 / 物体 / 任务多样性 | human 场景多样性 + robot 可执行性 |
| 主要工程依赖 | 机器人硬件、复位流程 | SLAM、latency 标定、gripper 复刻 | MPS、SLAM、SAM2、hand-eye 标定、robot teleop |
| 论文中的定位 | EgoMimic 的 robot 监督来源 | 信息丰富但 ergonomic / passive scale 受限 | 可穿戴、可被动扩展的第一视角 human embodiment data |

## 5. 怎么选：不是“谁替代谁”，而是监督从哪里来

从 VLA 视角看：

- **UMI** 解决的是“如何把 human demo 的 action interface 设计得足够接近 robot deployment”；
- **EgoMimic** 解决的是“当 human 和 robot 观察 / 动作分布仍然不同，怎样通过 co-training 让 shared representation 从 human data 里榨出泛化”；
- **传统遥操** 仍然是当前 most reliable 的 contact / gripper / joint 监督来源，也是 EgoMimic 没有摆脱的底座。

### VLA 数据栈层级

把各类 manipulation 数据按 **规模从大到小**、**可执行监督从弱到强** 排成一条链：

$$
\text{海量普通视频}
\;\gt\;
\text{大量带手部/动作追踪的人类数据}
\;\gt\;
\text{中等规模 UMI/手持设备数据}
\;\gt\;
\text{少量高质量遥操作数据}
\;\gt\;
\text{部署后的在线回流数据}
$$

| 层级 | 典型来源 | 规模 | 监督强度 | 在本文脉络中的位置 |
| --- | --- | --- | --- | --- |
| 海量普通视频 | 互联网 / 第三视角视频 | 最大 | 弱：多为视觉预训练、affordance、高层意图 | 背景里 MimicPlay planner 路线；不能直接替代 robot joint 监督 |
| 带 hand tracking 的人类数据 | Aria / MPS、Project Aria 生态 | 大 | 中：3D hand pose + SLAM，可转 action chunk | **EgoMimic 人类分支**；Fig.7–8 的 scene/object 泛化主要来自这里 |
| UMI / 手持设备数据 | GoPro + handheld gripper | 中 | 中–强：relative EE + gripper width，接近 deploy interface | **UMI 单数据源路线**；dynamic / in-the-wild 任务更合适 |
| 高质量遥操作数据 | ALOHA / WidowX→ViperX joint teleop | 小 | 强：joint action、contact、夹爪 | **EgoMimic robot 分支**；Table II 密度低但 joint 监督不可替代 |
| 在线回流数据 | 部署 rollout、失败重试、人工纠错 | 最小 | 最强：任务相关、可闭环修正 | EgoMimic / π 系列后续 RL、RECAP 等方向；不在本文实验范围内 |

> 读这条链的方式：**越往上越适合扩 scene / visual / 动作模式覆盖；越往下越适合补 contact、joint、gripper 和 task-specific 纠正。** EgoMimic 的价值在于把中间两层（hand tracking 人类数据 + teleop robot 数据）拉进同一个 ACT 共训循环，而不是只用顶层视频或只用底层 teleop。

# 实验：人类数据提升任务表现、泛化和数据效率

训练与评估包含三项真实世界长程任务：

- **Continuous Object-in-Bowl**：连续抓取玩具、放入 bowl、再倒出，45 条 rollout。
- **Laundry**：双臂折叠随机位置与旋转的 T-shirt，40 条 rollout。
- **Groceries**：一只手拉开软袋把手，另一只手装入 3 包 chips，50 条 rollout。

指标含义：

- **Pts ↑**：分阶段任务得分，适合连续 Object-in-Bowl 和多步骤操作。
- **SR ↑**：完整任务 success rate。
- **Open Bag ↑**：Groceries 中成功抓住并拉开袋把手的比例。

Baseline 包括 
1. **ACT**（只用 robot data 的 SOTA IL） 
2. **MimicPlay**（human high-level planner + robot low-level ACT）。


### MimicPlay baseline 与 EgoMimic 的差异

**MimicPlay**（Long-horizon imitation learning by watching human play）把 human video 当作 **高层规划信号**，robot data 只训练 **低层 executor**。EgoMimic 论文附录按原 setup 复现：先用 human + robot 数据训练 ResNet-18 + GMM **high-level planner**，预测 3D hand trajectory；再把 planner 的 latent 作为 style variable $z$ 喂给 **只训 robot data 的 ACT low-level policy**。

EgoMimic 则让人类和机器人 batch **同时更新 shared vision encoder 与 ACT transformer**，human 侧直接监督 pose head，robot 侧额外监督 joint head。人类数据不再只提供“计划”，而是与 robot EEF pose 一起构成 **action-level co-training**。

| 方面 | MimicPlay | EgoMimic |
| --- | --- | --- |
| 人类数据作用 | 训练 high-level planner（GMM 3D trajectory） | 直接参与 shared policy 训练 |
| 机器人数据作用 | 只训练 low-level ACT controller | 同时提供 pose 与 joint 监督 |
| 架构 | 分层：planner → latent $z$ → controller | 统一 shared Transformer + 浅层 input/output head |
| 人类侧输出 | latent plan / 未来手部 3D 轨迹 | 归一化后的 hand pose action chunk |
| 低层是否直接吃 human 监督 | 否；human 信息经 planner latent 间接注入 | 是；human batch 直接更新 shared representation |
| 时间对齐 | 人类数据 4× slow-down（EgoMimic 沿用） | 人类 1 s chunk vs robot 4 s chunk，均采样 100 步 |
| Table III 典型差距 | Groceries Open Bag 40%，Laundry SR 50% | Open Bag 70%，Laundry SR 88% |
| Fig.7 新场景 Object-in-Bowl | 4 Pts（human 场景信息未传到 robot 低层） | 63 Pts |
| 主要优点 | 长时序规划、human video 数据效率高 | 人机 shared action 表示、scene/object 泛化 |
| 主要缺点 | planner–controller 瓶颈；低层吃不到 human action scale | 需 SLAM / hand tracking / SAM2；joint 仍依赖 robot teleop |

> MimicPlay 的瓶颈在于：**human data 的 scale 停在 planner**，low-level policy 仍只在 robot demo 分布上学习；遇到 Groceries 软袋接触、Laundry 双臂协作等需要 shared contact 表征的阶段，latent plan 不足以替代 action-level co-training。EgoMimic 在 Fig.7 新场景 63 Pts vs 4 Pts 的对比，正是这一结构差异的最直接证据。

## 结果 1：共同训练在人类与机器人数据上获得最高任务表现
![](assets/egomimic_table3_results.png)
**Table III｜三项真实机器人任务，所有指标越高越好。**

| 方法 | Bowl Pts | Laundry Pts | Laundry SR | Groceries Pts | Groceries SR | Open Bag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ACT | 39 | 82 | 55% | 82 | 22% | 54% |
| Mimicplay | 71 | 78 | 50% | 53 | 8% | 40% |
| EgoMimic（无 human） | 68 | 104 | 73% | 92 | 28% | 60% |
| EgoMimic | **128** | **114** | **88%** | **110** | **30%** | **70%** |

EgoMimic 相比 ACT 的 task score 相对提升 34%–228%。相比相同结构但没有 human data 的 EgoMimic，Bowl、Laundry、Groceries 的 Pts 分别增加 60、10、18。相对 MimicPlay，EgoMimic 在 Groceries Open Bag（70% vs 40%）和 Laundry SR（88% vs 50%）上差距尤其大，说明 **统一 co-training 比 hierarchical human planner 更能把 human contact 经验传给 robot policy**。


## 结果 2：人类示范覆盖的新对象和新场景会迁移到机器人

![](assets/egomimic_fig7_generalization.png)

**Fig.7｜泛化评估。** 左：Laundry 在 unseen cloth color 上测 SR。蓝柱为训练分布内颜色，橙柱为未见颜色。EgoMimic 在未见颜色上约 85% SR，ACT 为 25%。右：Object-in-Bowl 在新场景测 Pts。EgoMimic 在人类见过、机器人没见过的场景取得 63 Pts；MimicPlay 用相同 human 信息只有 4 Pts。

这张图支持 H2：**human data 带来的 scene / object 变化，可以通过 shared action representation 传到 robot policy**；也侧面说明 UMI 强调的 in-the-wild visual diversity 与 EgoMimic 的 co-training 是不同层面的泛化机制——EgoMimic 还需要 robot data 来落地执行。

## 结果 3：一小时人手数据比一小时机器人数据提供更多示范

![](assets/egomimic_fig8_scaling.png)

**Fig.8｜数据规模与 Object-in-Bowl 得分。** 横轴是总数据小时数，纵轴是 task Pts。橙线：只用 robot data 的 ACT；蓝线：含 human data 的 EgoMimic。2 h robot + 1 h human 的 EgoMimic 得 128 Pts，3 h robot 的 ACT 得 74 Pts。

曲线说明两件事：human 数据采集密度更高（同任务 1 h 人类约 10× demo 条数）；在已有 2 h robot data 时，加 1 h human 比再加 1 h robot 更划算——**有效 wall-clock 配比约 2:1（robot:human）**，但总 demo 条数仍人类占优。该结论在 Object-in-Bowl 上验证，数值不能直接外推到所有任务或所有 robot 形态。

# 消融：三个对齐设计各自贡献什么

![](assets/egomimic_table4_ablations.png)

**Table IV｜Object-in-Bowl 的共同训练 Pts，越高越好。**

| 变体 | Pts | 相对完整模型变化 |
| --- | ---: | ---: |
| EgoMimic | **128** | — |
| 移除 red line | 112 | -16（-13%） |
| 移除 red line 与 mask | 95 | -33（-26%） |
| 移除 action normalization | 79 | -49（-38%） |
| 移除 human data | 68 | -60（-47%） |

#### Q1：跨 embodiment 数值对齐是否必要？

去掉 action normalization 下降 49 Pts，说明 shared trunk 若直接吃原始 hand / robot 数值，会学成两套表示，human data 无法有效 scale performance。

#### Q2：视觉对齐是否必要？

mask 和 red line 合计带来 33 Pts。模型需要同时消除 appearance gap，并保留末端几何提示。

#### Q3：human data 本身贡献多少？

移除 human data 后下降 60 Pts，接近把 EgoMimic 打回“仅 robot co-training 架构、无 human 增益”的水平（68 Pts）。

# 训练成本、优点、不足与隐含假设

## 训练与部署配置

- 策略：ACT，ResNet-18，4 层 encoder、7 层 decoder、hidden dim 512、8 heads。
- 训练：AdamW，lr $5\times10^{-5}$，120,000 iterations，global batch 128，4×A40 约 24 h。
- rollout：RTX 4090 上 1 Hz 推理、25 Hz 执行；预测 4 s chunk，执行前 1 s。
- 数据处理：Aria raw stream 上传 MPS；SAM2 在训练与 robot evaluation 时生成 mask。

## 优点

- **方法层面**：把 human hand trajectory 升格为 action-level supervision，而不是只做 high-level planner。
- **实验层面**：真实长程双臂任务上显著超过 ACT 和 MimicPlay，并在 unseen color / scene 上验证迁移。
- **工程层面**：复用 ALOHA 类 teleop 底座，额外 human 分支只需 Aria + MPS。
- **方向意义**：给出“wearable egocentric data + robot teleop co-training”的完整栈，与 UMI 的“handheld gripper single-source deployment”形成互补。

## 不足

- human data 依赖 **3D hand tracking + SLAM**，普通 RGB 视频不够。
- **robot data 不可省略**；joint / gripper 监督无法从 Aria hand pose 单独恢复。
- 部署链路包含 **SAM2 实时分割**，增加延迟和失败点。
- 没有与 UMI 等同任务、同 robot 的直接 benchmark；跨论文比较只能停留在 interface 层。
- 实验绑定 **Aria + ViperX + WidowX** 栈，更换相机、机械臂或 tracker 需重新标定和对齐。

## 隐含假设

- MPS hand tracking 误差在 manipulation 时间尺度上足够小。
- 4× human slowdown 足以对齐 human / robot 速度差。
- pose head 上学到的 shared representation 能迁移到 joint head 的实际控制。
- human 数据里的 scene diversity 与 robot 数据里的 contact diversity 可以通过 co-training 互补，而不是互相干扰。

# 对 VLA 与数据扩展的启发

上文 **VLA 数据栈层级** 给出从普通视频到在线回流的五层结构；下面是对 EgoMimic 工程落地的几条直接结论。

1. **先对齐监督空间，再混合数据源**：跨 embodiment co-training 的关键对象是当前视角坐标下的 future pose chunk。
2. **shared trunk + embodiment head 是实用接口**：共享视觉与时序表征，joint decoder 承担 robot 执行约束。
3. **human data 的价值包含 scene 覆盖和收集密度**：它既提供更多 demonstrations，也带来 robot lab 没有的背景、光照、物体和操作习惯。
4. **与 UMI 的分工**：UMI 把 demonstration/policy interface 做到几乎同构；EgoMimic 则回答“当 observation 和 action 仍然异质时，怎样共训才能吃到 human scale”。
5. **遥操不会消失**：无论 UMI 还是 EgoMimic，只要 robot joint / gripper 监督或 in-lab contact 数据仍不可替代，ALOHA 类 teleop 就还是落地底座。

# 总结

EgoMimic 的完整执行链是：

$$
\text{Aria human data}
\rightarrow
\text{camera-frame pose chunks}
\rightarrow
\text{domain normalization and visual masking}
\rightarrow
\text{shared ACT representation}
\rightarrow
\text{pose and robot-joint action heads}.
$$

它把人类第一视角操作从高层意图来源变成直接的 action supervision。Table III、Fig.7 和 Fig.8 分别证明：共训提升真实任务成功、把 human 场景变化迁移给 robot、并提高每小时新增数据的收益。

与 **传统遥操** 相比，EgoMimic 用 human data 换 scene/object 规模和采集密度，但 robot teleop 仍是 joint 监督来源。与 **UMI** 相比，EgoMimic 更强调可穿戴、被动式 egocentric 采集和 human+robot 共训，而不是 handheld gripper 的单数据源零样本部署。实际选型取决于你更缺 **野外示范规模**，还是更缺 **robot 可执行 contact 监督**。

## 索引信息

> 类别：论文笔记 / 机器人与 VLA / 模仿学习 / 跨 embodiment 学习  
> 索引标签：#EgoMimic #ImitationLearning #EgocentricVideo #HumanRobotCoTraining #ACT #UMI #Teleoperation #Manipulation #VLA
