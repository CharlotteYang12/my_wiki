> 三篇都在做「想象未来」，但奖励从哪来不一样。GAIA-2 只生成可控多相机视频，不算分。AD-R1 用 occupancy 世界模型滚出未来占用，再在体素上用规则算碰撞 / 冲出路面 / 净空。DreamerAD 先把候选轨迹丢进 NavSim 闭环打出 PDMS 分维，再把这些分数蒸馏进一个读 latent 的 reward model，RL 时不再跑仿真器。

# 三篇概览

把这三篇放在一起读，是因为它们回答的是同一个工程问题的三个连续断点：

| 论文 | 世界模型扮演什么 | 真正要修的断点 | 一句话 |
| --- | --- | --- | --- |
| [GAIA-2](https://arxiv.org/abs/2503.20523) | 可控多视角视频生成器 / 数据引擎 | 通用视频模型控不住驾驶场景 | 把 ego 动作、他车、天气、路网写成条件，从噪声生成一致的五路相机视频 |
| [AD-R1](https://arxiv.org/abs/2511.20325) | occupancy 模拟器 | 世界模型对危险动作过于乐观 | IWM 滚出未来占用，规则在体素上算 reward，再 GRPO 精炼 IL policy |
| [DreamerAD](https://arxiv.org/abs/2603.24587) | 单步 latent 想象空间 | 像素扩散太慢，且不能每步都跑 NavSim | 先用 NavSim 闭环分数蒸馏 reward model，RL 时只读 latent 打分 |

适合已经知道「世界模型可以做梦」但不清楚驾驶里这个梦该长什么样、能不能当 critic、算得动算不动的读者。相关笔记：[[world_model-dreamer_v4]]、[[ad-wam]]、[[ad-gssm]]、[[rl-flow_grpo]]。

# 投稿与资源

| | GAIA-2 | AD-R1 | DreamerAD |
| --- | --- | --- | --- |
| 机构 | Wayve | 澳门大学 / 理想汽车 / 中山大学 等 | 中科院自动化所 / 长安科技 |
| arXiv 首次 | 2025-03-26 | 2025-11-25 | 2026-03-26（v1）；HTML 见 v2 |
| 接收 | 未找到公开会议接收信息 | [CVPR 2026 Findings Poster](https://cvpr.thecvf.com/virtual/2026/poster/40620) | ECCV 2026 |
| PDF | [arXiv](https://arxiv.org/pdf/2503.20523) · [Wayve 技术报告](https://wayve.ai/wp-content/uploads/2025/03/GAIA_2_Technical_Report.pdf) | [arXiv](https://arxiv.org/pdf/2511.20325) · [CVPR open access](https://openaccess.thecvf.com/content/CVPR2026F/papers/Yan_AD-R1_Closed-Loop_Reinforcement_Learning_for_End-to-End_Autonomous_Driving_with_Impartial_CVPRF_2026_paper.pdf) | [arXiv](https://arxiv.org/pdf/2603.24587) |
| Project | [wayve.ai/thinking/gaia-2](https://wayve.ai/thinking/gaia-2/) | 未找到公开项目页 | 未找到独立项目页 |
| Code | 未找到公开代码 | 未找到公开代码 | [pengxuanyang/DreamerAD](https://github.com/pengxuanyang/DreamerAD) · [HF weights](https://huggingface.co/pengxuanyang/DreamerAD) |

# 背景：驾驶世界模型要回答什么

> 驾驶世界模型的数学对象不是「下一帧好不好看」，而是状态转移核 $p(s'\mid s, a, c)$：给定当前状态、自车动作 $a$ 和场景条件 $c$，下一状态是什么。

端到端驾驶的主流仍是模仿学习：观察 $o_t$ 和导航指令 $g$ 直接映射成轨迹 $\tau$。IL 在专家分布里很稳，但一离开示范流形就会 compounding error。RL 能补长尾，却不能在真车上试错。于是世界模型被拉来当内部环境。这里的 $\mathcal{M}$ 就是学出来的状态转移，不是 policy，也不打分：

$$
\hat{s}_{t+1:t+K}=\mathcal{M}(s_{\le t}, \tau)
$$

输入历史状态和一条动作轨迹 $\tau$，输出未来状态序列；多步只是把转移叠起来。Reward 另接规则或蒸馏头。驾驶里这条转移比游戏更苛刻：

1. **多主体**：他车、行人会反应，不能只播专家回放。
2. **多相机一致**：量产车看的是 5–8 路 surround view，不是单帧风景。
3. **动作因果**：同样的历史，猛打方向和保持车道必须对应不同未来。
4. **失败可见**：碰撞、冲出路面必须被预测出来，而不能被模型「圆」成安全画面。

常见范式可以先钉成三类，后面三篇各占一块：

| 范式 | 状态 $s$ 是什么 | 优点 | 失败模式 |
| --- | --- | --- | --- |
| 像素 / 视频生成 | RGB 多相机序列 | 可看、可当数据引擎 | 慢；视觉逼真不等于物理诚实 |
| 占用 / 4D occupancy | 语义体素网格 | 几何和碰撞可直接算 | 依赖 3D 标注；观感不如视频 |
| Latent 想象 | 视频 tokenizer 的连续 latent | 快，还能解码回看 | latent 本身没有碰撞标签，奖励必须另蒸 |

GAIA-2 把第一类做成工业级可控模拟器。AD-R1 指出第二类如果只吃安全数据，会系统性撒谎。DreamerAD 把第一类压成第三类，让 RL 交互频率够用。

# 关键术语

后文反复出现的接口概念先钉死。

| 术语 | 是什么 | 为什么需要 | 和谁配套 |
| --- | --- | --- | --- |
| Optimistic bias | 世界模型在危险动作条件下仍生成「障碍消失、草地变柏油」的安全未来 | 这样的 $\mathcal{M}$ 会给坏轨迹打高分，RL critic 失效 | AD-R1 的 RFB 专门测这个 |
| Impartial World Model (IWM) | 对安全 / 危险动作都忠实预报后果的 occupancy 世界模型 | 没有它，想象失败学不到惩罚 | Counterfactual Synthesis + TAG + fidelity loss |
| Counterfactual Synthesis | 把真实安全日志当可编辑舞台，程序化生成冲出路面、穿墙、撞车的 ego 轨迹，再刚体变换占用网格 | 真数据几乎没有失败样本 | 依赖 nuScenes 的 3D 标注做场景分解 |
| RFB | Risk Foreseeing Benchmark：450 条 3 秒危险轨迹，测世界模型会不会预报失败 | 普通占用指标只测安全场景，测不出撒谎 | G-IoU / f-IoU / DAF |
| Shortcut Forcing | 在 flow matching 里同时条件化信号水平 $t$ 和步长 $d$，用教师两小步蒸馏一大步 | 把**扩散采样**从约 100 步压到 1–4 步；时间 rollout 仍是 $\hat z_1,\ldots,\hat z_8$ | DreamerAD 的 SF-WM；和 [[world_model-dreamer_v4]] 的 shortcut 同一家族 |
| SF-WM | Epona 在 NavSim 微调后再做 shortcut forcing 的版本；RL 里真正滚未来的 $\mathcal{M}$ | 不是第二个并联世界模型 | VisDiT（视觉下一帧）和 TrajDiT（轨迹）是它内部的分支，不是两套 WM |
| AD-RM | 读历史 / 未来 latent 和轨迹前缀，逐步出 8 维 PDM 分 | SF-WM 只想象场景，不打分 | 标签来自离线 NavSim 闭环；RL 时冻结 |
| Gaussian vocabulary sampling | 先从 8192 条轨迹滤出 256 条邻域词表，再按策略轨迹的高斯邻域抽样 | 纯高斯扰动会走出物理上不合法的轨迹，世界模型开始幻觉 | DreamerAD 的 GRPO 探索；词表不是策略本身 |
| 规则奖励 | 在预报出的占用网格上用固定公式打分：体积碰撞 IoU、冲出路面体素数、净空、$Z$ 方差 | occupancy 已经是几何，不必再学一个打分器 | AD-R1：$\mathcal{M}$ 只负责滚世界，reward 是规则 |
| Reward model 蒸馏 | 先用 NavSim PDM 对词表轨迹跑闭环，得到 8 维分数当标签，再训一个读 latent 的网络去拟合 | RL 内循环不能每步都跑仿真器 | DreamerAD：仿真器只在蒸馏阶段出现 |
| PDMS / EPDMS | NavSim 闭环综合分。v1 是 PDMS，v2 扩成 EPDMS（多了 DDC、TLC、LK、HC、EC） | 规划论文的主指标；越高越好 | AD-R1 报 PDMS；DreamerAD 把同一套分维蒸进 reward model |

# 方法总览：三条路线一张地图

```text
真实驾驶日志
    │
    ├─ GAIA-2：视频 tokenizer + 8.4B flow transformer
    │     条件 = 速度/曲率 + 3D box + 天气/路网 + CLIP/scenario embedding
    │     输出 = 最多 5 路 448×960 视频
    │     用处 = 数据引擎：从噪声造长尾、真视频里换天气/插车、改动作预演未来
    │     下游喂感知 / IL；不当 RL gym（50 步去噪太慢，像素碰撞也不可信）
    │
    ├─ AD-R1：占用 tokenizer + I²-Former
    │     IWM 滚出未来 4D occupancy
    │     规则在体素上算碰撞 / 冲出路面 / 净空 → reward
    │     再用 GRPO 精炼 DiffusionDrive / ReCogDrive
    │
    └─ DreamerAD：Epona 视频 DiT + Shortcut Forcing
          离线：词表轨迹 → NavSim 闭环 8 维分 → 蒸馏 reward model
          在线：SF-WM 单步滚 latent，reward model 打分，不再跑 NavSim
          策略从 256 条词表邻域采样，GRPO 更新
```

相对「外接 CARLA / 交通流回放 / 单场景 3DGS 重建」，后两篇都主张：**用学出来的 $\mathcal{M}$ 当环境**。分歧在未来用 occupancy 还是 latent 表示，以及分数是规则算出来的，还是从 NavSim 闭环蒸出来的。

# GAIA-2：先做成可控的驾驶视频世界

> GAIA-2 不训练开车策略。它把世界模型做成可条件控制的多相机生成器：从噪声、从上下文、或从局部 mask，生成地理和天气都对得上的 surround video。

## 它要解决的瓶颈

通用 text-to-video 追求好看和时序连贯，驾驶还要同时满足：ego 动力学、他车 3D 状态、路网语义、多相机外参、以及长尾危险场景。已有驾驶生成模型通常只覆盖其中几项：单相机、弱条件、或不能 inpaint / 编辑真实视频。

输入是历史 latents（可空）、动作 $a_t$（速度 + 曲率）和条件向量 $c_t$。输出是未来连续 latents，再经 tokenizer decoder 还原成最多 5 路 $448\times 960$ 视频。

![](assets/gaia2_fig1_diversity.png)

**Fig.1｜从噪声生成的多样性。** 五行相机是 BACK LEFT / FRONT LEFT / FRONT / FRONT RIGHT / BACK RIGHT；九行覆盖英 / 美 / 德，以及日落、雪、夜、雾。看的是跨视角空间对齐，以及国家、天气、时段是否真的被条件抓住，而不是同一条路换滤镜。

## 架构：高压缩 tokenizer + 时空分解 Transformer

![](assets/gaia2_fig2_architecture.png)

**Fig.2｜GAIA-2 总览。** 上路：五路相机独立编码 → 与噪声插值 → 时空分解 Transformer 去噪 → decoder 还原。中路：三种训练任务（from scratch / from context / inpainting）。下路：flow matching 时间表，以及用重叠滑窗做超过训练窗口的自回归 rollout。

相对 GAIA-1 的离散 token，GAIA-2 改成**连续 latent**。空间压缩 $32\times$（常见 LDM 是 $8\times$），时间压缩 $8\times$，通道加到 $L=64$。一组典型数字：

$$
(T_v,H_v,W_v)=(24,448,960)\;\rightarrow\;(T_L,H,W)=(3,14,30)
$$

总压缩约 $384$–$400\times$。更短的 token 序列换来更快推理和更好的时序建模；所以 decoder 比 encoder 更大（85M / 200M），并用滑窗联合解码来补时间一致性。

Tokenizer 损失是 $L_1+L_2+$ LPIPS + DINO 蒸馏 + 很弱的 KL；decoder 再单独 GAN 微调。世界模型是 **8.4B** space-time factorized transformer（22 层，$C=4096$，32 heads），用 flow matching 学速度场。

训练时随机抽上下文长度 $t\in\{0,\ldots,T-1\}$，$t=0$ 就是从噪声生成。未来 latents 与噪声线性插值（论文 Eq.1，整理形式）：

$$
x_{t+1:T}^{\tau}=\tau\,x_{t+1:T}+(1-\tau)\,\epsilon_{t+1:T},\qquad
v_{t+1:T}=x_{t+1:T}-\epsilon_{t+1:T}
$$

模型预测 $\hat v$，目标是 $L_2$。$\tau$ 用双峰 logit-normal：80% 围绕中等噪声学有用梯度，20% 靠近纯噪声学生成结构和低层运动。

## 条件怎么灌进去

| 条件 | 注入方式 | 为什么这样选 |
| --- | --- | --- |
| ego 速度 / 曲率 | AdaLN | 动作应调制每一个空间 token；实验上比 cross-attention 更准 |
| 3D box、metadata、CLIP、scenario embedding | cross-attention | 数目可变，适合当一组条件 token |
| 相机内外参 / 畸变、时间戳 | 加到 token 上 | 多车型、多帧率、多标定必须显式告诉模型「这是哪只眼睛」 |

动作用 `symlog` 压到 $[-1,1]$：曲率跨四个数量级（$s=1000$），速度用 $s=3.6$ 换成 km/h。3D box 先投到各相机 2D，再做成 $T\times N\times B\times 13$；训练时对特征和实例做 dropout，推理才能只给 2D 框或少给几辆车。

数据约 **2500 万段 2 秒视频**（2019–2024，英 / 美 / 德，轿车 + 厢式车，5 或 6 路相机，20/25/30 Hz）。验证按地理围栏 hold-out，不是随机切片段。训练任务混合：70% from scratch、20% 上下文预测、10% 空间 inpainting。单条件 80% dropout、全部条件 10% dropout，留给 CFG。

## 推理模式

推理默认 50 步 linear-quadratic 噪声表，默认不用 CFG；稀有危险场景才开 2–20 的 guidance，且可以对 box 覆盖区域做空间选择性 CFG。

| 模式 | 输入 | 用来干什么 |
| --- | --- | --- |
| From scratch | 纯噪声 + 条件 | 合成全新场景 |
| Autoregressive rollout | $k=3$ 个时间 latent 做上下文 | 改动作后续写未来 |
| Inpainting | 时空 mask + 可选 3D box | 往真实视频里插车 |
| Scene editing | 真实视频部分加噪再改条件去噪 | 同一条 ego 轨迹换成雨 / 夜 / 雪 |

后三种让 GAIA-2 更像数据引擎，而不只是演示视频。论文用 FDD / FID 看画质，FVMD 看运动，用 OneFormer mask 对 3D box 投影算 IoU 看条件服从。验证损失和人眼偏好最对齐；没有 NavSim 式闭环规划分。

## 局限

长程 rollout 仍会漂。8.4B + 50 步去噪不是实时闭环。动作条件是速度和曲率，不是完整规划轨迹；也没有 occupancy 级碰撞监督。它能**画出**危险场景，但不保证画出来的碰撞在几何上可当 RL 奖励。这正是后两篇要接的活。

# AD-R1：世界模型必须会想象失败

> 用 occupancy 世界模型当内部模拟器之前，先治乐观偏差。只在安全专家数据上训出来的 $\mathcal{M}$，遇到危险轨迹会编造安全未来；这样的 critic 会把 RL 带沟里。

## 它要解决的瓶颈

闭环 RL 需要环境给奖励。外接图形引擎有 sim-to-real，交通流回放不交互，单场景 3DGS 重建贵且不多样。学一个 4D occupancy 世界模型看起来正好：轨迹进，未来体素出，碰撞可以直接算。

AD-R1 的诊断是：现有占用世界模型（DOME、$I^2$-World）几乎只见过安全日志。条件改成「朝行人开」或「冲上草坪」时，它们不会预报碰撞，而会让行人消失、草地变成柏油。模型完成的是「补一个像训练集的安全场景」，不是「执行这条控制会怎样」。

![](assets/adr1_fig1_optimistic_bias.png)

**Fig.1｜乐观偏差。** (a) 外接模拟器 RL；(b) 改用 occupancy 世界模型当内部环境；(c) 标准模型对危险计划仍给 0.9 的假安全奖励；(d) IWM 预报碰撞 / 冲出路面并给 0 分。先看 (c)→(d)：同一条 unsafe plan，critic 是否还在撒谎。

策略精炼写成（论文 Eq.1）：

$$
\pi^{*}=\arg\max_{\pi}\mathbb{E}_{\tau\sim\pi(o_t,g)}\bigl[R(\tau,o_t)\bigr]
$$

奖励不是神经网络打的。IWM 只负责预报未来占用（Eq.2），分数由占用上的规则算出来：

$$
\{\hat O_{t+k}\}_{k=1}^{K}=\mathcal{M}(O_{\le t},\tau)
$$

整个框架成立，当且仅当 $\mathcal{M}$ 对**任意** $\tau$——尤其是坏的——保持因果忠实。

## 两阶段 pipeline

![](assets/adr1_fig2_overview.png)

**Fig.2｜AD-R1。** 上半：把真实占用拆成静态环境 / ego / 动态物体，程序化生成 Off-Road、Penetration、Collision，再和安全数据一起训 IWM。下半：预训练 agent 采样一组轨迹，IWM 想象 4D 未来，4D reward 算优势，GRPO 回传。世界模型先学会诚实，策略才能在梦里改行为。

### Counterfactual Synthesis：失败数据怎么造

真实 nuScenes 几乎没有事故。AD-R1 把每条安全日志当成可编辑舞台，造 **1800** 条训练失败片段，另留 **450** 条给 RFB。

编号步骤：

1. **分解当前帧 $O_t$**：用 nuScenes 3D 标注 + 聚类，拆出静态环境、动态物体、ego 状态。没有标注就走不通；作者承认这是当前限制。
2. **选失败靶点 $p_{\text{target}}$**：
   - Off-road（约 30%）：靶点放在最近可行驶边界外；
   - 静态穿透（约 30%）：靶点放进建筑 / 护栏 / 植被；
   - 动态碰撞（约 40%）：靶点设为他车恒速外推的未来位置。
3. **运动求解**：历史动量方向 $h_{\text{hist}}$ 与指向靶点的单位向量 $v_{\text{target}}$ 混合（论文 Eq.3–4）。补充材料写成惯性位置与拦截位置的加权，混合系数 $\gamma_k=(k/K)^2$，避免一步急打方向。
4. **占用重采样**：算反事实 ego 坐标系相对原坐标系的刚体变换 $T_k$，插值得到新的未来网格（Eq.5）：
   $$
   O'_{t+k}(v')=O_{t+k}\bigl(T_k(v')\bigr)
   $$
   他车和场景结构跟着 ego 坐标系一起变，碰撞在新网格里变成「真的撞上」。

训练时 **80% 真实安全 + 20% 合成失败** 是加权抽样，不是数据集体积比。补充材料 Table 5：再提高失败比例会伤场景保真（G-IoU），再降低则治不好乐观偏差。

### 模型侧：强迫它跟着轨迹走

Backbone 跟 $I^2$-World：占用网格 $200\times200\times16$，范围 $[-40,40]\times[-40,40]\times[-1,5.4]$ m，体素 0.4 m；VQ-VAE codebook 512；forecaster 24 层、$d=1024$。看 2 s 历史（4 帧 @ 2 Hz），预报 3 s（6 帧）。

只加数据还不够，模型仍可能「自己打方向躲开」来圆成安全未来。两个补丁：

1. **Trajectory-Aware Gating**：把 $\tau$ 栅格化成 2D mask，CNN 出 $A_{\text{traj}}\in[0,1]^{h\times w}$，再 $F_{\text{gated}}=F_{\text{scene}}\odot A_{\text{traj}}$（Eq.6）。路径上的障碍不能被忽略。
2. **Ego-Trajectory Fidelity Loss**：从预测占用里取出 ego 体素中心 $\hat p_{\text{ego}}^{t+k}$，拉向命令轨迹上的 $p_{\text{ego}}^{t+k}$（Eq.7）。世界模型的职责是预报，不是替司机避障。

$$
\mathcal{L}_{\text{total}}=\mathcal{L}_{\text{baseline}}+\lambda\mathcal{L}_{\text{fidelity}}
$$

### RL：IWM 当 critic，GRPO 精炼已有 policy

扩散规划器被写成有限步 MDP。对一次观察采 $G$ 条轨迹（DiffusionDrive $G=64$，ReCogDrive $G=8$），每条都丢进冻结的 IWM 做梦，得到标量 $r_i=\mathcal{R}(\hat S^{(i)})$。组内标准化优势（Eq.9）：

$$
\hat A_i=\frac{r_i-\mathrm{mean}(\{r_j\})}{\mathrm{std}(\{r_j\})}
$$

目标是 $\mathcal{L}_{\text{RL}}+\lambda\mathcal{L}_{\text{BC}}$：提高组内相对好的轨迹的似然，同时锚定预训练参考策略，防止忘驾驶常识。

4D 奖励是规则，不是学出来的头。占用相对纯视频的好处是：碰撞、路面、净空都能写成体素集合上的公式：

| 项 | 在占用里怎么算 | 2D BEV 做不到的 |
| --- | --- | --- |
| 体积碰撞 $\mathcal{R}_{\text{coll}}$ | ego 与他车体素 IoU，接触就重罚，重叠越大越罚 | 能区分「擦到」和「嵌进去」 |
| 冲出路面 | ego 脚印落在 Sidewalk / Vegetation 的体素数 | 语义可行驶，不是画质 |
| 垂直净空 | ego 上方安全泡与 Building 相交 | 桥、限高 |
| 路面平稳 | 脚印下方 Drivable 体素的 $Z$ 方差 | 2D「可行驶」可能是路缘 |

再加进度和速度，加权求和。安全项必须来自「真的预报了碰撞」，而不是轨迹几何启发式——否则又绕回乐观模型。

## 实验怎么读

两套评测不要混：

1. **RFB（世界模型）**：450 条合成危险轨迹。G-IoU 看整场语义是否还在；f-IoU 看 ego 前方危险体积有没有被预报；DAF 看他车有没有被「幽灵化」。三项都是越高越好。
2. **NavSim 闭环（策略）**：主看 PDMS。NC / DAC / TTC 是安全，EP 是进度，Comf. 是舒适。AD-R1 是 **plug-and-play 后训练**，看的是 DiffusionDrive、ReCogDrive 加上 IWM 之后涨多少，不是从零训一个 SOTA planner。

### 结果 1：occupancy 世界模型在 RFB 上几乎不会预报失败

这张表评的是冻结的 $\mathcal{M}$，不是 planner。输入一条 3 秒危险 $\tau$，看滚出来的未来占用和合成真值占得准不准。普通安全场景的 occupancy mIoU 不在这里；那套指标测不出撒谎。

| World Model | G-IoU $\uparrow$ | f-IoU $\uparrow$ | DAF $\uparrow$ |
| --- | --- | --- | --- |
| DOME | 21.01 | 14.21 | 8.75 |
| $I^2$-World | 30.91 | 21.44 | 14.21 |
| IWM | **40.21** | **45.91** | **25.10** |

f-IoU 从 21.4 到 45.9，说明「ego 前方到底有没有东西」被纠正了；DAF 从 14.2 到 25.1，说明他车不再被抹掉。这是 optimistic bias 的直接定量证据。策略有没有变好，看下面的 PDMS。

![](assets/adr1_fig4_failure_forecast.png)

**Fig.4｜同一条冲出路面轨迹。** 上：合成真值；中：DOME 把绿化带补成继续可走的路；下：IWM 跟着命令轨迹预报失败。如果只看安全场景的占用 mIoU，这两种模型可以都很漂亮。

### 结果 2：用乐观模型做 RL 会掉点，用 IWM 才涨

NavSim 上 DiffusionDrive 88.1 → **89.8（+1.7）**。ReCogDrive-stage2 从 86.5 到 **91.9**；相对论文主表里已经 IL+RL 过的 Recogdrive（90.8）是 +1.1。更关键的是消融：

| 配置 | 这一行在加什么 | G-IoU | PDMS |
| --- | --- | --- | --- |
| DiffusionDrive | 只有 IL 规划器，不接世界模型 | — | 88.1 |
| + $I^2$-World | 接原版占用 WM 当 critic。只见过安全数据，会撒谎 | 30.91 | **85.3** |
| + CS | WM 训练混入 Counterfactual Synthesis 失败占用 | 37.22 | 89.1 |
| + CS + MR | 再加上 TAG（路径门控）和 ego fidelity loss，逼 $\mathcal{M}$ 跟着命令轨迹走 | 40.21 | 89.3 |
| + CS + MR + R | 同一套诚实 WM，RL 奖励改成占用上的 4D 规则分（碰撞 / 冲出路面 / 净空） | 40.21 | **89.8** |

CS = 造失败数据；MR = TAG + Fidelity，改的是 $\mathcal{M}$；R = 4D 规则奖励，改的是 RL。G-IoU 到 CS+MR 就停在 40.21，因为最后一行世界模型没再变，只换了打分方式。

> 把一个会撒谎的世界模型接进 RL，比不用世界模型更差。Counterfactual Synthesis 是最大头；4D 奖励是在诚实预报之后才有意义。

## 局限

合成失败依赖 3D 标注和恒速外推，不是真实事故分布。RFB 本身也来自同一套合成器，存在「用自己的造数方式评自己」的风险。占用世界模型看不到外观语义（红绿灯灯色、临时施工牌）。+1.7 PDMS 是精炼已有强 IL，不是从零超越 RecogDrive 90.8 那一档。DreamerAD 后文把它定位成：occupancy RL 有效，但贵、吃标注、没用上视频 latent。

# DreamerAD：把想象搬进单步 latent

> 像素扩散世界模型能做梦，但 2 s/帧没法做高频 RL。DreamerAD 认为去噪后的 Video DiT latent 已经有空间和语义结构，RL 应该直接在这份 latent 上滚动、打分、更新策略。

## 它要解决的瓶颈

真实试错太贵；图形引擎有域差；GAIA-2 这类视频世界模型当数据引擎可以，当 RL 环境太慢（Epona 原版约 100 步，~2.4 s/帧）。AD-R1 证明了「梦里学开车」成立，但占用表示吃标注，也没有把视频生成模型内部的 denoised feature 用起来。

DreamerAD 的假设：Epona 的 denoised latent 做 PCA 就能看出车道和车辆，说明这份表示够当状态 $s$。于是：

$$
\hat z_{t+1}=\mathrm{SF\text{-}WM}(z_{\le t}, \tau),\qquad
r_t=\mathrm{RewardModel}(\tau_{0:t}, z_{\text{hist}:t})
$$

训练时不解码 RGB；需要解释事故时再 decode。这是和 GAIA-2「必须出像素」相反的效率选择。

![](assets/dreamerad_fig1_imagination.png)

**Fig.1｜同一场景两条轨迹的想象。** 每行左列是危险轨迹（路缘 / 广告牌 / 路灯，红分），右列是安全替代（绿分），最右两张 BEV。看的是 reward model 会不会在碰撞帧变红，而不只是后验画一条更好的规划线。

## 三阶段训练

![](assets/dreamerad_fig3_architecture.png)

**Fig.3｜DreamerAD RL。** 先各自看三个冻住或待更新的模块，再看 RL 环：采样出 $G$ 条 → 想象 → 打分 → GRPO。RGB decode 只供可视化。

```text
WM 训练：驾驶数据 ───────────────→ SF-WM
RM 训练：轨迹词表 + 仿真器标签 ──→ AD-RM

RL 训练：
Policy ──采样 G 条轨迹──→ SF-WM ──→ AD-RM ──→ GRPO
   ↑                                              │
   └──────────────────策略更新────────────────────┘

```

| 模块 | 管什么 | 不管什么 | 输出 |
| --- | --- | --- | --- |
| Policy | 怎么开 | 未来长什么样、几分 | 基准 $\tau_{\mathrm{act}}$ |
| SF-WM | 沿着**一条** $\tau$ 场景变成什么 | 打分、改策略、自己抽轨迹 | 该条的 $\hat z_{1:8}$ |
| AD-RM | 这条 $(\tau,\hat z)$ 每步各维多少分 | 生成画面、生成轨迹、自己抽轨迹 | $8\times 8$ 分 $\to r_{\mathrm{final}}$ |
| 采样 | RL 里围绕 $\tau_{\mathrm{act}}$ 抽出 $G$ 条 | 训 WM / 渲仿真真值 | $\{\tau^{(i)}\}_{i=1}^{G}$ |
| GRPO | 用这 $G$ 个分组内比，回写 Policy | 改 SF-WM / AD-RM | 更新后的 Policy |

离线三步，都在 32×H20 上跑：先把 Epona 迁到 NavSim 并训 Policy（~1 天），再蒸馏 SF-WM（~3 天）和 AD-RM（~1 周），最后 Vocabulary GRPO 只动 Policy（~8 小时）。

### Policy

输入：Condition Frames（DCAE → latent）、Historical Trajectories（Action Emb）、高层驾驶上下文。输出一条基准

$$
\tau_{\mathrm{act}}\in\mathbb{R}^{B\times T\times 3}
$$

每个时刻是 $(x,y,\theta)$。正文明确有这条 policy trajectory，但它是分类头的加权、还是连续轨迹头的输出，没写。词表不训练、也不直接当策略；RL 里才拿它当探索栅栏。$\log\pi_\theta$ 见 GRPO。

### SF-WM

Epona 是基础世界模型；NavSim 微调后再 shortcut forcing，得到 SF-WM。VisDiT / TrajDiT 是它内部的视觉下一帧分支和轨迹分支（实验里分别 1 步和 20 步采样），不是第二套世界模型。RL 时冻结。

输入：历史 latent $z_{-3:0}$ 和一条候选 $\tau$。输出：未来 4 s、每 0.5 s 一个场景 latent。基础 Epona 还能顺带预测轨迹；RL 里轨迹由采样给出，SF-WM 只沿该条滚场景，不改轨迹、不在词表上再抽。同一 $z_{-3:0}$，换 $\tau$ 就换一条梦。

$$
Z=\mathrm{DCAE}(O)\in\mathbb{R}^{B\times P\times L\times C},\quad
a=\mathrm{MLP}(A)\in\mathbb{R}^{B\times P\times 3\times D}
$$

$$
\hat z_1=\mathrm{SF\text{-}WM}(z_{-3:0},\tau_{0:1}),\qquad
\hat z_{t}=\mathrm{SF\text{-}WM}(z_{-3:0},\hat z_{1:t-1},\tau_{0:t})
$$

两个「步」：时间 rollout 是 $\hat z_1,\ldots,\hat z_8$；扩散采样是生成某一个 $\hat z_t$ 内部迭代几次。RL 默认每个时刻 1 次扩散。Shortcut forcing 同时条件化信号水平 $t$ 和步长 $d$，最小 $d$ 用 $x_1-x_0$，更大 $d$ 用两个半步教师速度的平均（论文 Eq.4–8）：

$$
v_1=\phi_\theta(x_t,t,d/2),\quad
x_{\mathrm{mid}}=x_t+v_1\cdot d/2,\quad
v_2=\phi_\theta(x_{\mathrm{mid}},t+d/2,d/2)
$$

$$
v_{\mathrm{target}}=\begin{cases}
x_1-x_0 & d=d_{\min}\\
\mathrm{sg}((v_1+v_2)/2) & \text{otherwise}
\end{cases}
$$

![](assets/dreamerad_fig4_onestep.png)

**Fig.4｜同为单步扩散。** Epona 越滚越糊；SF-WM 车道和车还在。不是只预测 $\hat z_1$。1 / 4 / 16 步 EPDMS 都是 87.7–87.8（0.03 / 0.10 / 0.40 s），规划分不吃更多去噪步。

### AD-RM

独立于 SF-WM 的打分器。离线标签来自词表轨迹的 NavSim PDM（0–4 s 每 0.5 s、8 维）。RL 时冻结，对一条 $(\tau,\hat z)$ 打一份分，不再跑仿真器，也不再从 $\Gamma$ 里抽。不生成画面，不生成轨迹。

$$
\hat{\mathbf r}_t=\mathrm{AD\text{-}RM}(\tau_{0:t},\,z_{-3:0},\,\hat z_{1:t})
$$

$\hat{\mathbf r}_t=(\hat r_{nc},\hat r_{dac},\hat r_{ddc},\hat r_{tlc},\hat r_{ep},\hat r_{ttc},\hat r_{lk},\hat r_{hc})$。第 $t$ 步看整段已生成 latent，不是只看 $\hat z_t$。图注 “decoded from latent” 是从特征**预测**分数；训练不 decode RGB。

| Horizon | SF-WM 给 | AD-RM 出 |
| --- | --- | --- |
| $0.5$ s | $\hat z_1$ | 8 维 |
| $\cdots$ | $\cdots$ | $\cdots$ |
| $4.0$ s | $\hat z_8$ | 8 维 |

8 个 query 对压缩历史 latent（512→32）做 cross-attention，BCE 监督。20% 标注到 EPDMS 87.5，拉满 87.7：分数表背不下来，不能据此说它读懂了 latent 里好坏差在哪。

安全维 $\{nc,dac,ddc,tlc\}$ 走 log-sigmoid，任务维 $\{ep,ttc,lk,hc\}$ 走加权和再取 log。任一安全项接近 0，该步 $r_{\mathrm{total}}^t$ 掉向 $-\infty$。再 $r_{\mathrm{final}}=\sum_{t=1}^{8}w_t r_{\mathrm{total}}^t$。

### 采样

采样和 GRPO 是同一环，不在训 SF-WM / AD-RM 时发生。词表 $\Gamma$ 离线造好；RL 每个场景：Policy 出 $\tau_{\mathrm{act}}$ → 抽出 $G$ 条 → 冻住的 SF-WM / AD-RM 想象并打分 → 下一节 GRPO 回写 Policy。论文叫在 latent imagination space 做 RL。需要看事故时再把 latent decode 成 RGB；正常训练跳过解码。

不是「从词表挑一条 → 直接执行」。Fig.3 的 Sampling $\times G$ 评估的是一组候选。

**Vocabulary Filtering（离线，RL 之前）。** 8192 条大库按终点和真实驾驶的差筛：纵向 $|\Delta x|\le 10$ m，横向 $|\Delta y|\le 5$ m，航向 $\Delta\theta\le 20^\circ$，再按横向偏移均匀留 $K=256$，得到 $\Gamma$。Relativization 改成相对当前车坐标。$\Gamma$ 不训练：多种合法开法，贴着人类分布，不是任意噪声。

**混合采样（RL 每个场景一次）。** 正文只写了 $G=g_1+g_2$ 两路，没写 softmax 的 logits 从哪来：

1. $g_1$ 条：按 “softmax probabilities” 从 $\Gamma$ 里抽。
2. $g_2$ 条：从 policy trajectory 附近的 Gaussian neighborhood 抽；几何上可写成 $\tau\sim\mathcal{N}(\tau_{\mathrm{act}},\sigma^2)$，邻域用马氏距离卡。

保留变道 / 让行等多峰，又不开出离流形、让 WM 幻觉的怪轨迹。对照：WorldRFT 随机扰动 86.6，Flow-GRPO 改 SDE 87.0，词表邻域 87.7。logits / $\log\pi_\theta$ 见 GRPO。

**有了 $G$ 条之后（仍是 RL，不是训 WM）。** 不进仿真器、不渲真值、不回写 SF-WM / AD-RM。同一场景：

$$
\tau^{(1)},\tau^{(2)},\ldots,\tau^{(G)}
$$

$$
\tau^{(i)}\;\rightarrow\;\hat z^{(i)}_1,\ldots,\hat z^{(i)}_8
\qquad
\hat{\mathbf r}^{(i)}_1,\ldots,\hat{\mathbf r}^{(i)}_8
\qquad
r_{\mathrm{final}}^{(i)}
$$

```text
同一场景
  ├─ τ⁽¹⁾ ─ SF-WM ─ AD-RM ─ r_final⁽¹⁾
  ├─ τ⁽²⁾ ─ SF-WM ─ AD-RM ─ r_final⁽²⁾
  ├─ …
  └─ τ⁽ᴳ⁾ ─ SF-WM ─ AD-RM ─ r_final⁽ᴳ⁾
                         ↓
                  组内比较 / GRPO
```

$G$ 次是 $G$ 次条件想象，不是一条梦里分叉，也不是一条日志扩成 $G$ 条仿真数据。

### GRPO

只更新 Policy。SF-WM / AD-RM 冻结。输入就是上一节的 $\{r_{\mathrm{final}}^{(i)}\}_{i=1}^{G}$，组内标准化（论文仍除 std）：

$$
A_i=\frac{r_i^{\mathrm{final}}-\mathrm{mean}(r_{1:G}^{\mathrm{final}})}{\sqrt{\mathrm{var}(r_{1:G}^{\mathrm{final}})}}
$$

$$
\mathcal{L}_{\mathrm{total}}=\mathcal{L}_{\mathrm{actor}}+\mathcal{L}_{\mathrm{bc}}+\mathcal{L}_{\mathrm{kl}}
$$

clipped actor 提高 $A_i>0$ 的轨迹似然；$L_1$ BC 和 KL 钉住参考策略。采样对照见上一节。

正文还写了重要性比

$$
\rho_i=\exp\bigl(\log\pi_\theta-\log\pi_{\mathrm{old}}\bigr)
$$

所以实现上必须能给**已经采到的** $\tau^{(i)}$ 算新旧 policy 的 log-probability（或等价物）。但正文没有展开这个接口：softmax 的 logits 是什么、policy 是否输出 $K=256$ 个分类分数、$\log\pi_\theta(\tau^{(i)}\mid x)$ 怎么算、词表轨迹如何接到 diffusion / flow 的噪声轨迹或 ODE likelihood。因此不能写成「已确认是 $K$ 类分类器」或「已确认是连续 flow 对候选算密度」。两种都只是可能：

| 可能 | 含义 | 正文有没有钉死 |
| --- | --- | --- |
| 词表分类器 | $f_\theta(x)$ 出 $K$ 个 logits，$\pi_\theta(\tau^k\mid x)=\mathrm{softmax}(\ell)_k$；$\tau_{\mathrm{act}}$ 另由轨迹头出，或是词表加权 | 没有。没有说输出 $K$ 维分类 |
| 连续轨迹密度 | 先出 $\tau_{\mathrm{act}}=\pi_\theta(x)$，再对候选算 $\log\pi_\theta(\tau^k\mid x)$，softmax 用这些 log-prob | 没有。flow / diffusion 的 likelihood 怎么定义也没写 |

能钉的只有：有 $\Gamma$；混合采样走 softmax + 高斯邻域；GRPO 用 $\rho_i$，所以必须有某种 policy likelihood。怎么算，正文不够。

## 实验怎么读

主榜是 **NavSim v2 EPDMS**，和 AD-R1 的 v1 PDMS 不是同一张表。DreamerAD 是 camera-only，从 Epona 出发；AutoVLA / RecogDrive 用了更强 VLM encoder，作者自己说 v1 上总分仍略低是因为表示起点不同。

看结果时盯四列：EPDMS、NC、DAC、EP。安全涨、EP 微降，是故意的安全优先。

### 结果 1：latent RL 在 v2 上相对 Epona +2.6

| Method | NC | DAC | EP | TTC | EPDMS |
| --- | --- | --- | --- | --- | --- |
| Epona | 97.1 | 95.7 | 88.6 | 96.3 | 85.1 |
| DreamerAD | **98.0** | **97.2** | 87.8 | **97.4** | **87.7** |

NC +0.9，DAC +1.5，TTC +1.1，EP **−0.8**。v1 PDMS：Epona 86.2 → 88.7（+2.5）。

### 结果 2：三块都有用，单步已经够

三列分别是：$\mathcal{M}$ 能不能单步滚、分数细不细、候选 $\tau$ 从哪来。默认都是单步推理做 RL。

| ID | SF-WM | AD-RM | 采样 | 这一行在干什么 | EPDMS |
| --- | --- | --- | --- | --- | --- |
| 1 Epona | | | | 原版 IL / flow 规划器，不进想象 RL | 85.1 |
| 2 | | ✓ | vocab | 仍用 Epona 原版 WM 单步滚（会糊），只加上蒸馏的逐步打分 + 词表采样 | 86.4 |
| 3 | ✓ | | vocab | 单步转移已经清楚，但没有逐步 reward，信用分配粗 | 87.0 |
| 4 全文 | ✓ | ✓ | vocab | 快且清楚的 $\mathcal{M}$ + 逐步打分 + 词表邻域探索 | **87.7** |
| 5 | ✓ | ✓ | WorldRFT | 前两块不变，采样改成随机扰动，轨迹动力学不连续，$\mathcal{M}$ 开始幻觉 | 86.6 |
| 6 | ✓ | ✓ | Flow-GRPO | 前两块不变，把 flow 的 ODE 改成 SDE 逼探索，轨迹发锯齿 | 87.0 |

SF-WM 修转移（1 步还看得清）；AD-RM 修打分（0.5 s 一档，不是只看终点）；词表修探索（候选必须还是合法车迹）。5 / 6 证明后两块齐了，采样一乱，分照样掉。

## 启发与不足

### 启发

真正可拿走的不是「又一个 87.7」，而是把驾驶世界模型拆成三条可独立换的接口。

1. **$\mathcal{M}$ 是转移，不是打分器。** SF-WM 只滚 $p(\hat z\mid z,\tau)$；分在 AD-RM。GAIA-2 停在生成，AD-R1 用规则在占用上算分，DreamerAD 把同一分工搬到视频 latent。后面要换奖励，不必重训世界模型。
2. **规划不需要像素。** 1 / 4 / 16 步 EPDMS 持平（87.7–87.8）。去噪步数服务的是观感；RL 要的是 latent 里还能分清车道和车。这是和 GAIA-2「必须出像素」相反的效率选择，也是 Dreamer 那套「在想象里学」能进驾驶的前提。
3. **仿真器只配出现在蒸馏阶段。** 词表轨迹离线进 NavSim PDM → 8 维标签 → AD-RM；RL 八小时不再跑仿真。高频 GRPO 的瓶颈不是算法，是每次打分别再调图形引擎。
4. **探索半径由 $\mathcal{M}$ 的支持集决定，不由 RL 公式决定。** 同样的 SF-WM + AD-RM，WorldRFT 86.6、Flow-GRPO 87.0、词表邻域 87.7。乱采样让转移出流形，critic 再细也是在给幻觉打分。消融把三块拆开了，这比再报一个总分有用。
5. **逐步、分维的分比终点 PDMS 好用。** 0.5 s × 8 维，安全项走 log-sigmoid。信用分配在时间上能对上碰撞帧（Fig.1 变红），不是整条轨迹一个标量。

工程上：冻住 $\mathcal{M}$ 和 RM，只动 Policy；代码和权重公开。复现门槛低于前两篇。

### 不足

多数缺口来自同一件事：**他们用词表躲开了 AD-R1 要解决的诚实问题，又用评测器自己当奖励。**

1. **奖励克隆了榜。** AD-RM 蒸的是 NavSim 非反应式 PDM，主指标还是 EPDMS。不是 occupancy 上的碰撞 IoU。他车不会因为你抢线而让。优化的是「仿真器喜欢的轨迹」，不是「物理上不撞」。20% 标注到 87.5、拉满 87.7，只能说明分数表背不下来，不能说明它在读 latent 里的碰撞。也没有 $\mathrm{RM}(\tau)$ vs $\mathrm{RM}(\tau,\hat z)$ 的消融——分有可能主要来自轨迹几何，想象只是配角。
2. **没有测 optimistic bias。** 没有 RFB。SF-WM 吃的是日志未来，危险 $\tau$ 是外推。词表把 $\tau$ 关在专家邻域，于是不必证明「草地会不会被圆成柏油」。Fig.1 是选出来的红/绿例子，不是失败预报基准。和 AD-R1 比：那边先证明坏 critic 有害（88.1→85.3），这边直接不让策略走到坏 critic 会撒谎的区域。
3. **探索治幻觉，也禁止恢复。** 已经骑上路沿再回来，不在 $\Gamma$ 里。失败样本来自邻域里被 PDM 标低的轨迹，不是合成事故。开放长尾（施工、对向加塞、需要大转向绕开）不在这个支持集里。
4. **增益小，而且绑在 Epona 上。** +2.6 EPDMS（85.1→87.7），NC/DAC/TTC 涨、EP −0.8，是更保守，不是更会开。作者自己说 v1 上总分隔着更强 VLM encoder。八小时 GRPO 精炼已有 IL，和 AD-R1 同一档，不是从零 RL。
5. **GRPO 接口写了 $\rho_i$，likelihood 没写清**（见上节）。仍除组内 std；[[rl-nord]] 里同族除法会压死高方差难场景。正文没对过这件事。
6. **单步 latent 换掉了数据引擎能力。** 画质低于多步，不能当 GAIA-2 那种可编辑视频工厂。一个模型很难同时又快、又诚实、又好看。

隐含假设：专家邻域里已经有「该被罚的危险」；非反应式 PDM 代表要优的安全；冻住的 $\mathcal{M}$ 在这个邻域上够用。三个都不必然带到真车。

# 三篇对照

| | GAIA-2 | AD-R1 | DreamerAD |
| --- | --- | --- | --- |
| 状态 | 连续视频 latent → RGB | 4D 语义占用 | 连续视频 latent，训练不解码 |
| 动作接口 | 速度 + 曲率 | 完整 ego 轨迹 | 轨迹点 $(x,y,\theta)$ |
| 世界模型目标 | 可控、好看、多相机一致 | 对危险动作诚实 | 单步、可解码、够打分 |
| 失败从哪来 | 用极端动作 / box 条件**生成**危险画面 | 程序化**合成**失败占用 | 在专家邻域里让 PDM **标注**坏轨迹 |
| RL | 无 | GRPO 精炼现成 planner | GRPO 精炼 Epona 策略 |
| 奖励 | 无 | occupancy 想象 + **规则**算分 | NavSim 闭环分数 **蒸馏** 成 latent reward model |
| 闭环榜 | 无 | NavSim PDMS +1.7 | NavSim v2 EPDMS 87.7 |
| 算力印象 | 256×H100，8.4B | 8×H20 训 IWM + 精炼 | 32×H20；RL 只要 8 小时 |
| 公开物 | 视频与技术报告 | 论文；无代码 | 代码 + 权重 + assets |

设计选择可以收成一张表：

| 设计 | 解决的问题 | 机制 | 证据 | 潜在局限 |
| --- | --- | --- | --- | --- |
| 连续高压缩视频 latent（GAIA-2） | 多相机长序列算不动 | $32\times$ 空间 / $8\times$ 时间，通道 64 | 五路 448×960 可生成、可编辑 | 压缩掉的几何不一定够碰撞判决 |
| AdaLN 灌 ego 动作（GAIA-2） | 动作条件弱 | 速度/曲率走 AdaLN，其余走 x-attn | 文中对比 x-attn 更准 | 动作参数化比规划轨迹粗 |
| Counterfactual Synthesis（AD-R1） | 没有失败数据 → 乐观偏差 | 80/20 混合合成碰撞与冲出路面 | 朴素 WM 做 RL：88.1→85.3；加 CS：89.1 | 合成器 = 评测器的一部分 |
| Fidelity loss + TAG（AD-R1） | 模型偷偷改 ego 轨迹来「避祸」 | 路径门控 + ego 中心 L2 | G-IoU 37.2→40.2，PDMS 89.1→89.3 | 增益小于造数本身 |
| occupancy + 规则奖励（AD-R1） | 视频里没法直接判碰撞 | IWM 滚体素，规则算 IoU / 净空 / $Z$ 方差 | 再加 R 到 89.8 | 规则看到假占用就会给错分 |
| Shortcut Forcing（DreamerAD） | 100 步扩散不能进 RL 环 | 递归多分辨率步长蒸馏 | 1 步 0.03 s，EPDMS 与 16 步持平 | 画质仍低于多步，只是规划够用 |
| 词表邻域采样（DreamerAD） | OOD 动作让 WM 幻觉 | 256 条合法轨迹上高斯抽样 | 优于 WorldRFT / Flow-GRPO | 探索被关在示范附近 |

# 优点、不足与隐含假设

**优点**

- 三条线把「生成式世界模型」从演示视频推进到可当数据引擎、可当 critic、可当 RL 环境。
- AD-R1 把 optimistic bias 定义成可测的东西（RFB），并给出「坏 critic 有害」的消融，这比再刷一个 PDMS 更有用。
- DreamerAD 把 shortcut / Dreamer 式想象和驾驶 GRPO 接起来，还公开了代码。

**不足**

- 没有一篇同时做到：多相机像素诚实、占用级碰撞可算、单步延迟、开放探索。
- GAIA-2 与后两篇的评测几乎不重叠，无法说「更好的生成 = 更好的规划」。
- AD-R1 的失败数据和 RFB 同源；DreamerAD 的奖励来自非反应式仿真。
- 三篇都还是开环或非反应式闭环为主，不是真车他车会反击的闭环。

**隐含假设**

- 未来由 $(o,a)$ 决定，且学到的 $\mathcal{M}$ 在策略将要访问的 $(o,a)$ 上可靠。
- NavSim 的非反应式交通足以代表要优化的安全。
- 专家轨迹邻域里已经包含「需要被惩罚的危险」；更远的恢复动作要么被 AD-R1 合成出来，要么被 DreamerAD 直接排除。
- Offline / 想象里的 PDMS 增益能迁移到实车（三篇都没有公开路测）。

# 对后续研究 / 工程的启发

研究上，值得追的不是再做一个更大的驾驶视频模型，而是把三篇的接口接起来：

1. 用 GAIA-2 这类可控生成器**制造**视觉上多样的失败，用 AD-R1 的占用头**监督**碰撞是否发生，用 DreamerAD 的单步 latent **跑** GRPO。
2. 把 RFB 做成与合成器脱钩的失败预报基准：真实事故、重建场景、或他车反应式仿真。
3. 明确探索半径：词表保证不幻觉，反事实合成保证见过失败；两者之间缺一个「幻觉检测器」。

工程上：

- 先测 critic 会不会撒谎，再开 RL。接一个乐观世界模型，PDMS 会往下走。
- 若要高频交互，优先 shortcut / 单步 latent，不要在 RL 内循环里跑 50–100 步视频扩散。
- 监控分两套：世界模型看 f-IoU / 他车是否消失 / 单步重建是否糊；策略看 NC、DAC 与 EP 的此消彼长。
- 复现优先级：DreamerAD 有代码；AD-R1 的关键复现物是 Counterfactual Synthesis 和 RFB；GAIA-2 只能当能力上限和条件设计参考。

# 总结

GAIA-2 证明驾驶世界模型可以成为**可控、多相机、可编辑**的生成基础设施。AD-R1 证明：这个模型如果只在安全数据上训练，就不配当 RL critic；**会想象失败**是先决条件，否则闭环精炼会倒退。DreamerAD 证明：一旦想象空间够快、探索被关在物理上说得通的轨迹上，**latent 里的 GRPO** 就能把 Epona 从 85.1 推到 87.7 EPDMS。

最有说服力的证据分别是：GAIA-2 的条件一致性与多种推理模式；AD-R1 里「乐观 WM → PDMS 85.3」对「IWM → 89.8」；DreamerAD 里 1 步与 16 步 EPDMS 持平。最大的共同缺口是：还没有一个公开系统，把像素级可控生成、失败预报的诚实性和单步 RL 效率放在同一条可复现流水线上。

## 索引信息

> 类别：论文笔记 / RL 世界模型 / 自动驾驶 / 闭环强化学习  
> 索引标签：#GAIA2 #ADR1 #DreamerAD #WorldModel #Occupancy #FlowMatching #GRPO #NavSim #OptimisticBias
