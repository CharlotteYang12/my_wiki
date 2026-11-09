# PERSIST：把世界模型的记忆从像素历史搬进持久 3D 状态

> PERSIST 不把“过去看过的帧”当作长期记忆，而是维护一个随动作演化的 latent 3D world-frame。相机位姿从这个 3D 状态检索当前视角所需的信息，再指导像素生成，因此长程 rollout 的空间一致性不再完全依赖有限 context window。

论文：**Beyond Pixel Histories: World Models with Persistent 3D State**  
作者：Samuel Garcin, Thomas Walker, Steven McDonagh, Tim Pearce, Hakan Bilen, Tianyu He, Kaixin Wang, Jiang Bian  
机构：University of Edinburgh, Microsoft Research  
首次公开：arXiv:2603.03482，2026-03-03；最新版本 v2，2026-06-03  
本地 PDF：`raw/Beyond Pixel Histories World Models with Persistent 3D State.pdf`  
资源：[arXiv](https://arxiv.org/abs/2603.03482) · [Project](https://francelico.github.io/persist.github.io/) · [GitHub](https://github.com/francelico/PERSIST)  
公开接收信息：ICML 2026（Proceedings of the 43rd International Conference on Machine Learning）。

![](assets/persist_fig1_pipeline.png)

Fig.1 给出 PERSIST 的完整 autoregressive loop：从初始像素帧出发，先生成围绕 agent 的 3D latent world-frame，再预测相机状态，将 3D latent 投影到屏幕空间，最后在投影结果引导下生成像素帧。关键变化是：**世界状态先演化，图像只是从状态中渲染出来。**

# 背景：互动 world model 为什么会忘记空间？

互动 world model 需要在每个时间步根据 action 继续生成观察：

$$
o_t
\xrightarrow{a_t}
o_{t+1}
$$

它不同于一次性视频生成：模型必须持续响应用户或 agent 的控制，且在长程 rollout 中保持“刚离开过的区域仍存在、回头时结构不变、屏外事件仍在发生”。

## 像素历史范式的局限

主流 autoregressive video diffusion model 把过去的 observation 和 action 放入 context window，再生成下一帧。它的优点是能逐步交互；问题是：

1. **context 有限**：高分辨率 video token 昂贵，即使压缩也通常只能保留数秒历史。
2. **像素不是状态**：每帧只记录特定视角下的局部信息，含有冗余且受遮挡、视角影响。
3. **检索越来越难**：key-frame memory bank 随时间增长，模型要从大量 2D 帧中猜测哪一帧含有当前视角需要的空间证据。
4. **几何一致性只能隐式学习**：模型可生成视觉上合理的下一帧，却未必保存物体在 3D 中的位置、遮挡关系和屏外动态。

这使长程生成容易出现物体消失 / 重现、回看时地形改变、镜头移动时深度关系错误等问题。

## world model 的数学对象

论文将交互环境记作：

$$
E
=
\langle
S, O, A, \Omega, p
\rangle
$$

其中 $S$ 是隐藏环境状态，$O$ 是观察，$A$ 是动作，$\Omega:S\rightarrow O$ 是从状态到图像的部分投影，$p(s' \mid a,s)$ 是环境转移。理想 world model 要在同一 action sequence 下生成与真实环境相近的 observation sequence。

真实的 $S$ 往往不可访问，也未必适合直接渲染。例如游戏的真实状态可能是程序内存。PERSIST 选择一个可学习、可渲染的状态代理：

$$
\tilde{s}_t
=
\langle
w_t, c_t
\rangle
$$

$w_t$ 是以 agent 为中心的 3D world-frame，$c_t$ 是相机状态。它不是环境真实隐藏状态的完整复制，而是一个足够支持空间记忆、动态预测和图像生成的 3D proxy。

![](assets/persist_fig2_memory.png)

Fig.2 是这层抽象最直观的解释：world-frame 保存附近 3D 空间；相机 $c_t$ 不是“又一段记忆”，而是查询键，决定从 $w_t$ 的哪些 voxel features 取出信息并投影成当前视图。

# 方法总览：环境、相机、renderer 三个耦合模块

PERSIST 将每步模拟拆为：

1. **World-frame model $W_\theta$**：根据历史 world-frame、相机、动作和像素 latent，生成下一时刻 3D world latent。
2. **Camera model $C_\theta$**：预测 agent 在 world-frame 中的相机位置、朝向和 field of view。
3. **Pixel model $P_\theta$**：从 3D world-frame 的 screen-space 投影和动作生成下一帧 pixel latent。

三个模块都不是将过去所有图像搬进上下文。它们只保留固定长度的局部时间窗口，但 $w_t$ 本身持续携带空间状态，因此 episode 变长不会要求 memory bank 无限增长。

## 输入数据与中间表示

训练轨迹包含像素观察 $O$、动作 $A$、world-frame $W$ 和相机状态 $C$。在本文的 voxel 游戏环境里：

- action 是 23 维 multi-hot 键盘 / 离散鼠标输入；
- world-frame 是围绕 agent 的 $48^3$ voxel grid；
- 相机是 10 维向量：位置 3D、旋转 6D、FOV 1D；
- 2D-VAE 将像素压为 latent $\bar{o}$，3D-VAE 将 voxel world-frame 压为 latent $\bar{w}$。

训练依赖环境提供的 ground-truth $W,C$；但推理时只需初始 RGB frame 与 camera pose，$w_0$ 由 world-frame model 自行生成。

## 1. 先生成动态 3D world-frame

训练样本是一段由 Luanti 环境直接导出的同步轨迹：

\[
\{(o_t,a_t,w_t,c_t)\}_{t=0}^{T}.
\]

- \(o_t\)：第 \(t\) 步的 RGB 观察；2D-VAE 将它编码为 \(\bar o_t\)。
- \(a_t\)：第 \(t\) 步的 23 维键盘与鼠标动作。
- \(w_t\)：第 \(t\) 步、以 agent 为中心的真实 \(48^3\) voxel world-frame；3D-VAE 将它编码为 \(\bar w_t\)。
- \(c_t\)：环境导出的真实相机位置、朝向和 FOV。

训练时，当前时刻的真实 \(\bar w_t\) 是 \(W_\theta\) 的生成目标。rectified flow 先给 \(\bar w_t\) 加噪得到 \(\bar w_t^\tau\)，网络读取这个带噪 target 和过去 \(K\) 步的真实上下文，预测将 \(\bar w_t^\tau\) 恢复为 \(\bar w_t\) 的速度场。每个时间步，$W_\theta$ 执行的条件生成可以写成：

$$
\bar{w}_t
\sim
W_\theta
\left(
\bar{W}_{t-1:t-K},
A_{t:t-K},
C_{t-1:t-K-1},
\bar{O}_{t-1:t-K-1}
\right)
$$

其中 \(\bar W_{t-K:t-1}\) 提供最近 \(K\) 个真实 3D 状态，\(A_{t-K:t}\) 提供这段时间内的动作，\(C_{t-K-1:t-1}\) 指定历史图像的相机位置和方向，\(\bar O_{t-K-1:t-1}\) 提供历史 RGB 证据。训练时这些条件全部来自环境轨迹；推理时它们由前几步的模型输出填充。

\(W_\theta\) 是以 causal DiT 为主体的 rectified-flow network，内部包含三类 attention：

1. **3D spatial attention**：在当前 world latent 的 voxel tokens 之间传递信息。每个 token 使用其 voxel 中心的 XYZ 绝对坐标编码，因此网络知道方块位于 agent 周围的哪个空间位置。
2. **Temporal attention**：在时间维连接当前和历史 world tokens，学习移动、碰撞、液体变化等状态转移。
3. **Cross-attention**：读取历史图像条件。每个 pixel patch 会和由历史 \(c_t\) 计算的 Plücker ray embedding 拼接，ray embedding 给出该 patch 对应的相机射线，从而将 2D 可见证据写入对应的 3D 位置。

动作与相机先经 MLP 联合嵌入，再与 flow timestep embedding 一起通过 AdaLN 注入每个 DiT block。网络输出 world latent 的速度场；经过多次 denoising 得到 \(\bar w_t\)，3D-VAE 随后将它解码回 \(48^3\) voxel world-frame。

它支持 $\bar W=\varnothing$ 的条件，因此初始时可由 $o_0,c_0$ 生成 $w_0$。这使模型训练时使用 3D supervision，却不要求部署时提供 ground-truth 3D state。

![](assets/persist_fig3_initialization.png)

Fig.3 对比两种初始化：第一行只给 RGB frame，模型自行生成初始 world-frame；第二行额外给定 world-frame。两种设置都能产生长程、随 action 演化的 3D 世界，但显式 $w_0$ 提供了更强的初始几何约束。

## 2. Camera model：预测位置、朝向和视野

$C_\theta$ 用 causal transformer 预测当前相机状态：$c_t = \langle pos_t, rot_t, fov_t \rangle$。

其中 \(pos_t\) 是相机在 world-frame 中的 3D 位置，\(rot_t\) 是相机朝向，\(fov_t\) 是视野角度。模型直接预测位置，并预测相对上一帧的 \(\Delta pitch\)、\(\Delta yaw\) 和 \(\Delta fov\)；推理时将这些增量加到上一帧相机状态，得到 \(c_t\)。每个输出分量使用 MSE 训练。

renderer 读取 \(c_t\)，将 world-frame 中位于当前视锥内的 voxel features 投到 pixel plane，形成 pixel model 的 3D 条件。因此 \(c_t\) 同时定义 agent 的移动轨迹和当前画面对应的空间位置。`Camera-GT` 直接使用真实相机轨迹；它的 FVD 接近主模型，但真实轨迹与模型生成的 world-frame 可能产生局部碰撞冲突，例如 agent 穿过墙体或悬浮。

## 3. world-to-pixel：让 3D 状态约束图像生成

PERSIST 使用可微投影：

$$
\mathcal{R}(c,w)
=
\left(
\tilde{w}_{2D},
d
\right)
$$

其中 $\tilde{w}_{2D}$ 是每个像素对应的 depth-ordered voxel feature stack，$d$ 是这些 features 的相机空间深度。它们拼接为 $w_{2D}$，其空间尺寸与 pixel latent 对齐。

![](assets/persist_fig4_projection.png)

Fig.4 展示投影的结果：同一个 3D world-frame 不只投出最前层 voxel，而是保留按深度排列的 feature stack，因此 pixel denoiser 同时获得几何、遮挡与深度线索。

pixel model 的生成条件是：

$$
\bar{o}_t
\sim
P_\theta
\left(
W^{2D}_{t:t-K},
A_{t:t-K},
\bar{O}_{t-1:t-K}
\right)
$$

对应论文 Eq.6。$P_\theta$ 类似 learned deferred shader：$w_{2D}$ 提供结构性几何约束，pixel denoiser 再补充纹理、光照、粒子效果等 3D latent 不含的信息。实现上分配给 $w_{2D}$ 的通道多于历史 pixel latent，强制模型优先依赖 3D 条件。

## 4. 训练 / 推理分布不一致如何缓解？

训练时各模块看到 ground-truth encoded latents；推理时它们必须依赖自己的历史预测，产生 exposure bias。PERSIST 使用：

1. **Diffusion forcing**：训练时给不同时间帧独立采样 noise level，使 denoiser 适应不同质量的历史上下文。
2. **交叉噪声增强**：训练 world model 时向 pixel latent 注入 10% 随机噪声；训练 pixel model 时向 world latent 注入 10% 随机噪声。

因此 $W_\theta,C_\theta,P_\theta$ 可以分别训练，再在 inference 时组合，无需额外 end-to-end fine-tuning。

# 实验设置：评估的是持久性，不只是单帧逼真度

实验在 Luanti / Craftium 的程序化 voxel 世界中进行。训练集包含约 40M interactions、100K trajectories、460 小时 24Hz gameplay；测试是 held-out game worlds，而非训练地图的重复视角。

评估包含：

- **FVD ↓**：分别在 200 / 400 / 600-frame clip 上评估视频分布差异。
- **FID ↓**：逐帧衡量与 ground truth 的图像分布差异，用于看质量是否随时间崩溃。
- **Human study ↑**：28 名参与者、800+ rollout evaluations，按 Visual Fidelity、3D Consistency、Temporal Consistency、Overall 四项 1–5 分评分。

baseline 的含义：

| 方法 | 记忆方式 / 用途 |
| --- | --- |
| Oasis | 只条件于最近 sliding window 的像素历史，等价于移除 3D 条件。 |
| WorldMem | 根据相机状态从不断增长的 pixel memory bank 检索 keyframe。 |
| PERSIST-S | 较小 world denoiser，空间 token 数少 8 倍。 |
| No-3D-Upscale | 不将 3D latent 上采样到原生 voxel resolution 再投影。 |
| Camera-GT | 用 ground-truth camera 替代学习的 camera model。 |
| PERSIST+$w_0$ | 初始时额外给真实 3D world-frame，测试显式 3D 初始化的上限。 |

![](assets/persist_table1_2_results.png)

## 结果 1：3D state 是否减缓长程退化？

Table 1 的列是 rollout 长度 200、400、600 frames，指标 FVD 越低越好。Oasis 从 409 恶化到 875；PERSIST 为 129、141、148，随 horizon 增长几乎不劣化。WorldMem 在 200 帧是 358，之后没有报告；这与 pixel key-frame retrieval 的长期扩展困难一致。

`No-3D-Upscale` 的 FVD 为 216、231、247，显著差于 PERSIST，说明高分辨率 3D latent 投影带来的深度分辨率与 pixel alignment 是关键。`PERSIST-S` 仅略差于完整模型，表明 3D memory 本身对 spatial token compression 较鲁棒。`PERSIST+w_0` 最好，但它得到额外 ground-truth 3D 初始状态，不能与单 RGB 初始化的主模型直接视为公平比较。

Table 2 的 human study 则回答自动 FVD 没测到的空间一致性。PERSIST 的平均分约为 Visual Fidelity 2.8、3D Consistency 2.5、Temporal 2.5、Overall 2.6，均优于 Oasis 和 WorldMem；给真实 $w_0$ 后 Overall 为 3.0。它证明 3D state 的优势不只体现在 distribution metric，也体现在人对几何与时间稳定性的感受。

![](assets/persist_fig5_long_rollouts.png)

Fig.5 是 600-step qualitative rollout。三行分别是 PERSIST、Oasis、WorldMem；读图重点是同一地形被重复观察时是否仍保持结构。像素历史 baseline 会逐步累积不可恢复的视觉 artifact，PERSIST 则将像素生成持续锚定在 world-frame 上。

## 结果 2：逐帧质量是否真的稳定？

![](assets/persist_fig6_fid_stability.png)

Fig.6 横轴是 episode frame index，纵轴是相对 ground truth 的 FID，越低越好。Oasis（橙色）在约 200 帧后迅速升到 300 以上；WorldMem（绿色）从其 memory 初始化后也持续恶化。PERSIST（蓝色）大致维持在 120–140，PERSIST+$w_0$（棕色）约 90–120。

这张图支持“persistent 3D state 减少长程 drift”，但不能证明生成已完全正确：PERSIST 开始时的 FID 略高，是模型重新生成初始 pixel frame 以对齐 $w_0$ 与 $o_0$ 的代价；后续附录也显示长至 2,000 steps 时仍会出现局部 artifact。

## 结果 3：3D state 带来哪些像素 history 做不到的能力？

![](assets/persist_fig7_3d_edits.png)

Fig.7 展示 mid-episode 3D editing：暂停 rollout，直接编辑 $w_t$，再从 $\{\tilde w_t,c_t,o_t,a_t\}$ 继续生成。编辑地形 / biome 或放入树木等资产后，结果以几何一致方式出现在后续图像中。与手改像素帧再作为 context 相比，3D edit 直接操作的是状态，而不是某个视角的表面图像。

![](assets/persist_fig8_offscreen_dynamics.png)

Fig.8 展示三类持久性：屏外树木仍能发生碰撞；未被相机看到的洞穴可持续积水；屏外积水之后可流入屏幕。它不是严格的物理 simulator 验证，而是 qualitative evidence：显式 world-frame 允许模型保存和演化当前视角以外的空间，而非只重画屏幕内像素。

# 优点、局限与工程启发

## 优点

- **固定成本空间记忆**：不需要 episode 越长就检索越大的像素 memory bank。
- **几何一致性有结构来源**：pixel model 的条件来自与相机对齐的 3D projection，而不是只希望网络从数据中隐式学会多视角一致。
- **状态可编辑**：可以初始化、读取和修改 $w_t$，获得像素模型难以提供的可控性。
- **world / pixel 解耦**：world-frame 用于结构和持久性，pixel model 用于外观细节，职责更清晰。

## 局限

- **训练需要 3D supervision**：本文直接从 simulator 获得 voxel world-frame 与 camera state；迁移到纯真实视频尚无解。
- **空间仍有限**：world-frame 只覆盖 agent 周围有限区域，远处信息会随移动被丢弃。
- **并非实时**：PERSIST-S 在单 A100、20 denoising steps 下约 2672 ms / frame；降为 world 2 步、pixel 4 步可到约 886 ms / frame，仍只有约 1.13 FPS。
- **autoregressive drift 未消失**：各模块训练时看 ground truth、推理时看彼此预测，长程后仍会出现地形 / 纹理 drift 或碰撞错误。
- **FVD 不等价于物理正确**：Camera-GT 的 FVD 与主模型接近，却会出现穿墙等物理错误。

## 对世界模型与 agent 训练的启发

1. 长程一致性不应只被当作“更长 context”的问题；应显式选择什么状态会跨视角、跨时间持续存在。
2. 3D state 的价值不只是提高 metric，也提供可查询、可编辑、可作为 agent simulator state 的对象。
3. 若要从真实数据学习，可探索 2D-to-3D foundation model 生成的 synthetic geometry supervision。
4. 更合理的未来路线是将分模块模型在自生成 rollout 上端到端 post-train，直接降低 exposure bias。

# 总结

PERSIST 将互动 video world model 从“有限像素历史预测下一帧”改为“先更新持久 3D latent state，再从当前相机渲染下一帧”。在程序化 voxel 世界中，这使 FVD / FID 的长程退化显著减缓，并支持 3D 编辑和屏外动态。最大的代价是需要 3D 监督、当前状态范围有限且推理仍不实时；因此它更像为长期世界建模提出了一种可操作的状态表示，而不是已经通用的真实世界 simulator。

## 索引信息

> 类别：论文笔记 / 生成世界模型 / 3D 表示 / 交互式视频生成  
> 索引标签：#WorldModel #3DState #PersistentMemory #Diffusion #FlowMatching #InteractiveGeneration #PERSIST
