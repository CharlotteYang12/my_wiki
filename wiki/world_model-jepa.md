# JEPA：从表征预测到分层世界模型

> **一句话主线**：JEPA 不预测下一帧的每个像素，而是在可学习的 latent space 中预测“世界接下来会处于什么状态”；V-JEPA 2 把这条路线扩展到互联网视频和机器人规划，V-JEPA 2.1 补回局部空间结构，H-JEPA 再把单尺度预测改造成多时间尺度、逐层生成 subgoal 的世界模型。

这三篇论文恰好构成一条清晰的演进链：

| 工作 | 核心问题 | 关键改动 | 最重要的证据 |
| --- | --- | --- | --- |
| V-JEPA 2 | 大规模视频自监督学到的表示能否直接支持理解、预测和规划？ | 百万小时视频预训练；冻结 encoder 后训练 action-conditioned predictor | SSv2 77.3；EK100 Recall@5 39.7；不到 62 小时 DROID 数据后可 zero-shot 控制 Franka |
| V-JEPA 2.1 | V-JEPA 的全局语义强，但 patch feature 为什么不够 dense？ | context loss、deep self-supervision、图像/视频独立 tokenizer、数据与模型扩展 | ADE20K 22.2→47.9 mIoU；NYUv2 0.682→0.307 RMSE；抓取成功率 60%→80% |
| H-JEPA | 单层 latent world model 如何处理长时域规划？ | 每层使用独立 latent space 和更长时间步长；自顶向下产生 subgoal | Visual AntMaze 成功率 18%→73%；更少 planner compute；DROID 上层级模型的离线轨迹 fidelity 更高 |

# 1. JEPA 基础：预测“可预测的抽象”，而不是重建像素

## 1.1 JEPA 的数学对象

给定同一观测的两个相关部分：

- $x$：context，例如保留下来的可见视频 patch、过去若干帧或当前状态；
- $y$：target，例如被 mask 的 patch、未来帧或未来状态；
- $E_\theta$：context encoder；
- $E_{\bar\theta}$：target encoder，通常由 $E_\theta$ 的 exponential moving average（EMA）更新；
- $P_\phi$：predictor，把 context representation 映射到 target representation；
- $m$：mask 位置、时间位置、动作等条件。

JEPA 的一般形式可以整理为：

$$
z_x=E_\theta(x),\qquad
z_y=E_{\bar\theta}(y),\qquad
\hat z_y=P_\phi(z_x,m),
$$

$$
\mathcal L_{\mathrm{JEPA}}
=d\!\left(\hat z_y,\operatorname{sg}(z_y)\right).
\tag{整理形式}
$$

这里 $\operatorname{sg}$ 表示 stop-gradient，$d$ 可以是 $L_1$ 或 $L_2$ 距离。训练时更新 context encoder 和 predictor；target encoder 不直接接收梯度，而是缓慢跟随 context encoder：

$$
\bar\theta\leftarrow \tau\bar\theta+(1-\tau)\theta .
\tag{整理形式}
$$

> **关键不是“在 latent 里做 reconstruction”这么简单，而是 latent 本身也在学习。** encoder 可以主动丢弃不可预测的像素噪声，只保留对目标预测有用的状态变量。

## 1.2 为什么不直接预测像素？

像素空间的下一帧包含大量与决策无关、甚至本质上不可预测的细节，例如纹理、反光、阴影和叶片抖动。pixel-generative world model 必须为这些细节分配容量，并显式表示多模态未来；若用单一 $L_1/L_2$ 重建目标，还容易得到模糊平均。

JEPA 把目标改成 target encoder 给出的 representation：

1. target encoder 决定哪些视觉变化值得保留；
2. predictor 只需预测这些可预测因素；
3. 表征距离可以直接成为规划中的 goal cost；
4. 不必先解码一张图，再从图中重新估计状态。

但这也把问题从“像素是否逼真”转成了“latent 是否保存了规划需要的信息”。如果 encoder 丢掉机器人、深度或局部几何，预测 loss 仍可能很低，规划却会失败。V-JEPA 2.1 的 dense feature 修复和 H-JEPA 的 inverse-dynamics loss，正是在处理这类问题。

## 1.3 collapse 为什么会发生？

如果 encoder 对任何输入都输出同一个常数 $c$，predictor 也输出 $c$，那么：

$$
E_\theta(x)=E_{\bar\theta}(y)=P_\phi(E_\theta(x),m)=c,
$$

预测误差为零，但表示不含任何信息。这是 joint-embedding 方法的 representation collapse。

V-JEPA 采用 stop-gradient 与 EMA teacher 形成非对称更新；H-JEPA 采用 SIGReg，约束 batch 与时间维上的 embedding 分布接近各向同性高斯。两者都在阻止“所有输入映射到同一点”，但**不保证留下的恰好是控制相关变量**。H-JEPA 在场景高度多样的 DROID 上还需要 inverse dynamics，才能避免“只记静态背景、丢掉运动机械臂”的 slow-feature collapse。

## 1.4 JEPA 与相邻范式的区别

| 范式 | 预测目标 | 必须处理的难点 | 对规划的含义 |
| --- | --- | --- | --- |
| MAE / pixel reconstruction | 被 mask 的像素 | 纹理和低层细节 | 表示未必自然形成可用的状态距离 |
| 对比学习 | 正样本靠近、负样本分开 | 负样本定义与 augmentation invariance | 擅长语义，但不直接学习 dynamics |
| 生成式 world model | 下一帧或未来视频的分布 | 多模态生成、解码成本、像素误差 | 可视化直观，但规划成本高 |
| JEPA | target encoder 的 latent | collapse、表示缺失、latent metric 是否可规划 | 可直接在 latent 中 rollout 和计算 goal cost |

# 2. 从 V-JEPA 2 到 H-JEPA：问题是如何逐层暴露的

> 三篇论文不是简单的“模型越来越大”。每一篇都暴露了上一阶段目标函数没有约束到的自由度。

1. **V-JEPA 2：先证明 latent prediction 可以规模化。** action-free 视频学习视觉状态，再用少量带动作机器人视频学习 latent dynamics。
2. **V-JEPA 2.1：只监督 masked token 不够。** 可见 context token 可以退化为全局信息聚合器，而不保存自己的局部位置；因此 dense task 很差。
3. **H-JEPA：单一 latent 和单一时间尺度不够。** 长 horizon 既造成 autoregressive error accumulation，也造成动作搜索空间膨胀；同一个表示还要同时容纳腿部姿态等快变量和位置等慢变量。

# 3. V-JEPA 2：先学视觉世界，再补动作条件

## 3.1 论文概览与资源

- **论文**：V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning
- **作者 / 机构**：Mahmoud Assran 等，FAIR at Meta、Mila / Polytechnique Montréal
- **首次公开**：arXiv v1，2025-06-11
- **PDF**：[alphaXiv](https://www.alphaxiv.org/pdf/2506.09985) ｜ [arXiv](https://arxiv.org/abs/2506.09985)
- **Project / Blog**：[Meta V-JEPA](https://ai.meta.com/research/vjepa/) ｜ [Blog](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks)
- **Code**：[facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)
- **接收信息**：未找到公开会议接收信息；公开条目仍以 arXiv preprint 标注。

## 3.2 两阶段训练：action-free representation 与 action-conditioned dynamics 解耦

![V-JEPA 2 的两阶段训练](./assets/jepa_vjepa2_multistage.png)

**Fig.2｜两阶段各自学什么。** 左侧用互联网图像和视频学习“什么视觉状态值得表示”；右侧冻结 encoder，只用机器人视频训练“动作如何改变这个状态”。这使大量无动作标注的视频负责 representation，小规模机器人轨迹只负责 dynamics。

### 阶段一：mask-denoising in representation space

对完整视频 $y$ 随机丢掉时空 tubelet，得到 masked view $x$。context encoder 只看可见 token；predictor 接收可见表示和携带位置的 mask token，预测被遮区域的 target representation：

$$
\min_{\theta,\phi,\Delta_y}
\left\|
P_\phi\!\left(\Delta_y,E_\theta(x)\right)
-\operatorname{sg}\!\left(E_{\bar\theta}(y)\right)
\right\|_1 .
\tag{V-JEPA 2 Eq.1}
$$

$\Delta_y$ 不携带图像内容，只告诉 predictor “要预测哪个时空位置”。loss **只施加在 masked patches**；$\bar\theta$ 是 $\theta$ 的 EMA。

模型把视频切成 $2\times16\times16$ 的时空 tubelet，并使用分解到时间、高、宽三个轴的 3D-RoPE。论文的主要扩展不是新 loss，而是四项 scaling：

1. 数据从约 200 万视频扩到 VideoMix22M，合计超过 100 万小时；
2. encoder 从 ViT-L 约 3 亿参数扩到 ViT-g 超过 10 亿参数；
3. 训练从 9 万步扩到 25.2 万步；
4. 在 cooldown 阶段逐步提高空间分辨率和视频长度。

### 阶段二：V-JEPA 2-AC 学动作条件 latent dynamics

冻结第一阶段 encoder，把第 $t$ 帧编码为 $z_t=E(x_t)$。约 3 亿参数的 causal predictor 同时读取历史视觉 latent、机器人动作 $a_t$ 和末端执行器状态 $s_t$，预测下一状态：

$$
\mathcal L_{\mathrm{TF}}(\phi)
=\frac{1}{T}\sum_{k=1}^{T}
\left\|
P_\phi\!\left((a_t,s_t,E(x_t))_{t\leq k}\right)
-E(x_{k+1})
\right\|_1 .
\tag{V-JEPA 2 Eq.2}
$$

仅用 teacher forcing 会让训练时永远接触真实 $z_t$，推理时却接触自己的 $\hat z_t$。为降低 exposure bias，论文再加入两步 autoregressive rollout：

$$
\mathcal L_{\mathrm{rollout}}(\phi)
=
\left\|
P_\phi(a_{1:T};s_1,z_1)-z_{T+1}
\right\|_1 ,
\tag{V-JEPA 2 Eq.3}
$$

$$
\mathcal L(\phi)
=\mathcal L_{\mathrm{TF}}(\phi)+\mathcal L_{\mathrm{rollout}}(\phi).
\tag{V-JEPA 2 Eq.4}
$$

实际 rollout loss 使用 $T=2$，只反向穿过一个 recurrent step。这是在收益和训练不稳定性之间的折中，并没有消除长 rollout 的误差累积。

## 3.3 推理：把动作当成优化变量

![V-JEPA 2-AC 的 latent MPC](./assets/jepa_vjepa2_planning.png)

**Fig.7｜不是 policy 直接吐动作，而是 world model 评价动作。** 当前图像与 goal image 经同一个 encoder 得到 $z_k,z_g$。候选动作序列经过 predictor rollout，末状态离 $z_g$ 越近，能量越低。

$$
\mathcal E(\hat a_{1:T};z_k,s_k,z_g)
=
\left\|
P_\phi(\hat a_{1:T};s_k,z_k)-z_g
\right\|_1 ,
\tag{V-JEPA 2 Eq.5}
$$

$$
a_{1:T}^{*}
=\arg\min_{\hat a_{1:T}}
\mathcal E(\hat a_{1:T};z_k,s_k,z_g).
$$

论文用 Cross-Entropy Method（CEM）优化动作序列：从高斯分布采样轨迹，保留低能量 elite，更新每个时间步的均值和方差，重复若干轮。机器人只执行第一步，然后重新观察并规划，即 model-predictive control（MPC）。

这一接口有三个直接含义：

- **任务定义来自 goal image**，无需为 reach、grasp、pick-and-place 分别训练 reward；
- **world model 与搜索器解耦**，同一 predictor 可以换 CEM、gradient planning 或其他 optimizer；
- **表示距离承担 reward 的角色**，因此 encoder 丢掉什么信息，会直接决定 planner 看不见什么误差。

## 3.4 实验如何证明三种能力？

### 视觉理解与预测

- Something-Something v2：77.3 top-1，说明表示能捕获细粒度运动；
- EPIC-KITCHENS-100 action anticipation：39.7 Recall@5，相对此前最佳结果提高约 44%；
- 与 8B LLM 对齐后，在 PerceptionTest 达 84.0、TempCompass 达 76.9，说明 action-free encoder 可迁移到视频问答。

这些指标分别测 classification、future action anticipation 和语言对齐，不能把数值直接横向比较；共同证据是同一 frozen / pretrained representation 能支持不同 probe。

### zero-shot 机器人规划

V-JEPA 2-AC 只在约 2.3 万条、少于 62 小时的 DROID 轨迹上训练，部署到两个训练中未出现的实验室、两台 Franka：

| 方法 | Reach | Grasp：杯 / 盒 | Reach with object：杯 / 盒 | Pick-and-place：杯 / 盒 |
| --- | ---: | ---: | ---: | ---: |
| Octo | 100% | 15% / 0% | 15% / 70% | 15% / 10% |
| V-JEPA 2-AC | 100% | 65% / 25% | 75% / 75% | 80% / 65% |

表中是两个实验室结果的平均值，每项 10 次试验。它证明 latent MPC 在这组目标图像任务上优于该 Octo fine-tuning baseline，但不等于普适地优于行为克隆 VLA：任务范围、动作接口和 baseline 训练设置都很具体。

与 Cosmos action-conditioned video model 相比，单张 RTX 4090 上：

| 方法 | 每步规划 | Reach | Grasp：杯 / 盒 | Pick-and-place：杯 / 盒 |
| --- | ---: | ---: | ---: | ---: |
| Cosmos | 4 min | 80% | 0% / 20% | 0% / 0% |
| V-JEPA 2-AC | 16 s | 100% | 60% / 20% | 80% / 50% |

这项结果支持“直接在 latent 中预测比生成视频更适合搜索”，但不能把速度差全部归因于 JEPA objective：两者模型规模、采样器和训练成熟度也不同。

## 3.5 局限：V-JEPA 2 解决的是短程、视觉目标驱动的规划

1. **相机坐标歧义**：没有显式标定，模型必须从单目画面推断 Cartesian action axis；论文实际人工尝试相机位置后才找到稳定设置。
2. **长 horizon**：autoregressive prediction error 会累积，动作序列搜索空间也随 horizon 快速增长；pick-and-place 仍依赖人工提供多个中间 goal image。
3. **gripper timing**：失败常来自过早闭合或运输中张开，表示距离并不天然提供离散接触事件的好 cost。
4. **不是纯 action-free 控制学习**：互联网视频预训练不需要动作，但 V-JEPA 2-AC 仍需要带动作的 DROID 数据。

# 4. V-JEPA 2.1：让每个 patch 对自己的位置负责

## 4.1 论文概览与资源

- **论文**：V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning
- **作者 / 机构**：Lorenzo Mur-Labadia 等，FAIR at Meta、Universidad de Zaragoza
- **公开版本**：2026-03 发布；本文解析 PDF 为 arXiv v3（2026-06-11）
- **PDF**：[alphaXiv](https://www.alphaxiv.org/pdf/2603.14482) ｜ [arXiv](https://arxiv.org/abs/2603.14482)
- **Code**：[facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)
- **Conference**：[ECCV 2026 Poster](https://eccv.ecva.net/virtual/2026/poster/4392)

## 4.2 失败模式：visible token 变成了“免费 register”

V-JEPA 2 的 Eq.1 只监督被 mask 的位置。predictor 虽然也输出 visible context token 对应的表示，但这些输出不进入 loss。因此 context token 不必忠实表示自己的 patch；它们可以充当全局信息缓存，帮助预测别处，却让局部空间信息难以线性读出。

证据是 frozen V-JEPA 2 在：

- ADE20K semantic segmentation 只有 22.2 mIoU；
- NYUv2 depth estimation 为 0.682 RMSE；
- PCA patch map 呈碎片化，而不是物体边界一致的区域。

> **V-JEPA 2.1 的核心判断**：dense feature 不是“规模足够大后自然出现”的副产品；必须让 visible token 也为自己的时空位置承担预测误差。

## 4.3 Dense Predictive Loss

![V-JEPA 2.1 结构](./assets/jepa_vjepa21_architecture.png)

**Fig.4｜V-JEPA 2.1 的监督流。** 上路 x-encoder 只接收 visible token；下路 EMA y-encoder 接收完整输入。红色 prediction loss 监督 masked token，蓝色 context loss 监督 visible token；两种 loss 都在多个 encoder depth 上计算。

原始 masked-token loss 是：

$$
\mathcal L_{\mathrm{predict}}
=\frac{1}{|\mathcal M|}
\sum_{i\in\mathcal M}
\left\|
P_\phi(E_\theta(x),\Delta_y)_i
-\operatorname{sg}(E_{\bar\theta}(y)_i)
\right\|_1 .
\tag{V-JEPA 2.1 Eq.1}
$$

V-JEPA 2.1 对 context index 集合 $\mathcal C$ 增加：

$$
\mathcal L_{\mathrm{ctx}}
=\frac{1}{|\mathcal C|}
\sum_{i\in\mathcal C}
\lambda_i
\left\|
P_\phi(E_\theta(x),\Delta_y)_i
-\operatorname{sg}(E_{\bar\theta}(y)_i)
\right\|_1 ,
\tag{V-JEPA 2.1 Eq.2}
$$

$$
\mathcal L_{\mathrm{dense}}
=\mathcal L_{\mathrm{predict}}+\mathcal L_{\mathrm{ctx}}.
$$

若所有 visible token 都用很大的固定权重，模型可以直接复制 context feature，dense task 上升但全局 action recognition 急剧下降。作者因此让距离 mask 越近的 context token 权重越高：

$$
\lambda_i
=\frac{\lambda}
{\sqrt{d_{\min}(i,\mathcal M)}} .
\tag{V-JEPA 2.1 Eq.3}
$$

$d_{\min}(i,\mathcal M)$ 是 context token $i$ 到最近 masked token 的时空 block 距离。这个权重把监督集中到 mask 边界附近：模型既不能完全无视 visible token 的局部含义，又不会让“复制所有可见输入”压倒真正的预测任务。训练还对 $\lambda$ 做 warmup，以降低早期优化不稳定。

## 4.4 Deep Self-Supervision 为什么能补回 global semantics？

只加 context loss 时，ADE20K 从 22.2 升到 33.8 mIoU，但 SSv2 从 72.8 降到 62.5。说明强局部约束可能让网络过度服务低层对应关系。

V-JEPA 2.1 从三个中间 block 和最终 block 取出 representation：

1. 沿 channel 维拼接四层特征；
2. 用轻量 MLP 融合并降维；
3. predictor 产生对应四个深度的输出；
4. 每一层都计算 $\mathcal L_{\mathrm{predict}}$ 与 $\mathcal L_{\mathrm{ctx}}$。

多层目标让局部信息不必只停留在浅层，同时让不同深度都接到直接训练信号。加上 deep self-supervision 后，ADE20K 继续升到 38.6，SSv2 恢复到 72.1。

## 4.5 图像与视频为什么需要不同 tokenizer？

共享 transformer 不等于输入端也必须共享。V-JEPA 2.1 使用：

- 图像：2D convolutional patch embedding；
- 视频：3D convolutional tubelet embedding；
- 两者加 modality embedding，再送进同一个 encoder。

如果把静态图像复制成伪视频交给 3D tokenizer，时间维的 inductive bias 与计算都不自然。独立 tokenizer 让模型原生吸收 1.42 亿张图像与 VideoMix22M 视频，同时共享高层 representation space。

## 4.6 ablation：收益不是单纯来自扩大模型

![V-JEPA 2.1 逐项消融](./assets/jepa_vjepa21_ablation.png)

**Fig.5｜横轴是逐步加入的训练设计；左纵轴是 ADE20K mIoU，越高越好；右纵轴是 SSv2 accuracy，越高越好。** context loss 首先换来 dense 表示，但牺牲 global recognition；deep self-supervision 修复这一 trade-off；之后的数据、tokenizer、模型和高分辨率 cooldown 继续共同扩展。

| 累积配置 | IN1K Acc. | SSv2 Acc. | NYUv2 RMSE ↓ | ADE20K mIoU ↑ |
| --- | ---: | ---: | ---: | ---: |
| V-JEPA 2 | 82.2 | 72.8 | 0.682 | 22.2 |
| + Context loss | 72.6 | 62.5 | 0.474 | 33.8 |
| + Deep self-supervision | 80.8 | 72.1 | 0.463 | 38.6 |
| + VisionMix163M | 81.6 | 72.6 | 0.418 | 40.8 |
| + Multi-modal tokenizer | 81.6 | 72.6 | 0.415 | 41.4 |
| + ViT-G scaling | 84.8 | 76.1 | 0.365 | 47.1 |
| + High-resolution cooldown | 85.5 | 77.7 | 0.307 | 47.9 |

这张表支持两层结论：

- **机制结论**：context loss 与 deep self-supervision 在 ViT-L 阶段就产生明显变化，不是参数量的伪影；
- **最终 SOTA 结论**：47.9 / 77.7 是 loss、数据、模型和分辨率的累积结果，不能只归因于 dense loss。

## 4.7 对 world model 和机器人的实际收益

V-JEPA 2.1 沿用同一个 24-layer、约 3 亿参数的 action-conditioned predictor 和 DROID 训练设置，只替换视觉 encoder：

| Encoder / planner | Reach | Grasp | Pick-and-place |
| --- | ---: | ---: | ---: |
| V-JEPA 2，horizon 1 | 100% | 60% | 80% |
| V-JEPA 2.1，horizon 1 | 100% | 70% | 80% |
| V-JEPA 2.1，horizon 8 | 100% | 80% | 80% |

这里每类 10 个任务。“20% improvement”指抓取成功率从 60% 到 80%的 **20 个百分点**，不是相对提升 20%。深度和局部几何改善让较长 rollout 首次带来收益；但 pick-and-place 没提升，失败已从空间理解转移到 gripper action timing。

在 open-loop navigation 中，V-JEPA 2.1 latent 让 diffusion planner 只需 8 个 denoising steps，而原 SD-VAE 方案至少 128 步；平均规划时间从 103.2 秒降到 10.6 秒，同时平均 ATE 从 3.032 降到约 2.99。需要注意，这项实验会在导航数据上 fine-tune encoder，并额外训练 CDiT world model，不是 frozen encoder 的 zero-shot 对比。CDiT 预测 clean representation 而非 noise，并使用 DDIM，以免在至少高 80 倍的 embedding 维度中加噪后离开 data manifold。

## 4.8 局限

1. **dense 与 global 的冲突没有被理论消除**：权重、warmup 和多层监督是经验配方。
2. **最终增益混合了多种变量**：ViT-G、VisionMix163M 与高分辨率 cooldown 都贡献显著算力。
3. **latent 维度给 generative planner 带来困难**：高维表示不是所有下游 dynamics model 都容易拟合。
4. **机器人证据仍小**：每项 10 次，单台 table-top Franka；20 个百分点应视为有价值但方差较大的信号。

# 5. H-JEPA：把“预测更远”变成新的 latent level

## 5.1 论文概览与资源

- **论文**：H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning
- **作者 / 机构**：Wancong Zhang、Basile Terver、Michael Rabbat、Yann LeCun、Randall Balestriero；NYU、AMI、INRIA Paris、Brown University
- **公开版本**：arXiv v1，2026-10-05
- **PDF**：[alphaXiv](https://www.alphaxiv.org/pdf/2610.06805) ｜ [arXiv](https://arxiv.org/abs/2610.06805)
- **Project**：[h-jepa.com](https://h-jepa.com/)
- **Code**：[kevinghst/H-JEPA](https://github.com/kevinghst/H-JEPA)
- **接收信息**：未找到已确认的公开会议接收信息；第三方对 ICLR 2027 的预测不是接收结果。

## 5.2 单层 world model 的两个长时域瓶颈

1. **时间瓶颈**：预测 100 个细步会累积 100 次误差，planner 还要在更高维的动作序列中搜索。
2. **表示瓶颈**：低层 dynamics 需要腿部姿态、接触等快变量；“是否接近目标”常只关心位置和慢变量。一个 latent distance 很难同时做好两件事。

HWM 已经使用多 horizon predictor，但它们共享一个 latent space，只解决部分时间分解。H-JEPA 的关键增量是：**每个时间尺度都有自己的 encoder、action encoder、predictor 和 latent metric。**

## 5.3 如何构造多层状态与动作？

![H-JEPA 的多尺度训练](./assets/jepa_hjepa_training.png)

**Fig.2｜左侧构造层级，右侧逐层训练。** 示例中 $s_2=2,w_2=1$：第二层每隔两个第一层状态取一个抽象状态，但聚合两个低层 action，因为它必须描述这整个跨步转移。

第一层：

$$
z_t^{(1)}=E^{(1)}(o_t),\qquad
a_t^{(1)}=A^{(1)}(a_t).
$$

对第 $\ell$ 层，stride $s_\ell$ 控制上层相邻状态相隔多少个下层 step，window $w_\ell$ 控制每个上层状态汇总多长的下层状态窗口：

$$
z_t^{(\ell)}
=E^{(\ell)}
\left(
z_{t s_\ell:t s_\ell+w_\ell}^{(\ell-1)}
\right),
$$

$$
a_t^{(\ell)}
=A^{(\ell)}
\left(
a_{t s_\ell+w_\ell-1:(t+1)s_\ell+w_\ell-1}^{(\ell-1)}
\right).
\tag{H-JEPA Eq.1}
$$

论文实验统一使用 $w_\ell=1$，所以上层 state encoder 是 pointwise；但 action encoder 仍聚合 $s_\ell$ 个动作，因为一个上层转移跨越了完整 stride。

每层 predictor $F^{(\ell)}$ 根据过去状态和动作预测下一 latent：

$$
\mathcal L_{\mathrm{pred}}^{(\ell)}
=\frac{1}{c_\ell}
\sum_{\tau=1}^{c_\ell}
\left\|
F^{(\ell)}
\left(z_{1:\tau-1}^{(\ell)},a_{1:\tau-1}^{(\ell)}\right)
-z_{\tau+1}^{(\ell)}
\right\|_2^2 .
\tag{H-JEPA Eq.2}
$$

为防止每层 collapse，把 batch 与时间上的 $n$ 个 $D$ 维表示组成
$Z^{(\ell)}\in\mathbb R^{n\times D}$，加入 SIGReg：

$$
\mathcal L^{(\ell)}
=\mathcal L_{\mathrm{pred}}^{(\ell)}
+\lambda_\ell\operatorname{SIGReg}(Z^{(\ell)}).
\tag{H-JEPA Eq.3}
$$

所有层端到端联合训练，上层 loss 的梯度会流过下层 encoder。越高层必须跨越越长时间预测，于是无法稳定预测的快变量会自然被丢弃；慢变量若对长程预测稳定，则被保留。

## 5.4 自顶向下规划：上层 rollout 变成下层 subgoal

![H-JEPA 分层规划](./assets/jepa_hjepa_planning.png)

**Fig.3｜两层例子。** 第二层在抽象空间里对最终 goal 做长程规划；它的第一个 predicted latent 成为第一层 subgoal。第一层不必一次搜索到最终目标，只需完成较短的局部动作序列。

最高层先优化 macro-action，使 rollout 终点接近 goal：

$$
a_{0:H_L-1}^{(L),*}
=
\arg\min_{a_{0:H_L-1}^{(L)}}
\left\|
\hat z_{H_L}^{(L)}-g^{(L)}
\right\|_2^2 .
\tag{H-JEPA Eq.4}
$$

然后第 $\ell+1$ 层的 predicted states 变成第 $\ell$ 层 subgoal。为在同一空间比较，第 $\ell$ 层的细粒度预测先经 $E^{(\ell+1)}$ 投影：

$$
\tilde z_i^{(\ell+1)}
=E^{(\ell+1)}
\left(
\hat z_{i s_{\ell+1}:i s_{\ell+1}+w_{\ell+1}}^{(\ell)}
\right).
\tag{H-JEPA Eq.5}
$$

下层优化 terminal subgoal，并可用 $\beta$ 约束中间 subgoal：

$$
\begin{aligned}
a_{0:H_\ell-1}^{(\ell),*}
=\arg\min_{a_{0:H_\ell-1}^{(\ell)}}
\Bigg[
&\left\|
\tilde z_{K_{\ell+1}}^{(\ell+1)}
-\hat z_{K_{\ell+1}}^{(\ell+1),*}
\right\|_2^2\\
&+\beta\sum_{i=1}^{K_{\ell+1}-1}
\left\|
\tilde z_i^{(\ell+1)}
-\hat z_i^{(\ell+1),*}
\right\|_2^2
\Bigg].
\end{aligned}
\tag{H-JEPA Eq.6}
$$

closed-loop 时通常只追第一个 subgoal，即 $K_{\ell+1}=1$；重新观察后再从顶层规划。这里的收益来自两个不同机制：

- **temporal decomposition**：把长动作序列切成多个短搜索问题；
- **representation hierarchy**：在更抽象的 latent 中计算 goal distance，让 cost 更接近真正的任务进度。

## 5.5 为什么高层 latent 会成为更好的 cost？

Visual AntMaze 中，level-1 distance 在离目标较远时几乎是平的，gradient planner 缺少方向；higher-level distance 沿迷宫走廊平滑变化。作者固定 level-1 dynamics 和 planner，只更换计算 goal cost 的 latent space：

| 模型深度 | 原生 L1 cost | 最佳 higher-level projection cost | 完整 hierarchical planning |
| --- | ---: | ---: | ---: |
| 2 levels | 23.3% | 31.3%（L2） | 39.3% |
| 3 levels | 16.7% | 22.0%（L3） | 73.3% |
| 4 levels | 10.0% | 26.7%（L4） | 63.3% |

单层 LeWM 为 $18.0\%$。higher-level projection 在不生成 subgoal 时已能提升，证明抽象 cost 本身有贡献；完整三层从 22.0% 再升到 73.3%，说明 temporal decomposition 也不可替代。

## 5.6 主要结果：层数不是越多越好

![H-JEPA 的规划性能与层数](./assets/jepa_hjepa_results.png)

**Fig.6｜上排横轴是每 episode 的 planner TFLOPs、纵轴是 success rate；下排横轴是层数。** FourRoom、AntMaze 和 Cube 中层级通常改善 success–compute frontier；Push-T 在三层后退化，因为短 episode 使高层训练可用 transition 大幅减少。

关键结果：

- Visual AntMaze：flat LeWM 约 18%，三层 H-JEPA 约 73%；
- FourRoom：三层接近 100%，明显高于相同预算的 flat planner；
- OGBench Cube：层级有中等收益；
- Push-T：两层最好，三、四层反而下降。

因此不能把 hierarchy 当成无条件 scaling law。高层 stride 会丢训练样本：Push-T 三层每 epoch 只保留 flat baseline 的 58% transition，四层只保留 14%。当任务本来就短、没有明显 timescale separation 时，多一层只是数据和优化负担。

## 5.7 DROID：为什么还需要 inverse dynamics？

![H-JEPA 在 DROID 上的 IDM 与计算量消融](./assets/jepa_hjepa_droid.png)

**Fig.9｜左侧对比固定场景 Cube 与跨 episode 改变场景、光照、相机和物体的 DROID；右上是 IDM / hierarchy 消融，右下是 fidelity–compute frontier。** 纯 prediction objective 在 DROID 上优先记住稳定的场景 identity，忽略难预测的机械臂运动，形成 slow-feature collapse。

H-JEPA 用相邻状态反推动作：

$$
\mathcal L_{\mathrm{idm}}^{(\ell)}
=\frac{1}{T-1}
\sum_{t=1}^{T-1}
\frac{1}{d_a}
\left\|
I^{(\ell)}
\left(z_t^{(\ell)},z_{t+1}^{(\ell)}\right)
-\operatorname{sg}\!\left(a_t^{(\ell)}\right)
\right\|_2^2 .
\tag{H-JEPA Eq.8}
$$

这项 loss 迫使 latent 保存“哪些状态变化与动作有关”。对上层，目标是 Eq.1 聚合出的 macro-action，而不是原始 action；target 被 detach，梯度只通过两个 state representation 回到 encoder。

DROID 没有 simulator，论文采用离线 Fréchet fidelity：

$$
\operatorname{fidelity}
=
\frac{d_F(0,\tilde p)-d_F(p,\tilde p)}
{d_F(0,\tilde p)} .
\tag{H-JEPA Eq.7}
$$

$p$ 是计划的累计末端路径，$\tilde p$ 是 expert 路径，$0$ 是完全不动的路径。0% 等于不动，100% 等于 expert，负值比不动更差。无 IDM 时接近 0；加 IDM 的单层约 34%，HWM 两层约 35%，H-JEPA 两层约 40%，且在更低 planner compute 下达到更高 fidelity。

但这个结果仍是 **offline open-loop proxy**。Fréchet path similarity 不验证真实接触、抓取成功或 closed-loop recovery；论文也明确把真实机器人闭环验证留作后续工作。

## 5.8 局限与隐含假设

1. **固定 stride / window**：真实任务的事件长度可变，固定 $s_\ell$ 未必对齐语义阶段。
2. **latent Euclidean distance 被当作任务进度**：没有理论保证；AntMaze 有效，Push-T / Cube 的 abstract cost 就没有一致收益。
3. **gradient planning 成本仍高**：层级降低搜索成本，但不是 feed-forward policy。
4. **DROID 只做离线 fidelity**：不能据此断言真实机器人成功率会同幅提高。
5. **层级训练丢数据**：短 episode 到高层后可用 clip 数骤减。
6. **需要动作标注**：当前 H-JEPA 是 action-conditioned hierarchy，还没有从纯互联网视频学出可执行高层动作。

# 6. 三篇论文放在一起：JEPA 真正学到的是什么？

## 6.1 三种“保留信息”的约束

| 约束 | 强迫 latent 保留什么 | 不加时的失败 |
| --- | --- | --- |
| masked latent prediction | 能从 context 推断的语义与动态 | 没有视觉预测能力 |
| context loss | 每个 visible patch 的局部空间身份 | token 变全局 register，depth / segmentation 差 |
| inverse dynamics | 与动作导致的状态变化有关的信息 | 多样场景中只记背景，丢掉机械臂 |
| higher-level long-stride prediction | 长时间仍可预测的慢变量 | 单层同时混合快、慢变量，goal cost 不平滑 |

这说明“预测未来会自动得到完整世界状态”是不成立的。prediction objective 更准确的归纳偏置是：

> 在给定 horizon、数据分布、predictor 容量和 regularizer 后，保留最容易降低预测误差的信息。

因此：

- horizon 改变，会改变“什么可预测”；
- scene diversity 改变，会改变背景和 agent 谁更容易预测；
- loss 落在哪些 token / layer 上，会改变局部与全局信息如何分布；
- 动作条件与 inverse dynamics 决定 latent 是否把 controllable factor 单独表示出来。

## 6.2 representation 与 dynamics 应不应该解耦？

V-JEPA 2 / 2.1 的路线是先大规模训练视觉 encoder，再冻结它训练 action predictor。优势是：

- action-free 视频可扩到百万小时；
- representation 可复用于分类、VQA、depth、tracking 和不同 world model；
- 机器人数据只训练较小的 dynamics 模块。

H-JEPA 则强调 end-to-end：上层 objective 的梯度能重塑下层 representation，使表示适合规划。优势是任务动力学与 cost geometry 更一致，但训练数据规模和跨域复用更受限。

更合理的工程组合可能是：

1. 用 V-JEPA 2.1 级别的 action-free 预训练初始化低层视觉 encoder；
2. 用机器人 action data 训练 end-to-end hierarchical dynamics；
3. 保留 context / dense supervision，避免上层规划微调破坏局部几何；
4. 加 IDM 或 controllability objective，确保 agent state 不被背景淹没；
5. 再蒸馏 planner 到快速 policy，降低线上迭代搜索延迟。

这是一条研究推论，不是三篇论文已经共同验证的完整系统。

## 6.3 与 VLA 的关系

JEPA world model 不等于 VLA policy：

- VLA 学 $a_t\sim\pi(a_t\mid o_{\leq t},\text{language})$，一次前向直接生成 action；
- JEPA world model 学 $z_{t+1}\sim F(z_{\leq t},a_{\leq t})$，再通过搜索选择 action。

它们可以互补：

1. VLA 产生候选 action chunk，JEPA rollout 负责筛选；
2. JEPA planner 生成高质量 trajectory，再蒸馏给 VLA；
3. language goal 对齐到 H-JEPA 高层 latent，上层负责语义 subgoal，低层 VLA 执行；
4. JEPA prediction error / goal distance 可成为 critic 或 safety filter 的输入。

最大的接口难点是 language goal 与视觉 latent metric 的对齐，以及 planner 是否能在机器人控制周期内完成搜索。

# 7. 如何读这些实验，而不过度外推？

| 结论 | 证据强度 | 边界 |
| --- | --- | --- |
| JEPA 表示可规模化到强视频理解 | 强：多个冻结特征 benchmark | 不等于生成式理解或因果建模 |
| latent planning 比像素视频生成更高效 | 中等：同任务 Cosmos 对比差距大 | 模型规模与 sampler 不完全受控 |
| context supervision 改善 dense feature | 强：机制消融和线性 probe 一致 | 最终 SOTA 还依赖规模与数据 |
| dense feature 改善抓取 | 中等：60%→80%，空间失败减少 | 每项仅 10 次，pick-and-place 未提升 |
| representation hierarchy 改善 AntMaze | 强：cost-only 与完整 hierarchy 两层消融 | Push-T 反例说明不是普适收益 |
| H-JEPA 可用于真实机器人 | 初步：DROID 离线 fidelity | 尚无真实机器人 closed-loop 成功率 |

# 8. 对后续研究与工程实践的启发

## 8.1 研究问题

1. **自适应时间抽象**：用 event boundary 或 uncertainty 学习可变 stride，而不是人工固定 $s_\ell$。
2. **controllability-aware representation**：把 IDM 从辅助 loss 扩展到区分可控、不可控 latent factor。
3. **不确定性 world model**：当前确定性 latent rollout 难表达多种可行未来，长程搜索需要分布式预测。
4. **语言化高层 goal**：让 H-JEPA 高层 latent 与语言或任务图对齐，而不是只能接 goal image。
5. **planning-to-policy distillation**：训练时用慢 planner，部署时用 action policy，并保留 world model 做校验和 recovery。
6. **真实闭环层级验证**：H-JEPA 的核心收益必须在接触丰富、长程、可恢复的真实机器人任务上验证。

## 8.2 复现时最该监控什么？

- **representation rank**：只看 prediction loss 无法发现 collapse；
- **agent / object probe**：分别线性探测背景、机器人、物体、深度和位置；
- **rollout horizon curve**：误差随 horizon 的增长，而非只报 one-step loss；
- **goal-cost monotonicity**：沿 expert trajectory，latent distance 是否总体下降；
- **每层有效样本数**：stride 后还剩多少训练 transition；
- **planning success–compute frontier**：成功率必须与采样数、迭代数、TFLOPs 和 wall-clock 一起报告；
- **真实闭环失败类别**：空间估计、gripper timing、接触、camera shift、搜索失败应分开统计。

# 9. 总结

> JEPA 的价值不只是“省掉 decoder”，而是允许模型通过 prediction horizon 和目标函数选择抽象层级；它的风险也来自同一件事——模型可能选择了最容易预测、却不是控制最需要的信息。

- V-JEPA 2 证明了 action-free 大规模视频预训练可以成为 latent world model 的视觉底座，并用少量机器人轨迹补上 action-conditioned dynamics。
- V-JEPA 2.1 证明只监督 masked token 会牺牲局部空间结构；visible-token context loss 与 deep self-supervision 能同时恢复 dense 和 global feature。
- H-JEPA 证明长程规划不仅需要更长 predictor，还需要不同时间尺度的独立 latent space 和 top-down subgoal；但 hierarchy 只在任务确有时间尺度分离、且高层仍有足够数据时有效。

三篇论文共同给出的最重要方法论是：**不要只问 world model 的 prediction loss 是否下降，而要逐项检查 latent 是否保存了空间、动作、目标距离和跨时间尺度规划真正需要的信息。**

# 10. PDF 解析与图表抽取自检

<details>
<summary>展开查看</summary>

- 已完整读取三份 PDF：V-JEPA 2（48 页）、V-JEPA 2.1（37 页）、H-JEPA（40 页）。
- 已识别标题、作者、摘要、章节、公式、Figure 与 Table，并非仅基于摘要撰写。
- 本页裁取：V-JEPA 2 Fig.2 / Fig.7；V-JEPA 2.1 Fig.4 / Fig.5；H-JEPA Fig.2 / Fig.3 / Fig.6 / Fig.9。
- 所有 PNG 均只保留图体、坐标轴、legend、panel 标号和图内短标签；已移除 PDF 英文 caption 与周围正文。
- V-JEPA 2 robot manipulation、V-JEPA 2.1 recipe ablation、H-JEPA cost-space ablation 等结果已复刻为 Markdown 表格。
- 关键公式使用 MathJax，标注原论文 Equation 编号；跨论文统一表达处标记为“整理形式”。
- 已检查公式中无裸露的比较符号，并统一使用 $z_{1:t-1}$ 表示历史索引。
- 已核验 Project / Code：V-JEPA 2 与 2.1 共用官方代码库；H-JEPA 有 project page 与公开代码。
- 公开接收信息：V-JEPA 2.1 为 ECCV 2026 Poster；V-JEPA 2 与 H-JEPA 未找到已确认会议接收信息。

</details>

## 索引信息

- 分类：RL 世界模型
- 领域：视频自监督、latent world model、机器人规划、表征学习
- 标签：JEPA、V-JEPA 2、V-JEPA 2.1、H-JEPA、MPC、hierarchical planning、dense feature
