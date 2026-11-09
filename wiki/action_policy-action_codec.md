> ActionCodec 的核心结论是：好的 action tokenizer 不应只追求动作重构误差低，而要把离散 token 当作 VLA 的监督标签来设计——相近动作应给出稳定 token，容量不能过剩，token 要和视觉语言上下文对齐，并尽量减少 token 间依赖。

# 论文概览

来源：`raw/ActionCodec What Makes for Good Action Tokenizers.pdf`

论文：**ActionCodec: What Makes for Good Action Tokenizers**  
作者：Zibin Dong, Yicheng Liu, Shiduo Zhang, Baijun Ye, Yifu Yuan, Fei Ni, Jingjing Gong, Xipeng Qiu, Hang Zhao, Yinchuan Li, Jianye Hao  
机构：Knowin AI、Tsinghua University、Tianjin University、Fudan University、Shanghai Innovation Institute  
首次公开：2026-02-17（arXiv v1；PDF 标注 Preprint, February 18, 2026）

- [arXiv](https://arxiv.org/abs/2602.15397)
- [PDF](https://arxiv.org/pdf/2602.15397)
- [GitHub](https://github.com/ZibinDong/actioncodec)
- [Hugging Face 模型](https://huggingface.co/ZibinDong/ActionCodec-Base)
- 未找到独立 Project Page、OpenReview 或公开会议接收信息。

**一句话贡献**：论文把 action tokenizer 从“动作压缩器”重新定义成“VLA 的 proxy supervision target”，用信息论拆解什么样的 token 更容易被 VLM 学会，再把这些原则实现为 Perceiver + VQ/RVQ + 跨模态对比学习 + embodiment soft prompt 的 ActionCodec。

**主要结果**：

- SmolVLM2-2.2B 不做 robotics pre-training，仅用原生 AR fine-tuning，在 LIBERO 达到 **95.5%**；
- 加入 Block-wise Autoregression（BAR）后达到 **97.4%**；
- 5k steps 时达到 **89.5%**，FAST 同期为 **38.6%**；
- 1 秒动作只需 16 tokens，LIBERO 吞吐量达到 **22 action/s**，高于对比 tokenizer；
- 在 SO100 与 xArm 真实机器人上验证了 co-training、预训练和跨 embodiment action retargeting。

![](assets/actioncodec_fig1_overview.png)

**Fig.1｜设计原则与训练效率。** 上半部分概括四项原则：高 overlap rate、小词表与 token budget、视觉语言对齐、token 独立；下半部分显示 ActionCodec 在训练早期已经显著领先 FAST、MiniVLA VQ、VQ-VLA、binning 与 string。这里最值得看的是 **5k steps：89.5% vs. FAST 38.6%**，说明差距不仅是最终精度，也来自监督目标更容易优化。

# 背景：action tokenizer 为什么不能只看重构误差？

原生 AR VLA 把未来连续动作

\[
A \in \mathbb{R}^{T \times D}
\]

编码成离散 token 序列

\[
C=[c_1,\ldots,c_n],\qquad c_k \in \{1,\ldots,S\},
\]

再让 VLM 根据视觉 \(V\) 和语言 \(L\) 做 next-token prediction：

\[
\pi_\theta(C\mid V,L)=\prod_{k=1}^{n}p_\theta(c_k\mid V,L,c_{1:k-1}).
\]

其中：

- \(T\)：动作时间步数；
- \(D\)：每步动作维度；
- \(n\)：每个 action chunk 的 token budget；
- \(S\)：离散词表 / codebook 大小。

传统 tokenizer 主要优化 \(A\rightarrow C\rightarrow \hat A\) 的重构误差。但 **decoder 能重构，不等于 VLM 容易从图像和语言预测 token**。两个 tokenizer 即使 L1/L2 重构误差相近，仍可能制造完全不同的监督难度：

| 现象 | 重构视角 | VLA 优化视角 |
| --- | --- | --- |
| 相近动作落到不同 code | decoder 仍可能重构正确 | 相似观察对应冲突标签，梯度噪声大 |
| token / 词表过多 | 容量大、误差更低 | 更容易编码抖动与数据捷径，过拟合 |
| token 主要依赖前序 token | AR likelihood 可能更高 | 模型忽略当前图像与指令，错误会传播 |
| token 与任务语义无关 | 不妨碍动作 autoencoding | VLM 很难建立物体、指令与 action token 的映射 |

> 论文真正优化的对象不是 codec 本身，而是 **codec 生成的标签是否构成稳定、紧凑、可由多模态上下文预测的学习目标**。

# 核心问题与关键术语

## 四项设计原则先钉死

| 概念 | 是什么 | 为什么需要 | ActionCodec 怎么做 |
| --- | --- | --- | --- |
| **Overlap Rate（OR）** | 时间上高度重叠、物理动作相近的相邻 chunk，经对齐后得到相同离散 token 的比例；是局部 token 稳定性的经验代理 | OR 低意味着轻微抖动就跨越量化边界，相似观察会出现冲突标签 | TCL / CLIP 对比目标把相邻或语义相关动作拉近；最终 OR 约 72% |
| **Token budget \(n\)** | 一个 action chunk 用多少 token 表示 | 太大增加 AR 长度和监督容量，容易记高频噪声；太小则丢失动作细节 | 实验选择 \(n=16\) |
| **Vocabulary size \(S\)** | 单层 VQ codebook 的 code 数 | 过大使分类面更复杂并增加冗余；过小限制重构 | 实验选择 \(S=2048\) |
| **Vision-language alignment** | token 与当前图像、指令之间的互信息 | 让模型根据环境决定动作，而非仅沿用历史 token 语法 | 加 CLIP-style action-language loss；TCL 提供时间语义结构 |
| **Residual grammar** | 给定 \(V,L\) 后，当前 token 仍可从前序 token 获得的信息 | 过强会使 AR policy 依赖历史 token，早期错误向后传播 | Perceiver 只做 cross-attention，去掉 token-token self-attention |
| **Embodiment soft prompt** | 每种机器人一组可学习 query embedding | 共享通用动作先验，同时保留关节定义、频率等硬件差异 | embodiment ID embedding + timestamp Fourier embedding |
| **RVQ post-training** | 主 VQ 学稳定 token 后，再用 residual codebook 精修残差 | 避免直接训练 RVQ 把 OR 降到 20% 以下 | 冻结 encoder 和第一层 codebook，只训练 residual codebooks / decoder |

这里的 **overlap** 不是注意力窗口重叠。它衡量的是：连续轨迹中相邻 chunk 本来共享大部分物理过程，tokenizer 是否也给它们稳定、相似的离散表示。论文没有在正文给出独立的 OR 闭式公式，而是把它作为 Artifact Entropy 的可测 proxy。

## 与 OAT 的问题定义有什么不同？

[[action_policy-oat]] 与 ActionCodec 都反对“只做高保真压缩”，但两者重点不同：

| 维度 | OAT | ActionCodec |
| --- | --- | --- |
| 首要问题 | 怎样让 token 适合从左到右、可随时提前停止的 AR generation | 怎样让 token 成为稳定、低歧义、可从视觉语言预测的监督标签 |
| 量化 | FSQ，典型配置 8 tokens、词表 1000 | learned VQ，默认 16 tokens、codebook 2048；后接 RVQ post-training |
| 核心结构 | nested dropout + causal register attention | Perceiver cross-attention + TCL / CLIP + soft prompt |
| token 关系 | **主动有序**：前 token 粗、后 token 精，形成 prefix dependency | **主动独立**：减少 residual grammar 和错误传播 |
| 解码性质 | 强调任意 token prefix 都能解码，支持 anytime inference | 固定 token budget；主要强调训练效率、闭环表现和跨 embodiment |
| 主要风险 | 短 prefix 缺少精细控制；ordering 学不好 | 独立 token 不提供天然 coarse-to-fine 前缀；VQ 边界仍可能不稳定 |

这不是简单的“谁对谁错”。OAT 优化的是 **progressive / anytime decoding**，因此有意建立顺序；ActionCodec 研究的是普通 AR VLA 中的 **监督可学习性与闭环鲁棒性**，实验发现强 token 依赖会诱发 temporal hallucination。两篇论文共同提示：token 间结构必须服务于部署目标，不能默认“更强的 AR 依赖一定更好”。

# 方法总览

ActionCodec 分为 tokenizer 预训练与 VLA 训练两个阶段：

1. **统一动作时间窗口**：每条样本编码固定 1 秒动作，不同数据集可有 5/15/20/30 Hz 等不同长度。
2. **注入 embodiment 与时间信息**：机器人 ID 变成 learnable soft prompt；每个动作时间戳经 Fourier embedding 作为位置编码。
3. **Perceiver encoder 压缩**：固定数量 learnable queries 对可变长度动作序列做 cross-attention，得到 \(n=16\) 个 latent。
4. **VQ 离散化**：每个 latent 找最近 codebook vector，生成 16 个 action token。
5. **多目标训练**：VQ reconstruction 之外，用 TCL、CLIP-style loss 与 L1 regularization 提高 OR、时序结构和语言对齐。
6. **RVQ 后训练**：冻结稳定的主表示，只学习 residual codebooks 与更好的 decoder，以降低细粒度重构误差。
7. **训练 VLA**：冻结 tokenizer，把动作转成 `<|action_i|>` 标签，扩展 VLM 词表并做原生 cross-entropy fine-tuning。
8. **闭环推理**：VLM 从图像、指令和 proprioception 预测 action tokens；decoder 还原 1 秒连续动作，机器人执行后重新观察。

![](assets/actioncodec_fig2_architecture.png)

**Fig.2｜ActionCodec 架构。** 左侧 Perceiver 用 learnable embeddings 作 query、动作序列作 key/value；中间 encoder—VQ—decoder 完成 tokenization；右侧同时优化 reconstruction、time contrastive、CLIP 与 regularization loss。可变长度输入配合固定 query 数，使不同控制频率最终都压到统一 token budget。

# 核心方法精读

## 1. 从 VLA NLL 反推 token 设计

论文把 VLA 的期望负对数似然分解为（Equation 2）：

\[
\mathbb{E}[\mathcal{L}_{\mathrm{NLL}}]
=D_{\mathrm{KL}}(P_{\mathrm{data}}\parallel P_\theta)
+H(C\mid V,L).
\tag{2}
\]

- \(D_{\mathrm{KL}}\)：模型分布与 token 数据分布之间的拟合误差；
- \(H(C\mid V,L)\)：给定同样视觉和语言后，正确 token 仍有多不确定。

模型规模主要影响前一项；tokenizer 直接塑造后一项。若相似的 \(V,L\) 被分配到不稳定 token，VLA 会接收互相冲突的梯度。论文进一步写成（Equation 3）：

\[
H(C\mid V,L)
=\underbrace{H(C\mid A)}_{\text{Artifact Entropy}}
+\underbrace{I(C;A)}_{\text{Capacity}}
-\underbrace{I(C;V,L)}_{\text{Perceptual Alignment}}.
\tag{3}
\]

这给出三条直接方向：

1. 降低 \(H(C\mid A)\)：相近动作不要因微小噪声跳到不同 token；
2. 控制 \(I(C;A)\)：保留完成任务所需动作信息，但不要把抖动也编码进去；
3. 提高 \(I(C;V,L)\)：token 应和当前环境、物体与指令直接相关。

### Artifact Entropy 为什么在确定性 VQ 中仍存在？

严格来说，固定动作 \(A\) 经过确定性 encoder 时 \(H(C\mid A)=0\)。但真实机器人动作始终带有传感噪声和控制抖动。论文因此在局部扰动下重新定义（Equation 7）：

\[
H(C\mid A)
\coloneqq
\mathbb{E}_{\epsilon\sim\mathcal{N}(0,\sigma^2)}
\left[H(F(A+\epsilon))\right].
\tag{7}
\]

若 \(A\) 正好靠近 VQ Voronoi 边界，极小的 \(\epsilon\) 就会改变 nearest code。对 decoder 来说两种 code 可能都能重构动作，但对 VLA 来说，这是“几乎相同的图像和指令却对应不同分类标签”。

## 2. 高 OR：让相近动作落入稳定 token 区域

论文先用 action perturbation + InfoNCE 人工构造 26%、40%、70% OR 的 tokenizer，再在同一个 SmolVLM2-256M 上测试。结果显示，OR 越高：

- 收敛越快；
- 最终成功率越高；
- VLA 的 action [BOS] hidden state 更早形成稳定 task cluster；
- 训练后期更不容易过拟合。

![](assets/actioncodec_fig3_design_results.png)

**Fig.3｜设计选择验证。** 每行最右侧星形为 20k steps。Block 3 中，OR 从 26% 提高到 70% 后，最终成功率从 **37.4% 提高到 86.2%**；500 steps 时 70% OR 已达到 **33.4%**，naive VQ-VAE 为 8.2%，FAST 为 2%。图中也能看到：L1 重构误差接近并不意味着 VLA 表现接近。

最终模型不直接依赖 action-noise InfoNCE，而采用两个更稳定的对比目标：

1. **TCL（Time Contrastive Learning）**：把动作 chunk \(Z_i\) 与相邻 chunk \(Z_i^+\) 拉近，与 batch 内其他 chunk \(Z_i^-\) 推远（Equation 5）；
2. **CLIP-style loss**：让 action latent 与配对语言 embedding \(y_j\) 相似、与不配对语言远离（Equation 6）。

\[
\mathcal{L}_{\mathrm{TCL}}
=-\sum_i
\log
\frac{\exp S(Z_i,Z_i^+)}
{\exp S(Z_i,Z_i^+)+\exp S(Z_i,Z_i^-)}.
\tag{5}
\]

其中 \(S\) 是 cosine similarity。TCL 学到演示的时间连续性；CLIP loss 则让 VLA attention 更聚焦指令相关物体。两者都会提高 OR，但提供的语义偏置不同。

## 3. 小而够用的容量：\(n\) 比 \(S\) 更敏感

在 Artifact Entropy 受控时：

\[
I(C;A)\approx H(C)
\leq \sum_{k=1}^{n}H(c_k)
\leq n\log_2 S.
\]

因此 token budget \(n\) 与 vocabulary size \(S\) 共同给出表示容量上界。实验扫描：

\[
n\in\{8,16,32,64\},\qquad
S\in\{512,1024,2048,4096\}.
\]

关键结论不是“一味压缩”：

- \(n,S\) 太大：latent cluster 变得分散，容易拟合高频噪声和 spurious correlation；
- \(n,S\) 太小：重构误差显著上升，精细控制信息不足；
- **token budget 比词表大小更影响过拟合**，因为每增加一个序列位置都会增加预测步骤与组合空间；
- 论文最终采用 \(n=16,S=2048\)。

## 4. Token independence：减少 residual grammar

论文把第 \(k\) 个 token 可获得的信息拆成（Equation 4）：

\[
I(c_k;V,L,c_{1:k-1})
=\underbrace{I(c_k;V,L)}_{\text{Visual-Language Alignment}}
+\underbrace{I(c_k;c_{1:k-1}\mid V,L)}_{\text{Residual Grammar}}.
\tag{4}
\]

对语言而言，依赖前文是必要语法；但对闭环机器人动作，过强 residual grammar 可能让模型“顺着自己刚生成的 token 编下去”，而不是重新依赖当前图像与指令。

ActionCodec 用 Perceiver cross-attention 实现独立 token：

1. \(n\) 个 learnable queries 都读取完整 action input；
2. query 之间不做 self-attention；
3. 因而 tokenizer 不显式建立 token-token dependency；
4. VLA 仍可按 AR 形式预测，但每个目标 token 本身更依赖动作 / 多模态上下文。

![](assets/actioncodec_fig5_6_alignment_independence.png)

**Fig.5–6｜跨模态对齐与错误传播。** Fig.5 中 CLIP tokenizer 更聚焦指令相关物体，TCL 更偏向演示中的动作位置；两者都让 40 个 LIBERO task 的 latent 更有结构。Fig.6 在某个 token 位置注入错误后，Independent 的后续重构误差整体更低；SA / Causal 对早期错误更敏感，支持“少依赖历史 token”的设计。

这也给 [[action_policy-oat]] 留下一个重要边界：OAT 的 coarse-to-fine causal ordering 对 anytime decoding 有价值，但如果部署时总生成完整序列，或视觉反馈频繁变化，过强前缀依赖可能放大误差。理想设计可能需要把“可渐进细化”与“同一层 token 相互独立”结合起来，例如 ActionCodec 的 RVQ level + BAR。

## 5. Embodiment soft prompt：统一语义，不抹平硬件差异

ActionCodec 在 LIBERO、BridgeData、DROID 等异构数据上共同预训练。不同机器人存在：

- 关节 / EE action 定义不同；
- 控制频率不同；
- 同样 1 秒内 action sequence 长度不同；
- 机械约束与动作尺度不同。

处理过程是：

1. 为每个 embodiment 分配一个 learnable ID embedding；
2. 把该 embedding 作为 Perceiver query 侧的 soft prompt；
3. 依据控制频率和 1 秒窗口计算每个动作的真实 timestamp；
4. timestamp 经过 Fourier embedding，注入 encoder key/value 与 decoder query；
5. 主网络参数跨机器人共享，soft prompt 吸收机器人特有约束。

![](assets/actioncodec_fig14_soft_prompt.png)

**Fig.14｜Soft prompt 与时间编码。** embodiment ID 告诉 codec“这是哪台机器人”，Fourier timestamp 告诉它“这个动作发生在 1 秒窗口的什么位置”。因此 5 Hz 的 WidowX 与 30 Hz 的 xArm 不必强行 reshape 成同长度序列。

![](assets/actioncodec_fig10_cross_embodiment.png)

**Fig.10｜跨 embodiment action transfer。** 同一段 1 秒 WidowX 动作被编码成共享 token，再分别解码为 20 Hz LIBERO-Franka、15 Hz DROID-Franka 与 30 Hz xArm 轨迹，动作趋势一致。它证明 latent 有一定 hardware-agnostic semantics，但只是短轨迹 retargeting 展示，不等价于未见机器人上的完整任务 zero-shot success。

## 6. RVQ post-training：把“稳定标签”和“高保真解码”拆开

直接训练多层 RVQ 虽能降低重构误差，却会把 OR 降到 20% 以下。ActionCodec 使用三步流程：

1. **先训练单层 VQ**：用 reconstruction + TCL + CLIP + regularization 学到高 OR、跨模态对齐的主 token；
2. **冻结 encoder 与第一层 codebook**：初始化 residual depth \(L=3\) 的 RVQ，只让新增 residual codebooks 和 decoder 学剩余误差；
3. **按用途部署**：
   - 普通 ActionCodec：把 RVQ post-trained decoder 权重复制回单层 VQ，token 完全不变但解码更准；
   - ActionCodec-BAR：保留完整 RVQ，每个 codebook level 作为一个 block，逐层细化。

![](assets/actioncodec_fig15_rvq_posttrain.png)

**Fig.15｜RVQ post-training。** 关键是冻结的 encoder / primary VQ 保证第一层 token 不变，重构精度由 residual codebook 与 decoder 补齐。这样“标签稳定性”和“动作精度”不再互相拉扯。

# VLA 接入与推理

## 原生 AR 路径

1. 用冻结的 ActionCodec encoder 把演示动作编码成 16 个 token IDs；
2. 给 VLM 词表加入 `<|action_0|>...<|action_2047|>`；
3. 输入第三人称 / wrist 图像、proprioception 与任务文本；
4. 用标准 next-token cross-entropy 预测 16 个 action tokens；
5. ActionCodec decoder 还原连续 action chunk；
6. 执行并进入下一次闭环观察。

论文还比较三种架构扩展：

| 范式 | 怎么预测 | 与 ActionCodec 的关系 | LIBERO 结果 |
| --- | --- | --- | --- |
| Naive AR | 逐 token、约 \(n\) 次 forward | 基础设置 | 95.5% |
| Parallel Decoding（PD） | \(n\) 个 [BOS] query 双向 attention，一次并行输出 | token independence 使并行化损失较小 | 95.6% |
| Knowledge Isolation（KI） | VLM KV cache 条件下，由 flow action expert 生成连续动作 | ActionCodec token 作为辅助 AR 目标 | 94.3% |
| Block-wise AR（BAR） | 同一 RVQ level 内并行，level 之间 AR | residual level 逐层修正 | **97.4%** |

ActionCodec 的“独立”并不表示 VLA 计算图里绝对没有前序 token，而是 **tokenizer 不主动把当前 token 的语义建立在其他 token 上**。这也是 PD 能一轮生成而仍保持性能的原因。

# 实验结果

## 如何读实验

- **LIBERO**：Goal / Spatial / Object / Long 四套任务，各 10 个任务、每任务 50 demos；成功率越高越好。
- **SimplerEnv-WidowX**：在 BridgeData 训练后对四个 OOD 桌面任务 zero-shot 仿真评测，每任务 120 trials。
- **SO100-ShapeSorter**：10 类数字积木，50 demos / 类，抓取和插入分别计分；绝对 joint action，30 Hz。
- **xArm-PickVeg**：30 demos / 蔬菜，第三人称 RGB，delta EE action，30 Hz。
- tokenizer intrinsic metric（L1/L2、OR）只能帮助解释机制，最终证据仍是 closed-loop success rate。

## 结果 1：ActionCodec 同时提高训练速度与最终成功率

LIBERO 主结果：

| Tokenizer / Model | Goal | Spatial | Object | Long | Avg. |
| --- | ---: | ---: | ---: | ---: | ---: |
| Binning（2.2B） | 27.4 | 64.2 | 71.0 | 50.8 | 53.4 |
| String（2.2B） | 30.8 | 69.6 | 71.6 | 26.4 | 49.6 |
| MiniVLA VQ（2.2B） | 82.1 | 82.8 | 90.2 | 75.2 | 82.6 |
| FAST（2.2B） | 89.2 | 90.2 | 97.2 | 85.8 | 90.6 |
| **ActionCodec（2.2B）** | **95.4** | **96.2** | **99.6** | **90.6** | **95.5** |
| **ActionCodec-BAR（2.2B）** | **97.6** | **97.2** | **99.8** | **94.8** | **97.4** |

这些模型没有 robotics pre-training，且 tokenizer comparison 统一使用 SmolVLM2 backbone。ActionCodec 256M / 500M 版本也能超过若干使用 2.2B backbone 的 tokenizer，说明 action representation 质量可能比单纯扩大 VLM 更划算。

## 结果 2：压缩、稳定和实时性可以同时成立

![](assets/actioncodec_table3_efficiency.png)

**Table 3｜tokenizer 效率。** ActionCodec 用 16 tokens 表示 20-step horizon，OR 为 **72%**，延迟 **0.9 s**、吞吐 **22 action/s**、成功率 **95.5%**。FAST 的 token budget 为 \(24.3\pm9.1\)、OR 19%、吞吐 13.1 action/s、成功率 90.6%。需注意延迟是完整模型推理设置下的数值，不应直接外推到不同硬件。

## 结果 3：真实机器人收益主要来自表示预训练与 co-training

![](assets/actioncodec_fig8_real_results.png)

**Fig.8｜SO100 ShapeSorter。** 10 个数字任务中，各方法 pick 差距相对小，place 差距更大。只有加入 SO100 community data co-training 的 ActionCodec 能稳定复现“插入失败后重新对齐”的长尾 recovery；任务内 demos 虽包含恢复轨迹，单任务训练仍难以学会。

xArm-PickVeg 上：

| 方法 | Success Rate |
| --- | ---: |
| **ActionCodec w/ pre-training** | **82.5%** |
| ActionCodec w/o pre-training | 74.1% |
| \(\pi_0\) | 75.0% |
| \(\pi_0\) FAST | 72.5% |

预训练把成功率提高 8.4 个百分点，并同时带来更低 L2 reconstruction loss 与更高 OR。

# 消融：哪些设计真正重要？

![](assets/actioncodec_table5_ablation.png)

**Table 5｜LIBERO 消融。**

- **去掉 co-training**：95.5% → 92.0%，下降 **3.5** 个百分点，是最大掉点；
- **有 co-training 但去掉 soft prompt**：95.5% → 92.7%，说明异构数据若没有 embodiment 条件，收益大幅受限；
- **去掉 RVQ post-training**：95.5% → 95.2%，仅下降 0.3，说明低重构误差不是 VLA 成功的首要条件；
- 换用 Qwen2.5VL-3B / InternVL3.5-2B 后分别为 95.1% / 94.6%，表明方法不依赖单一 VLM backbone。

> 最有说服力的组合证据是：OR 对成功率和收敛影响很大，而 RVQ 带来的额外重构精度只带来 0.3 点收益。它直接支持“稳定监督优先于极致 reconstruction fidelity”。

# 优点、不足与隐含假设

## 优点

1. **评价对象正确**：直接用 VLA 训练动态与闭环成功率筛选 tokenizer，而不是停留在 autoencoder metric。
2. **理论与实验闭环**：NLL / mutual information 分解对应 OR、容量、对齐、独立性四组可控实验。
3. **跨架构兼容**：原生 AR、PD、KI、BAR 均可接入。
4. **跨 embodiment 接口清晰**：固定 1 秒语义窗口 + timestamp encoding + embodiment soft prompt，比强行统一采样长度更合理。
5. **把冲突目标解耦**：RVQ post-training 避免“提高重构却破坏 token 稳定性”。

## 不足

1. **OR 仍是局部 proxy**：相邻 chunk token 一致不必然代表语义正确，也可能来自 codebook collapse。
2. **独立性结论有实验边界**：主要在 LIBERO + SmolVLM2 fine-tuning 设置验证，不能直接否定 OAT 式 coarse-to-fine token 或大规模预训练中的结构依赖。
3. **跨 embodiment 证据有限**：Fig.10 展示短轨迹动作趋势一致，不等于复杂任务层面的 zero-shot policy transfer。
4. **异构 action semantics 仍需人工规范**：soft prompt 能建模差异，但 joint angle、delta EE、gripper 等接口如何归一化仍影响共享 latent。
5. **原生 AR 延迟仍存在**：0.9 s 的 chunk 生成延迟对高频 reactive control 仍可能偏高，需要 PD / BAR 或异步执行。
6. **预训练规模有限**：只覆盖 LIBERO、BridgeData、DROID 及少量 SO100 数据，尚未证明 in-the-wild 多机器人扩展规律。

## 隐含假设

- 时间相邻 chunk 通常语义相近，因此高 OR 代表更少 artifact；
- 图像和语言包含足够信息确定动作，低 \(H(C\mid V,L)\) 是可实现目标；
- 1 秒窗口是不同机器人之间合适的统一时间尺度；
- tokenizer 预训练分布与 VLA 部署动作分布足够接近；
- decoder 的 reconstruction error 低于某个阈值后，VLA 优化质量比继续降低误差更重要。

# 对研究与工程的启发

1. **选 tokenizer 时先测 label stability**：除 reconstruction error 外，应加入 OR、扰动一致性、code usage、token-context mutual information 和错误传播测试。
2. **容量从小到大调**：先寻找满足控制精度的最小 \(n,S\)，不要默认更长 token / 更大 codebook 更强。
3. **跨机器人先统一时间语义**：用真实 timestamp 而非 sequence index 表示 1 秒内的位置，再用 embodiment condition 处理硬件差异。
4. **分离语义层和残差层**：主 token 负责稳定、可预测的动作语义；residual token 负责精细修正。这可能是统一 OAT progressive decoding 与 ActionCodec independence 的方向。
5. **闭环评测不能省**：重构、perplexity、互信息都是诊断量，最终仍要观察 error recovery、OOD 和真实机器人 success。

# 总结

ActionCodec 最重要的贡献不是一个更复杂的 VQ-VAE，而是一套面向 VLA 优化的 action tokenizer 评价框架：**高局部稳定性、适度容量、强视觉语言对齐、弱 token 间依赖**。实验中，高 OR 显著提高早期收敛和最终成功率，而进一步降低重构误差的收益很小。

与 [[action_policy-oat]] 合起来看，action token 的设计空间出现了两条互补主线：

- OAT 关注 token 是否 **短、总能解码、有 coarse-to-fine 顺序**；
- ActionCodec 关注 token 是否 **稳定、不过度冗余、对多模态可预测、不会沿序列放大错误**。

下一步更值得探索的不是二选一，而是把独立的语义 token 与有序的 residual refinement 组合起来：第一层提供稳定动作意图，后续层只在需要时补精度。

## 索引信息

> 类别：论文笔记 / 机器人控制 / Action Tokenization  
> 索引标签：#ActionCodec #ActionTokenization #VLA #VQ #RVQ #Perceiver #OverlapRate #CrossEmbodiment #AutoregressivePolicy
