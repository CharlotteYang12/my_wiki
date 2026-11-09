# From Tokens to Bytes：H-Net 如何学习动态 Tokenization

> **H-Net 的关键不是把 BPE 换成“另一个 tokenizer”，而是把切分边界、压缩率和多层抽象放进语言模型内部，与 next-byte prediction 端到端共同训练。**

原文：[From Tokens to Bytes I: Scaling Hierarchical Networks](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)，Cartesia Research，2026-10-28。

相关资料：

- [原始 H-Net 论文：Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955)
- [2025 年 H-Net 介绍](https://www.cartesia.ai/blog/hierarchical-modeling)
- 本文介绍的是显著改进后的内部版本；博客表示计划逐步发布，但写作时没有给出新架构的公开代码或 checkpoint。

# 1. 先说结论

这篇博客包含四组层次不同的结论：

| 层次 | 结论 | 证据强度 |
| --- | --- | --- |
| 受控 tokenizer 替换 | 单层 byte H-Net 在保持 backbone、压缩率和训练数据一致时优于 BPE Transformer | 最强：完整 scaling ladder，validation 和 downstream 都给出 compute multiplier |
| 更自由的两层架构 | 3.67B H-Net 用约 1T token-equivalent 达到 SmolLM3-3B 约 11T 的六任务平均分 | 有吸引力但控制较弱：参数、结构、数据复现和 cooldown 不完全一致 |
| 动态切分行为 | H-Net 的 chunk 会随上下文改变，重复新词逐渐被合并为更大单元 | 定性证据：可视化丰富，但缺少独立量化指标 |
| 跨模态普适性 | DNA 上约 6–7× compute gain；视觉模型产生无监督语义 chunk | DNA 有 scaling ladder；视觉只有早期定性结果 |

最稳妥的判断是：

> **学习 tokenization 确实显示出优于固定 BPE 的 scaling 信号，尤其是在 code、OOD code 和 DNA 这类固定词表难以覆盖的分布；但“10× 更高效”和“通用原子模型”仍包含更宽松的实验控制与研究愿景。**

# 2. 为什么 BPE 是瓶颈？

## 2.1 BPE 做了什么？

语言模型面对的是 UTF-8 byte sequence：

$$
b_{1:N},\qquad b_t\in\{0,\ldots,255\}.
$$

直接在 byte 上做标准 Transformer，序列太长。BPE 从 256 个 byte symbol 开始，在固定训练语料上反复合并最常见的相邻 pair，得到固定 vocabulary：

$$
\mathcal T_{\mathrm{BPE}}(b_{1:N})
=(u_1,\ldots,u_M),\qquad M\ll N.
$$

博客的数据混合上，一个 in-corpus 128K BPE token 平均覆盖 4.57 bytes；Llama-3 tokenizer 平均为 4.45 bytes。压缩后的 backbone 只处理约 $N/4.57$ 个位置，因此计算大幅下降。

问题在于切分函数 $\mathcal T_{\mathrm{BPE}}$：

- 在模型训练前离线确定；
- 不随当前 sentence、document 或任务变化；
- 高频语料获得更多 merge，低频语言和特殊符号被切得更碎；
- vocabulary 有限，变量名、新语言和新 notation 很难形成合适单元；
- tokenizer 不接收 language-model loss 的梯度。

因此 BPE 的压缩率不是纯粹的“信息复杂度”，而是训练语料频率、pretokenization 规则和 vocabulary budget 的共同结果。

## 2.2 为什么不能直接取消 tokenizer？

取消 BPE 后，每个 byte 都进入完整 backbone。即使 byte embedding 很小，sequence mixer 的位置数会扩大约 4–5 倍；softmax attention 还会承受平方级序列成本。

真正需要解决的是：

> 如何保持 byte-level 的开放输入空间，同时让昂贵的 main network 只处理少量、高信息密度的单位？

H-Net 的答案是：让模型自己学习哪些相邻 byte 应组成 chunk，并允许这个过程递归发生。

# 3. H-Net 的完整数据流

![](assets/hnet_fig1_architecture.png)

**Fig.1｜两阶段 byte H-Net。** 输入 byte 先经 encoder 和 learned chunking 压缩；main network 在较粗粒度上计算；随后 dechunk 回原分辨率，与 residual 合并，再由 decoder 完成 next-byte prediction。main network 本身可以继续是一个 H-Net。

## 3.1 单层 H-Net

用抽象接口表示，一层 H-Net 包含五步：

1. **Encoder**：把 byte-level input 编成逐位置表示

   $$
   h_{1:N}=E_\theta(b_{1:N}).
   $$

2. **Chunking / router**：根据内容和上下文预测 boundary，把连续位置组成可变长区间

   $$
   \mathcal S_\theta(h_{1:N})
   =\{[s_1,e_1],\ldots,[s_M,e_M]\}.
   $$

3. **Compression**：每个区间聚合成一个 chunk representation

   $$
   z_j=\operatorname{Chunk}_\theta
   (h_{s_j:e_j}),\qquad j=1,\ldots,M.
   $$

4. **Main network**：昂贵的 backbone 只在 $M$ 个动态 chunk 上运行

   $$
   \tilde z_{1:M}=F_\phi(z_{1:M}).
   $$

5. **Dechunk + Decoder**：把 coarse representation 路由回 byte resolution，与 encoder residual 结合后预测下一 byte

   $$
   \tilde h_{1:N}
   =\operatorname{Dechunk}_\theta(\tilde z_{1:M},\mathcal S_\theta)
   +h_{1:N},
   $$

   $$
   p(b_{t+1}\mid b_{1:t})
   =D_\theta(\tilde h_t).
   $$

这些公式是便于理解的接口形式，不是博客披露的新内部实现公式。新版 router、辅助目标和可微 chunking 细节尚未公开。

## 3.2 多层 H-Net

如果 $F_\phi$ 本身也是 H-Net，就得到递归 hierarchy：

$$
\text{bytes}
\rightarrow
\text{stage-0 chunks}
\rightarrow
\text{stage-1 chunks}
\rightarrow\cdots
\rightarrow
\text{main representation}.
$$

直觉上可形成：

- byte / character；
- stem、word 或符号片段；
- phrase、代码结构或更长 concept。

但这些层级没有词法标签监督，也不保证严格对应语言学层级。它们由 prediction loss、router objective、压缩约束与计算分配共同决定。

## 3.3 H-Net 与 learned tokenizer 的差别

| 方法 | 切分发生在哪里 | 是否依赖当前上下文 | 是否与 LM 联合训练 | 是否固定 vocabulary |
| --- | --- | ---: | ---: | ---: |
| BPE | 离线 preprocessing | 否 | 否 | 是 |
| 独立 learned tokenizer | 通常先训练 tokenizer，再训练 LM | 有时 | 通常分阶段 | 常有 codebook |
| 1-stage H-Net | 模型内部 | 是 | 是 | 否 |
| recursive H-Net | 模型内部多层 | 是 | 是 | 否 |

H-Net 的“token”其实是连续 hidden representation，而不是可查表的离散 token ID。它的主要收益不是省掉 embedding lookup，而是让 main network 的计算位置随输入动态变化。

# 4. 如何公平比较 byte model 与 BPE model？

这是文章最重要、也最严谨的部分。

## 4.1 数据必须是同一段 text

训练混合按 bytes 计：

- 70% English；
- 20% code；
- 5% math；
- 5% multilingual。

每个样本同时生成 byte view 和 BPE view，并保持 document boundary 一致。这样两组模型读取的底层 text 相同，而不是用“相同 token 数”造成实际数据量不同。

经过 in-corpus BPE 后，token 比例变为：

- 64.7% English；
- 23.7% code；
- 6.1% math；
- 5.5% multilingual。

变化本身已经说明 tokenizer 会重加权数据：压缩差的 domain 会产生更多 token，因而在按 token 计 batch 或训练 horizon 时占据更多计算。

## 4.2 用 BPB 消除 tokenizer 粒度差异

不同 tokenizer 的 token cross-entropy 不能直接比较。文章用 bits per byte：

$$
\operatorname{BPB}
=-\frac{1}{N\log 2}
\sum_{t=1}^{N}
\log p(b_t\mid b_{1:t-1}).
$$

BPB 表示平均编码一个原始 byte 需要多少 bit：

- 越低越好；
- 不依赖序列被切成多少 token；
- 可比较 BPE、byte 和 dynamic chunking model。

## 4.3 给 BPE 一个强 baseline

作者没有直接使用通用 tokenizer，而是在同一 corpus 上重新训练 128K BPE：

- Llama-3 tokenizer：4.45 bytes/token；
- in-corpus tokenizer：4.57 bytes/token；
- in-corpus BPE 本身带来约 1.1× compute gain。

这一步很重要，因为 H-Net 会天然适应训练分布；若 BPE 仍使用外部 tokenizer，比较会把“tokenizer domain mismatch”混入架构收益。

## 4.4 BPE scaling ladder

baseline 是一组深度和宽度同步增加的 Transformer：

| Rung | 总参数 | Backbone 参数 | 层数 | Hidden dim | Attention heads | FFN dim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L08 | 221M | 56.4M | 8 | 640 | 8 | 2304 |
| L12 | 399M | 169M | 12 | 896 | 12 | 3200 |
| L16 | 673M | 378M | 16 | 1152 | 16 | 4096 |
| L20 | 1.22B | 822M | 20 | 1536 | 20 | 5504 |
| L24 | 1.81B | 1.35B | 24 | 1792 | 24 | 6400 |
| L28 | 2.62B | 2.10B | 28 | 2048 | 28 | 7424 |

每层 head dimension 固定 128；attention head 数等于层数；MLP 使用 SwiGLU，intermediate dimension 约为 $3.6D$。训练使用 Muon、WSD schedule，并通过 iso-FLOP sweep 拟合 compute-optimal scaling law。

## 4.5 把每个 BPE rung 只替换成 H-Net

单层 H-Net 对照刻意限制自由度：

1. inner network 与 BPE backbone 完全相同；
2. outer encoder / decoder 与 BPE embedding + LM head 做参数和 FLOPs 匹配；
3. 用辅助目标把 H-Net 平均压缩率约束到 BPE 的 4.57 bytes/unit；
4. 直接沿用 BPE rung 的 batch size 和 learning rate；
5. 底层 text 完全相同。

这不是最优 H-Net，而是为了隔离一个问题：

> 当 backbone、平均位置数、参数、FLOPs 和训练 recipe 都尽量不变时，动态 chunking 是否优于固定 BPE？

# 5. 单层 H-Net 的 scaling 结果

![](assets/hnet_fig4_scaling.png)

**Fig.4｜三组 compute-optimal scaling law。** 绿色是 byte H-Net，灰色是 BPE Transformer。图中 multiplier 表示 BPE 达到同一 BPB 所需 compute 与 H-Net 的比值。

定义 target loss $\ell$ 下的 compute multiplier：

$$
m(\ell)
=\frac{C_{\mathrm{BPE}}(\ell)}
{C_{\mathrm{HNet}}(\ell)}.
$$

$m=1.28$ 意味着 BPE 需要 H-Net 的 1.28 倍 compute；等价地，H-Net 只需约：

$$
\frac{1}{1.28}\approx 78\%
$$

的 compute，即节省约 22%，不是“节省 28%”。

结果：

| 评测 | Compute multiplier | 应如何理解 |
| --- | ---: | --- |
| Held-out validation BPB | 1.28× | 同分布 next-byte modeling 有稳定但不夸张的收益 |
| Paloma average | 1.83× | 跨语言和 domain 的 soft accuracy 差距扩大 |
| OLMES average | 2.06× | downstream transfer 约需一半 compute |

每个匹配规模的 H-Net 都低于对应 BPE rung 的 loss；而且相对优势从 in-domain validation 到 downstream 增大。这支持“动态、语义相关的切分更容易迁移”，但 Paloma / OLMES 使用的是正确答案 BPB 形式的 soft accuracy，不等同于标准 exact-match accuracy。

# 6. 为什么 code 上收益更大？

训练分布内 15 种编程语言：

- 最低：Markdown 1.49×；
- 最高：Go 2.40×；
- median：2.04×。

训练中未出现的 10 种语言：

- Haskell 2.19×；
- Prolog 最高 5.37×；
- OOD median：3.10×。

文章给出三种解释：

1. **开放词汇**：变量名、函数名、DSL keyword 和符号组合近乎无限，固定 vocabulary 很难覆盖。
2. **结构依赖上下文**：缩进、空格、换行和重复 motif 的意义取决于当前代码，而不是全局 corpus frequency。
3. **in-context tokenization**：同一新 identifier 重复出现后，router 可以在当前 context 中把它合成更大的 chunk。

一个关键排除项是：H-Net 不是因为给 code 分配了更多 compute。最大预算模型中，H-Net 对几乎所有 code source 的 bytes/chunk 都高于 BPE 的 bytes/token，即 **压缩更多、main network 位置更少，却取得更低 loss**。

不过，“语义 chunk 导致 OOD code 提升”仍是机制假设。文章展示了 scaling correlation 和切分可视化，但没有做冻结切分、随机切分或禁用 context-dependent router 的完整因果消融。

# 7. 两阶段 H-Net：10× 结论到底是什么？

## 7.1 与 SmolLM3 的配置

baseline 是公开的 SmolLM3-3B recipe。H-Net：

- stage 0：byte resolution，encoder / decoder 各 4 层 Mamba-2；
- stage 1：加入 sliding-window attention，并在两侧各有 4 层 Mamba-2；
- main network：40-layer Transformer，每层 shape 与 SmolLM3 相同；
- 两层目标压缩率约 4× 和 2×；
- 实际 main network 约每 7.6 bytes 处理一个位置；
- optimizer、weight decay、gradient clipping、peak LR 和 WSD schedule 尽量匹配。

资源分配：

| 模型 | 参数 | Training FLOPs / byte | Outer / embedding FLOPs | Main network FLOPs |
| --- | ---: | ---: | ---: | ---: |
| 2-stage H-Net | 3.67B | 4.44G | 43% | 57% |
| SmolLM3 | 3.08B | 4.36G | 8% | 92% |

两者 FLOPs/byte 在 2% 内，但 H-Net 参数多约 19%。H-Net 把大量 compute 用在 byte-level encoder / decoder，再通过更高压缩让 main Transformer 少处理约 40% 的位置。

## 7.2 实验结果

![](assets/hnet_fig7_smollm3.png)

**Fig.7｜六项任务平均分随 training token-equivalent 的变化。** H-Net 在约 1T 达到 63.7 左右；博客称这已匹配 SmolLM3 在约 11T 后的最终平均分，因此称为约 10× data / compute efficiency。

因为 FLOPs/byte 近似相同，处理相同底层数据量时 compute 也近似相同；所以 1T 对 11T 的数据差可以近似转成训练 FLOPs 差。

但这个结论不能与前面的 1.28× scaling ladder 混为一谈：

| 单层 ladder | 两阶段 SmolLM3 对照 |
| --- | --- |
| 只想隔离 learned tokenization | 同时改变 hierarchy、outer network 和 main depth |
| 参数、FLOPs、压缩率、backbone 严格匹配 | 3.67B vs 3.08B，参数不匹配 |
| 同一数据集逐样本双重编码 | SmolLM3 数据从公开 source 做 best-effort reproduction |
| 多个规模拟合 scaling law | 主要是两个大模型的 training trajectory |
| 结论约 1.28–2.06× | 结论约 10×，但混合更多设计自由度 |

# 8. 为什么 data matching 本身就有歧义？

SmolLM3 原始 mixture 按 token 计是：

$$
73.2/12.1/12.0/2.7
$$

对应 English / multilingual / code / math。换成 byte-level matching 后约为：

$$
76.5/10.9/10.3/2.2.
$$

原因是 BPE 对 English 压缩得更好，对 code 压缩得更差。若按 BPE token 数匹配，code 会占更多底层 byte 或 compute；若按 byte 匹配，两个模型对每个 domain 的 main-network 位置数又不同；若按每个 source 的 FLOPs 匹配，就必须改变数据量。

因此三件事无法同时满足：

1. 每个 domain 看相同 bytes；
2. 每个 domain 看相同 token / chunk 数；
3. 每个 domain 花相同 compute。

博客选择相同 byte-level mixture 和近似相同总体 FLOPs/byte，这是合理选择，但不是唯一“公平”定义。尤其 H-Net 对 code 压缩更多，既可能是更好的 abstraction，也意味着 main network 在 code 上花更少 compute；性能提升不能简单解释为“code 得到了更多算力”。

# 9. In-context tokenization 是什么？

![](assets/hnet_fig11_in_context.png)

**Fig.11｜新造词在同一 context 中反复出现。** 左侧 H-Net 的 stage-1 chunk 从较碎逐渐变成整词或更大单元；右侧 Llama-3 BPE 的切分固定。默认示例中 H-Net 使用 54 个 chunk，而 Llama-3 使用 114 个 token。

博客展示三类行为：

1. **新概念**：第一次看到陌生词时切得较碎；重复出现后逐渐合并。
2. **重复格式**：当下一段高度可预测时，router 形成更长 chunk，减少 main-network 位置。
3. **重复 motif**：对字母块或数字块，模型发现反复出现的隐模式并按 motif 切分。

这里的“learn”容易误解。推理时模型权重没有更新；变化来自：

$$
p(\text{boundary at }t)
=f_\theta(b_{1:t}),
$$

即同一参数化 router 在不同 prefix hidden state 下输出不同边界。更准确的说法是 **context-conditioned tokenization**，不是 test-time gradient learning。

这种机制可能解释新 identifier 和 OOD code 的收益：固定 BPE 只能使用训练期 vocabulary；H-Net 可以在当前文件中临时形成高频 concept。但文章没有报告 boundary adaptation 对 loss 的独立贡献，仍需 router ablation 验证。

# 10. 新版 H-Net 与原始 LH-Net 的区别

2025 版被称为 LH-Net，其中 L 可理解为 lazy / lookahead：看到下一个 chunk 开始后，才确定前一个 boundary。它获得更多 future context，但会带来：

- autoregressive next-byte prediction 的时间对齐问题；
- 多层 hierarchy 更难嵌套；
- CJK 等多 byte character 在多阶段后仍可能切错；
- 英文 stem boundary 不稳定。

新版展示的切分更贴近：

- `track + ers`；
- `wonder + ed`；
- `near + by`；
- CJK character boundary。

但新版“核心架构与学习机制”尚未公开，因此当前无法从博客复现改进来自 causal boundary definition、router objective、dechunking 还是训练 recipe。

# 11. 从 token 到 atom：DNA

DNA vocabulary 只有 A/C/G/T，本来就不存在大词表问题，但仍有多尺度结构：

- coding region 常以 codon（三个 nucleotide）为自然单位；
- intron / promoter 不遵循 codon reading frame；
- overlapping genes 可能切换 reading frame；
- tRNA 的局部自然单位可能回到单 nucleotide；
- telomere repeat 信息密度低，可用很长 chunk。

实验让 H-Net 和 Transformer 都直接输入 nucleotide，H-Net 目标压缩约 6×。训练数据是约 274B nucleotide 的 prokaryote genome。

![](assets/hnet_fig13_dna_scaling.png)

**Fig.13｜DNA compute-optimal scaling。** H-Net 在 validation、`gtdb_valid_small` 和 `gtdb_test` 上分别得到 5.95×、5.83×、7.06× compute multiplier。

这比语言结果更能说明收益不只是“替代 BPE”：两边输入 vocabulary 同为 nucleotide，差别是 H-Net 能动态压缩和分配 main-network compute。

但数据边界需要注意：

- validation 与训练来自相同 genome 的不同 segment；
-两个官方 held-out set 的 contig 未训练，但同一 genome 的其他 contig 出现在训练中；
- human gene 的 codon / intron 可视化是跨物种定性泛化，不是完整下游功能预测 benchmark。

# 12. 从 token 到 atom：视觉

![](assets/hnet_fig15_vision_chunks.png)

**Fig.15｜多维 H-Net 在 held-out 图像上的 learned chunks。** 左侧是带边界的图像，右侧用颜色标识 177 个 chunk；chunk 不要求空间连续或像素同质。

作者把多维 H-Net 接入 pixel-space flow-matching baseline JiT，让模型沿三个维度动态分配 compute：

1. **空间**：细节丰富区域分配更多 chunk，平坦背景合并；
2. **integration time**：不同 denoising step 使用不同粒度；
3. **sample**：复杂图像使用更多计算，简单图像更少。

非局部 grouping 是最有趣的现象：被前景遮挡而空间不连续的背景区域可能被归为同一 chunk，像是在利用隐式 3D structure。

但这一节只有定性图：

- 没有 FID、GenEval 或 reconstruction / likelihood 结果；
- 没有与 token merging、adaptive computation baseline 对照；
- 没有报告实际 wall-clock speedup；
- “推断 3D structure”来自观察，不是有 3D ground truth 的验证。

因此视觉部分应视为 research preview，而不是已证实的通用架构结论。

# 13. “Bitter Lesson”叙事应如何理解？

文章把 H-Net 描述为更符合 bitter lesson：

- 从低层 raw data 学 abstraction；
- 减少手工 vocabulary 和 preprocessing；
- 同一 hierarchy 原理可用于语言、DNA、音频和视觉。

这个方向成立，但 H-Net 并非“完全没有先验”：

- 仍人工选择 hierarchy stage 数；
- 仍设定目标 compression ratio；
- 仍设计 encoder、decoder、router 和 auxiliary loss；
- 语言大模型中 main network 仍是 Transformer；
- DNA、视觉需要不同维度结构和数据接口。

更准确的判断是：

> H-Net 把“具体切在哪里”从人工算法移交给数据学习，但“允许怎样切、分几层、压缩多少、如何保持因果性”仍是架构先验。

# 14. 优点、局限与开放问题

## 14.1 优点

1. **受控实验扎实**：单层 ladder 尽量固定 backbone、数据、压缩率、参数和 FLOPs。
2. **指标口径正确**：用 BPB 比较不同 token granularity。
3. **收益在困难分布上扩大**：code、OOD code 与 DNA 比 English validation 更明显。
4. **计算可动态分配**：低信息区域形成大 chunk，高信息区域保留细粒度。
5. **连续 representation**：无需固定词表，可自然处理新 symbol 和新 modality。

## 14.2 局限

1. **新版未公开**：关键 architecture improvement 和训练机制无法复现。
2. **10× 不是纯 tokenizer 消融**：两层 H-Net 改了参数分配、stage、main depth 和 compression。
3. **SmolLM3 数据是 best-effort reproduction**：并非使用完全相同的私有数据流。
4. **缺少 wall-clock 与 memory 指标**：FLOPs/byte 接近不代表 kernel efficiency、通信和显存占用接近。
5. **dynamic shape 工程复杂**：可变 chunk 数可能影响 batching、padding、kernel fusion 和 serving latency，博客没有讨论。
6. **生成如何缓存未展开**：autoregressive decoding 时 boundary、dechunk state 和多层 cache 如何增量维护仍不清楚。
7. **定性边界不等于可解释语义**：看起来像 word、codon 或 object，不代表模型内部因果依赖这些人类概念。
8. **跨模态成熟度不同**：语言和 DNA 有 scaling，视觉只有 preview，音频只有动机。

## 14.3 最值得继续验证的问题

- 自由学习 compression ratio 后，compute-optimal frontier 是否继续优于 BPE？
- 固定 H-Net boundary、随机 boundary、context-free router 各损失多少？
- 在相同 wall-clock、显存和 serving latency 下是否仍有 FLOPs 优势？
- dynamic chunking 是否改善 exact-match、reasoning 和 long-context，而不只是 BPB soft accuracy？
- in-context tokenization 对 OOD identifier 的因果贡献有多大？
- router 是否会出现 boundary collapse、过度压缩或 domain-specific instability？
- Post II 的 loss-to-loss scaling 能否在更多独立 baseline 上复现？

# 15. 总结

H-Net 解决的不是“byte model 太慢”这一表面问题，而是重新设计计算单位：

> BPE 先用 corpus frequency 固定压缩，再让模型理解 token；H-Net 一边理解输入，一边决定什么值得成为一个计算单元。

最可信的结果是单层受控 ladder：只替换 tokenization 后，validation compute gain 为 1.28×，Paloma / OLMES 扩大到 1.83× / 2.06×，code 和 OOD code 进一步扩大。两阶段模型的约 10× 结果展示了 hierarchy 的上限潜力，但混合了更多架构变量。DNA 的 6–7× scaling 提供了跨语言的有力信号；视觉则仍处于定性预览阶段。

如果后续公开模型、wall-clock 结果和 router 消融仍支持这些结论，H-Net 的意义会超过“tokenizer-free LM”：它可能成为一种让模型按信息密度动态决定计算粒度的通用 architecture。

## 索引信息

- 分类：大模型训练系统与优化
- 领域：语言模型架构、tokenization、byte-level modeling、adaptive computation
- 标签：H-Net、dynamic chunking、BPE、bytes、scaling law、in-context tokenization、DNA、flow matching
