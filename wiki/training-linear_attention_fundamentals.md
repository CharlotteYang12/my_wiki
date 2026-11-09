> Linear Attention 的关键不是“删掉一部分 attention”，而是把 query-key 相似度写成 feature map 内积，利用矩阵乘法结合律，先把历史 key-value 压进固定大小矩阵状态。这样自回归解码不再保存不断增长的 KV cache；但训练时仍要解决 causal scan 的串行性、状态 IO 和有限状态容量问题。

# 文章概览

来源：`raw/Linear Attention Fundamentals _ Hailey Schoelkopf.html`

文章：**Linear Attention Fundamentals**  
作者：Hailey Schoelkopf  
发布日期：2024-07-09  
类型：技术博客 / 数学教程

- [原文](https://haileyschoelkopf.github.io/blog/2024/linear-attn/)
- [Linear Transformer 原论文：Transformers are RNNs](https://arxiv.org/abs/2006.16236)
- [Gated Linear Attention（GLA）](https://arxiv.org/abs/2312.06635)
- [Parallel DeltaNet](https://arxiv.org/abs/2406.06484)
- [Mamba-2 / SSD](https://arxiv.org/abs/2405.21060)

原文没有独立 Figure、Table 或实验结果，内容由公式推导构成。

**一句话总结**：Linear Attention 用可分解 kernel

$$
\operatorname{sim}(q,k)=\phi(q)\phi(k)^\top
$$

替代 softmax similarity，再把

$$
\bigl(\phi(Q)\phi(K)^\top\bigr)V
$$

重排成

$$
\phi(Q)\bigl(\phi(K)^\top V\bigr),
$$

避免显式构造 $L\times L$ attention matrix，并得到一个类似 RNN 的固定大小 matrix state。

# 背景：Softmax Attention 的成本来自哪里？

设序列长度为 $L$，每个 head 的 query / key / value 维度暂时都记为 $d$：

$$
Q,K,V\in\mathbb{R}^{L\times d}.
$$

标准 scaled dot-product attention 为：

$$
O=\operatorname{Softmax}\left(\frac{QK^\top}{\sqrt d}\right)V.
$$

为突出主线，原文省略 $\sqrt d$ 与 causal mask。这里有两个大矩阵乘法：

1. $QK^\top$ 生成 $L\times L$ attention score，约需 $O(L^2d)$ FLOP；
2. attention matrix 再乘 $V$，同样随 $L^2$ 增长。

FlashAttention 可以通过 tiling 避免把完整 $L\times L$ 矩阵写回 HBM，显著降低实际显存和 IO；但它**没有改变 attention FLOP 关于序列长度的二次复杂度**。

## 训练和解码面对的瓶颈不同

| 场景 | Softmax Attention 做什么 | 随长度增长的成本 |
| --- | --- | --- |
| Full-sequence training / prefill | 所有 query 与所有历史 key 计算 | 总计算 $O(L^2d)$ |
| 单步 autoregressive decode | 当前 $q_l$ 查询 KV cache 中 $1\ldots l$ 的 key/value | 第 $l$ 步 $O(ld)$ |
| 生成完整 $L$ tokens | 每一步都扫描更长 KV cache | 累计 $O(L^2d)$ |
| KV cache | 保存每层过去所有 $k_i,v_i$ | 每层 $O(Ld)$ |

> Linear Attention 首先解决的是：历史信息能否压成固定大小 sufficient state，而不是让每个新 query 再扫描整段 KV cache。

# 关键术语与张量形状

## Feature map $\phi$

Linear Attention 假设 query-key similarity 可以写成：

$$
\operatorname{sim}(q,k)
=\phi(q)\phi(k)^\top,
$$

其中：

$$
\phi:\mathbb{R}^{d}\rightarrow\mathbb{R}^{d'}.
$$

- $d$：原始 query / key 维度；
- $d'$：kernel feature dimension；
- $\phi(q),\phi(k)\in\mathbb{R}^{d'}$；
- 通常希望 similarity 非负，以便归一化后的权重行为更接近 attention probability。

这里的 linear 不是说 $\phi$ 必须是线性函数，而是最终计算复杂度对序列长度 $L$ 线性增长。

## Kernel trick 在这里具体做什么？

Softmax attention 的未归一化权重是：

$$
\exp(qk^\top).
$$

理想情况下，希望存在有限维 $\phi$ 满足：

$$
\exp(qk^\top)=\phi(q)\phi(k)^\top.
$$

但 exponential dot-product kernel 一般没有可精确计算的有限维 feature map。Linear Attention 的实际路线包括：

| 路线 | 做法 | 代价 |
| --- | --- | --- |
| 换 kernel | 用 identity、ELU + 1 等简单 $\phi$ | 不再等价于 softmax，表达能力会变 |
| 近似 softmax kernel | 用随机 / 确定性 features 近似 exponential kernel | $d'$ 越大近似越好，但 state 和计算越贵 |
| 直接学习 recurrence | 将 linear attention 视作 gated matrix-state model | 不强调逼近 softmax，而强调硬件效率与任务性能 |

## Matrix state $S_l$ 与 normalizer $Z_l$

对 causal sequence 的前 $l$ 个 token，定义：

$$
S_l=\sum_{i=1}^{l}\phi(k_i)^\top v_i
\in\mathbb{R}^{d'\times d},
$$

$$
Z_l=\sum_{i=1}^{l}\phi(k_i)^\top
\in\mathbb{R}^{d'}.
$$

$\phi(k_i)^\top v_i$ 是 outer product：一个 $d'$ 维 column 与一个 $d$ 维 row 组合成 $d'\times d$ 矩阵。它把“key feature 与 value 的关联”累加到 fast-weight matrix $S_l$ 中。

| 对象 | 形状 | 携带的信息 |
| --- | --- | --- |
| $\phi(q_l)$ | $1\times d'$ | 当前 token 想检索什么 |
| $\phi(k_l)^\top v_l$ | $d'\times d$ | 当前 key-value 写入量 |
| $S_l$ | $d'\times d$ | 历史所有 key-value 的压缩关联 |
| $Z_l$ | $d'$ | 归一化所需的历史 key mass |
| $o_l$ | $d$ | 当前 token 读出的 attention output |

# 从 Softmax Attention 推到 Linear Attention

## 1. 把 attention 看成 normalized similarity

对单个 query，softmax attention 可写成：

$$
\operatorname{Attention}(q,K,V)
=
\frac{\sum_{i=1}^{L}\exp(qk_i^\top)v_i}
{\sum_{i=1}^{L}\exp(qk_i^\top)}.
$$

把 $\exp(qk_i^\top)$ 替换成任意非负 similarity：

$$
o(q)=
\frac{\sum_{i=1}^{L}\operatorname{sim}(q,k_i)v_i}
{\sum_{i=1}^{L}\operatorname{sim}(q,k_i)}.
$$

这一步只是把 softmax attention 放进更一般的 normalized kernel aggregation 框架。

## 2. 要求 similarity 可以分解

若

$$
\operatorname{sim}(q,k_i)
=\phi(q)\phi(k_i)^\top,
$$

则：

$$
o(q)=
\frac{
\sum_{i=1}^{L}
\phi(q)\phi(k_i)^\top v_i
}{
\sum_{i=1}^{L}
\phi(q)\phi(k_i)^\top
}.
$$

因为 $\phi(q)$ 与求和索引 $i$ 无关，可以提到求和外：

$$
o(q)=
\frac{
\phi(q)
\left(
\sum_{i=1}^{L}\phi(k_i)^\top v_i
\right)
}{
\phi(q)
\left(
\sum_{i=1}^{L}\phi(k_i)^\top
\right)
}.
$$

括号中的两项正是 $S_L$ 与 $Z_L$。

## 3. 全序列矩阵形式：改变乘法顺序

忽略 causal mask 时：

$$
O=
\frac{
\phi(Q)\left(\phi(K)^\top V\right)
}{
\phi(Q)\left(\sum_{i=1}^{L}\phi(k_i)^\top\right)
}.
$$

关键计算顺序是：

1. $\phi(K)^\top V$：$(d'\times L)(L\times d)\rightarrow d'\times d$；
2. $\phi(Q)\bigl(\phi(K)^\top V\bigr)$：$(L\times d')(d'\times d)\rightarrow L\times d$。

全程不需要构造 $L\times L$ attention matrix。

## 复杂度到底从多少降到多少？

| 方法 | 时间复杂度 | 主要中间状态 |
| --- | --- | --- |
| Softmax attention | $O(L^2d)$ | $L\times L$ scores / tiles |
| Linear attention | $O(Ldd')$ | $d'\times d$ matrix state |
| 当 $d'=d$ | $O(Ld^2)$ | $d\times d$ matrix state |

因此“linear”只指对 $L$ 线性。若 $L$ 不够大、$d'$ 很大，$O(Ld^2)$ 不一定比高度优化的 FlashAttention 更快。实际速度还取决于 kernel fusion、state IO、batch size、head dimension 和硬件利用率。

# Recurrent Form：为什么 Linear Transformer 也是 RNN？

## Causal 输出的逐位置形式

在位置 $l$，只能使用 $1\ldots l$ 的 key-value：

$$
o_l=
\frac{
\phi(q_l)\sum_{i=1}^{l}\phi(k_i)^\top v_i
}{
\phi(q_l)\sum_{i=1}^{l}\phi(k_i)^\top
}.
$$

代入 $S_l,Z_l$：

$$
o_l=\frac{\phi(q_l)S_l}{\phi(q_l)Z_l}.
$$

状态递推为：

$$
S_l=S_{l-1}+\phi(k_l)^\top v_l,
$$

$$
Z_l=Z_{l-1}+\phi(k_l)^\top.
$$

这给出完整的单步解码过程：

1. 当前 hidden state 投影出 $q_l,k_l,v_l$；
2. 计算 $\phi(q_l),\phi(k_l)$；
3. 把新 key-value outer product 写进 $S_l$；
4. 把 key feature 写进 $Z_l$；
5. 当前 query 从 $S_l$ 读出 $\phi(q_l)S_l$；
6. 用 $\phi(q_l)Z_l$ 归一化；
7. 只把固定大小的 $(S_l,Z_l)$ 传给下一 token。

## “每 token $O(1)$”应该怎样理解？

这里的 $O(1)$ 是**相对于历史长度 $l$**：

- Softmax decode 每一步读取不断增长的 KV cache，成本随 $l$ 增长；
- Linear attention 每一步只更新固定形状的 $S_l,Z_l$。

但对 hidden dimension 并不是常数。单步主要计算仍约为：

$$
O(dd').
$$

状态内存约为：

$$
O(dd'+d').
$$

若 $d'=d$，每个 head / layer 要维护 $d\times d$ matrix state。它不随上下文增长，但可能比短上下文的 KV cache 更大。

## 去掉 normalizer 后的最简形式

一些工作为了数值稳定或简化硬件实现，省略 $Z_l$，并可能直接使用 identity feature map：

$$
S_l=S_{l-1}+k_l^\top v_l,
$$

$$
o_l=q_lS_l.
$$

这时模型更像 fast weight programmer：

- $k_l^\top v_l$ 是一次“写入”；
- $q_lS_l$ 是一次“读取”；
- $S_l$ 是由 token 动态生成的临时权重矩阵。

它已不再严格模拟 normalized softmax attention，但可以端到端学习出有用的 sequence model。

# Parallelization：理论 FLOP 线性，为什么训练仍可能很慢？

## Full recurrence 的硬件问题

按位置依次执行

$$
S_l\leftarrow S_{l-1}+\phi(k_l)^\top v_l
$$

只有 $O(Ldd')$ FLOP，但存在三个实际瓶颈：

1. **依赖链**：必须先得到 $S_{l-1}$ 才能计算 $S_l$，难以并行全部 $L$ 个位置；
2. **State IO**：每步都要读取和写回 $d'\times d$ state；
3. **Backward storage**：反向传播需要中间 state，全部保存很占显存，不保存又需要重算。

GPU 更擅长大的矩阵乘法，而不擅长沿序列执行大量小且相互依赖的 state updates。因此 FLOP 更少不代表 wall-clock 更快。

## 为什么直接写 causal matrix 又回到了 $O(L^2)$？

全并行 causal attention 为：

$$
O=
\left[
\phi(Q)\phi(K)^\top\odot M
\right]V,
$$

其中 $M\in\mathbb{R}^{L\times L}$ 是 lower-triangular causal mask。

如果没有 $M$，结合律允许先算 $\phi(K)^\top V$；但逐元素乘 $M$ 后，不能把括号直接换过去。显式构造 $\phi(Q)\phi(K)^\top$ 又产生 $L\times L$ 矩阵，复杂度退回 $O(L^2)$。

# Chunkwise Form：训练时的折中方案

原文沿用相关论文的 chunk 表达，但 chunk 数与 chunk 长度符号容易混淆。这里重新约定：

- 序列长度：$L$；
- 每个 chunk 长度：$B$；
- chunk 数：$N=L/B$；
- 第 $c$ 个 chunk 的输入：$Q_{[c]},K_{[c]},V_{[c]}$；
- 进入第 $c$ 个 chunk 前的历史状态：$S_{[c]}$。

## 1. Chunk 之间用 recurrent update

处理完 chunk $c$ 后：

$$
S_{[c+1]}
=S_{[c]}
+\phi(K_{[c]})^\top V_{[c]}.
$$

这里一次更新汇总 $B$ 个 token，而不是逐 token 写 state。跨 chunk 的长期信息被压进 $S_{[c+1]}$。

## 2. Chunk 内部用并行 causal attention

为突出 state 与局部项，下面沿用原文在 chunkwise 小节中的简化写法，省略 $Z$ normalizer；保留归一化的实现还需对 denominator 做同样的 chunkwise 累积。

第 $c$ 个 chunk 的输出由两部分组成：

$$
\begin{aligned}
O_{[c]}
=\;&
\underbrace{
\phi(Q_{[c]})S_{[c]}
}_{\text{之前 chunks 的历史}}\\
&+
\underbrace{
\left(
\phi(Q_{[c]})\phi(K_{[c]})^\top
\odot M_B
\right)V_{[c]}
}_{\text{当前 chunk 内 causal attention}}.
\end{aligned}
$$

其中 $M_B\in\mathbb{R}^{B\times B}$。

直观上：

- **远距离历史**：经过固定大小 state 压缩；
- **当前局部窗口**：保留完整 pairwise causal interactions；
- **硬件执行**：chunk 内可以用高吞吐矩阵乘法。

这也是 sliding-window attention + recurrent state 混合结构常见的原因：局部精确检索与长期压缩记忆负责不同能力。

## 3. Chunk size 的 trade-off

| $B$ 的选择 | 并行性 | Chunk 内成本 | 跨 chunk state 步数 | 典型问题 |
| --- | --- | --- | --- | --- |
| 很小 | 低 | 小 | 多 | 类似逐 token recurrence，kernel launch / IO 多 |
| 中等 | 较好 | 可控 | 适中 | 通常是硬件友好的折中 |
| 很大 | 高 | $O(B^2)$ 增长 | 少 | 局部 attention 显存和 FLOP 上升 |
| $B=L$ | 全并行 | 退回完整 causal attention | 1 | 丢失线性复杂度优势 |

Chunkwise form 的粗略计算可以拆成：

$$
O(Ldd')\quad\text{state aggregation}
$$

与

$$
O(LBd')\quad\text{intra-chunk causal products}.
$$

$B$ 固定时仍对 $L$ 线性，但常数与并行效率由 $B$ 决定。

# State materialization：用显存换并行

## 方案 A：保存每个 chunk 的起始 state

先通过 scan 得到：

$$
S_{[1]},S_{[2]},\ldots,S_{[N]}.
$$

一旦所有起始 state 可用，各 chunk 的 $O_{[c]}$ 可以并行计算。

**优点**：

- forward 的 chunk outputs 并行；
- backward 可直接复用 state，减少重算。

**代价**：

$$
O(Nd'd)
$$

额外显存与 HBM IO。

## 方案 B：不保存中间 state

只保留当前 state，按 chunk 顺序计算输出。

**优点**：

- state memory 近似 $O(d'd)$；
- 适合显存受限或 inference prefill。

**代价**：

- chunks 之间更串行；
- backward 必须重算中间 states，增加 FLOP。

现代实现通常通过 parallel scan、recomputation、SRAM tiling 和 fused kernel 在两者之间取折中。文章指出 Mamba-2 / SSD 也采用相似的 chunkwise hardware-aware 思路；这一类实现有时被称为 Flash Linear Attention。

# 三种计算形态统一起来

| 形态 | 历史信息表示 | 时间复杂度（对 $L$） | 并行性 | 最适合 |
| --- | --- | --- | --- | --- |
| Full softmax | 长度为 $L$ 的 KV / attention matrix | 二次 | 高 | 中短序列训练、精确检索 |
| Linear recurrent | 固定 $d'\times d$ state | 线性 | 沿序列低 | Autoregressive decode |
| Linear parallel | 显式 causal pairwise matrix | 二次 | 高 | 理论推导，不保留线性优势 |
| Linear chunkwise | 跨 chunk state + chunk 内 attention | 固定 $B$ 时线性 | 中高 | GPU 训练 / prefill |

> 同一个 linear attention layer 可以在训练时用 chunkwise form，在 decode 时用 recurrent form；两者应计算同一 recurrence，只是执行顺序不同。

# Linear Attention 真正牺牲了什么？

文章主要讲计算形式，没有展开模型质量边界。理解该路线还需要补上以下约束。

## 1. 固定状态是压缩，不是无限记忆

Softmax attention 保留每个历史 key/value，query 可以直接选择某个位置。Linear attention 把所有历史写进：

$$
S_l\in\mathbb{R}^{d'\times d}.
$$

不同 key-value associations 会叠加，可能互相干扰。上下文变长时，state 大小不变不代表信息无损；它意味着模型必须持续压缩。

## 2. 精确 associative recall 更困难

需要“从很长上下文中精确找回某个 token”的任务，对 softmax attention 很自然：query 与每个 key 比较后直接读取对应 value。固定 matrix state 更像 compressed memory，容易在大量相似 key 之间发生 collision。

这也是许多实用架构混合：

- local / sliding-window softmax attention；
- linear recurrent memory；
- convolution 或 gated state update。

## 3. 无衰减累加会污染 state

最简单 recurrence：

$$
S_l=S_{l-1}+k_l^\top v_l
$$

只写不删。随着序列增长，旧信息、噪声与无关 token 会不断累积。RetNet、GLA、DeltaNet 等方法引入 decay、gate 或 delta-rule update，本质上是在回答：

> 什么应该写入、保留、覆盖或遗忘？

## 4. Normalization 有数值与表达 trade-off

保留 $Z_l$ 更接近 normalized attention，但分母可能过小或数值范围不稳定；去掉它实现更简单，却改变了函数族。工程上需要监控 denominator、state norm、gate saturation 与长序列漂移。

# 如何判断一种 Linear Attention 是否真的更好？

不能只看渐近复杂度，应同时检查：

| 维度 | 需要测什么 | 常见误判 |
| --- | --- | --- |
| Training throughput | tokens/s、MFU、不同 $L$ 下 crossover point | FLOP 少就一定更快 |
| Decode throughput | batch / context length 下 tokens/s | 只报单 batch 短上下文 |
| State memory | 每层每 batch 的 $d'\times d$ state | “固定内存”等于“小内存” |
| Recall quality | associative recall、copy、needle、long-context perplexity | 只看平均语言建模 loss |
| Stability | state norm、normalizer、长序列外推 | 训练长度内稳定就能无限外推 |
| Kernel quality | $\phi$ 维度、非负性、近似误差 | 任意 feature map 都能替代 softmax |
| Chunk kernel | $B$、state materialization、recompute | 理论 $O(L)$ 等于 hardware-efficient |

# 对模型设计与工程实践的启发

1. **先明确优化阶段**：decode bottleneck 可直接受益于 recurrent form；training bottleneck 则必须有 chunkwise / scan kernel。
2. **复杂度要写全维度**：不要只写 $O(L)$，应写 $O(Ldd')$ 和 state $O(dd')$。
3. **把 $d'$ 当作容量旋钮**：更大的 feature dimension 提高 kernel / memory capacity，也同步增加计算和 state IO。
4. **局部 attention 与线性状态互补**：局部窗口负责精确近期依赖，matrix state 负责远距离压缩信息。
5. **Chunk size 是硬件超参数**：它同时决定局部二次成本、GEMM 尺寸、scan 长度、显存和 backward 重算。
6. **训练与推理实现必须等价**：chunkwise forward 和 recurrent decode 若在归一化、gate、精度或状态更新顺序上不一致，会产生 train-inference mismatch。
7. **固定状态必须有遗忘机制**：长序列应用应重点验证 decay / gate / delta update，而不只是增加 context length。

# 总结

Linear Attention 的数学核心只有两步：

1. 用 feature map 把 similarity 分解为 $\phi(q)\phi(k)^\top$；
2. 用结合律把历史 key-value 聚合为固定 matrix state。

这使 causal attention 可以写成 RNN recurrence：

$$
S_l=S_{l-1}+\phi(k_l)^\top v_l,
\qquad
o_l=\frac{\phi(q_l)S_l}{\phi(q_l)Z_l},
$$

从而把 autoregressive decode 对历史长度的单步成本从 $O(l)$ 降为相对 $l$ 的 $O(1)$。

真正困难的是硬件和容量：逐 token recurrence 虽然 FLOP 线性，却串行且 IO-heavy；chunkwise form 用局部并行 attention 和跨 chunk recurrence 才能获得实际训练速度。与此同时，固定 state 必然压缩历史，可能牺牲精确 recall。因此 Linear Attention 不是 Softmax Attention 的无损加速，而是一组围绕 **效率、状态容量、检索能力与硬件并行性** 的架构 trade-off。

## 索引信息

> 类别：技术博客 / 大模型架构 / Attention  
> 索引标签：#LinearAttention #Attention #Transformer #RNN #ChunkwiseParallel #GLA #DeltaNet #Mamba2 #LongContext
