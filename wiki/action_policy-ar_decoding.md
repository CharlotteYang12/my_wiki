> Softmax 把 logits 变成下一步 token 的概率；top-k / top-p 只裁当前步的候选；beam search 同时养多条完整序列。机器人 AR action head 默认 greedy，后两者不是训练算法。

# 背景

自回归（AR）策略每次只预测**下一个 token**。对动作 token 来说：

$$
p(T_{1:L}\mid o)=\prod_{i=1}^{L}p(T_i\mid T_{<i},o)
$$

第 $i$ 步，网络吐出词表大小 $V$ 的一组 logits $z\in\mathbb{R}^V$。后面所有解码策略都从这组分数出发。

| 系统 | 词表 $V$ 大概是什么 | 一个 token 表示什么 |
| --- | --- | --- |
| RT-1 bin | 256 | 某一动作维落在哪个 bin |
| OAT / FSQ | $\sim 1000$ | 第 $i$ 个粗到细 code |
| RT-2 | VLM 文本词表 | 把连续动作写成数字文本后再分词 |

相关笔记：[[action_policy-oat]]、[[action_policy-action_codec]]、[[embodied-galaxea_g_0_5]]。

# 方法

三个名字不在同一层：

| 名字 | 层级 | 做什么 |
| --- | --- | --- |
| Softmax | 分布 | 把分数变成 $p(T_i\mid T_{<i},o)$ |
| Top-k / top-p | 单步裁剪 | 决定这一步从哪几个 token 里抽 |
| Beam search | 序列搜索 | 同时维护 $B$ 条完整假设，按累计分数留优 |

训练几乎总是 teacher forcing + softmax 交叉熵：下一步目标是示范里的真值 token，不跑 beam。推理才选解码器。

```text
观察 o
  → Transformer 出 logits
  → softmax 得到 p(token)
  → greedy / top-k / beam 选出 token
  → detokenize 成连续动作
  → 发给控制器
```

## Softmax：分数 → 概率

$$
p_j=\frac{e^{z_j/T}}{\sum_{k=1}^{V}e^{z_k/T}}
$$

$T$ 是 temperature：

| $T$ | 分布形状 | 效果 |
| --- | --- | --- |
| $T\to 0$ | 几乎只剩最大项 | 接近 greedy |
| $T=1$ | 原始训练分布 | 按模型学到的概率采样 |
| $T>1$ | 更平 | 更随机，探索更多 |

Softmax **不是搜索算法**，只是把「谁更大」变成「抽到谁的概率是多少」。选出谁，取决于下一步用 greedy、采样、top-k 还是 beam。

## 单序列解码：greedy / sample / top-k

每一步只维护**一条**正在生成的序列。

**Greedy**：$\hat T_i=\arg\max_j p_j$。最快、最稳，机器人闭环里最常用。坏处是局部最优：第 1 步选错，后面全错。

**纯采样**：按 $p$ 抽一个。能覆盖多峰（抓 A 或抓 B 都对），但偶发抽到低概率 token，动作会抖。

**Top-k**：先只留概率最高的 $k$ 个，其余置 0，再重新归一化后采样。

```text
logits → softmax → 只留 top-k → 再归一化 → 采样
```

$k=1$ 就是 greedy。$k=V$ 就是纯采样。$k=5\sim 50$ 是常见折中：砍掉长尾垃圾 token，又不完全锁死。

**Top-p（nucleus）**：不固定个数，从高到低累加概率直到 $\ge p$（如 0.9）。分布尖时候选少，分布平时候选多。

| 方法 | 这一步看什么 | 随机性 | 典型用途 |
| --- | --- | --- | --- |
| greedy | 最大的 1 个 | 无 | 机器人实时控制、RT-1 / RT-2 部署 |
| top-k | 最大的 $k$ 个 | 有 | 要一点多样性，又怕抽到垃圾 token |
| top-p | 累计概率够 $p$ 的一撮 | 有 | LLM 文本生成更常见 |
| 纯采样 | 全部 $V$ 个 | 最大 | 训练时的 teacher-free 探索 |

top-k / top-p 都是**一步之内**的局部裁剪，不管整条动作序列往后好不好。

## Beam search：同时养 $B$ 条序列

Beam 不再「一步定终身」，而是保留 $B$ 条部分序列（beam width）。

每一步：

1. 每条 beam 各自跑一次模型，得到 $V$ 个候选。
2. 一共 $B\times V$ 个「旧序列 + 新 token」。
3. 按整条序列的累计对数概率打分，只留最好的 $B$ 条：
   $$
   s(T_{1:i})=\sum_{t=1}^{i}\log p(T_t\mid T_{<t},o)
   $$
   实际常除以长度 $\alpha$（length penalty），否则短序列总占优。
4. 重复到长度 $L$ 或遇到结束符。最终取分数最高的那条。

$B=1$ 退化为 greedy。$B$ 越大越接近穷举，算力近似乘 $B$。

小例子：$V=4$，词表 `{A,B,C,D}`，$B=2$。

```text
步1:  A:0.40  B:0.35  C:0.20  D:0.05
      留下 [A], [B]

步2:  A后面: AA 0.12, AB 0.20, AC 0.06, AD 0.02
      B后面: BA 0.18, BB 0.04, BC 0.10, BD 0.03
      8 个里留 2 个: [AB], [BA]

步3:  再展开 8 个，再留 2 个……
```

greedy 第 1 步锁死 A，永远看不到 `BA...`。beam 还能把「开头稍差、后面更好」的 `B` 养着。

| | top-k | beam search |
| --- | --- | --- |
| 维护几条序列 | 1 | $B$ |
| 决策范围 | 只看当前步 | 看整条累计分数 |
| 每步算力 | 1 次前向 | $B$ 次前向 |
| 输出 | 一个 token | 一条（或 $B$ 条）完整序列 |
| 能不能补救早先的错 | 不能 | 能，只要那条还在 beam 里 |

# 和机器人 AR action head 的关系

闭环机器人（RT-1、RT-2、OAT anytime）几乎都是 **greedy**。控制频率高，多花 $B$ 倍算力换一句「全局更像示范的 token 串」，通常不值；多峰动作（既可以左绕也可以右绕）上，beam 还会塌到单一模式。

- **Top-k / temperature** 更像加噪声：需要多样性，或后面还要做 rejection / 投票时用。
- **Beam** 在机器翻译里常见，在实时 VLA 里少见。偶尔出现在「先生成一串语言计划再执行」，或离线对同一观察搜几条动作再挑，那已经接近 test-time search，不是标准 action head。

RT-1、RT-2、OAT 的 softmax 一样，beam 的必要性不一样：

| 模型 | token 怎么出 | 长程依赖 | beam 有没有用 |
| --- | --- | --- | --- |
| RT-1 | 同一时刻多个动作维并行，每维一个 256-way softmax | 弱 | 基本不需要 |
| RT-2 | 动作写成文本 token，从左到右 AR | 有 |  theoretically 可能，部署仍多用 greedy |
| OAT | 对 $H_l$ 个有序 code 做标准 next-token | 有，且 coarse-to-fine | 同上；anytime 时更常提前停，而不是加宽 beam |

# 小结

softmax 给分布，top-k 裁当前步的候选，beam 在多条完整假设里找累计概率最大的那条。机器人 action head 默认 greedy；top-k 管随机性；beam 管序列级搜索，贵，且不一定更适合控制。

## 索引信息

> 类别：方法笔记 / 机器人控制 / Autoregressive Decoding  
> 索引标签：#AR #Softmax #TopK #BeamSearch #ActionTokenization #VLA #解码
