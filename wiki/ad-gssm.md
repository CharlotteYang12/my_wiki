> 训练一个网络映射环境 $\to$ 安全标准 $\to$ 违规程度（即危险）的关系 在任意环境下可以都可以知道当前的危险程度 

# 原理

## 概率转换
这个公式是 GSSM 风险量化逻辑的核心，它利用统计学中的**极值理论**将“物理间距”转化为了“概率风险”。

$$p(s, n|X) = (Pr(S > s|X))^n$$

---

### 1. 公式理解

*   **$S$**：是一个**随机变量**，代表在某种特定背景下，两个道路使用者之间可能出现的“间距”。
*   **$s$**：是当前时刻**实际测量到**的具体间距数值（例如：1.5米）。
*   **$X$**：代表**交互背景（Context）**。这不仅仅是一个数字，而是一个包含天气（如下雨）、路面状况、车辆当前速度、历史轨迹等信息的集合。
*   **$n$**：代表**冲突强度**，也可以理解为“观测次数”。它描述了在 $n$ 次类似的交互中，当前这个间距 $s$ 能够维持其“最小值”地位的频次。
*   **$Pr(S > s | X)$**：这是一个**条件概率**，表示：在背景 $X$ 下，随机发生一次交通交互，其产生的间距 $S$ **大于**当前实测间距 $s$ 的概率。
    *   例如：如果在雨天（$X$），99.9% 的车距都保持在 1.5米（$s$）以上，那么这个概率就是 0.999。
*   **$p(s, n|X)$**：这是最终的**目标概率**，表示：在背景 $X$ 下，连续进行 $n$ 次独立的观测，所有这 $n$ 次观测的间距都**依然大于** $s$ 的概率。换句话说，它是 $s$ 作为这 $n$ 次观测中“最小值”的概率边界。

---

### 2. 环境到安全标准
1.  **假设：** 间距大于当前 $s$ 的概率为 $P = Pr(S > s | X)$。
2.  **连乘：** 观测 $n$ 次，所有间距都大于 $s$ 的概率是 $P^n$。
3.  **寻找强度：** 我们想知道，观测多少次（$n$ 等于多少），这个概率会掉到一半（0.5）？这意味着在这个强度下，当前的 $s$ 有 50% 的可能性成为这 $n$ 次观测中的最小值。
4.  **解方程：**
    $$P^n = 0.5$$
    $$\ln(P^n) = \ln 0.5$$
    $$n \ln P = \ln 0.5$$
    $$n = \frac{\ln 0.5}{\ln P}$$
5.  **最终分值：** 为了把这个可能非常巨大的 $n$ 变成人类好理解的分数，取对数：$M = \log_{10} n$。

在 GSSM 模型中，**$M$ 代表风险等级（Risk Level）**。

你可以把它类比为地震的“震级”：它是一个**对数刻度**，用来衡量当前这个驾驶行为在当前环境下到底有多“极端”。

以下是 $M$ 的三个维度的含义拆解：



### 3.M 物理含义：罕见程度&风险等级
从数学上讲，$M = \log_{10} \hat{n}$。这里的 $\hat{n}$ 是指：在完全相同的交通背景下，你需要观测多少次交互，才能遇到一次像现在这么近（或更近）的间距。

*   **$M = 0$**：表示这是一个**中位数**行为。即在相同的路况下，有一半的人比你离得近，一半的人比你离得远。这通常是安全的。
*   **$M = 3$**：代表这种行为非常罕见。在 1,000 次类似的交互中，只有 1 次会像你现在这么近。这通常意味着已经处于危险边缘。
*   **$M = 4$**：极度危险。10,000 次类似交互中才出现一次的极端行为。

> 当 $s$ 小于背景 $X$ 下的中位间距时，对应的 $M$ 较大，碰撞风险更高。特别是当 $s = 0$ 时，$M$ 为无穷大，表示发生了真实的碰撞。


## 概率分布推导

### 1. 核心任务：参数化概率分布
在之前的定义中，风险取决于 $Pr(S > s|X)$。为了让计算机能够处理这个概率，我们需要知道间距 $s$ 服从什么样的统计分布。
*   **目标：** 用一个参数集 $\phi(X)$ 来描述间距的累积分布函数 $F_S(s; \phi(X))$。
*   **可训练性：** 只要我们确定了分布的形式，神经网络就可以通过学习来预测这些参数 $\phi(X)$，从而使风险量化变得可计算。

---
### 2. 关键假设：对数正态分布 (Lognormal Distribution)
作者根据先前的研究，假设在特定的交互背景 $X$ 下，道路使用者之间的间距 $s$ 服从**对数正态分布**。

*   **分布参数：** 包含两个参数：均值 $\mu$ 和方差 $\sigma^2$。神经网络的任务就是输出这两个值：$\hat{\phi}(X) = (\hat{\mu}(X), \hat{\sigma}^2(X))$。


#### 公式 (3)：概率密度函数 (PDF)
$$f_S(s; \phi(X)) = \frac{1}{s\sqrt{2\pi\hat{\sigma}^2(X)}} \exp \left( - \frac{(\ln s - \hat{\mu}(X))^2}{2\hat{\sigma}^2(X)} \right)$$
这代表了在背景 $X$ 下，不同间距 $s$ 出现的可能性大小。

#### 公式 (4)：参数化后的 GSSM
将 $Pr(S>s|X)=1-F_S(s;\phi(X))$ 代入 $M=\log_{10}n$ 后：

$$
\mathrm{GSSM}(s,X)
=
\log_{10}\!\left[
\frac{\ln 0.5}{\ln\!\big(1-F_S(s;\phi(X))\big)}
\right]
=
\log_{10}\!\left[
\frac{\ln 0.5}{\ln\!\Big(\tfrac12\big[1-\mathrm{erf}\big(\frac{\ln s-\hat\mu(X)}{\sqrt{2\hat\sigma^2(X)}}\big)\big]\Big)}
\right]
$$

关键中间量是 **标准化对数间距**（越小越“挤”）：

$$
z=\frac{\ln s-\hat\mu(X)}{\hat\sigma(X)}.
$$

$z$ 进入 erf → 得到 $Pr(S>s|X)$ → 再变成风险等级 $M$。网络**从不直接回归 $M$**；它只学 $(\mu,\sigma)$，危险程度是代入实测 $s$ 后算出来的。

---

### 3. 网络怎么学到均值 / 方差（最重要）

**监督信号不是事故标签，而是自然驾驶里真实测到的间距 $s$。**

对每条样本 $(s_i,X_i)$：

1. 网络 $g_W(X_i)$ 输出 $\hat\mu(X_i)$、$\hat\sigma^2(X_i)$（训练时实际常预测 $(\mu,\log\sigma^2)$ 以保数值稳定）。
2. 假设在该背景下 $\ln S\sim\mathcal{N}(\mu,\sigma^2)$，即 $S$ 为对数正态。
3. 用 **负对数似然（NLL）** 强迫「网络给出的分布」能解释观测到的 $s_i$：

$$
\ell_{\mathrm{NLL}}(s_i,X_i)
=
\frac12\Big[\ln(2\pi)+\ln\hat\sigma^2(X_i)
+\frac{(\ln s_i-\hat\mu(X_i))^2}{\hat\sigma^2(X_i)}\Big]
+\ln s_i
\quad\text{(论文 Eq.5)}
$$

直觉拆开：

| 项 | 在干什么 | 学到什么 |
| --- | --- | --- |
| $(\ln s-\mu)^2/\sigma^2$ | 观测落在分布中心附近则小 | **$\mu$ 被拉向同类背景 $X$ 下 $\ln s$ 的典型值**（“正常间隙”的对数均值） |
| $\ln\sigma^2$ | $\sigma$ 太小会罚“装得太准”、太大也会因前一项不匹配而亏 | **$\sigma$ 学到同类背景下间隙的离散程度**（雨天/拥堵时正常波动更大 → $\sigma$ 更大） |
| $\ln s$ | 对数正态 PDF 的雅可比项 | 与参数无关的常数项（对固定 $s$） |

因此：

- 训练集几乎全是 **正常交互**；没有“危险=1”的标签。
- 网络学的是 **$p(s\mid X)$：在背景 $X$ 下，人们通常把车留多远、波动多大**。
- 这就是“环境 → 安全标准”：$\phi(X)=(\mu(X),\sigma(X))$ 就是该环境下的可调安全模板。

再加 **SmoothNLL**：对 $X$ 加微小噪声得 $X'$，用 JS 散度惩罚 $\phi(X)$ 与 $\phi(X')$ 剧变，避免连续轨迹上风险分跳变（论文 Eq.6）。

---

### 4. $\mu$、$\sigma$ 与最终危险程度 $M$ 的关系

推理时固定网络，只测当前间距 $s$：

```text
X ──► 网络 ──► (μ, σ)     ← “这种情况下正常该留多远、多散”
s ──► 与 (μ, σ) 比较 ──► Pr(S>s|X) ──► n ──► M = GSSM
```

# 训练过程 


## 1. 完整的训练流程图：

```mermaid
flowchart LR
    X_i[原始特征 Xi] --> Encoder[编码器]
    X_i --> Noise[添加微小噪声]
    Noise --> X_prime[扰动特征 Xi']
    
    X_prime --> Encoder
    
    Encoder --> Dist_i["(μ, σ²)"]
    Encoder --> Dist_prime["(μ', σ'²)"]
    
    Dist_i -- "NLL：用观测间距 s 拟合 lognormal" --> Label[真实观测间距 s]
    Dist_i -- "JS：分布要平滑" --> Dist_prime
    
    Label --> Optimizer[优化器: 调整全网络权重]
    Dist_prime --> Optimizer
```

> 训练结束只得到 $g_W:X\mapsto(\mu,\sigma)$。**风险分 $M$ 不在 loss 里**；部署时拿当前 $s$ 代入公式 (4) 现算。

---

## 2. 网络结构 (Network Architecture)

目标很窄：给上下文 $X$ 出 $(\mu,\log\sigma^2)$，不是端到端回归风险分。附录 A.3 明确说架构为验证 GSSM 而**故意做轻**；激活全程 **GELU**。

```text
X_C (即时) ──► MLP 编码器 ──► 若干 64-d token θ_C
X_E (环境) ──► MLP 编码器 ──► 4 个 64-d token θ_E
X_T (历史) ──► LSTM 编码器 ──► 5 个 64-d token θ_T
                    │
                    ▼ 拼接成 token 序列 + 正交高斯随机特征
                    ▼ BatchNorm
                    ▼ Attention Pool：6 × Self-Attention（特征融合主路径）
                    ▼ 2 层 CNN, k=3（token 序上局部混合）
                    ▼ 双头 3 层 MLP → μ 与 log(σ²)
```

$$\phi(X)=g_D\big([\theta_C;\theta_E;\theta_T]\big),\quad
\hat\phi=(\hat\mu,\widehat{\log\sigma^2})$$

---

### 2.1 输入拆成三组，为何分开编

| 组 | 内容 | 编码器 | Encoding unit（每单元 → 1 个 token） |
| --- | --- | --- | --- |
| $X_C$ | 交互双方**当前瞬时**状态 | **5 层 MLP** | **每个标量/特征单独一个 token**（便于后面做特征归因） |
| $X_E$ | 外部环境类别 | **4 层 MLP** | 先 one-hot，再合成 **4 块**：天气 / 光照 / 路面 / 交通密度 → 各 1 token |
| $X_T$ | 过去 **2.5 s** 运动学时间序列 | **单层单向 LSTM** | 时间反转后送入 LSTM；输出里每 0.5 s 取 1 个 → **5 个 token**（覆盖最近 0.5/1/1.5/2/2.5 s） |

**$X_C$ 里典型量（相对坐标系，原点在主体 $i$，y 轴沿 $i$ 速度）：**  
车长 $l_i,l_j$、平均半宽、双方速度模、对象速度分量、相对速度相关项、$|\boldsymbol{v}_{ij}|\mathrm{sgn}(\Delta v)$、航向角差、多向间距极角 $\rho_{ij}$；可选主体加速度。  
**注意：** $s$（径向间距）是监督目标，不进 $X$；且 $X_T$ 会 **随机 dropout 部分值置 0**，防止历史序列泄漏间距信息。

**$X_E$：** 光照（昼/暮/夜有灯/夜无灯…）、天气（晴/雾/雨/雪…）、路面（干/湿/冰/泥…）、密度（LOS A–F）。类别特征，不是连续轨迹。

**$X_T$：** 窗口内 $\{\omega_i,|\boldsymbol{v}_i|,x_{\boldsymbol{v}_j},y_{\boldsymbol{v}_j}\}$ 等；反转时间再进 LSTM，使“靠近当前时刻”的信息在序列前端被优先编码。

**为何 token 在编码器内互不混：** 归因（Expected Gradients）要对「某一 encoding unit」独立算贡献；若编码器内部就把速度和天气搅在一起，归因会失意义。融合留给解码器。

每个 token 维数固定为 **representation dim = 64**（表 A.2）。

---

### 2.2 解码器总览

三路 token 拼成一条序列后，解码器按固定顺序走：

1. 加 **正交高斯随机特征**（确定性、绑位置，enrich / 正则）  
2. **BatchNorm**（对齐尺度）  
3. **Attention Pool**（主融合，§2.3）  
4. **CNN $k=3$**（局部再混）  
5. **双头 3 层 MLP** → $\hat\mu$ 与 $\widehat{\log\sigma^2}$

推理只出 $(\mu,\sigma)$；风险 $M$ 仍用公式 (4) 后置计算。

---

### 2.3 Attention Pool：把一堆 token 压成少数向量

一句话：

> **Self-attention** 是 token↔token 交换信息（$N\to N$）；**Attention pooling** 是用少量 query 从大量 token 里“捞”重要信息，做 $N\to M$（常 $M=1$ 或 $M\ll N$）的压缩。

#### 和普通 pooling 的差别

有一段特征：

$$
X=[x_1,x_2,\ldots,x_N],\quad x_i\in\mathbb{R}^d
$$

- Mean pooling：$\displaystyle z=\frac1N\sum_i x_i$（大家平权）  
- Max pooling：逐维取最大  

Attention pooling 先学「谁重要」，再加权：

$$
\alpha_i=\mathrm{softmax}(s_i),\qquad
z=\sum_{i=1}^{N}\alpha_i x_i
$$

$s_i$ 是 attention score。

#### 最常见实现：一个可学习 query

$$
q\in\mathbb{R}^d,\quad
Q=qW_Q,\; K=XW_K,\; V=XW_V
$$

$$
A=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt d}\right),\qquad
z=AV
$$

- $X$：例如 $N=100$ 个 token  
- $q$：只有 **1** 个 query  
- 输出 $z$：只有 **1** 个向量  

即 $[N,d]\to[1,d]$。这就是 pooling。

#### 对比 self-attention

| | Self-attention | Attention pooling |
| --- | --- | --- |
| Query 数 | $N$（每个 token 一个） | $1$ 或少数 $M$ |
| 计算 | $N\times N$ | $1\times N$ 或 $M\times N$ |
| 形状 | $N\to N$ | $N\to 1$ 或 $N\to M$ |
| 在问什么 | 「别人里谁对我有用？」 | 「整段里什么最值得汇总进最终表征？」 |

#### 和 `[CLS]` 的关系

`[CLS, x_1,\ldots,x_N]` 经多层 self-attention 后取 $h_{\mathrm{CLS}}$，也是一种**隐式** pooling（CLS 慢慢吸干序列信息）。  
显式 attention pooling 更直白：专门用 pooling query 做一次（或少数次）$N\to M$ 汇聚。

#### 多个 pooling query（$N\to M$）

VLM / VLA 里常见：

```text
576 image tokens
      ↓  Attention Pooling（32 个 learnable queries）
32 tokens → 送给 LLM / policy
```

$Q\in\mathbb{R}^{M\times d}$，$M\ll N$。各 query 可分工（主体 / 前车 / 行人 / 车道…），不必手写语义，模型能学 specialization。比平均池化强，因为不是一锅粥。

#### 交通例子（直觉）

BEV / 上下文特征：

$$
X=[x_{\mathrm{road}},x_{\mathrm{car1}},x_{\mathrm{ped}},x_{\mathrm{building}},\ldots]
$$

Mean pooling：路、建筑、车平权。  
Attention pooling（例如要左转）可能学成 $\alpha_{\mathrm{ped}}=0.35,\ \alpha_{\mathrm{car}}=0.30,\ \alpha_{\mathrm{building}}=0.01$，汇总向量主要表达**和当前决策相关**的信息。

#### 落回 GSSM

编码器给出一串独立上下文 token（速度、天气、历史片段…）$\in\mathbb{R}^{L\times 64}$。解码器用 **Attention Pool（论文实现：6 层在特征 token 上的 attention 融合）** 做跨特征汇聚，再经 CNN $k=3$ 局部平滑，双头 MLP 读出 $(\mu,\log\sigma^2)$。

```text
L 个特征 token  ──Attention Pool──► 融合表征 ──► (μ, σ)
```

雨天该多大权重调制相对速度，由 attention 权重决定，而不是手写规则。

---

### 2.4 参数量、超参与算力

| 输入配置 | 参数量 | 解码器占比 |
| --- | ---: | ---: |
| 仅 $X_C$ | 773,286 | ~95.9% |
| $X_C+X_E$ | 857,486 | ~87.5% |
| $X_C+X_E+X_T$（完整） | **885,664**（<0.9M） | ~85.8% |

参数几乎都在解码器（Attention Pool + CNN + 双头），编码器很轻。

| 超参 | 值 | 含义 |
| --- | --- | --- |
| Representation dim | 64 | 每个特征 token 维度 |
| Attention Pool | 6 × self-attn block | 跨特征全局融合（主融合） |
| CNN | 2 层，k=3 | 融合后的局部混合 |
| MLP heads | 各 3 层 | 分别出 $\mu$、$\log\sigma^2$ |
| Batch size | 512 | |
| LR | $10^{-4}$ | |
| Dropout | 0.2 | |
| Max epochs | 150 | |
| SmoothNLL 的 $\beta$ | 5 | JS 平滑项权重 |
| 扰动噪声 | 变量范围的 1% | 生成 $X'$ 做平滑 |

A100 上完整模型约 **每毫秒 ~4 万次交互查询**；25 ms 内可算约一千次交互——满足车载实时。

> 架构为验证指标服务，不是冲 SOTA 大模型；换更强 backbone 仍应保持「$X\mapsto(\mu,\sigma)$，风险公式后置」这一接口。

---

# 实验结果 

作者在 **2,591 起真实的事故和近乎事故**（来自 SHRP2 数据库）上验证了模型。

### 1. 检测准确性：全面超越基准
GSSM 在各项指标上均显著优于传统的物理指标（如 TTC2D、ACT）。

| 指标 | **GSSM** | ACT | TTC2D |
| :--- | :--- | :--- | :--- |
| **AUPRC (准确性得分)** | **0.900** | 0.824 | 0.818 |
| **高召回率下的精准度 (Recall $\geq$ 90%)** | **0.814** | 0.795 | 0.674 |

### 2. 预警及时性：黄金 2.6 秒
*   **中值提前时间 (mTTI)：** GSSM 能在碰撞发生前 **2.6 秒** 发出警报。
*   **预警稳定性：** 相比于 ACT 和 TTC2D，GSSM 的预警时间分布更集中（置信区间更窄），意味着它在不同场景下的表现更稳健。

<!-- Bar Chart: GSSM 与传统指标的准确性对比 (AUPRC) -->

### 3. 不同交互场景的泛化能力
GSSM 在各种复杂的交互中都保持了极高的准确率，尤其是传统指标难以处理的侧向和路口冲突。

*   **追尾 (Rear-end)：** AUPRC 0.858
*   **相邻车道 (Adjacent lane)：** AUPRC 0.771
*   **路口穿越/转弯 (Crossing/Turning)：** AUPRC 0.747
*   **合并 (Merging)：** AUPRC 0.865

> GSSM 在所有交互场景中，在以安全为重点的检测准确性方面都明显更有效。这在追尾之外的冲突中尤为突出。 [场景表现](https://alphaxiv.org/abs/2505.13556v5?page=16)

## 索引信息

> 类别：论文笔记 / 自动驾驶安全 / 风险评估  
> 索引标签：#GSSM #自动驾驶 #风险评估 #安全指标 #极值理论 #交通交互 #事故预警

