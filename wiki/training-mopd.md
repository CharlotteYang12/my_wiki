# MOPD：用多教师 On-Policy Distillation 整合 LLM 能力

> **一句话结论**：MOPD 不让多个领域 reward 在一次联合 RL 中互相拉扯，而是先从同一个 SFT checkpoint 并行训练领域专家，再让统一 student 在自己的 rollout 上接受对应专家的逐 token 蒸馏。它把“能力生产”和“能力整合”拆开，在 Qwen3-30B-A3B 上恢复了领域教师平均 **93.7%** 的能力增量。

## 论文概览

- **标题**：[MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training](https://arxiv.org/abs/2606.30406)
- **作者**：Wenhan Ma、Jianyu Wei、Liang Zhao、Hailin Zhang、Bangjun Xiao、Lei Li、Qibin Yang、Bofei Gao、Yudong Wang、Rang Li、Jinhao Dong、Zhifang Sui、Fuli Luo
- **机构**：Peking University、LLM Core, Xiaomi、University of Hong Kong、Renmin University of China
- **首次公开**：2026-06-29，arXiv v1
- **PDF**：[arXiv PDF](https://arxiv.org/pdf/2606.30406)
- **HTML**：[arXiv HTML](https://arxiv.org/html/2606.30406)
- **论文解读页**：[alphaXiv](https://www.alphaxiv.org/pdf/2606.30406)
- **OpenReview**：[Ir65sQ5tV6](https://openreview.net/forum?id=Ir65sQ5tV6)
- **公开展示**：[ICML 2026 RLxF Workshop](https://icml.cc/virtual/2026/workshop/54067)
- **Project / 官方代码**：未找到原论文作者公开的项目页或官方代码。后来的 [Open-MOPD](https://github.com/BytedTsinghua-SIA/Open-MOPD) 是另一组作者的开放复现与改进，不应当作本文官方实现。

MOPD 解决的不是“怎样把某一项能力 RL 得更高”，而是下一步问题：

> 已经有 Math、Instruction Following、SWE 等各自很强的 RL teacher，怎样把它们装进一个可部署模型，同时尽量不损失任何领域能力？

论文最值得读的三点：

1. **组织方式改变**：各领域独立做 RL，最后才整合，降低跨团队和跨 reward 的耦合。
2. **训练信号改变**：从 trajectory-level 稀疏 reward，换成 teacher 对 student rollout 的 token-level log-probability 差。
3. **teacher 不是越强越好**：与 student 同源、分布接近，比绝对能力更强但分布很远更重要。

## 为什么已有能力整合方式不够

不同领域天然需要不同 RL 系统：

- Math 使用可验证答案 reward；
- SWE 需要 sandbox、工具调用和多轮 agent rollout；
- Instruction Following 使用 rubric / constraint reward；
- Search、Safety 又有各自的数据、环境与评价器。

把这些任务直接混进一次 RL，并不只是“多加几种数据”。它把 reward 尺度、序列长度、采样环境、收敛速度和超参数全部耦合起来，容易产生 see-saw effect：一个领域上升，另一个领域回退。

| 范式 | 怎么整合 | 密集监督 | On-policy | 可并行 | 主要失败模式 |
| --- | --- | --- | --- | --- | --- |
| Param-Merge | 平均参数或合成 task vector | 否 | 不适用 | 是 | 权重空间不保证功能线性可合并 |
| Off-Policy Finetune | 用 teacher 生成固定回答，再做 SFT | 是 | 否 | 是 | student 推理前缀偏离 teacher 数据，产生 exposure bias |
| Mix-RL | 混合各领域 prompt 做一次联合 RL | 否 | 是 | 否 | reward、数据和收敛速度互相干扰 |
| Cascade RL | 各领域按顺序连续做 RL | 否 | 是 | 否 | 后续 RL 遗忘前面能力，训练链很长 |
| **MOPD** | 独立训练 teacher，再在 student rollout 上按领域蒸馏 | **是** | **是** | **是** | 依赖正确 routing 和 teacher–student 分布对齐 |

这里的 **on-policy** 是指蒸馏状态来自当前 student 自己生成的前缀，而不是 teacher 预先生成的静态 completion：

$$
x\sim\mathcal D,\qquad
y\sim\pi_\theta(\cdot\mid x).
$$

teacher 只负责在 student 已经走到的前缀 $(x,y_{1:t-1})$ 上打分。这样训练时和 student 推理时访问的是同一类状态，避免了标准 teacher-forcing SFT 的 exposure bias。

## 方法总览：先生产专家，再整合能力

![](assets/mopd_fig1_pipeline.png)

**Fig.1｜三阶段 MOPD pipeline。** 左侧先得到覆盖多领域的共同 SFT 起点；中间从同一起点并行训练各领域 RL teacher；右侧由 student 自己生成回答，按 prompt 领域把回答送给对应 teacher prefill，再用 reverse KL 更新 student。重点是 teacher 不替 student 生成轨迹。

### Stage 1：General SFT 建立共同起点

先在覆盖所有目标领域的广泛语料上训练一个 SFT model，记为 $\pi_{\mathrm{SFT}}$。它同时承担两个角色：

1. Stage 2 所有领域 teacher 的共同初始化；
2. Stage 3 MOPD student 的初始化。

共同起点不是无关紧要的工程设置。它限制了 teacher 与 student 的初始策略距离，是后续稳定蒸馏的核心条件。

### Stage 2：并行训练领域 RL teacher

对每个领域 $d$，从同一个 $\pi_{\mathrm{SFT}}$ 出发训练：

$$
\pi_{\phi_d}
\leftarrow
\operatorname{RL}_d(\pi_{\mathrm{SFT}}).
$$

每个领域可以使用自己的算法、reward、sandbox、采样长度和超参数。例如 Math 做 RLVR，SWE 做 executable-sandbox agent RL。各领域训练互不依赖，因此可以并行开发，单个领域失败也不必重启其他训练。

### Stage 3：在 student 自己的轨迹上按领域蒸馏

每个 optimization step 的数据流是：

1. **采样 prompt**：从多领域混合数据中取 $x$，同时保留其领域标签 $d$。
2. **student rollout**：student $\pi_\theta$ 生成 $y=(y_1,\dots,y_T)$。
3. **prompt routing**：根据 $d$ 把 $(x,y)$ 发给对应 frozen teacher $\pi_{\phi_d}$。
4. **teacher prefill**：teacher 不重新生成，而是在相同 student prefix 上计算逐 token 概率。
5. **policy update**：缩小 student 与该领域 teacher 的 token distribution 差异。

最终只部署一个 student；teacher group 仅在训练期间存在。

## 核心目标：Student-to-Teacher Reverse KL

给定领域 $d$ 的 prompt $x$ 和 student rollout $y\sim\pi_\theta$，论文最完整的目标是逐 token reverse KL：

$$
\mathcal L_{\mathrm{rev\text{-}KL}}
=
\mathbb E_{\substack{x\\y\sim\pi_\theta}}
\left[
\frac{1}{|y|}
\sum_t
\sum_v
\pi_\theta(v\mid x,y_{1:t-1})
\log
\frac{
\pi_\theta(v\mid x,y_{1:t-1})
}{
\pi_{\phi_d}(v\mid x,y_{1:t-1})
}
\right].
\tag{1}
$$

其中：

- $x$：prompt；
- $d$：prompt 对应的领域；
- $y$：student 自己生成的回答；
- $t$：回答中的 token 位置；
- $v$：完整词表中的候选 token；
- $\pi_\theta$：待训练的统一 student；
- $\pi_{\phi_d}$：该领域冻结的 RL teacher。

它最小化的是

$$
D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\phi_d}),
$$

即 student-to-teacher reverse KL。直觉上，student 在自己实际会访问的 prefix 上，尽量把概率质量放到 teacher 也认为合理的 token 上。相较 outcome reward，它不是等到完整回答结束才得到一个分数，而是每个 token 都有监督。

但要注意“dense”的准确含义：

- **PG 实现**：每个位置只使用实际采样 token 的 teacher/student log-probability 差，是“沿序列逐 token 密集”，不是完整词表监督；
- **Top-$k$ 实现**：每个位置同时利用 teacher 的 $k$ 个高概率 token，更接近分布蒸馏。

## 实现一：把 log-probability 差当作 token advantage

论文把 Eq. (1) 写成 policy-gradient 形式：

$$
\nabla_\theta\mathcal L
=
-
\mathbb E_{x,y}
\left[
\frac{1}{|y|}
\sum_t
\log
\frac{\pi_{\phi_d}(y_t)}{\pi_\theta(y_t)}
\nabla_\theta\log\pi_\theta(y_t)
\right].
\tag{2}
$$

于是定义 token-level distillation advantage：

$$
\widehat A_{\mathrm{MOPD},t}
=
\operatorname{sg}
\left[
\log\pi_{\phi_d}(y_t\mid x,y_{1:t-1})
-
\log\pi_\theta(y_t\mid x,y_{1:t-1})
\right].
\tag{3}
$$

$\operatorname{sg}$ 表示 stop-gradient。这个 advantage 很直观：

- $\widehat A_t>0$：teacher 比 student 更认可采样 token，应提高其概率；
- $\widehat A_t\lt 0$：teacher 认为该 token 的概率比 student 更低，应压低其概率；
- $|\widehat A_t|$：teacher 与 student 在这个 token 上的分歧强度。

为避免概率很小的 token 产生过大 log-ratio，论文做双边裁剪：

$$
\widehat A^{\mathrm{clip}}_{\mathrm{MOPD},t}
=
\operatorname{clip}
\left(
\widehat A_{\mathrm{MOPD},t},
-A_{\max},
+A_{\max}
\right),
$$

最终最小化：

$$
\mathcal L^{\mathrm{PG}}_{\mathrm{MOPD}}(\theta)
=
-
\mathbb E_{x,y}
\left[
\frac{1}{|y|}
\sum_t
\widehat A^{\mathrm{clip}}_{\mathrm{MOPD},t}
\log\pi_\theta(y_t)
\right].
\tag{4}
$$

实验默认 $A_{\max}=5$。这个形式能直接接入 PPO / GRPO trainer：rollout、token mask 和 policy loss 框架保留，只把 reward-based advantage 换成 teacher log-ratio advantage。不再需要 trajectory reward、group mean/std 或 value critic。

### 它和 GRPO 的关系

| 项目 | GRPO | MOPD-PG |
| --- | --- | --- |
| 信号来源 | verifier / reward model 的回答级 reward | domain teacher 的 token log-probability |
| 比较对象 | 同一 prompt 下多个回答 | 同一 token 上 teacher 与 student |
| advantage 粒度 | 通常 sequence-level，再广播给 token | 原生 token-level |
| rollout 数 | 通常每题 $G>1$ | 实验中 $N=1$ |
| critic | 不需要 | 不需要 |
| 主要风险 | 稀疏 reward、组内方差偏置 | teacher–student 分布差距、routing 与 teacher serving 成本 |

## 实现二：Top-$k$ 蒸馏及其修正项

PG 版本每个位置只观察一个采样 token，仍有采样方差。Top-$k$ 版本取 teacher 在位置 $t$ 的高概率 token 集：

$$
\mathcal T_t^d
=
\operatorname{TopK}_k
\left(
\pi_{\phi_d}(\cdot\mid x,y_{1:t-1})
\right).
$$

论文使用：

$$
\begin{aligned}
\mathcal L^{\mathrm{TopK}}_{\mathrm{MOPD}}(\theta)
=
\mathbb E_{x,y}
\Bigg[
\frac{1}{|y|}
\sum_t
\sum_{v\in\mathcal T_t^d}
\Bigg(
&\pi_\theta(v)
\log\frac{\pi_\theta(v)}{\pi_{\phi_d}(v)}\\
&-\pi_\theta(v)+\pi_{\phi_d}(v)
\Bigg)
\Bigg].
\end{aligned}
\tag{5}
$$

最后两个修正项不是装饰。若只在 top-$k$ 子集上截断 reverse KL，对单个概率 $p=\pi_\theta(v)$ 求导会得到：

$$
\frac{\partial}{\partial p}
\left[
p\log\frac pq
\right]
=
\log\frac pq+1,
$$

其驻点是 $p=q/e$，不是希望的 $p=q$。加入 $-p+q$ 后：

$$
\frac{\partial}{\partial p}
\left[
p\log\frac pq-p+q
\right]
=
\log\frac pq,
$$

驻点恢复为 $p=q$。这是 Eq. (5) 相比朴素 top-$k$ truncated KL 的关键。

Top-$k$ 还有系统价值：只需从 teacher service 回传每个位置的少量 token id 与 logit，而不是完整 vocabulary distribution。论文默认 $k=64$。

## 为什么必须使用 same-origin teacher

![](assets/mopd_fig3_teacher_alignment.png)

**Fig.3｜同源 teacher 与外部强 teacher 的训练动态。** 横轴都是训练 step；左图是 Math accuracy，越高越好；中图是 student–teacher reverse KL，越低越接近；右图是 student entropy。实线为同源 RL teacher，虚线为更大的外部 Qwen3-235B-A22B teacher。外部 teacher 初始 KL 约 $0.19$，是同源 teacher 的约 5 倍；PG 版本逐渐退化，Top-$k$ 版本约在 step 18 崩溃。

“更强 teacher 应该教得更好”在 on-policy distillation 中并不成立。原因是 teacher 评分的 prefix 来自 student：

1. 若两者同源，student rollout 大多还处于 teacher 的高概率区域；
2. teacher 能在这些 prefix 上给出平滑、有区分度的信号；
3. 若 teacher 分布相距很远，student token 普遍落入 teacher 低概率区；
4. advantage 主要变成负值，优化容易压缩 entropy、收窄到单一 mode，甚至发散。

Table 4 的定量结果：

| Math teacher | Loss | AIME25 | AIME26 | IFBench | IFEval | SWE-bench V. | Norm. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 同源 RL teacher | PG | 51.46 | 65.31 | 77.89 | 93.84 | 50.40 | **0.9373** |
| 同源 RL teacher | Top-$k$ | 51.77 | 64.79 | 75.85 | 93.07 | 50.20 | 0.9093 |
| Qwen3-235B-A22B | PG | 45.63 | 51.56 | 79.25 | 93.99 | 50.60 | 0.6003 |
| Qwen3-235B-A22B | Top-$k$ | 0.94 | 0.42 | 72.96 | 88.97 | 51.20 | **-1.1898** |

同源条件下 PG 与 Top-$k$ 很接近，说明这时单 token estimator 已经足够稳定；Top-$k$ 没有表现出预期的额外稳定性。真正决定训练是否稳定的不是 teacher 参数量，而是 teacher–student policy overlap。

## 工程实现：把 teacher prefill 当成异步 reward service

MOPD 相比普通 RL 多了一次 teacher prefill。若把它串行塞进 trainer，延迟会直接叠加。论文的实现是：

1. 每个领域 teacher 独立部署为 prefill service；
2. student sampler 持续生成；
3. 某条 rollout 完成后，立即异步发往对应 teacher；
4. teacher 返回逐 token log-probability 或 top-$k$ logits；
5. teacher prefill 与其他序列的 student sampling 重叠。

论文报告 teacher prefill 几乎没有带来可测的 wall-clock overhead。但这不等于“没有成本”：它仍需要额外 teacher 显存、计算和网络传输，只是关键路径延迟被 sampling 掩盖了。

## 实验设置：怎样读这些结果

### Qwen3-30B-A3B 受控实验

所有方法从同一个 Qwen3-30B-A3B-Base 的 general SFT checkpoint 开始。

| 领域 | 训练 / 评测特点 | Benchmark | 评测协议 |
| --- | --- | --- | --- |
| Math | RLVR；最大长度 32,768 | AIME25、AIME26 | 每题采样 32 次，报告 avg@32 |
| Instruction Following | IFBench recipe 合成；最大长度 32,768 | IFBench、IFEval | 每题采样 1 次 |
| SWE | R2E-Gym-Lite；最大长度 65,536；最多 50 轮交互 | SWE-bench Verified | 每题采样 1 次 |

所有 benchmark 使用 temperature $1.0$，不使用 top-$p$ 或 top-$k$ 截断。

训练配置中的关键差异：

| 方法 | Batch / rollout | 数据规模或混合 |
| --- | --- | --- |
| Domain RL | Math / IF：BS 144，$N=8$；SWE：BS 80，$N=8$ | Math / IF 约 175K sequence；SWE 约 150K |
| Mix-RL | BS 256，$N=8$ | Math : IF : SWE = 0.35 : 0.35 : 0.30 |
| MOPD | BS 2048，$N=1$ | 同样的 0.35 : 0.35 : 0.30；不使用 Dynamic Sampling |

### 归一化分数衡量“恢复了多少 teacher headroom”

不同领域从 SFT 到 RL teacher 的可提升空间不同，不能直接平均 raw accuracy。论文定义：

$$
\widetilde s_d
=
\frac{
s_d-s_d^{\mathrm s}
}{
s_d^{\mathrm t}-s_d^{\mathrm s}
},
$$

其中 $s_d^{\mathrm s}$ 是 SFT student，$s_d^{\mathrm t}$ 是领域 teacher，$s_d$ 是待评方法：

- $\widetilde s_d=0$：没有超过 SFT 起点；
- $\widetilde s_d=1$：完全追平领域 teacher；
- $\widetilde s_d>1$：超过 teacher；
- $\widetilde s_d\lt 0$：比 SFT 起点更差。

总分对领域做等权平均：

$$
\overline{\widetilde s}
=
\frac{1}{|\mathcal D|}
\sum_{d\in\mathcal D}
\widetilde s_d.
$$

这个指标回答的是“teacher 产生的能力增量被统一模型保留了多少”，不是绝对能力，也不能脱离所选 SFT baseline 和 teacher 单独比较。

## 主要结果：MOPD 最接近三个领域 teacher

| Method | AIME25 | AIME26 | IFBench | IFEval | SWE-bench V. | Norm. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Student（SFT-only） | 45.42 | 54.48 | 42.69 | 84.17 | 35.80 | 0.0000 |
| RL Teacher | 54.79 | 63.65 | 78.40 | 95.50 | 51.20 | 1.0000 |
| Mix-RL | 52.71 | 63.75 | 75.00 | 94.58 | 48.80 | 0.8818 |
| Cascade RL | 48.54 | 61.88 | 77.11 | 95.80 | 47.80 | 0.7752 |
| Off-Policy Finetune | 51.56 | 63.44 | **80.95** | 93.35 | 45.80 | 0.8241 |
| Param-Merge（Avg.） | 47.81 | 59.58 | 53.74 | 88.79 | 39.60 | 0.3280 |
| Param-Merge（Task Arithmetic） | 49.38 | 63.96 | 78.23 | **95.81** | 48.80 | 0.8574 |
| **MOPD** | 51.46 | **65.31** | 77.89 | 93.84 | **50.40** | **0.9373** |

MOPD 比最强 baseline Mix-RL 高 $0.0555$，即 5.5 个 normalized-score points。更重要的是它的三个领域分数都落在 $[0.91,0.95]$，范围只有 $0.044$；它不一定赢得每一个 raw benchmark，但最均匀地保留了各 teacher 的能力。

对照方法揭示了不同失败模式：

- **Cascade RL**：顺序为 IF $\rightarrow$ Math $\rightarrow$ SWE；后续 SWE 阶段使 Math 回退。
- **Off-Policy Finetune**：IF 可超过 teacher，但 SWE 只恢复约 65% headroom，静态 teacher trajectory 对 agent task 转移不均匀。
- **Param-Merge**：简单平均只有 0.328；Task Arithmetic 可到 0.857，但领域间波动仍大。
- **Mix-RL**：是最平衡的 baseline，但仍受稀疏 trajectory reward 和跨领域联合优化拖累。

![](assets/mopd_fig2_training_dynamics.png)

**Fig.2｜三领域训练动态与样本效率。** 横轴是该领域累计训练 sequence 数（K），纵轴是 accuracy。红线 MOPD 在 IF 约 25K、SWE 约 30K 就接近 teacher plateau；Mix-RL 通常需要 150K–180K。Math 的波动较大，但 MOPD 仍更早到达高水平。该图支持的是“每个 student token 都有 teacher 信号，因此单条 rollout 的监督密度更高”，不是 MOPD 总计算量更低。

## 309B MiMo-V2-Flash：工业规模是否仍有效

论文把完整 pipeline 用到 309B 参数的 MiMo-V2-Flash，teacher 覆盖 Math、Code、IF、SWE 与 Tool Use：

| Model | AIME25 | HMMT25 | LCB | IFBench | SWE-Bench V. | $\tau^2$-Bench | $\tau^2$-Telecom |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Student | 89.3 | 76.9 | 77.5 | 55.4 | 67.8 | 75.9 | 92.7 |
| Teacher | 93.9 | 82.6 | 82.6 | 68.9 | 74.2 | 79.6 | 95.0 |
| MOPD | **94.1** | **84.4** | **83.2** | 66.7 | 73.4 | **80.3** | **95.3** |
| MOPD $-$ Teacher | +0.2 | +1.8 | +0.6 | -2.2 | -0.8 | +0.7 | +0.3 |

7 个 benchmark 中 5 个达到或超过对应 teacher，IFBench 和 SWE-Bench Verified 分别低 2.2、0.8。它证明方法能进入 frontier-scale production pipeline，但不能替代 Qwen3 实验中的受控对比：MiMo 表没有 Mix-RL / Cascade 等同预算 baseline，也没有公开总训练 FLOPs。

## 多轮演化：整合后的 student 可以成为下一轮共同起点

一轮 MOPD 后，把统一 student 作为新起点，再训练新一轮 Math / IF teacher，之后再次 MOPD：

| Round | AIME25 | AIME26 | IFBench | IFEval | SWE-bench V. | Norm. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Iter 1 MOPD | 51.46 | 65.31 | 77.89 | 93.84 | 50.40 | 0.937 |
| Iter 2 RL Teacher | 54.27 | 65.52 | 81.46 | 95.65 | 50.40 | 1.030 |
| Iter 2 MOPD | 53.44 | 64.90 | 79.76 | 95.44 | 50.20 | **0.986** |

第二轮只训练和蒸馏 Math / IF，没有新 SWE teacher。结果说明：

1. Iter-1 student 上仍存在可被领域 RL 开采的 headroom；
2. 新 teacher 可以继续把能力注回统一 student；
3. Norm. 从 0.937 升至 0.986，但仍没有完全达到 Iter-2 teacher 的 1.030。

这形成一种可循环的后训练结构：

$$
\text{general student}
\rightarrow
\text{parallel domain RL}
\rightarrow
\text{MOPD integration}
\rightarrow
\text{stronger general student}.
$$

## 设计选择小结

| 设计选择 | 解决的问题 | 技术机制 | 证据 | 潜在局限 |
| --- | --- | --- | --- | --- |
| student on-policy rollout | 固定 teacher 数据的 exposure bias | teacher 在 student prefix 上评分 | MOPD 比 Off-Policy Finetune 高 0.1132 Norm. | student 进入 teacher 极低概率区域时信号可能失效 |
| per-prompt teacher routing | 多教师如何协同 | 每个已知领域映射到一个 frozen teacher | 三领域恢复 91%–95% headroom | 假设领域标签正确且任务边界清楚 |
| token-level log-ratio advantage | trajectory reward 稀疏 | 每个采样 token 都有 $\log\pi_T-\log\pi_S$ | IF / SWE 约 25K / 30K 达 plateau | reverse KL 可能 mode-seeking；依赖 teacher 校准 |
| same-origin teacher | 大 KL 导致训练不稳 | teacher 与 student 共享 SFT 初始化 | 初始 KL 约 0.04；外部 teacher 约 0.19 并崩溃 | 限制跨模型家族、跨 tokenizer 蒸馏 |
| Top-$k$ 修正 KL | 单 token estimator 方差与 full-vocab 通信量 | 只传 teacher top-64，加 $-p+q$ 修正驻点 | 同源条件 0.909 vs. PG 0.937 | top-$k$ 外的分布仅受 softmax 间接约束 |
| 异步 teacher service | prefill 串行延迟 | 与 student sampling 重叠 | 报告几乎无 wall-clock overhead | 总 FLOPs、显存和服务复杂度仍增加 |

## 优点、局限与隐含假设

### 优点

1. **把能力生产和整合解耦**：不同团队可并行优化各自 teacher，最后统一蒸馏。
2. **监督更密集**：teacher 把一个 trajectory reward 扩展成逐 token 学习信号。
3. **训练与推理状态匹配**：student 始终在自己的 prefix 上学习。
4. **容易接入 RL 基础设施**：PG 版本只需替换 advantage estimator。
5. **结果均衡**：不是只在少数 benchmark 上赢，而是三个领域都接近 teacher。

### 局限

1. **routing 被当成已知条件**：实验数据自带领域标签，没有验证模糊、多领域或错误 routing。
2. **teacher 分布必须接近 student**：强外部 teacher 反而导致 entropy collapse，限制跨模型能力搬运。
3. **计算成本没有消失**：每条 rollout 仍要额外经过 teacher prefill；论文只报告 wall-clock 被异步隐藏。
4. **完整复现受限**：general SFT corpus、部分训练数据与 MiMo 系统细节并未完整开放。
5. **统计报告有限**：主表没有置信区间或多随机种子方差；AIME 使用 avg@32，而其他任务单次采样。
6. **归一化分数依赖分母**：某领域 teacher headroom 很小时，微小 raw 变化可能被放大。
7. **领域 token 预算可能失衡**：论文按 prompt 比例混合，但不同领域回答长度差异很大，实际 token-level 梯度份额未必等于 prompt 份额。后续独立工作 [Open-MOPD](https://arxiv.org/abs/2608.19098) 正是把 sequence length、收敛速度和异步 staleness 识别为新的 capability imbalance 来源。

### 隐含假设

- 每个 prompt 都存在明确、唯一且可靠的最佳 teacher；
- teacher 在 student 访问的 prefix 上仍能给出可信概率；
- 同源 RL teacher 的能力提升已经编码进 token distribution，而不只体现在少数探索轨迹；
- token-level reverse KL 与最终 task success 足够一致；
- 异步 teacher score 的 policy staleness 不会显著破坏更新；
- 多轮迭代不会逐步放大 teacher 的错误、偏见或 reward hacking。

## 对研究和工程实践的启发

### 研究启发

- **Teacher selection 应考虑 policy distance**：不应只按 benchmark 分数选 teacher，可以联合约束能力与初始 KL。
- **Routing 可以从硬标签扩展到软组合**：让一个 prompt 同时获得多个 teacher 信号，但必须处理相互矛盾的 token distribution。
- **优化预算应按 token 和 capability gap 分配**：prompt 比例不能代表实际梯度份额。
- **把 reward 与 distillation 结合**：teacher log-ratio 提供 dense shaping，verifier reward 保证最终正确性，可能减少“模仿 teacher 错误”。
- **研究 reverse KL 的 mode-seeking 边界**：特别是 teacher/student overlap 较低时，entropy collapse 是核心风险。

### 工程启发

如果要复现，优先保证：

1. 所有 teacher 与 student 共享 tokenizer、架构家族和 SFT 初始化；
2. 数据携带可靠 domain id，并记录每个 domain 的 prompt share、token share 与梯度范数；
3. 上线前监控 student–teacher KL、policy entropy、advantage 正负比例和裁剪比例；
4. teacher prefill 服务异步化，并监控 score staleness、队列长度和网络 payload；
5. 先用 PG 版本建立稳定 baseline；只有通信或方差成为瓶颈时再引入 Top-$k$；
6. 保留各领域独立评测，不能只看一个平均 Norm. score。

## 总结

MOPD 的核心不是一种更复杂的 RL objective，而是一种后训练分工：

> 各领域 RL 负责把能力推高，on-policy distillation 负责把这些能力稳定地收回一个统一模型。

最有说服力的证据是 Qwen3-30B-A3B 上的受控比较：MOPD 的 normalized score 为 0.937，超过 Mix-RL 的 0.882，并把三个领域都保持在 teacher headroom 的 91%–95%。最关键的负面结论同样重要：绝对能力更强但分布不同的 teacher 会让训练退化甚至崩溃。

因此，MOPD 更准确的适用边界是：**多个同源、领域清晰、可独立强化的 teacher 之间的能力整合**。它还没有解决任意异构 teacher 的通用知识融合。

## 索引信息

> 类别：大模型后训练 / 强化学习  
> 索引标签：#MOPD #OnPolicyDistillation #MultiTeacher #PolicyDistillation #PostTraining #ReverseKL #CapabilityIntegration
