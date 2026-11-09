> 最终答案对不代表推理对，而定理证明根本没有最终答案可对。DeepSeekMath-V2 的做法是先训一个能「指出问题」的证明 verifier，用 meta-verification 防它编造问题，再把这个 verifier 当 reward model 训 generator，并强制 generator 在同一次输出里按同一套 rubric 给自己打分。verifier 与 generator 交替迭代，新证明由「放大验证算力」自动打标，回头继续喂 verifier。

# 论文概览

论文：**DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning**  
作者：Zhihong Shao、Yuxiang Luo、Chengda Lu、Z.Z. Ren、Jiewen Hu、Tian Ye、Zhibin Gou、Shirong Ma、Xiaokang Zhang  
机构：DeepSeek-AI  
首次公开：2025-11-27（arXiv v1）  
底座：DeepSeek-V3.2-Exp-Base

- [arXiv](https://arxiv.org/abs/2511.22570)
- [PDF](https://arxiv.org/pdf/2511.22570)
- [Code / Model](https://github.com/deepseek-ai/DeepSeek-Math-V2)
- 未找到公开会议接收信息

这篇要解决的不是「怎么把 AIME 刷更高」，而是 **outcome reward 用不了的时候，reward 从哪来**。答案是：让另一个 LLM 读证明、找问题、打分，再想办法让这个打分本身可信。

相关笔记：[[rl-basic]]（advantage / GRPO 基础）、[[rl-r1_zero_critical]] 与 [[rl-grpo_group_std_identity]]（GRPO 的组内记账）、[[rl-opsa]]（同样在追问「dense token 信号到底来自哪」）、[[training-sft_rl]]。

# 背景：final answer reward 的两个断点

RLVR 的标准形态是：采样答案 → 和 ground truth 比对 → 0/1 reward → GRPO。这条链在两个地方断：

1. **答案对 ≠ 推理对。** 靠错误互相抵消、靠记忆相似题，都能撞对数字。reward 是推理正确性的不可靠代理。
2. **证明题没有可比对的数字。** IMO / Putnam 这类题要的是逐步严格推导，`\boxed{}` 里没有东西可以判。

后果是：只用 final answer reward 训出来的模型，写自然语言证明时经常逻辑不闭合，而且**几乎不会怀疑自己**——把明显有洞的证明高置信度地判为正确。作者把这件事叫做 **generation-verification gap 消失**：如果验证能力不比生成能力强，就没有可用的改进信号。

作者的三条前提假设（论文写成 observations，本质是设计依据）：

- 人不需要参考答案也能找出证明里的问题；
- 在放大验证努力之后仍找不到问题的证明，更可能是对的；
- **「找出有效问题所需的努力」本身可以当作证明质量的代理**，从而拿来优化生成。

第三条是整套方法的支点：它把「证明对不对」这个不可直接判定的量，换成「多少次独立验证之后还挑不出毛病」这个可以花算力去逼近的量。

# 关键对象：先钉死四个模型 / 数据集

| 符号 | 是什么 | 输入 | 输出 |
| --- | --- | --- | --- |
| $\pi_\varphi$ | proof verifier | 题 $X$、证明 $Y$、评分 rubric $\mathcal{I}_v$ | 一段 proof analysis $V$：先汇总发现的问题，再给分 $s'\in\{0,0.5,1\}$ |
| $\pi_\eta$ | meta-verifier | $X,Y,V$、meta rubric $\mathcal{I}_{mv}$ | 对 $V$ 本身的分析 + 质量分 $ms\in\{0,0.5,1\}$ |
| $\pi_\theta$ | proof generator | 题 $X$ | 证明 $Y$ + 自评 $Z$（自评按同一套 $\mathcal{I}_v$，含自打分 $s'$） |
| $\mathcal{D}_p$ | 题库 | — | 17,503 道 AoPS 竞赛证明题 |
| $\mathcal{D}_v$ | verifier 冷启动数据 | — | $(X_i,Y_i,s_i)$，$s_i$ 由数学专家按 rubric 标 |
| $\mathcal{D}_{mv}$ | meta-verifier 数据 | — | $(X_i,Y_i,V_i,ms_i)$，$ms_i$ 专家标 |

评分 rubric 是三档，不是连续分：

- **1**：完全正确，每步都交代清楚；
- **0.5**：整体逻辑成立，但有细节省略或小错；
- **0**：没真正解决题目、有致命错误或严重缺失。

rubric 里还有一条硬约束（附录 A.2）：**引用文献不豁免证明义务**。除非解答自己把被引结论也证了，否则不能给 1。这条是为了堵「我引用某定理所以成立」这种最常见的伪严格。

# 方法：三段 RL + 一个自动打标闭环

<img src="assets/dsm2_fig1_cnml_categories.png" width="700">

**Fig.1｜五类题上的平均证明分。** 蓝 Gemini 2.5-Pro、橙 GPT-5-Thinking-High、绿 DeepSeekMath-V2。几何差距最大（0.17 / 0.15 vs 0.52）。注意这张图的打分者是**本文自己的 verifier**，不是人；跨模型比较受这一点限制。

## 第一段：把 verifier 训出来

给定 $(X,Y)$，verifier 要输出分析和分数。RL 的 reward 只有两块：

- **格式 $R_{\text{format}}$**：指示函数，检查回复里同时出现「Here is my evaluation of the solution:」和跟在固定句式后、写在 `\boxed{}` 里的分数；
- **分数 $R_{\text{score}}$**：和专家标注的接近程度

$$
R_{\text{score}}(s_i',s_i)=1-\lvert s_i'-s_i\rvert .
$$

目标是**乘性**的：

$$
\max_{\pi_\varphi}\;
\mathbb{E}_{(X_i,Y_i,s_i)\sim\mathcal{D}_v,\;(V_i',s_i')\sim\pi_\varphi(\cdot\mid X_i,Y_i)}
\bigl[R_{\text{format}}(V_i')\cdot R_{\text{score}}(s_i',s_i)\bigr].
$$

格式不对直接归零，不是扣一点分。

冷启动数据怎么来：AoPS 爬 17,503 道题（优先奥赛、集训队选拔、2010 年后明确要求证明的题）→ 用 DeepSeek-V3.2-Exp-Thinking 的一个变体生成候选证明（该模型没为定理证明优化过，倾向写得短而错，所以**提示它多轮自我改写**以提高完整度）→ 按题型随机抽样，专家逐条按 rubric 打分。

verifier 的 RL 起点是 DeepSeek-V3.2-Exp-SFT（在数学和代码推理数据上做过 SFT 的版本），不是 Base。

## 第二段：meta-verification 堵住「编问题」

上一步只监督**分数**，不监督**理由**。漏洞很直接：面对一个 $s_i<1$ 的坏证明，verifier 只要把分数猜对就能拿满 reward，哪怕它列出的问题是编的。这会让 verifier 在被当作 reward model 时不可信——它给低分的理由 generator 没法修。

于是引入 meta-verifier $\pi_\eta$：它不重新解题，也不重判证明对错，只审 verifier 的那段分析。附录 A.3 把审查拆成四块：

1. **Step Restatement**：分析里复述的解答行为，回原文核对是否真的存在；
2. **Defect Analysis**（论文点明这是最重要的一块）：指出的错误 / 缺陷是否真的成立；
3. **Expression Analysis**：表述是否准确；
4. **Score Analysis**：最终分数和它自己找到的缺陷是否匹配。

meta-verifier 自己也用 RL 训，reward 结构和 verifier 一样（format + score，对着专家标的 $ms_i$）。

训好之后，回头**加强 verifier**，reward 变成三项连乘：

$$
R_V=R_{\text{format}}\cdot R_{\text{score}}\cdot R_{\text{meta}} .
$$

$R_{\text{meta}}$ 就是 meta-verifier 给的质量分。连乘的含义是：**分数猜对但理由是编的，reward 一样塌**。

增强版 verifier 同时在 $\mathcal{D}_v$ 和 $\mathcal{D}_{mv}$ 上训，$\mathcal{D}_{mv}$ 上沿用训 meta-verifier 的那套 reward。结果是**一个模型同时会做验证和元验证**——这一点后面高算力搜索会用到。

效果：在 $\mathcal{D}_v$ 的验证集上，verifier 分析的平均质量分（由 meta-verifier 评）从 0.85 升到 0.96，**证明分预测的准确率保持不变**。

能钉死的就是这一句：分析质量涨了，打分准确率没掉。论文没有给「加不加 meta-verification 会让最终 generator 的证明分差多少」的消融。

## 第三段：generator 被迫给自己打分

朴素做法是把 verifier 当 reward model：

$$
\max_{\pi_\theta}\;
\mathbb{E}_{X_i\sim\mathcal{D}_p,\;Y_i\sim\pi_\theta(\cdot\mid X_i)}[R_Y],
\qquad
R_Y=\pi_\varphi(\cdot\mid X_i,Y_i,\mathcal{I}_v)\text{ 给出的证明分}.
$$

但作者观察到一个具体失败：**让 generator 在一次输出里既写证明又自评时，它倾向宣称自己对**，哪怕外部 verifier 轻易能挑出洞。它能照外部反馈改，却不能用同样的严格度审自己。

修法是把自评写进训练目标。generator 输出证明 $Y$ 之后，接一段自评 $Z$，格式和 rubric 与 verifier 完全一致，自评里含一个自打分 $s'$。然后用 verifier 同时评这两截：$Y$ 得 $R_Y=s$，$Z$ 得 meta-verification 分 $R_{\text{meta}}(Z)=ms$。

$$
R=R_{\text{format}}(Y,Z)\cdot\bigl(\alpha\,R_Y+\beta\,R_Z\bigr),
\qquad
R_Z=R_{\text{score}}(s',s)\cdot R_{\text{meta}}(Z),
$$

取 $\alpha=0.76$、$\beta=0.24$。注意结构：format 在**外面乘**，两项质量分在里面加权求和。$R_Z$ 内部又是乘性的——自打分准 **且** 自评理由站得住，才拿得到 $\beta$ 那一份。

这套 reward 造出三条激励：

| 行为 | 后果 |
| --- | --- |
| 证明错，但老实承认 | $R_Y$ 低，$R_Z$ 可以拿满 |
| 证明错，谎称正确 | $R_Y$ 低，$R_Z$ 也低（$s'\neq s$） |
| 证明对，且准确判断自己严格 | 两项都高，最优 |
| 定稿前尽量找问题、修问题 | 直接抬高 $R_Y$，是拿高分的主路径 |

论文原话是「让模型显式知道自己的 reward function，并通过刻意推理而不是盲目试错去最大化它」。附录 A.1 的生成 prompt 把 rubric 原文抄给了 generator，还直白写着「你不能作弊，作弊我们会发现并惩罚」。

## 闭环：放大验证算力来自动打标

generator 变强之后会写出 verifier 一次挑不出毛病的证明。这些恰恰是 verifier 最需要的训练数据，但人工标注跟不上——题越难、错误越隐蔽。

作者的观察是两条：

1. 采更多 verifier 样本，抓到真实问题的概率上升；
2. **复核 verifier 指出的问题就是 meta-verification，而这件事比从零找问题容易，也更 sample-efficient。**

于是自动打标流程是：

1. 每条证明生成 $n$ 份独立验证分析；
2. 对报出问题（分数 0 或 0.5）的分析，各生成 $m$ 份 meta-verification；多数确认则该分析判为 valid；
3. 看给出**最低分**的那些分析：若至少 $k$ 份 valid，证明就打上这个最低分；若所有验证尝试都没找出正当问题，打 1；否则丢弃或转人工。

$n,m,k$ 论文没有给具体数值。最后两轮训练迭代里，这条流水线**完全替代了人工标注**，作者只说抽检结果与专家判断吻合，没给一致率数字。

## 迭代顺序

RL 算法用 GRPO。每轮迭代：

1. 先优化 proof verification；
2. proof generator **从 verifier 的 checkpoint 初始化**，再训生成；
3. 从第二轮起，verifier 的初始化用一个经 rejection fine-tuning、把上一轮验证与生成能力**合并**过的 checkpoint。

所以「verifier」和「generator」在后期不是两个独立模型，而是同一个 checkpoint 谱系上按任务分化的两个角色。最终评测里也是**一个模型**同时干生成和验证。

# 推理侧：把验证算力当搜索预算

方法本身只给出「怎么训」。真正把 IMO 分数拉起来的是三种测试时用法，接口不同：

**1. One-shot。** 每题 8 条证明；正确性由 8 份验证分析多数投票判定。

**2. 顺序精化（self-verification 驱动）。** 先生成「证明 + 自评」，然后把上一轮输出重新喂回 generator（附录 A.4 的 refinement prompt），让它去解决自己列出的问题。**停止条件是自评给到满分，或达到最大轮数**。每题开 32 条独立精化线程。

<img src="assets/dsm2_fig2_sequential_refine.png" width="440">

**Fig.2｜ISL 2024 上轮数换分数。** Pass@1（每线程最终证明的平均分）1 轮 0.15 → 8 轮 0.27；Best@32（每题选自评分最高的那条）0.26 → 0.42。Best@32 明显高于线程均值，是「自评能区分好坏」的直接证据；两条线都还在往上走。

作者对这里的解释值得记：难题上模型**知道**自己的证明不成立，但 128K context 装不下「一次性修完所有问题」，所以要靠多轮把上下文接长。

**3. 高算力搜索。** 维护一个候选证明池：

- 初始 64 条证明，每条配 64 份验证分析；
- 每轮按平均验证分选出 64 条最高分证明，各配 8 份随机抽的分析，**优先抽那些报出问题（0 / 0.5）的**；
- 每个「证明 + 分析」对生成 1 条精化证明，回填池子；
- 最多 16 轮，或某条证明**通过全部 64 次验证**即停。

停止条件是这套方法的核心接口：不是「达到某个分数」，而是「放大到 64 次独立验证都挑不出毛病」。对应前面第二条前提假设。

# 实验结论

<img src="assets/dsm2_table1_competitions.png" width="420">

**Table 1｜竞赛成绩。** 灰底=完整解出，下划线=部分分。IMO 2025 解出 5/6，83.3%；CMO 2024 解出 4 题另有 1 题部分分，73.8%；Putnam 2024 解出 11/12、剩下一题小错，98.3%（118/120），高于人类最高分 90。两项高中赛事均达金牌线。

<img src="assets/dsm2_fig3_proofbench.png" width="700">

**Fig.3｜IMO-ProofBench，人工评分。** 除 DeepSeekMath-V2 外的数字全部引自 Luong et al. (2025)。Basic 集 99.0，超过 Gemini Deep Think (IMO Gold) 的 89.0；Advanced 集 61.9，略低于其 65.7，但明显高于 GPT-5(20.0)、Gemini 2.5 Pro(17.6) 等。这是全文唯一由人打分的跨模型对比。

一个值得记的定性观察：**没完全解出的题，generator 通常能自己指出证明里真实存在的问题；完全解出的题则能通过全部 64 次验证。** 这说明失败模式是「知道不对但修不动」，而不是「自以为对」——正是第三段 reward 设计要换来的行为。

# 不足：躲开了什么，没解决什么

躲开了：ground-truth 答案、形式化语言、外部更强 teacher 的 logits，以及后期的人工标注。

没解决 / 论文没给：

- **Fig.1 的裁判是自家 verifier。** 跨模型的 CNML 比较存在自指风险；只有 IMO-ProofBench 是人工评分。
- **$n,m,k$、迭代轮数、各轮数据量都没写**，自动打标与专家的一致率只有定性描述。
- **meta-verification 只有一条链路证据**（分析质量 0.85→0.96，验证集上）。它对最终证明分的贡献没有消融。
- **$\alpha=0.76,\beta=0.24$ 没有扫参**，为什么是这两个数，正文没说。
- 最难的 IMO 级题目仍然打不下来；Advanced 集也没超过 Gemini Deep Think (IMO Gold)。
- 自然语言证明**没有形式化保证**。作者自己把这条路定位成「informal 推理去引导 formal prover」的上游，而不是替代 Lean。
- 全套结果依赖极大的测试时算力（64 证明 × 64 验证 × 最多 16 轮），论文没给单题成本。

# 启发（收到接口）

1. reward 可以不来自答案，而来自「**在放大验证之后仍找不到问题**」。这套接口适用于任何「难判定但可挑错」的任务，前提是挑错比从头做容易。
2. 生成式 reward model 会编理由。堵法不是让它更准，而是**再加一层只审理由、不审对错的模型**，并用**乘性** reward 让「猜对分数」单独拿不到奖励。
3. 想让模型的自评可信，就得把自评本身放进 reward，并且分开评「打分准不准」和「理由站不站得住」。只加「请自我检查」的 prompt 不改变激励。
4. 让 generator 从 verifier 的 checkpoint 初始化，是把验证能力当作生成能力的先验；这比再挂一个独立 critic 省一次前向。
5. 测试时的停止条件写成「通过 $N$ 次独立验证」，就把质量目标直接换算成了算力预算，可调、可解释。

## 索引信息

> 类别：论文笔记 / 强化学习 / 大模型 / 定理证明  
> 索引标签：#DeepSeekMath #自我验证 #MetaVerification #生成式RewardModel #GRPO #定理证明 #TestTimeCompute #IMO
