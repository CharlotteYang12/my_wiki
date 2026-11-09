> R1-Zero 式强化学习的效果，既取决于 RL 算法，也取决于基础模型和提示模板。提出了Dr. GRPO—— GRPO Done Right 同时去掉按回答长度和奖励标准差归一化，用 Qwen2.5-Math-7B 配合 Dr. GRPO 直接做 RL，Oat-Zero-7B 在 AIME 2024 上达到 43.3%，五项基准平均 51.4%。

# 论文概览

论文：**Understanding R1-Zero-Like Training: A Critical Perspective（Dr. GRPO）**  
作者：Zichen Liu、Changyu Chen、Wenjun Li、Penghui Qi、Tianyu Pang、Chao Du、Wee Sun Lee、Min Lin  
机构：Sea AI Lab、National University of Singapore、Singapore Management University  
首次公开：2025-03-26；本文按 arXiv v2（2025-10-06）  
接收：COLM 2025；另有 [AI4Math @ ICML 2025 Poster](https://openreview.net/forum?id=jLpC1zavzn)，Submission 64

- [arXiv](https://arxiv.org/abs/2503.20783)
- [PDF](https://arxiv.org/pdf/2503.20783)
- [Code](https://github.com/sail-sg/understand-r1-zero)
- [Models](https://huggingface.co/collections/sail/oat-zero-understanding-r1-zero-like-training-67dcdb07b9f3eb05f1501c4a)
- [Oat framework](https://github.com/sail-sg/oat)


# 背景

## deepseek R1-Zero 
DeepSeek-R1-Zero 从 **DeepSeek-V3-Base（约 671B）**出发，目标是用大规模 RL 探索数学、编程、STEM、逻辑等推理任务中的能力

### 它到底在优化什么

token generation 是 MDP。状态是问题和已生成前缀：

$$
s_t=[q_1,\ldots,q_M,o_1,\ldots,o_{t-1}],
$$

动作是下一个 token $o_t$，transition 是确定性的 append。rule verifier 通常只在整条 response 末尾给 outcome reward：

$$
R(q,o)=
\begin{cases}
1,&o\text{ 含正确最终答案},\\
0,&\text{otherwise}.
\end{cases}
$$

论文把 KL 设为 0：这里不是 learned reward model，因此没有 reward-model extrapolation 这一类 OOD 风险，不需要用 reference policy 保护 RM 的支持集。这是作者对数学 verifier 的设定，不等于奖励绝对可靠：answer extraction 漏洞、格式退化和 reward hacking 仍可能存在，也不应外推到通用 RLHF。

R1-Zero-like 训练是否能启动，至少要过两道门：

1. **QA 门**：base LM 得在给定 template 下真的回答问题，而不是续写网页。
2. **探索门**：同题多采样时至少偶尔答对；若 pass@$G=0$，group RL 没有正样本。


## 背景 model和它的template们
| Template | 给模型的信号 | 典型输出 | 主要特点 |
|---|---|---|---|
| **R1 template** | “先在 `<think>` 中推理，再在 `<answer>` 中给出答案” | `<think>推理过程</think><answer>最终答案</answer>` | 强调显式推理过程和固定输出格式 |
| **Qwen-Math template** | “请逐步解题，并把最终答案放在 `\boxed{}` 中” | `推理过程……\boxed{最终答案}` | 使用 Qwen 的对话格式，适合数学解题 |
| **No template** | “直接面对这道题并生成回答” | `题目 → 直接生成答案或推理` | 干预最少，可能更好地保留基础模型原有能力 |

| 阶段 | Template 是否影响 | 原因 |
| --- | --- | --- |
| 预训练 | 间接影响，通常不是主要因素 | 预训练主要学习下一个 token；但训练数据本身的格式，例如“问题—答案”是否拼接在一起，会决定模型之后是否适应某种 template。 |
| SFT | 关系很强 | SFT 会让模型学习训练数据中的输入格式和输出格式。训练时使用什么 template，推理时最好使用相同或兼容的 template，否则可能出现格式不匹配，导致精度下降。 |
| RL | 关系非常强 | Template 决定 RL 开始时模型能否正常回答、是否会生成推理过程，以及奖励函数能否正确解析答案。它还会影响 RL 的初始精度和最终精度。 |


# Base model：所谓「涌现」可能早就在预训练里
## Template 先把 completion model 变成 policy
> 恰当的模板能让已有能力以适合 RL 的方式表现出来——能作答，也能探索到可获奖励的轨迹 

![](assets/r1zero_fig3_base_attributes.png)

**Fig.3｜三种初始属性。** 左：template 能否诱发答题；中：不同温度下 pass@8，衡量能否采到正确路径；右：self-reflection 检测计数。三个指标都在 RL 前测。

> 基础模型在 RL 开始前就可能已经会回答、会探索，也会出现自我反思式表达；而模板会显著影响这些能力表现出来的方式。因此，评估 RL 的贡献时，不能只看训练后模型表现或推理文本变长，还要看它的基础模型和模板在训练前已经带来了什么。并且，“出现自我反思”本身不等于“准确率更高”；论文对 DeepSeek-R1-Zero 的分析也没有发现反思行为必然对应更高的推理准确率


测试 6 个 base model、500 道 MATH 题：

- Llama / DeepSeek 系列加合适的 R1 template 后，回答率明显提高；
- DeepSeek-V3-Base 无 template 时回答率最低，更接近纯 completion model；
- Qwen2.5 反而无 template 时回答率最高，接近 100%。

中图 pass@8 表明测试模型都能偶尔采到正确路径，因此具备启动 verifier RL 的必要条件。它不证明后续一定能学好，只排除了「组内永远全错」。

## Qwen2.5 无 template 更强：证据与猜测分开

论文 Table 1：

| Model | 4-shot 平均 | R1 template | Qwen template | No template |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-Math-1.5B | 19.7 | 7.9 | 24.2 | **33.1** |
| Qwen2.5-Math-7B | 23.8 | 0.0 | 26.5 | **38.2** |


能钉死的是：在这五个数学 benchmark、greedy、3k token 下，无 template 最好，平均相对 4-shot 约提高 60%。

不能钉死的是原因。论文**猜测** Qwen2.5-Math 预训练见过拼接的 question-answer 文本，直接学了 $p_\theta(q;o)$，所以 base model 已经像 SFT model；没有公开数据配方证据证明这条因果链。

## Aha moment 不是 RL 独占

DeepSeek-V3-Base 在 RL 前也能生成 “Aha”“wait” 一类 self-reflection 文本；R1-Zero 中这类模式更多，但出现 self-reflection 与答对没有正相关。

这只能否定「看到关键词 = RL 从零发明反思」的强叙事。检测器由关键词与 LLM judge 交叉构成，附录仍展示 false positive，因此不能升级成「RL 没有创造任何新 reasoning strategy」。

# GRPO 的两个 bias：先分开

![](assets/r1zero_fig1_drgrpo.png)

**Fig.1｜公式和 token efficiency。** 左边红色标出 Dr. GRPO 删除的 $1/\lvert o_i\rvert$ 与 $1/\mathrm{std}(R)$；右边同样 reward 水平下，Dr. GRPO 停在更短输出。图顶部没有保留论文英文 caption。

标准 PPO 的目标对 response 中 token 求和。原始 GRPO 实现常写成：

$$
\frac{1}{G}\sum_{i=1}^G
\frac{1}{\lvert o_i\rvert}
\sum_{t=1}^{\lvert o_i\rvert}
\min\left(
\rho_{i,t}\widehat A_i,\,
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\widehat A_i
\right),
$$

其中

$$
\widehat A_i=
\frac{R_i-\operatorname{mean}(R_{1:G})}
{\operatorname{std}(R_{1:G})}.
$$

![](assets/r1zero_fig4_biases.png)

**Fig.4｜两个除法是两种 bias。** 橙色箭头表示 response-level 的 $1/\lvert o_i\rvert$；蓝色圆表示 question-level 的 $1/\mathrm{std}(R)$。它们作用的轴不同，不能只说「去 std 就解决过长」。

| Bias | 除了什么 | 在重加权谁 | 直接后果 |
| --- | --- | --- | --- |
| Response-level length bias | 每条 response 的 $\lvert o_i\rvert$ | 同题内不同长度 response | 正 advantage 的短答案更新更大；负 advantage 的长错误惩罚更小 |
| Question-level difficulty bias | 每题组内 $\mathrm{std}(R)$ | batch 内不同题 | 低 std 的非退化组被相对放大；全对 / 全错则无对照 |

## Length bias：长错误为什么越罚越轻

对正确 response，$\widehat A_i>0$。除以长度后，同样总 advantage 被分给更多 token，短正确答案的每条 response 更新更强。

对错误 response，$\widehat A_i<0$。长度越长，整条 response 的平均惩罚越小；于是 optimizer 会偏好「更长但仍错误」的路径。训练中长度和 reward 同时涨，不能自动解释成 reasoning 变深。

论文还检查 trl、OpenRLHF、verl、SimpleRL-Zero、Open-Reasoner-Zero，当时这些 PPO / GRPO 实现都含 response-length normalization。这个 bias 早于 GRPO，可能来自预训练 `loss.mean()` 的实现习惯。

## Std bias：问题之间的预算被改了

题目间权重偏差的风险是：**训练不再按原本的数据分布，平均优化每道题的期望奖励，而会额外偏重某些题目、轻视另一些题目。**


这可能带来几类问题：

- **优化重心偏移**：模型会更多优化被放大的题组，而不是按训练题目分布均衡提升。
- **梯度尺度不均**：某些题的样本更新很强，另一些题的更新相对弱，训练可能更不稳定或更难调参。
- **能力分配不理想**：模型可能把学习资源花在某些题组上，却没有相应提升整体泛化表现。



简单说：**问题不是模型“比较了不同题目”本身，而是每道题被不同的 std 再缩放，可能让训练过度关注某些题组。**

### GRPO 的 std 按题目组计算，不是全 batch

设一个训练 batch 有 $B$ 道题，每题采样 $G$ 个回答。**标准 GRPO 分别对每道题自己的 $G$ 个回答计算奖励标准差**，不是把整个 batch 的 $B\times G$ 个奖励混在一起计算。论文公式也是先对题目 $q_b$ 采样一组回答，再用该组奖励计算 advantage（论文第 5 页）。

对第 $b$ 道题，采样回答 $o_{b,1},\dots,o_{b,G}$，得到奖励：

$$
R_{b,1},R_{b,2},\dots,R_{b,G}.
$$

先只在这道题的 $G$ 个回答中计算平均奖励：

$$
\mu_b=\frac{1}{G}\sum_{i=1}^{G}R_{b,i},
$$

再在同一组回答中计算标准差：

$$
\sigma_b=
\sqrt{
\frac{1}{G}
\sum_{i=1}^{G}(R_{b,i}-\mu_b)^2
}.
$$

每个回答的 advantage 为：

$$
A_{b,i}=\frac{R_{b,i}-\mu_b}{\sigma_b}.
$$

因此，回答 $o_{b,i}$ 只和**同一道题的其他回答**比较。这个标量通常赋给该回答的所有生成 token：

$$
A_{b,i,t}=A_{b,i}.
$$

这里用总体标准差写法说明概念。论文规定的是组内标准化，但没有在公式中写数值稳定用的 $\varepsilon$；具体代码可能采用不同的方差估计约定或稳定处理，不能把某种实现细节当成论文必定规定的参数。

### 和全 batch 统一归一化的区别

按题目组归一化时，每道题都有自己的 $\mu_b$ 和 $\sigma_b$：

$$
A_{b,i}=\frac{R_{b,i}-\mu_b}{\sigma_b}.
$$

如果改成全 batch 统一归一化，则先计算一个全局均值和标准差：

$$
\mu_{\mathrm{batch}}
=
\frac{1}{BG}\sum_{b=1}^{B}\sum_{i=1}^{G}R_{b,i},
$$

$$
\sigma_{\mathrm{batch}}
=
\sqrt{
\frac{1}{BG}\sum_{b=1}^{B}\sum_{i=1}^{G}
(R_{b,i}-\mu_{\mathrm{batch}})^2
},
$$

$$
A_{b,i}^{\mathrm{batch}}
=
\frac{R_{b,i}-\mu_{\mathrm{batch}}}{\sigma_{\mathrm{batch}}}.
$$

两者的参照系不同：

- **组内归一化**：回答和同一道题的其他回答比较；
- **全 batch 归一化**：回答和 batch 内所有题的回答比较。

例如，容易题可能大多数回答正确，难题可能大多数回答错误。GRPO 会按两道题各自的奖励分布分别缩放；全 batch 归一化则用同一把尺度衡量两组样本。后者不是本文描述的 GRPO advantage。

### 为什么除组内 std 会产生 difficulty bias

一道题的组内标准差较小时，只要奖励不是完全相同，除以较小的 $\sigma_b$ 就会放大该题的 advantage。因此，一道题对梯度的影响不仅取决于相对奖励，还取决于这一组奖励的离散程度。论文称其为 **question-level difficulty bias**：不同题目的组内奖励方差不同，会在策略更新中获得不同的有效权重（论文第 6 页）。

以 $G=8$、正确奖励为 $1$、错误奖励为 $0$ 为例：

- 题目 A：7 个正确、1 个错误，$\mu_A=0.875$、$\sigma_A\approx0.331$。正确回答的 advantage 约为 $0.378$，唯一错误回答约为 $-2.646$；
- 题目 B：4 个正确、4 个错误，$\mu_B=0.5$、$\sigma_B=0.5$。正确和错误回答的 advantage 分别为 $+1$、$-1$。

A 题的少数错误得到很大的负 advantage，而 B 题的正负回答都是单位幅度。std normalization 因而不是给所有样本统一乘一个常数，而是在题目之间重新分配更新权重。

### 组内 advantage 如何进入 policy loss

忽略 KL 项和其他实现细节，GRPO 的简化损失可写为：

$$
\mathcal{L}_{\mathrm{GRPO}}
=
-\frac{1}{B}
\sum_{b=1}^{B}
\frac{1}{G}
\sum_{i=1}^{G}
\frac{1}{|o_{b,i}|}
\sum_{t=1}^{|o_{b,i}|}
\min\left(
r_{b,i,t}A_{b,i},
\operatorname{clip}(r_{b,i,t},1-\epsilon,1+\epsilon)A_{b,i}
\right),
$$

其中：

$$
r_{b,i,t}
=
\frac{\pi_\theta(o_{b,i,t}\mid q_b,o_{b,i,<t})}
{\pi_{\theta_{\mathrm{old}}}(o_{b,i,t}\mid q_b,o_{b,i,<t})}.
$$

组内 std 会缩放该回答所有 token 对 policy loss 的贡献。式中的 $1/|o_{b,i}|$ 是另一个独立问题：它按回答长度重新加权；本文分别把二者称为 question-level difficulty bias 和 response-level length bias（论文第 5–6 页）。

后来的 [[rl-grpo_group_std_identity]] 对 binary reward 给出更精确边界：

- 非静默组里，GRPO 相对不除 std 的 Dr. GRPO 更重视低 $\sigma$ 的难度两端；
- 但全对 / 全错时 $\sigma=0$，组内没有梯度；
- 因此「极端题相对权重大」与「极端题经常 silent」可以同时成立。

# Dr. GRPO：同时去掉两个 normalization

Dr. GRPO 的 advantage：

$$
\widehat A_i^{\mathrm{Dr}}
=R_i-\operatorname{mean}(R_{1:G}).
$$

换成带 batch 题目下标的写法，就是：

$$
\widetilde A_{b,i}=R_{b,i}-\mu_b.
$$

它仍让每个回答和同题组均值比较，但不再被不同题目的 $\sigma_b$ 额外缩放。最简洁地区分是：**GRPO 每题组内先减均值、再除本组 std；Dr. GRPO 每题组内只减均值，不除 std。** 全 batch 统一归一化则是另一种目标，不是本文公式中的 GRPO（论文第 7 页）。

response aggregation 不再除 $\lvert o_i\rvert$，而是除一个全局固定 generation budget $L_{\max}$：

$$
\frac{1}{G}\sum_{i=1}^G
\frac{1}{L_{\max}}
\sum_{t=1}^{\lvert o_i\rvert}
\min\left(
\rho_{i,t}\widehat A_i^{\mathrm{Dr}},\,
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)
\widehat A_i^{\mathrm{Dr}}
\right).
$$

$L_{\max}$ 是常数，只改整体学习率尺度，不会让不同 response 因自身长度得到不同权重。组均值 advantage 与 RLOO 只差 $G/(G-1)$ 常数。




# 实验怎么读

核心训练对照使用 Qwen2.5-1.5B base、R1 template、MATH train、Math-Verify；评 AIME2024、AMC、MATH500、Minerva Math、OlympiadBench。

看三组量：

1. **Training reward**：是否学到 verifier reward。
2. **正确 / 错误输出长度**：长度涨在有用 reasoning，还是错误 overthinking。
3. **五榜平均**：短了以后是否掉准确率。

![](assets/r1zero_fig5_dynamics.png)

**Fig.5｜Dr. GRPO 主要砍掉错误长度。** 两者 training reward 和平均 benchmark 接近；GRPO 的训练输出继续涨到约 1000 token，Dr. GRPO 稳在约 500。正确答案长度相近，错误答案差最大：GRPO 约 1.9k，Dr. GRPO 回落到约 1.0k。

这支持「原始 GRPO 的增长部分来自 optimizer bias」，但不能说所有 long CoT 都无用：Dr. GRPO 的正确输出仍从约 150 增到 400+。

## 两个 bias 谁主导什么

![](assets/r1zero_fig8_ablation.png)

**Fig.8｜分别删除 length / std normalization。** 去 length norm 的蓝线和 Dr. GRPO 红线最短，说明长度主要由 response-level bias 驱动；去任一 bias 的 variant 都比 vanilla GRPO 有更高 reward / benchmark，但曲线只有一个小规模 setting。

## 最小 recipe 的结果

![](assets/r1zero_fig2_main_results.png)

**Fig.2｜7B 主结果。** Oat-Zero-7B 在 AIME 2024 为 43.3%，五榜平均 51.4%；图中所有方法按论文的 3k generation budget 对齐。

论文 Table 4 的完整边界：

- Oat-Zero-7B：AIME 43.3、AMC 62.7、MATH500 80.0、Minerva 30.1、OlympiadBench 41.0，平均 51.4；
- OpenReasoner-Zero-7B @ 3k 平均 43.0；@ 8k 为 45.9；
- R1-Distill-Qwen-7B @ 8k 平均 54.7，高于 Oat-Zero，但它是 distillation 且预算更长；
- 因而「SOTA」应限定为论文当时比较的 7B R1-Zero-like / AIME 设置，不是所有 7B reasoning model 的绝对最高。

# Template、数据覆盖和 pretraining

论文还给出三个容易被总榜遮住的结果：

1. **失配 template 会先毁掉能力**：Qwen2.5-Math-1.5B 无 template 初始很强，R1 template 初始低；合适数据上的 RL 能重新爬到约 40%。
2. **覆盖不总等于规模**：Qwen-Math template 下，简单且 OOD 的 GSM-8K 也能把难榜明显拉高。若 base policy 已有知识，RL 可能是在强化已有行为，不是在灌新知识。
3. **领域预训练提高 RL ceiling**：Llama-3.2-3B 原版经 Dr. GRPO 平均 3.3→6.8；FineMath 预训练后 6.0→14.8；NuminaQA 拼接预训练模型 0.14→20.7。

第三点证明「先放入领域能力，RL 更能释放」，但 NuminaQA 的初始 greedy 分数极低又 RL 涨很大，不能简化成初始 accuracy 越高 ceiling 越高。

# 启发、不足与隐含假设

## 启发

1. **先测 base policy，再谈 RL 涌现**：回答率、pass@$G$、template 敏感性和预训练痕迹都是必要 baseline。
2. **长度是结果，不是能力指标**：至少把正确 / 错误输出长度分开；若增长集中在错误样本，先查 aggregation bias。
3. **两个 normalization 要分开消融**：length norm 管 response，std norm 管 question；只报「Dr. GRPO 更好」看不出机制。
4. **rule reward 可以省 reference model**：数学 / 代码 verifier 可靠时，去 KL 能省显存与算力；learned RM 不应照搬。
5. **小而匹配的数据可能够用**：若知识已在 base model 里，RL 数据更像行为选择器，而不是知识库。

## 不足

1. **“unbiased” 有目标约定**：它指恢复 token-sum PPO / REINFORCE 目标；换成 sequence-average、token-average 或长度有意正则化时，所谓 bias 取决于你要优化的单位。
2. **Qwen / 数学集中**：主要结论来自 Qwen2.5 与 verifiable math；代码、agent、通用偏好 reward 未验证。
3. **预训练泄漏只是 hypothesis**：无 template 强不等于一定见过拼接 QA 数据。
4. **Aha 检测不等于机制识别**：关键词和 LLM judge 都有 false positive；“出现反思文本”不代表真正在线纠错。
5. **std 的分析尚不完整**：原论文指出 difficulty bias，但没处理 finite-$G$ silent mass、group-size law；这由后来的恒等式论文补上。
6. **最终提升不只来自 optimizer**：base model、template、question set、去 KL、训练预算都一起变了；Oat-Zero 主结果不能当成 Dr. GRPO 单项消融。
7. **无 KL 不等于无分布问题**：binary checker 不会像 learned RM 那样外推失真，但 policy 仍可能钻解析器漏洞、牺牲语言质量或变成 benchmark-specific。

## 隐含假设

- Math-Verify 的 binary final-answer reward 足够代表 reasoning quality；
- 正确答案长度增长更可能是有用推理，错误长度增长更可能是浪费；
- 五个数学 benchmark 能代表 R1-Zero-like reasoning；
- 固定 $L_{\max}$ 的 token-sum 目标就是用户真正想优化的 sequence-level 目标。

# 和新 std 恒等式论文的关系

| 问题 | 本文（2025） | [[rl-grpo_group_std_identity]]（2026） |
| --- | --- | --- |
| Length bias | 提出并实验验证 | 不研究 |
| Question std bias | 指出每题除 std 改变权重 | 给 binary reward 的有限组精确式 |
| Silent groups | 未系统展开 | $p^G+(1-p)^G$ |
| Group size | 经验设定 | $G^\star\approx[8\epsilon p(1-p)]^{-1}$ |
| Dr. GRPO | 去 length + std | 只沿 std 轴与 GRPO 比 |
| DAPO | 不在主线 | dynamic sampling = 丢 $\sigma=0$，但不等于完整 DAPO |

两篇合起来的稳健结论是：

> 不要把 per-response length mean 或 per-question std division 当成纯数值稳定技巧。它们分别决定「一条回答怎么计权」和「一道题怎么分训练预算」。

# 总结

这篇最重要的贡献不是宣称 RL 没有用，而是把 credit 拆开：

- base model 和 template 决定初始 policy 是否能答、能探索；
- 预训练已经含 self-reflection 痕迹，Aha 不能只靠关键词归功于 RL；
- GRPO 的 length normalization 会偏向长错误，std normalization 会重排问题权重；
- Dr. GRPO 去掉两者，在相近准确率下显著降低无效 token。

最强证据是正确 / 错误长度分拆与两项 bias 的消融；最大边界是数学 binary verifier、Qwen 系 base model，以及 “unbiased” 依赖目标定义。

## 索引信息

> 类别：论文笔记 / 强化学习 / 大模型后训练 / R1-Zero  
> 索引标签：#R1Zero #GRPO #DrGRPO #LengthBias #DifficultyBias #Reasoning #Qwen #RLVR
