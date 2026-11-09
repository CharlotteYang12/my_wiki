> GRPO 除以组内标准差（常被概括为“除以方差”），本来是为了防止高方差噪声主导训练；但在自动驾驶里，组内方差往往表示场景难度，难场景的关键梯度反而会被压小。NoRD 去掉这个 std（Dr. GRPO），不用 CoT、少一半以上数据，也能把 NAVSIM / WaymoE2E 开到能比的档。

# 投稿与资源

| | |
| --- | --- |
| 论文 | [NoRD: A Data-Efficient Vision-Language-Action Model that Drives without Reasoning](https://arxiv.org/abs/2602.21172) |
| 作者 / 机构 | Ishaan Rawal, Shubh Gupta, Yihan Hu, Wei Zhan；Applied Intuition / Texas A&M / UC Berkeley |
| arXiv 首次 | 2026-02-24（v1）；本文按 v3（2026-06-05） |
| 接收 | [CVPR 2026](https://nord-vla-ai.github.io/)（项目页、GitHub bib、Scirate 作者注释）；未找到 OpenReview |
| PDF | [arXiv](https://arxiv.org/pdf/2602.21172) |
| Project | [nord-vla-ai.github.io](https://nord-vla-ai.github.io/) |
| Code | [Applied-Intuition-Open-Source/nord](https://github.com/Applied-Intuition-Open-Source/nord) |
| Weights | [AppliedIntuitionResearch/nord](https://huggingface.co/AppliedIntuitionResearch/nord) · [nord-base](https://huggingface.co/AppliedIntuitionResearch/nord-base) |

适合已经知道 GRPO 组内比分、想弄清「除不除 std」会怎样的读者。相关笔记：[[rl-r1_zero_critical]]（Dr. GRPO 原文）、[[rl-grpo_group_std_identity]]（binary reward 的有限组恒等式）、[[rl-basic]]、[[world_model-ad_world_models]]。

# 背景：驾驶 VLA 为什么又贵又慢

主流驾驶 VLA 是两段：大库 + 自然语言 CoT 做 SFT，再用 GRPO 对齐 PDM / RFS。AutoVLA 一类能把 NAVSIM 刷高，但付三笔账：采数、标推理、推理时多吐一长串 token。

NoRD 的假设是：CoT 不一定是规划的因果因；EMMA / SimLingo 已经在普通榜上证明可以不推理。问题变成：把数据砍到 8 万条、完全不标推理，再接标准 GRPO，为什么几乎不动（76.66 → 77.18，+0.67%）？是弱 SFT 本身没潜力，还是优化器把信号吃掉了？

![](assets/nord_fig1_pipeline.png)

**Fig.1｜两条训练链。** 上：教师模型造推理 → 大库 SFT → RL。下：小库只 SFT 轨迹 token，RL 专门对付弱 policy。看的是学习负担从 SFT 挪到 RL，不是再造一个更大的推理模型。

# 关键术语

| 术语 | 是什么 | 为什么需要 | 和谁配套 |
| --- | --- | --- | --- |
| NORD-BASE | Qwen2.5-VL-3B 只做轨迹 SFT，无 CoT | 故意把 SFT 做弱，把学习留给 RL | 8 万 NAVSIM 样本；k-disc 2048 词表 |
| difficulty bias | 组内 reward 方差大时，除 std 把 $\lvert A\rvert$ 压小 | 难开场景失败多、方差大，梯度反而最小 | [[rl-r1_zero_critical]]；binary reward 的不同边界见 [[rl-grpo_group_std_identity]] |
| Dr. GRPO | $A_i=R_i-\bar R_g$，**不除**组内 std | 让中等难度、高方差组仍有可用更新 | NoRD 的 RL 段；另加 DAPO 非对称 clip，无 KL |
| k-disc token | 0.5 s 轨迹段聚类成 2048 个离散 token | 直接续写动作，不经语言推理 | 词表扩进 Qwen；512 词表会掉到 PDMS 83.1 |

# 方法：弱 policy 上的状态转移不是问题，advantage 才是

输入：前 / 左前 / 右前三路 RGB，过去 1.5 s 轨迹 token，当前速度和加速度，高层命令（左 / 右 / 直行）。输出：10 Hz 未来轨迹 token（NAVSIM 8 个 / 4 s，WaymoE2E 10 个 / 5 s）。中间没有语言推理。

![](assets/nord_fig5_architecture.png)

**Fig.5｜NoRD。** 视觉编码器 + 语言 tokenizer + 动作 tokenizer，直接出 action tokens。效率来自少 token，不是来自更强的世界模型。

1. **离线词表**：训练集聚类成 2048 个 0.5 s 轨迹中心，新 embedding 按原词表的均值 / 协方差初始化。
2. **SFT**：next-token 预测这些轨迹 token。NAVSIM 约 8 万条；WaymoE2E 从官方训练集约 20% 再 85/15 切，约 1.2 万条。
3. **Rollout**：verl + vLLM，每条输入 $G=8$，温度 1.0。
4. **Reward**：$r=(r_f+r_l+r_d)/1.5$。格式对（`TRAJ_xxxx`）给 0.25，长度对给 0.25；任务分是 PDM 或归一化 RFS，再压到 $[0,1]$。
5. **更新**：Dr. GRPO + DAPO 非对称 clip（低 $-0.2$、高 $0.1$），**不加 KL**。

PDM（论文补充材料）是乘性安全门：

$$
\mathrm{PDMS}=\mathrm{NC}\times\mathrm{DAC}\times\frac{5\cdot\mathrm{TTC}+2\cdot\mathrm{C}+5\cdot\mathrm{EP}}{12}
$$

一项安全分接近 0，整条轨迹就接近 0。弱 SFT 在急转、变道上经常撞，组内分数两极分化：简单直行均值高、方差低；中等难度均值落在 $[0.2,0.65]$、方差高。

## 标准 GRPO 为什么失效
<img src="assets/nord_fig2_reward_dist.png" width="500">

**Fig.2｜弱 SFT 的组均值–方差。** 横轴是组内平均 PDM，色带是组 std。红框是高方差、GRPO 学不动的主体；绿框是低方差、已经会开的直行。下排：绿线真值、红线 NORD-BASE。

**Figure 2 想说明：NORD-BASE 最难的场景恰恰占多数，而标准 GRPO 在这些场景上学不到有效信号。**

可以把这张图拆成三部分理解：

### 1. 横轴：一组 rollout 的平均 PDM 分数

对于每个驾驶场景，模型不是只生成一条轨迹，而是采样 **8 条轨迹**，也就是一个 rollout group。

然后计算：

- 这 8 条轨迹的**平均 PDM 分数**：表示这个场景整体有多难；
- 这 8 条轨迹之间的**标准差**：表示模型在这个场景上有多不稳定。

PDM 分数综合衡量碰撞、是否在可行驶区域、车辆进度、舒适性和碰撞时间等因素，分数越高越好。 [PDM Score](https://www.alphaxiv.org/abs/2602.21172?page=3)

因此，图中大致可以这样读：

- **group-mean PDM 高**：这个场景比较简单，模型大多数时候都能做好；
- **group-mean PDM 低**：这个场景很难，模型大多数时候都失败；
- **band 很宽**：同一个场景里，有些采样轨迹成功，有些失败，模型表现不稳定；
- **band 很窄**：模型的多次采样结果比较一致。

### 2. 为什么两端的方差低？

论文观察到：

- 平均分数接近 **1** 的场景通常很简单，例如保持直行、匀速行驶，模型几乎每次都成功；
- 平均分数接近 **0** 的场景通常难到模型基本完全失败，例如分布外场景，生成的轨迹普遍得分很低；
- 中间分数约为 **0.2–0.65** 的场景方差最高。 [Reward Distribution](https://www.alphaxiv.org/abs/2602.21172?page=4)

直觉上，最有价值的其实是第三类场景：模型“有时会做对，有时会做错”。例如急转弯或换道时，8 次采样可能有几条安全通过，另外几条撞车。它说明模型已经隐约学会了正确行为，但还不稳定，正是强化学习应该重点改进的地方。

### 3. 为什么 GRPO 会被这个分布坑住？

标准 GRPO 的优势大致是：

$$
A_i=\frac{r_i-\text{组内平均奖励}}{\text{组内奖励标准差}}
$$

也就是说，同一组轨迹中，某条轨迹比平均水平好多少，要再除以这组轨迹的标准差。

问题在于：

- **低方差场景**：分母小，优势值被放大；
- **高方差场景**：分母大，优势值被压小。

结果就是，GRPO 更容易从“简单且稳定”的场景中得到强更新，却会削弱“困难但有希望”的场景所提供的学习信号。论文称这种现象为 **difficulty bias（难度偏置）**。 

可以用一个不太严格但直观的例子表示：

| 场景 | 8次采样结果 | 平均分 | 标准差 | GRPO倾向 |
|---|---|---:|---:|---|
| 直行 | 0.95, 0.96, 0.94… | 高 | 小 | 强学习信号 |
| 急转弯 | 0.9, 0.1, 0.2, 0.8… | 中 | 大 | 学习信号被削弱 |
| 极难场景 | 0.02, 0.01, 0.03… | 低 | 小 | 可能有信号，但样本少 |

所以图 2 的核心不是“模型在高分场景表现不好”，而是：

> **模型在中等难度场景中其实产生了丰富的成功/失败差异，但标准 GRPO 恰好把这些高方差场景的信号压弱了。**

![](assets/nord_fig3_grpo_vs_dr.png)

**Fig.3｜训练中组均值密度怎么挪。** 

GRPO 训练后，低方差、高分区域的样本增加了，但中间的高方差区域基本没有改善；因此最终 NORD-BASE 从 **76.66** 只提升到 **77.18**。 

NORD 的解决方法是换成 **Dr. GRPO**：去掉按组内标准差归一化的部分，让困难、高方差场景也能贡献足够大的梯度。这样分数从 **76.66** 提升到 **85.62**，提升 **11.68%**。 

## Dr. GRPO：只减均值

论文 Eq.1 求和下标写成了 $r(o_i)$，按定义应是对组内 $j$ 求和。整理形式：

$$
\hat A_{i}^{\mathrm{DrGRPO}}=r(o_i\mid x)-\frac1G\sum_{j=1}^{G}r(o_j\mid x)
\tag{整理自 Eq.1}
$$

Policy loss 仍是 token 级 PPO clip（Eq.2），importance ratio 乘同一个序列级 $A$，再做非对称 clip。NORD-BASE + Dr. GRPO：76.66 → **85.62（+11.68%）**。补充材料 Table 4：GRPO 把 Collision 从 96.5 打到 91.9，Progress 涨、TTC 崩；Dr. GRPO 安全和进度一起涨。

## 官方报告里谁还除 std

下面只列能在官方报告或团队论文里核对的**版本 / 阶段**，不把旧配方自动套到同系列未公开的新版上。NoRD 自己写进表，方便和驾驶 GRPO 对齐。

| 模型 / 训练阶段 | Advantage 怎么算 | Policy loss 的主要做法 | 聚合与正则 |
| --- | --- | --- | --- |
| NoRD：NORD-BASE + Dr. GRPO | $R_i-\bar R_g$，不除 std | token 级 PPO clipping；DAPO 非对称 clip | 论文跟 Liu et al.：明确去掉 KL |
| DeepSeek-V3.2 | $R_i-\bar R_g$，不除 std | token 级 PPO clipping，另加 off-policy masking 等稳定措施 | 每条序列先平均；保留可按领域调整的 KL |
| Kimi K2.5；K3 沿用其优化算法 | $R_i-\bar R_g$，不除 std | token 级裁剪 / 梯度 masking，不按 advantage 正负决定是否截断 | 按生成 token 总数平均；惩罚相对 old policy 的 log-ratio 平方 |
| MiniMax-M2 系列 | reward-to-go 减 trajectory baseline；公开公式没有 std | CISPO：裁剪 importance weight，detach 后乘 $A\log\pi$ | 按 token 总数平均；该目标公式未固定 reference KL |
| GLM-5：Reasoning RL | $(R_i-\bar R_g)/\sigma_g$，仍除 std | token 级 PPO clipping × IcePop 训练 / 推理分布修正 | 每条序列先平均；明确移除 KL |
| Qwen3 部分版本：GSPO | $(R_i-\bar R_g)/\sigma_g$，仍除 std | 按序列构造 importance ratio，再做序列级 clipping | 每条序列一个目标项 |
| Qwen3-VL：SAPO | $(R_i-\bar R_g)/\sigma_g$，仍除 std | 用平滑 sigmoid gate 替换硬 clipping | 每条序列先平均；核心公式未列 KL |

读这张表时只钉两件事：

1. **除不除 $\sigma_g$** 和 NoRD 的诊断是同一旋钮。DeepSeek-V3.2 / Kimi K2.5 / NoRD 不除；GLM-5 Reasoning RL 和列出的 Qwen3 GSPO / Qwen3-VL SAPO 仍除。
2. clip、平均方式和 KL 是另一组旋钮，不要和 std 绑死。NoRD 的 clip / 无 KL 只对它自己的实验成立。

[[world_model-ad_world_models]] 里 DreamerAD 写的是「优势组内标准化」再 GRPO，属于仍除 std 的那一支；若 SFT 已经很强、组方差不大，这个差别会被掩盖。

# 实验怎么读

两套榜不要和 [[world_model-ad_world_models]] 的 EPDMS 混：NoRD 的 NAVSIM 主报 **PDMS**（论文 Table 3 量级是 85.6 这种百分数）；WaymoE2E 主报 **RFS**（约 7.7）和 ADE@3。NoRD 是 camera-only、3 帧、无 LiDAR / HD map。BoN 是 6 个随机种子里按 PDM **oracle 选最好**，不是部署指标。

### 结果 1：换优化器，不是再堆 SFT

| 配置 | PDMS $\uparrow$ |
| --- | --- |
| NORD-BASE | 76.66 |
| + GRPO | 77.18（+0.67%） |
| + Dr. GRPO | **85.62（+11.68%）** |

同一套弱 SFT、同一套 PDM。GRPO 几乎白跑；去掉 std 才把急转 / 变道学会（Fig.4）。这是全文最硬的因果对照。

### 结果 2：数据少、无推理，闭环分能比

NAVSIM navtest（Table 3）：NoRD 85.6，3 帧、无推理、无 LiDAR。AutoVLA 89.1 / RecogDrive 89.6，但要推理标注和更多数据（论文写 1.6× / 34×）。NoRD-BoN 92.4，略过 AutoVLA-BoN 92.1——只说明 6 次采样里有一条好轨迹，不说明单次部署更强。

WaymoE2E（Table 2）：RFS 7.709，ADE@3 **1.250**，无推理、无 ensemble。Poutine 7.986 仍高，但论文称其数据大约 17×。SFT 约 1.2 万、RL 约 450 条。

词表 512 → PDMS 83.07，2048 → 85.62：动作码本太小，急转写不进去。

# 局限

- Dr. GRPO 只修 advantage 尺度，作者也写它仍不完美（引 DisCO）。不除 std 会让低方差组的 $|A|$ 不再被放大，简单场景的相对权重下降。
- 奖励是非反应式仿真 / 人类评分轨迹，不是占用几何；和他车交互的诚实性见 [[world_model-ad_world_models]]。
- BoN 和 Pareto 图里的「数据量」有一部分是作者按公开配置估的，不是统一复现。
- 失败案例（补充 Fig.13）仍有闯灯、擦障碍。3B + 三路前视覆盖不了全景。
- 没有证明「推理永远没用」；只证明在 NAVSIM / WaymoE2E 上，弱 SFT + 正确的组相对更新够用。

# 设计选择

| 设计 | 解决的问题 | 机制 | 证据 | 局限 |
| --- | --- | --- | --- | --- |
| 去掉组内 std | 高方差难场景梯度被掐 | $A=R-\bar R$ | +0.67% vs +11.68% | 简单组不再被放大 |
| 不标 CoT | 推理标注和延迟 | 直接出轨迹 token | 3× 更少 token；PDMS 85.6 | 不可解释中间决策 |
| 2048 k-disc | 连续轨迹不好做 AR | 0.5 s 段聚类 | 512 词表掉 2.5 PDMS | 词表外机动写不出 |
| DAPO 非对称 clip + 无 KL | 弱 policy 上熵崩 / 过度贴参考 | $\epsilon$ 不对称；不加 KL | 训练曲线持续高于 GRPO | clip 超参只报了这一组 |

# 启发

弱 SFT 不是不能 RL，先画组均值–方差再决定除不除 $\sigma$。驾驶 PDM 这种乘性安全门，天然制造两极奖励，正好踩中 GRPO 的 difficulty bias。复现优先看官方仓库和 HF 权重；对照实验只要在同一 NORD-BASE 上换 GRPO / Dr. GRPO。

## 索引信息

> 类别：论文笔记 / 强化学习 / 自动驾驶 / Dr.GRPO  
> 索引标签：#NoRD #DrGRPO #GRPO #DifficultyBias #VLA #NAVSIM #WaymoE2E #Advantage
