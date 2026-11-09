# π0.5：开放世界泛化的 VLA

> π0.5 的关键不是单纯扩大机器人数据集，而是把不同机器人、语言子任务、物体定位和 web 视觉语言数据共同训练到一个 VLA 中，再以“先预测子任务、再生成连续动作”的方式把常识迁移到未见过的真实家庭。

论文：**π0.5: a Vision-Language-Action Model with Open-World Generalization**  
作者 / 机构：Physical Intelligence（Kevin Black 等）  
首次公开：arXiv:2504.16054，2025-04-22  
本地 PDF：`raw/$π_{0.5}$ a Vision-Language-Action Model with Open-World Generalization-with-annotations.pdf`  
资源：[arXiv](https://arxiv.org/abs/2504.16054) · [Project](https://pi.website/blog/pi05) · [OpenPI](https://github.com/Physical-Intelligence/openpi) · [OpenReview](https://openreview.net/forum?id=vlhoswksBO) · [CoRL 2025 Proceedings](https://proceedings.mlr.press/v305/black25a.html)  
公开接收信息：CoRL 2025 Oral，OpenReview Submission 439。

![](assets/pi05_fig1_data_sources.png)

Fig.1 给出论文的主张：移动机器人在新家庭中工作时，需要的不只是“见过相似动作”，还需要物体语义、空间常识、子任务拆解和来自其他 embodiment 的操作经验。π0.5 将这些异构数据收进同一个模型，而不是使用单独的规划器和控制器。

## 它要解决什么？

常规 VLA 在训练分布附近已经能做抓取、开抽屉等短技能，但“把陌生厨房收拾好”还要求：

1. **识别陌生物体和场景角色**：知道哪个容器像收纳盒、哪个抽屉可用。
2. **组合已有技能**：将开抽屉、抓取、放置、关抽屉串成多步任务。
3. **处理未见过的环境布局**：机器人不能依赖训练家庭中的固定背景或物体位置。

只扩大目标移动机器人的 demonstration 数据很难覆盖全部家庭组合。π0.5 的建模假设是：**不同数据源贡献不同层级的知识，统一 VLA 能把它们迁移到同一具身任务。**

![](assets/pi05_fig2_new_kitchen.png)

Fig.2 是新厨房中的实际 rollout：机器人只接收“关柜门”“把东西放进抽屉”等高层目标，随后自行生成“拿起盘子”“打开右上抽屉”等中间子任务，并持续输出低层控制。

## 先看整条 pipeline

![](assets/pi05_fig3_model_overview.png)

Fig.3 将训练和推理分成两阶段：

1. **Pre-training**：把机器人动作、物体定位、caption、视觉问答、子任务文本都写成离散 token，以标准 next-token prediction 高效吸收异构数据。
2. **Post-training**：在家庭移动操作上加入 action expert，用 flow matching 生成连续 action chunk；同时保留文本 token 预测。
3. **Inference**：先从全局任务预测高层 subtask，再以该 subtask 为条件生成连续动作。

> 一个模型有两种输出接口：文本接口负责决定“此刻该做什么”，连续动作接口负责决定“身体具体怎么动”。

## 数据配方：每类数据补什么能力？

![](assets/pi05_fig4_training_data.png)

| 数据 | 缩写 | 提供的能力 | 训练阶段 |
| --- | --- | --- | --- |
| 多家庭移动机械臂 | MM | 目标 embodiment 的真实操作分布；约 400 小时、约 100 个家庭 | Pre-training + Post-training |
| 多环境固定机械臂 | ME | 更多家庭背景、桌面布局和物体变化 | Pre-training + Post-training |
| 实验室跨 embodiment 数据 | CE | 不同机器人和任务的可迁移 manipulation pattern | 仅 Pre-training |
| 高层子任务标注 | HL | 将“清理卧室”拆为可执行步骤，并学习 scene-grounded subtask | Pre-training + Post-training |
| 多模态 web 数据 | WD | 物体语义、caption、VQA、开放词汇定位 | Pre-training + Post-training |
| 人类 verbal instruction | VI | 人类如何在执行中给出恰当的下一步指令 | 仅 Post-training |

第一阶段中约 **97.6%** 的例子并非移动机器人家庭操作数据。论文的结果因此不只是“多采目标机器人数据”，而是异构 co-training 的迁移价值。

## 统一模型：高层文本与低层动作如何共存？

给定 observation $o_t$ 和总任务指令 $\ell$，π0.5 同时预测文本 subtask $\hat{\ell}$ 与 action chunk $a_{t:t+H}$：

$$
\pi_\theta(a_{t:t+H}, \hat{\ell} \mid o_t, \ell)
=
\pi_\theta(a_{t:t+H} \mid o_t, \hat{\ell})
\pi_\theta(\hat{\ell} \mid o_t, \ell)
$$

这是论文的分解式：第二项是高层 policy，例如从“清理厨房”和图像预测“拿起盘子”；第一项是低层 policy，在已有子任务条件下生成连续控制。

高层和低层不是两个独立模型。它们共享 VLA backbone，只是连续动作交给较小的 action expert。图像、语言 prompt 和 proprioception 作为共同 prefix；文本输出走自回归 decoder，连续动作走 flow matching action expert。

## 为什么先离散、后连续？

| 阶段 | 动作表示 | 目的 |
| --- | --- | --- |
| Pre-training | FAST 编码的离散 action tokens | 便于以标准自回归 token 训练，把异构数据压入同一 sequence model。 |
| Post-training / Inference | flow matching 连续 action chunk | 保留精细控制精度，并用 10 次 denoising 高效输出动作。 |

AR action token 主要用于训练 VLM 对“视觉—语言—动作”的理解；最终机器人控制依赖 action expert 输出的连续动作。

设真实 action chunk 为 $a_{t:t+H}$，噪声为 $\omega$，flow matching 中间动作是：

$$
a_{t:t+H}^{\tau,\omega}
=
\tau a_{t:t+H}
+
(1-\tau)\omega
$$

Post-training 的联合目标可以概括为：

$$
\mathcal{L}
=
\mathcal{L}_{\mathrm{token}}
+
\alpha \mathcal{L}_{\mathrm{flow}}
$$

这是论文 Eq.1 的整理形式。$\mathcal{L}_{\mathrm{token}}$ 保持文本、子任务和 FAST action token 的 cross-entropy 学习；$\mathcal{L}_{\mathrm{flow}}$ 让 action expert 拟合从噪声回到真实动作的方向；后训练使用 $\alpha=10$。

action expert 不看 FAST action token，避免训练时从离散动作答案泄漏到连续动作预测。两条路径只能从共同 observation / language prefix 获取信息。

## 训练与执行链条

### Pre-training：广而杂，但全部是 token 学习

模型从 SigLIP 400M + Gemma 2B 初始化，在混合数据上训练 280k gradient steps。机器人动作先经 FAST tokenization；web 图文和机器人数据都进入同一自回归目标。重点是学会对象、语言、子任务与跨机器人动作经验之间的联系。

### Post-training：收紧到家庭移动操作

随后训练 80k steps。模型新增随机初始化的 300M action expert，同时优化 token loss 和 flow matching loss：

1. 只保留 MM / ME 中成功且时长较短的轨迹，减少低质量动作。
2. 移除实验室 CE 数据，集中适配移动家庭操作。
3. 加入 VI：专家用实时语言逐步“遥操作”已训练低层 policy，提供高质量下一 subtask 示范。

### Inference：想一次，动一段

1. **高层推理**：所有四个相机和全局 prompt 输入 VLA，生成文本 subtask。
2. **低层推理**：腕部与前向相机、subtask 和 proprioception 输入 action expert；从噪声开始 denoise 10 步，得到连续 action chunk。
3. **执行**：机器人以 50 Hz 执行关节 / gripper target、底盘速度和 torso lift target；底层只使用简单 PD controller，没有额外 motion planner 或 collision detector。

移动平台有两条 6 DoF 手臂、平行夹爪、全向轮底盘、升降 torso 与四个相机，state / action 维度为 18 或 19。

## 实验：开放世界泛化是否真的发生？

![](assets/pi05_fig7_real_homes.png)

### 结果 1：新家庭中能否持续完成多步任务？

Fig.7 是真实环境的主结果图，读法分两半：

- **左侧 rollout**：每一行是一套未见过的真实家庭；横向是同一 episode 的时间顺序。黑色文字是人类的总指令，蓝色文字是模型在每张图后预测的高层 subtask。例如在“物品放入抽屉”中，模型依次输出开抽屉、拿夹子、把夹子放入、关抽屉。
- **右侧柱状图**：纵轴是 Average Task Progress，即按任务 rubric 计算的平均完成进度，不是单步 grasp accuracy。横轴分成 Real Home 1/2/3 与 Mock Environments；每组有具体任务，例如 `kitchen items in drawer`、`laundry in basket`、`kitchen dishes in sink`。每根柱来自 10 次 trial 的平均，误差条表示统计波动。

结果并不表示每一次都完成了全部任务，而是显示三套训练中从未出现的真实家庭中，大多数任务获得约 65% 到 95% 的完成进度；mock home 的分布与真实家庭接近，支持其被用作后续可重复的对照环境。单个任务通常持续 2 至 5 分钟，论文另展示了 10 至 15 分钟的厨房 / 卧室清理。

> 这里测的不是单次抓取，而是在新背景、新物体摆放和新任务链里持续完成多个步骤。

### 更多家庭是否真的更泛化？

![](assets/pi05_fig8_scene_scaling.png)

Fig.8 回答“多样性本身是否有用”。**黄线**的横轴是 post-training 中移动机器人数据覆盖的训练地点数：3、12、22、53、82、104；纵轴是四项未见 mock-home 长程任务的 Average Task Progress。黄线末端约 86%，说明在完整 π0.5 recipe 下，训练家庭越多，最终新家庭的平均完成进度通常越高；黄色阴影是结果波动范围。

右侧三根柱子不是黄线的延续，而是三个关键对照：

| 柱子 | 使用什么数据 | 想排除什么解释 | 结果含义 |
| --- | --- | --- | --- |
| 深绿色 `in-domain data` | 完整 recipe，且训练中直接包含测试 homes | “见过考场”时的参考上限 | 约 83%，与黄线 104 locations 的 OOD 结果接近。 |
| 浅绿色 `in-domain data no pre-training` | 见过测试 homes，但不使用其他 co-training 预训练 | 是否只要目标环境数据就够 | 约 38%，说明仅见过测试环境不足。 |
| 浅黄色 `104 locations no pre-training` | 未见测试 homes、用 104 个其他地点，但没有异构预训练 | 是否只要收集更多移动操作数据就够 | 接近 0%，说明完整 pre-training 配方不可少。 |

因此这张图最强的证据不是黄线单调上升，而是：**没见过测试家庭的完整 recipe，能接近直接用测试家庭数据训练的 in-domain control。**

![](assets/pi05_fig9_language_scaling.png)

Fig.9 检查“是否真的理解语言，而非恰好做对动作”。两张子图横轴同样是训练地点数：

- **左图纵轴 Follow Rate**：机器人是否从五个物体中拿对用户点名的物体。
- **右图纵轴 Success Rate**：除拿对外，是否成功将其放入指定 sink 或 drawer。
- **灰线**是训练中出现过的物体类别的测试，**黄线**是完全未出现过的 OOD 物体类别。

两种曲线都随地点数提升；OOD 曲线始终更低，说明未见物体仍是难点，但从约 15% 提升到 50% 以上，表明家庭多样性确实扩展了物体—语言—操作的关联，而不只是提高已见物体的机械熟练度。

### 哪些数据真正有用？

![](assets/pi05_fig10_11_ablations.png)

Fig.10 / 11 是数据消融，颜色表示删掉哪类训练数据：

- 黄色：完整 π0.5。
- 深绿：`no WD`，去掉 web data。
- 绿色：`no CE`，去掉实验室跨 embodiment 数据。
- 浅绿：`no ME`，去掉多环境固定机械臂数据。
- 最浅绿：`no CE or ME`，同时去掉两类跨 embodiment 机器人数据。

**Fig.10：长程操作。** 纵轴是四项 mock-home 任务的 Average Task Progress；横轴是上述变体。`no WD` 从约 79% 到约 73%，且图中 $p=0.385$，没有显著差异。去 CE、去 ME 分别降到约 51% 和 54%，同时去掉两者降至约 40%，且均为显著差异。结论是：**跨 embodiment 数据是长程物理操作泛化的主要来源；web data 在这个平均指标上不是主要瓶颈。**

**Fig.11：语言与物体泛化。** 横轴改为四个指标组：ID Follow Rate、ID Success Rate、OOD Follow Rate、OOD Success Rate；纵轴均为百分比。这里 `no WD` 在 OOD 两组明显下降，而 ME / CE 的移除在 ID、OOD 两侧都造成大幅下降。结论是：**web data 主要贡献物体语义和 OOD language grounding；其他机器人数据主要贡献可迁移的操作能力。**

![](assets/pi05_fig12_comparison.png)

### 结果 2：改进来自训练配方，还是仅来自更长训练？

Fig.12 的横轴是四项 mock-home 任务：`dishes in sink`、`items in drawer`、`laundry basket`、`make bed`；纵轴是 Average Task Progress。四种柱子分别是：

| 颜色 / 模型 | 对照意义 |
| --- | --- |
| 黄色 π0.5 | 完整 recipe。 |
| 灰色 π0-FAST+Flow (no HL) | 保留 FAST + flow 的混合动作训练，但没有 HL / WD，隔离高层语义和 web 数据的价值。 |
| 深绿 π0 300k | 原 π0，训练 300k steps。 |
| 浅绿 π0 80k | 原 π0，训练 80k steps。 |

完整 π0.5 在四项任务中都最高：例如 dishes in sink 约 91%，items in drawer 约 85%，而 π0-FAST+Flow 虽已明显强于原 π0，仍落后约 10 到 35 个百分点。因此结果排除了“只是 FAST token 或训练步数更多”的解释：**高层子任务与 web / 异构数据配方本身带来额外泛化收益。**

## 高层推理到底有多重要？

![](assets/pi05_fig13_high_level_inference.png)

论文 Fig.13 比较完整高层推理、没有 runtime 高层推理但训练过 HL 的 `implicit HL`、没有 HL、去掉 WD、去掉 VI、GPT-4 zero-shot planner 与 human high-level oracle。衡量的是同一批长程 household tasks 的 task progress。

结果应分两层读：

1. **显式高层推理最好。** 完整 π0.5 优于所有对照，说明把子任务真正输出给低层 action expert 仍有额外价值。
2. **HL 数据比 runtime 文本本身更基础。** `implicit HL` 是第二好；它不在测试时显式生成 subtask，但训练时见过 HL 数据。反过来，`no HL` 明显更差，说明 HL supervision 已经改变了低层 representation。

`no VI` 和 `no WD` 都显著退化，虽然 VI 仅占高层移动操作例子的约 11%。GPT-4 zero-shot 高层 planner 最弱：通用 LLM 的常识不能代替与机器人观测、可执行 action distribution 对齐的高层 policy；human oracle 也不一定胜过完整模型，因为人的子任务指令未必与训练出的低层 policy 最匹配。

## 优点、局限与工程启发

### 优点

- **异构数据按层级分工。** WD / HL / VI 主要供给语义和规划，ME / CE 主要供给操作可迁移性。
- **训练效率与控制精度兼顾。** 离散 FAST token 适合大规模预训练，flow action expert 适合快速连续控制。
- **统一模型减少接口误差。** 高层 subtask 与低层 action 在共享 VLA 中联合训练，避免外接 planner 与 policy 的分布错配。

### 局限

- 对陌生抽屉把手、难开柜门等物理差异仍会失败。
- 遮挡会造成 partial observability，例如手臂遮住待擦拭污渍。
- 高层 policy 会被局部物体状态干扰，例如重复开关抽屉。
- 上下文与记忆有限，跨房间导航或记住物品位置仍困难。
- 高层 prompt 的复杂度被训练 annotation 上限限制。

### 对复现的启发

1. 先确认目标缺的是**动作数据**还是**语义 / 子任务数据**，不要只扩充同类型 demonstration。
2. web 数据应接到可验证的语义任务，如 object localization、caption、subtask prediction，而非只做 backbone 初始化。
3. action token 与 continuous action expert 可以共同训练，但必须用 attention mask 隔离答案，防止 representation leakage。
4. 长程任务的高层文本应来自与机器人 execution 数据对齐的训练分布；通用 LLM 不能直接替代。

## 附录补充：原文还交代了什么？

### 评测不是简单的成功 / 失败二分类

Appendix B 给出了四项 household task 的 rubric。每项任务都拆成若干可观察的中间进度，例如是否拿起物体、是否打开容器、是否完成最终放置；Average Task Progress 是这些分项得分的归一化结果。

这解释了主文 Fig.7 / 8 为什么能显示 60%、80% 一类的中间值：它表示策略已完成部分长程步骤，不等于对应比例的 episode 完全成功。评测在未见 homes 中进行，按固定任务规则重复 trial，并通过交错执行不同 policy 减少环境随时间变化带来的偏差。

### 语言跟随测试刻意避免“碰巧拿对”

Appendix C 的语言测试会把目标物体和多个干扰物同时放进场景，且目标通常放得更远。指标分为：

- **Follow Rate**：是否选择了语言指定的物体。
- **Success Rate**：是否进一步把该物体正确放到指定位置。

因此 Follow Rate 衡量 language grounding，Success Rate 同时要求语义理解与低层 manipulation。对于未出现过的物体类别，随机猜测的水平很低，测试更能区分模型是否真的将 web / 多环境经验迁移到新物体。

### 不同任务依赖的数据源不同

Appendix D 将数据消融进一步拆到单任务：

- **Items in Drawer**：同时需要识别大量常见物体和完成抽屉操作，因此移除 cross-embodiment 数据或 web data 都会明显变差。
- **Dishes in Sink**：主要依赖可迁移的 manipulation pattern，对 web data 的敏感度较低，但移除 ME / CE 会下降。
- **Laundry Basket / Make Bed**：同样受跨机器人操作数据影响，但对其他数据源的敏感度随任务而异。

主文中的平均分不能替代这种任务级判断：同一数据源可能主要提升语义选物，也可能主要提升接触丰富的操作泛化。

### 实现细节说明两条动作表示为何不会互相作弊

Appendix E 补充，π0.5 的 action horizon 为 50 个控制步，action expert 约 300M 参数。连续 noisy action 经线性层进入 action expert；denoising time 由单独 MLP 编码，再通过 adaptive RMSNorm 注入各层。

更重要的是 attention mask 的方向：VLM 表示可被 action expert 读取，但 VLM 和 action expert 都不读取 FAST action token 作为连续动作答案；action expert 也不会反向提供信息给 VLM。这个限制保证“离散动作学得好”不能通过信息泄漏伪装成“连续 flow policy 学得好”。

## 总结

π0.5 给出的核心证据是：开放世界机器人泛化需要把“如何动”和“为什么此刻要做这一步”同时迁移。它用离散 token 将异构知识压入 VLA，再用 flow matching action expert 恢复连续控制精度；以同一模型先预测语义 subtask、再输出动作，从而在未见家庭中完成多分钟移动操作任务。

## 索引信息

> 类别：论文笔记 / 机器人与 VLA / 开放世界泛化  
> 索引标签：#Pi05 #VLA #机器人控制 #FlowMatching #ActionExpert #OpenWorldGeneralization
