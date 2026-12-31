# Wiki 日志

这个文件按时间记录 wiki 的摄取、整理、维护和结构调整。

## [2026-05-14] 初始化 | 建立 LLM Wiki

- 创建初始 wiki 目录结构。
- 添加维护规则文件。
- 添加 `wiki/index.md` 和 `wiki/log.md`。

## [2026-05-16] 维护 | 整理巨头公司融资页

- 将 `wiki/industry-ai_company_financing.md` 从零散记录整理成 Markdown 表格。
- 更新索引中的相关条目。

## [2026-05-16] 维护 | 校验商业数据

- 检查 `wiki/industry-ai_company_financing.md` 中的估值、融资、营收、订单、量产和 IPO 信息。
- 将页面改写为带来源和置信度说明的资料表。

## [2026-05-16] 维护 | 重构融资表结构

- 移除验证列和修正列。
- 将技术路线和产品信息拆成独立列。

## [2026-05-16] 维护 | 统一估值口径

- 加粗公司估值数字。
- 将人民币估值粗略折算成美元口径。

## [2026-05-16] 维护 | 添加融资阶段

- 为 `wiki/industry-ai_company_financing.md` 增加融资阶段列。

## [2026-05-25] 摄取 | DreamerV4 笔记

- 将 DreamerV4 相关原始笔记整理到 wiki。
- 抽取世界模型、想象训练、PMPO 和 Shortcut Models 等重点概念。
- 更新索引条目。

## [2026-05-25] 维护 | 集中图片资源

- 将 wiki 中的图片集中到 `wiki/assets/`。
- 更新 `wiki/embodied-bfm_zero.md`、`wiki/agent-react.md` 和 `wiki/world_model-dreamer_v4.md` 中的图片引用路径。

## [2026-05-25] 维护 | 添加索引标签并重建目录

- 重新读取当前 wiki 页面。
- 为现有页面添加类别和索引标签。
- 按类别重建 `wiki/index.md`，方便后续浏览和检索。

## [2026-05-25] 维护 | 调整索引信息位置

- 将各 wiki 页面顶部的类别和索引标签移动到页面末尾。
- 统一使用 `## 索引信息` 小节承载页面分类与标签。

## [2026-06-01] 摄取 | EmbodiedMidtrain 与 FD-loss 笔记

- 将 `wiki/embodied-midtrain.md` 纳入索引，归入机器人控制 / VLA 方向。
- 将 `wiki/vision_generation-fd_loss.md` 纳入索引，归入视觉生成方向。
- 为两篇页面补充末尾 `## 索引信息`。
- 将相关图片统一放入 `wiki/assets/` 并更新页面引用。

## [2026-06-05] 摄取 | Embodied Pi 与 GSSM 笔记

- 将 `wiki/embodied-pi_0_5.md` 纳入索引，归入机器人控制 / VLA 方向。
- 将 `wiki/ad-gssm.md` 纳入索引，归入自动驾驶安全方向。
- 为两篇页面补充末尾 `## 索引信息`。
- 确认 `embodied-pi_0_5.md` 图片引用指向 `wiki/assets/`。

## [2026-06-05] 维护 | 按 AGENTS 规则整理工程

- 将 `wiki/rl-selfplay.md` 纳入索引，归入自动驾驶安全方向。
- 将 `wiki/rl-selfplay.md` 引用的图片移动到 `wiki/assets/` 并修正引用路径。
- 为 `wiki/rl-selfplay.md` 补充末尾 `## 索引信息`。

## [2026-06-05] 摄取 | SFT、RL 与 OPD 分布视角

- 根据 `raw/assets/sft_rl.md` 中的来源链接生成 `wiki/training-sft_rl.md`。
- 将 `wiki/training-sft_rl.md` 纳入索引，新增“大模型后训练”分类。
- 为 `wiki/training-sft_rl.md` 补充末尾 `## 索引信息`。

## [2026-06-05] 维护 | 用完整 HTML 更新 SFT / RL / OPD 页面

- 根据 `raw/SFT, RL, and On-Policy Distillation Through a Distributional Lens _ wh.html` 更新 `wiki/training-sft_rl.md`。
- 补充 OPD teacher 实验、RL 少遗忘原因和完整后训练流水线。

## [2026-06-05] 维护 | 为 SFT / RL / OPD 页面补关键图片

- 从完整 HTML 附件中筛选关键图片并复制到 `wiki/assets/`。
- 在 `wiki/training-sft_rl.md` 中补充分布示意、OPSD token KL、on-policy 几何、MiMo 对比和 reward/entropy 曲线图。

## [2026-06-09] 摄取 | OAT Ordered Action Tokenization

- 根据 `raw/OAT Ordered Action Tokenization.pdf` 生成 `wiki/oat.md`。
- 裁剪并引入 Fig.1、Fig.2、Fig.3、Table I、Table III 和 Table V 等关键图表。
- 将 `wiki/oat.md` 纳入索引，归入机器人控制方向。
- 为 `wiki/oat.md` 补充末尾 `## 索引信息`。

## [2026-06-11] 摄取 | Flow-GRPO 与 Q-Guided Flow 策略

- 根据 `raw/Flow-GRPO Training Flow Matching Models via Online RL.pdf` 生成 `wiki/rl-flow_grpo.md`。
- 根据 `raw/Test-Time Gradient Guidance of Flow Policies in Reinforcement Learning.pdf` 生成 `wiki/rl-test_time_gradient_guidance_flow_policies.md`。
- 裁剪并引入两篇论文的关键图表，统一放入 `wiki/assets/` 并更新页面引用。
- 将两篇页面纳入强化学习与世界模型相关索引，并补充末尾 `## 索引信息`。

## [2026-06-11] 维护 | 补齐索引与流程检查

- 更新 `wiki/index.md`，补入 Flow-GRPO、Q-Guided Flow 和 1000 层无监督 RL 的准确摘要。
- 将 OAT 页面索引从旧文件名 `wiki/oat.md` 修正为 `wiki/action_policy-oat.md`。
- 加固 `AGENTS.md` 中的摄取流程：新增或整理 wiki 页面后必须复核目标页面、`wiki/index.md` 和 `wiki/log.md`。

## [2026-06-12] 摄取 | GFT 与 RL 基础

- 根据 `raw/GFT From Imitation to Reward Fine-Tuning with Unbiased Group Advantages and Dynamic Coefficient Rectification.pdf` 生成 `wiki/training-gft.md`。
- 整理 GFT 对 SFT 的 policy gradient 解释、Group Advantage Learning、Dynamic Coefficient Rectification 和 SFT/GFT/GRPO 兼容性结论。
- 裁剪并引入 Fig.1、Fig.2、Table 1/2、Fig.3、Fig.4、Table 3/Fig.5、Table 4/5/Fig.6 等关键图表，统一放入 `wiki/assets/`。
- 新增 `wiki/rl-basic.md`，整理 reward、value、Q、advantage 及常见 RL 方法差异。
- 将 `wiki/training-gft.md` 和 `wiki/rl-basic.md` 纳入 `wiki/index.md` 的“大模型后训练”分类，并补充末尾 `## 索引信息`。

## [2026-06-15] 摄取 | Muon 谱优化器训练笔记

- 根据 `raw/Muon is Scalable for LLM Training.pdf` 生成 `wiki/training-muon_scalable.md`。
- 根据 `raw/muon is not that special.pdf` 生成 `wiki/training-muon_not_special.md`。
- 整理 Muon 在 LLM 训练中的 weight decay、update RMS 校准、Distributed Muon、scaling law 与 Moonlight 实验结果。
- 整理 Freon、Kaon、LMO 框架局限、alignment / descent potential 和 step-size optimality 等机制反思。
- 裁剪并引入两篇论文的关键图表，统一放入 `wiki/assets/`。
- 在 `wiki/index.md` 新增“训练与优化”分类，并为页面补充末尾 `## 索引信息`。

## [2026-06-17] 摄取 | Flow Matching 入门

- 根据 `raw/Flow Matching in 5 Minutes _ wh.html` 生成 `wiki/action_policy-flow_matching_5min.md`。
- 整理 source / target distribution、二维线性插值、velocity field、训练目标和采样过程。
- 为页面补充 2D 直线路径示意图，统一放入 `wiki/assets/`。
- 将 `wiki/action_policy-flow_matching_5min.md` 纳入 `wiki/index.md` 并补充末尾 `## 索引信息`。

## [2026-06-22] 摄取 | TEMPO Test-Time Training

- 根据 `raw/TEMPO Scaling Test-time Training for Large Reasoning Models.pdf` 生成 `wiki/training-tempo.md`。
- 整理 TEMPO 的 EM 视角、critic recalibration、policy refinement、ELBO 目标和 advantage 设计。
- 裁剪并引入 Fig.1、Fig.2 / Algorithm 1、Table 1、Fig.3/4、Table 2、Fig.5/6 等关键图表，统一放入 `wiki/assets/`。
- 将 `wiki/training-tempo.md` 纳入 `wiki/index.md` 的“大模型后训练”分类，并补充末尾 `## 索引信息`。

## [2026-06-22] 摄取 | Galaxea G0.5 VLA

- 根据 `raw/Galaxea_G0_5.pdf` 生成 `wiki/embodied-galaxea_g_0_5.md`。
- 整理 G0.5 的 VLM-as-Actor 路线、cross-embodiment ActionCodec、native CoT、visual memory、预训练数据和多 benchmark 结果。
- 裁剪并引入 Fig.1、Fig.2、Fig.3、Fig.4/5、Table 1/2/3、Table 4、Fig.9、Fig.10/11 等关键图表，统一放入 `wiki/assets/`。
- 将 `wiki/embodied-galaxea_g_0_5.md` 纳入 `wiki/index.md` 的“机器人控制”分类，并补充末尾 `## 索引信息`。

## [2026-06-22] 维护 | 补充星海图创始人背景

- 在 `wiki/industry-ai_company_financing.md` 中新增“创始人介绍”章节。
- 补充星海图创始团队、高继扬和赵行的教育、产业经历及路线意义。
- 补充星海图团队与融资相关来源链接。

## [2026-06-22] 维护 | 拆分商业数据口径

- 更新 `wiki/industry-ai_company_financing.md` 主表结构，将“融资 / 估值”和“销售 / 利润 / 用户量”拆成独立列。
- 将已公开的营收、订单、出货、产能、用户量和利润数据迁移到新列。
- 同步更新 Anthropic、OpenAI 和 Figure AI 的最新融资与业务数据口径。

## [2026-06-22] 摄取 | Joan Didion 记笔记散文

- 新增 `wiki/on_keeping_a_notebook.md`，整理 Joan Didion **On Keeping a Notebook** 的作品信息、核心问题和记笔记观。
- 因原文仍受版权保护，页面不转载完整原文，只保留阅读笔记、结构整理和短摘录。
- 将 `wiki/on_keeping_a_notebook.md` 纳入 `wiki/index.md` 的“其他资料”分类，并补充末尾 `## 索引信息`。

## [2026-06-22] 维护 | 合并 wiki 开头重复摘要

- 清理近期 wiki 页面中双摘要并存的问题，统一只保留页面最前面的一个导语。
- 更新 `wiki/training-tempo.md`、`wiki/training-gft.md`、两篇 Muon 页面、Flow-GRPO、QGF、1000-layer RL 和 EmbodiedMidtrain 页面。

## [2026-06-24] 摄取 | How to actually do research

- 将 X 链接入口与 Fabric 正文保存为 `raw/how-to-actually-do-research.md`。
- 新增 `wiki/research-how_to_actually_do_research.md`，整理研究能力训练、research taste、研究日志、反馈回路和失败案例分析。
- 将页面纳入 `wiki/index.md` 的“其他资料”分类，并补充末尾 `## 索引信息`。

## [2026-07-08] 摄取 | MAI-Thinking-1 技术报告

- 根据 `raw/MAI-Thinking-1 Building a Hill-Climbing Machine.pdf` 生成 `wiki/training-mai_thinking_1.md`。
- 整理 MAI-Thinking-1 的 hill-climbing machine、MAI-Base-1 架构、scaling ladder、数据混合、YOLO 训练基础设施、RL climb、agentic loop、安全训练和评测结果。
- 裁剪并引入 Fig.1、Fig.2、Fig.3、Fig.5、Fig.10、Fig.11、Fig.12、Fig.13、Fig.18 和 Table 11，统一放入 `wiki/assets/`。
- 将页面纳入 `wiki/index.md` 的“大模型后训练”分类，并补充末尾 `## 索引信息`。

## [2026-07-08] 维护 | 拆分大模型训练索引

- 将 `wiki/index.md` 中原“大模型后训练”拆分为“大模型训练系统”“大模型后训练方法”和“强化学习基础”。
- 将 `training-mai_thinking_1` 归入完整训练系统，将 `training-sft_rl`、`training-gft`、`training-tempo` 归入后训练方法，将 `rl-basic` 单独归入强化学习基础。

## [2026-07-08] 维护 | 重排 wiki 索引分类

- 重新检索 `wiki/` 页面分类，将相关内容按训练系统、后训练方法、RL 与策略优化、视觉生成、机器人与 VLA、自动驾驶与安全、Agent、研究方法与资料重排。
- 将 `ad-wam` 纳入自动驾驶与安全分类，将实际存在的 `essay-on_keeping_a_notebook` 修正纳入研究方法与资料分类。
- 同步更新 `AGENTS.md` 中的当前索引大类说明。

## [2026-07-10] 摄取 | πRL Flow-based VLA 在线强化学习

- 根据 `raw/$π_texttt{RL}$ Online RL Fine-tuning for Flow-based Vision-Language-Action Models.pdf` 生成 `wiki/rl-pirl.md`。
- 整理 πRL 的 Flow-Noise、Flow-SDE、两层 MDP、hybrid ODE-SDE sampling、PPO / critic 设计和主要实验结论。
- 裁剪并引入 Fig.1、Fig.2、Fig.3、Fig.4、Table 1、Fig.5、Fig.7、Fig.8、Table 2、Fig.9、Fig.10、Fig.11、Table 9，统一放入 `wiki/assets/`。
- 将页面纳入 `wiki/index.md` 的“机器人与 VLA”分类，并补充末尾 `## 索引信息`。

## [2026-07-10] 维护 | 移除 PDF 自检附录

- 批量移除 wiki 页面中“PDF 解析与图表抽取自检”这类生成过程附录，保留正文和末尾 `## 索引信息`。
- 更新 `AGENTS.md`，明确后续 wiki 正文不再显示 PDF 解析、图表抽取和资源检索自检信息。

## [2026-07-20] 维护 | 拆分公司融资分类

- 更新 `wiki/industry-ai_company_financing.md`，将大模型公司和具身智能 / 机器人公司拆成两个独立表格。
- 在具身智能 / 机器人公司表中新增苏度科技，并更新智元机器人的估值、营收、出货与目标口径。
- 补充苏度科技和智元机器人的公开来源链接。

## [2026-07-20] 维护 | 补充 Genesis 与具身创始人

- 在 `wiki/industry-ai_company_financing.md` 的具身智能 / 机器人公司表中新增 Genesis AI。
- 将“创始人介绍”改为“具身公司知名创始人”，补充 Figure、Skild、Genesis、苏度、银河通用、智元、宇树、智平方和 Physical Intelligence 等代表人物。
- 补充 Genesis 和具身公司创始人相关来源链接。

## [2026-07-20] 维护 | 补充墨奇与破壳

- 在 `wiki/industry-ai_company_financing.md` 的具身智能 / 机器人公司表中新增墨奇智能和破壳机器人。
- 在具身公司知名创始人表中补充黄青虬、高文礼和许华哲。
- 补充墨奇智能和破壳机器人的融资、技术路线与创始人来源链接。

## [2026-07-20] 重写 | πRL Flow-based VLA 在线强化学习

- 以原始 PDF 为准重写 `wiki/rl-pirl.md`，重组为 flow-based VLA 的 RL 瓶颈、Flow-Noise、Flow-SDE、两层 MDP、实验、消融与工程边界的理解路径。
- 纠正并简化关键公式，移除不兼容的 `\tag` 标注，明确 PPO 优化的是可计概率的 denoising path / transition。
- 保留并重新组织已裁剪的关键 Figure / Table 引用。

## [2026-07-20] 重写 | π0.5 开放世界 VLA

- 根据 `raw/$π_{0.5}$ a Vision-Language-Action Model with Open-World Generalization-with-annotations.pdf` 重写 `wiki/embodied-pi_0_5.md` 的 π0.5 部分。
- 整理异构数据 co-training、离散 FAST action token 预训练、flow matching action expert、语义子任务层级推理，以及真实新家庭泛化实验和数据消融。
- 裁剪并引入 Fig.1、Fig.2、Fig.3、Fig.4、Fig.7、Fig.8、Fig.9、Fig.10/11、Fig.12，统一放入 `wiki/assets/`；保留后半页既有的 π0.6 / RECAP 笔记。
- 更新 `wiki/index.md` 中的页面摘要。

## [2026-07-20] 摄取 | π∗0.6 RECAP 经验学习 VLA

- 根据 `raw/$π^{}_{0.6}$ a VLA That Learns From Experience-with-annotations.pdf` 新增 `wiki/embodied-pi_0_6.md`。
- 将原混合页拆分：π0.5 内容迁移为 `wiki/embodied-pi_0_5.md`，π∗0.6 / RECAP 独立成页。
- 整理 RECAP 的分布式 value function、优势二值条件、iterated offline RL、真实 rollout 与人工纠错，以及 throughput / success rate 实验。
- 裁剪并引入 Fig.1、Fig.2、Fig.3、Fig.4、Algorithm 1、Fig.7/8、Fig.9/10、Fig.11/12，统一放入 `wiki/assets/`。
- 更新 `wiki/index.md`，以 π0.5 和 π∗0.6 两个独立条目替代旧混合页。

## [2026-07-20] 维护 | 重写 π0.5 实验读图说明

- 重写 `wiki/embodied-pi_0_5.md` 的实验章节，逐图补充横轴、纵轴、颜色 / 对照组、指标定义和结论边界。
- 明确 Fig.8 的地点规模曲线与 in-domain / 无预训练柱状对照，Fig.9 的 ID / OOD language following 指标，以及 Fig.10-13 各数据和高层推理消融的解释。

## [2026-07-20] 维护 | 固化实验读图规范

- 在 `read_raw.md` 的实验结果章节新增“实验结果读图要求”。
- 要求主结果和消融图明确交代实验问题、横纵轴、图例与对照、数据范围、量化结论和结论边界，避免只做笼统性能描述。

## [2026-07-20] 维护 | 补充 π0.5 附录说明

- 在 `wiki/embodied-pi_0_5.md` 补充原文 Appendix B–E：任务 rubric、语言跟随评测、任务级数据消融和 Knowledge Insulation 实现细节。
- 将 `read_raw.md` 的实验读图要求改为抽象模板，移除具体指标、场景和示例内容。

## [2026-07-21] 维护 | 补充 π∗0.6 引文

- 在 `wiki/embodied-pi_0_6.md` 补充 Robert A. Heinlein 的 *Have Space Suit—Will Travel* 引文，并说明其与 RECAP 从尝试、失败和纠错中学习的关系。

## [2026-07-21] 维护 | 细化 RECAP value model

- 在 `wiki/embodied-pi_0_6.md` 补充分布式 value model 的 201-bin 分类形式、逐时刻 return label、cross-entropy 目标及连续 value 的提取方式。
- 说明 generalist pre-training、下游初始化和迭代 RECAP 各阶段的 value 数据来源，并记录论文披露的真实 rollout / correction 数据规模示例。

## [2026-07-21] 维护 | 澄清 RECAP 成功与失败 value 标签

- 在 `wiki/embodied-pi_0_6.md` 区分即时 reward 与 value model 拟合的 return-to-go。
- 补充成功 / 失败轨迹的累计回报序列，说明 $C_{\mathrm{fail}}$ 的作用及论文按任务最大长度归一化到 $(-1,0)$ 的口径。

## [2026-07-21] 维护 | 补充 RECAP 分布式 critic 结构

- 在 `wiki/embodied-pi_0_6.md` 补充 670M Gemma 3 value VLM、value head 与 201-bin 输出分布的结构。
- 对比普通 scalar value regression 与 distributional value model 的预测对象、输出头、监督标签和 loss，并说明由分布期望恢复标量 value 的过程。

## [2026-07-21] 维护 | 重排 RECAP value model 说明

- 将 `wiki/embodied-pi_0_6.md` 的分布式 value model 章节重排为“原理 → 数据 → 模型结构”。
- 将 return 分布、逐时刻标签与 loss 归入原理；将多阶段数据来源和真实采样规模单列；将 670M VLM 与 value head 放在最后说明。

## [2026-07-23] 维护 | 补充 RECAP reference policy 来源

- 在 `wiki/embodied-pi_0_6.md` 说明 $\pi_{\mathrm{ref}}$ 是当前累计数据的行为分布，而非额外训练的单一 actor。
- 补充 demonstrations、历史 rollout 和人工纠错如何构成 mixed reference distribution，以及 n-step advantage 的“实际结果减基线预期”来源。

## [2026-07-24] 维护 | 补充 RECAP flow likelihood 代理

- 在 `wiki/embodied-pi_0_6.md` 说明连续 flow action 如何通过加噪、vector-field MSE 与 ELBO 关系形成 log-likelihood 下界代理。
- 区分离散 token 的 cross-entropy 与连续 action expert 的 flow loss，明确 RECAP 通过 advantage condition 做监督学习，而非直接将 flow loss 用作 PPO ratio。

## [2026-07-24] 维护 | 补充 RECAP 迭代实验配置

- 在 `wiki/embodied-pi_0_6.md` 明确 Fig.9 / 10 中 pretrain、SFT 初始化、第一轮与第二轮 RECAP 的数据与训练配置。
- 补充折衣和纸箱装配各轮的 autonomous / intervention 数据收集规模，以及 throughput 与 success rate 的读图方式。

## [2026-07-27] 重写 | π∗0.6 背景与方法逻辑

- 依据原始 PDF 的 preliminaries、regularized RL 与 RECAP sections，重写 `wiki/embodied-pi_0_6.md` 的阅读顺序为“背景 → 核心问题 → 方法总览 → 方法细节 → 实验”。
- 在背景中补充 imitation learning 上限、轨迹 / return / value / advantage、flow VLA 的 policy-gradient 难点，以及 KL-regularized offline RL 的 policy extraction 视角。
- 更新 `read_raw.md` 的背景写法要求，明确基础概念需交代定义、直觉、训练信号、常见范式、失败模式与方法接口。

## [2026-07-27] 维护 | 推导 RECAP n-step advantage

- 在 `wiki/embodied-pi_0_6.md` 从原始 $A^\pi=Q^\pi-V^\pi$ 定义推导 n-step bootstrap advantage，并解释采样估计、无折扣设定与 $N$ 的 bias–variance 取舍。
- 记录本文下游迭代使用 $N=50$、generalist pre-training 使用整条 episode 的 $N=T$。

## [2026-07-27] 维护 | 重排 RECAP critic 背景与方法

- 将 $Q/V/A$ 定义、n-step bootstrap、期望与未来状态随机性、控制时间尺度和 critic 的逐时刻输出移入 `wiki/embodied-pi_0_6.md` 背景章节。
- 将方法部分收缩为 RECAP 特有的 mixed reference distribution、优势阈值、正负 indicator 和人工纠错标正策略，消除与背景的重复推导。

## [2026-08-03] 摄取 | PERSIST 持久 3D 世界模型

- 根据 `raw/Beyond Pixel Histories World Models with Persistent 3D State.pdf` 新增 `wiki/world-persist.md`。
- 整理像素历史 world model 的 context / 3D 一致性瓶颈、动态 latent 3D world-frame、相机检索、world-to-pixel 投影与 exposure bias 缓解。
- 裁剪并引入 Fig.1、Fig.2、Fig.3、Fig.4、Table 1/2、Fig.5、Fig.6、Fig.7、Fig.8，统一放入 `wiki/assets/`。
- 将页面纳入 `wiki/index.md` 的“强化学习、世界模型与策略优化”分类。

## [2026-08-03] 摄取 | Harness VLA 记忆引导的冻结 VLA

- 根据 `raw/Harness VLA Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents.pdf` 新增 `wiki/harness-vla.md`。
- 整理冻结 VLA 的接触操作边界、agentic harness、固定 primitive library、Task Specific / Global Memory、few-shot bootstrapping 与失败重试。
- 裁剪并引入 Fig.1、Fig.2、Table 2/3/4、Fig.4、Fig.6、Fig.7，统一放入 `wiki/assets/`。
- 将页面纳入 `wiki/index.md` 的“机器人与 VLA”分类。

## [2026-08-03] 维护 | 统一 Harness VLA 页面命名

- 将 `wiki/harness-vla.md` 重命名为 `wiki/embodied-harness_vla.md`。
- 将页面标题和 `wiki/index.md` 入口统一为 `Embodied Harness VLA`。

## [2026-08-03] 维护 | 补充 Harness VLA 执行闭环

- 在 `wiki/embodied-harness_vla.md` 的方法总览中补充从观察、primitive 选择、解析式 staging、`VLA_ACT` 接触操作到反馈重试 / 重规划的完整执行链。

## [2026-08-03] 维护 | 图示 Harness VLA 执行闭环

- 将 `wiki/embodied-harness_vla.md` 的文字执行链替换为 Mermaid 流程图，按 planner、解析式 primitive、`VLA_ACT` 和反馈 / 重试划分节点。

## [2026-08-03] 维护 | 补充 Harness VLA 控制器与 pipeline

- 在 `wiki/embodied-harness_vla.md` 补充 analytic primitives 的 model-based / deterministic 控制含义、适用范围与接触操作边界。
- 补充从多模态观察、planner JSON 调用、解析式 staging、`VLA_ACT`、反馈判断到重试 / 重规划的运行时 pipeline。

## [2026-08-03] 维护 | 简化 Harness VLA 执行链

- 将 `wiki/embodied-harness_vla.md` 中的 Mermaid 执行流程改为四步编号列表：观察规划、解析式 staging、`VLA_ACT` 接触操作、反馈与循环。

## [2026-08-03] 维护 | 翻译 Harness VLA 控制术语

- 将 `wiki/embodied-harness_vla.md` 的 analytic primitives 小节改为中文术语对照，解释 Planner、primitive、末端执行器、坐标目标、IK、操作空间控制、set-point、staging 和 contact-rich operation。
- 补充“移动到杯子旁 → VLA 抓取 → 搬运释放 / 失败重试”的端到端执行例子。

## [2026-08-03] 维护 | 重排 Harness VLA 术语表

- 将 `wiki/embodied-harness_vla.md` 的术语表按“Planner / primitive 接口 → 解析控制与接触分工 → 空间目标与 staging → 控制器与结束条件”重排。

## [2026-08-03] 维护 | 重写 Harness VLA 扰动结果说明

- 在 `wiki/embodied-harness_vla.md` 将 LIBERO-Pro 结果改写为“语言重定向 / 位置交换 → 直接 VLA 失败模式 → Planner 的重绑定动作 → 数值结果”的读图顺序。

## [2026-08-03] 维护 | 强调 Harness VLA 的编排增益

- 在 `wiki/embodied-harness_vla.md` 的 memory 小节说明，固定 primitive library 与冻结 VLA 权重不变；成功率提升主要来自大模型 Planner 对目标绑定、primitive 时机、参数、staging 与重试的任务编排。

## [2026-08-03] 维护 | 精简 Harness VLA 扰动结果

- 将 `wiki/embodied-harness_vla.md` 的 LIBERO-Pro 结果说明压缩为任务扰动含义、三种方法的 overall 对比、代表性 cell 提升和一句话结论。

## [2026-08-03] 维护 | 精炼 Harness VLA 导语

- 更新 `wiki/embodied-harness_vla.md` 导语，明确 Harness VLA 使用冻结 VLA 与 Claude Code / Codex 在固定 primitive 库中编排任务，不新增技能或更新 VLA 权重。

## [2026-08-03] 维护 | 简化 Harness VLA 主结果解读

- 将 `wiki/embodied-harness_vla.md` 的 Table 2 / 3 说明压缩为“比什么、结果是什么、说明什么”的直接表述。

## [2026-08-03] 维护 | 归类 PERSIST 为生成式世界模型

- 将 `wiki/world-persist.md` 重命名为 `wiki/world_model-generation_persist.md`，页面标题统一为 `Generation PERSIST`。
- 将索引分类“视觉生成与 Flow Matching”调整为“生成式模型、Flow Matching 与世界模型”，并将 PERSIST 迁入该分类。

## [2026-08-03] 维护 | 拆分生成式与 Diffusion Policy 索引

- 将 `wiki/index.md` 的“生成式模型、Flow Matching 与世界模型”调整为“生成式模型与世界模型”。
- 新增“Diffusion / Flow Policy 与后训练”分类，将 Flow-GRPO 与 Q-Guided Flow 页面从生成式 / 强化学习分类迁入。

## [2026-08-03] 维护 | 重写 PERSIST 方法与实验说明

- 按 `read_raw.md` 重写 `wiki/world_model-generation_persist.md`，沿“问题对象、完整 pipeline、模块输入输出、训练机制、实验问题、适用边界”组织正文。
- 补充 rectified flow、diffusion forcing、VAE 张量尺寸、逐步初始化与 rollout、相机预测、depth-ordered projection 和 pixel rendering 的具体执行过程。
- 将图表说明改成评测对象、坐标或表格含义、关键数值与结论边界的直接表述；保留现有索引入口和 9 张论文图表。

## [2026-08-09] 摄取 | EgoMimic 第一视角人类数据模仿学习

- 根据 `raw/EgoMimic Scaling Imitation Learning via Egocentric Video-with-annotations.pdf` 新增 `wiki/embodied-ego_mimic.md`。
- 整理 Aria 第一视角数据、相机坐标系动作重投影、分域 normalization、SAM2 mask / red-line 对齐、共享 ACT 表征与 pose / joint 双动作头。
- 裁剪并引入 Fig.1–4、Table III–IV、Fig.7–8，统一保存到 `wiki/assets/`；同步更新机器人与 VLA 索引入口。

## [2026-08-09] 维护 | 重写 EmbodiedEgoMimic 并补充 UMI / 遥操对比

- 按 `read_raw.md` 重写 `wiki/embodied-ego_mimic.md`，沿“背景对象、完整 pipeline、模块输入输出、实验问题、适用边界”组织正文。
- 新增「与遥操、UMI 的对比」章节：对照 ALOHA/WidowX 遥操、UMI handheld gripper 与 EgoMimic Aria 共训三条数据路线，说明采集接口、动作表示、策略结构与选型边界。

## [2026-08-09] 摄取 | ALOHA 低成本双臂精细操作

- 根据 `raw/Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware.pdf` 新增 `wiki/embodied-aloha.md`。
- 整理 ALOHA 硬件（WidowX/ViperX joint teleop、四相机、透明夹爪）、ACT（action chunking、temporal ensemble、CVAE transformer）、8 任务实验与 Fig.8 消融。
- 裁剪 Fig.1/3/4/5/6/7/8 至 `wiki/assets/aloha_*.png`；同步更新机器人与 VLA 索引入口。

## [2026-08-09] 摄取 | UMI 野外手持夹爪示教

- 根据 `raw/Universal Manipulation Interface In-The-Wild Robot Teaching Without In-The-Wild Robots-with-annotations.pdf` 新增 `wiki/embodied-umi.md`。
- 整理 demonstration interface（fisheye、side mirrors、IMU-SLAM、continuous gripper）、policy interface（relative trajectory、latency matching、inter-gripper proprio）、Diffusion Policy 与四类任务 + 野外泛化实验。
- 裁剪 Fig.1/2/5/6/7/8/9/10/11 至 `wiki/assets/umi_*.png`；补充与 ALOHA、EgoMimic 的对照；同步更新索引。

## [2026-08-12] 维护 | 融资表新增 Dyna Robotics

- 在 `wiki/industry-ai_company_financing.md` 具身智能表中新增 Dyna Robotics（种子轮 + Series A、估值、DYNA-1/DYNA-2 WAM 路线）。
- 补充创始人 Lindon Gao、York Yang、Jason Ma 及融资 / DYNA-2 来源链接；数据更新时间改为 2026-08-12。

## [2026-08-12] 摄取 | Dyna-2 World-Action Model 技术报告

- 根据 https://www.dyna.co/dyna-2 全文抓取，按 `read_raw.md` 新增 `wiki/embodied-dyna_2.md`。
- 整理 WAM 架构与 flow 目标、伪 EE 监督、1k→1M 嵌套 scaling、human→robot transfer、video co-training 消融、WAM vs VLA / 客户站 / 语言跟随。
- 原文保存至 `raw/Dyna-2_A_1-Million-Hour_Scaling_Law_for_World-Action_Models.md`；更新 `wiki/index.md` 机器人与 VLA 索引入口。

## [2026-08-12] 维护 | Dyna-2 官网图表截图入库

- 用 Playwright 从 https://www.dyna.co/dyna-2 截取 Fig.1/2/3/5/7/8/10/11/13/14/15 至 `wiki/assets/dyna2_fig*.png`。
- 更新 `wiki/embodied-dyna_2.md`，在对应论证位置插入截图与图注。

## [2026-08-19] 维护 | 索引表增加发布时间并排序

- 更新 `wiki/index.md`：每个分类表格增加「发布时间」列。
- 各表内按首次公开时间升序排列；无明确日期记为 `—` 并置底。

## [2026-08-24] 摄取 | ActionCodec 动作 Tokenizer

- 按 `read_raw.md` 精读 `ActionCodec: What Makes for Good Action Tokenizers`，新增 `wiki/action_policy-action_codec.md`。
- 梳理 VLA NLL / mutual information 分解、Artifact Entropy、Overlap Rate、容量控制、跨模态对齐、token independence、embodiment soft prompt 与 RVQ post-training。
- 裁剪 Fig.1/2/3/5–6/8/10/14/15 与 Table 3/5 至 `wiki/assets/actioncodec_*`，并以 Markdown 复刻 LIBERO、xArm 与 VLA paradigm 结果表。
- 在 `wiki/action_policy-oat.md` 增补 OAT ordering 与 ActionCodec independence 的对照；同步更新 `wiki/index.md`。

## [2026-08-24] 摄取 | Real-Time Chunking

- 按 `read_raw.md` 精读 `Real-Time Execution of Action Chunking Flow Policies`，新增 `wiki/action_policy-rtc.md`。
- 梳理 action chunking 的 inference delay、异步执行断点、ΠGDM guidance、frozen prefix、soft masking、双线程 Algorithm 1 与 latency buffer。
- 裁剪 Fig.1–8 至 `wiki/assets/rtc_*`；以 Markdown 复刻 \(\pi_{0.5}\) inference latency 与组件开销表。
- 补充 Kinetix 动态 benchmark、6 个真实双臂任务、guidance clipping / mask schedule 消融、系统限制与工程监控建议；同步更新 `wiki/index.md`。

## [2026-08-24] 摄取 | Linear Attention Fundamentals

- 按 `read_raw.md` 整理 Hailey Schoelkopf 的技术博客，新增 `wiki/training-linear_attention_fundamentals.md`。
- 从 normalized kernel attention 推导 matrix-valued recurrent state，补充 $Q/K/V$、feature map、$S_l/Z_l$ 的张量形状与完整单步数据流。
- 解释 full parallel causal form 为何退回二次复杂度，以及 chunkwise form 如何在跨 chunk recurrence、chunk 内并行、state materialization 与 backward recomputation 之间折中。
- 原文没有 Figure / Table；页面以公式和 Markdown 对照表整理复杂度、硬件效率、固定状态容量、recall 与 normalization 局限；同步更新 `wiki/index.md`。

## [2026-08-27] 摄取 | Behavioral Cloning Mystery

- 按 `read_raw.md` 整理 Seohong Park 的技术博客，新增 `wiki/embodied-behavioral_cloning_mystery.md`，并保存原始网页至 `raw/Behavioral cloning mystery - Seohong Park.html`。
- 复现式梳理四个 BC 反常现象：过拟合可能有益、open-loop 优于逐步 closed-loop、37 维 state 仍需要超大 ResMLP，以及无限 fresh data 下 feature scaling 仍改变成功率。
- 用 $d_E$ 与 $d_{\pi}$ 区分 dataset / learner-induced state distribution，解释 compounding error、non-Markov demonstration、temporal commitment、causal confusion 与 offline metric mismatch。
- 下载并嵌入原文 8 张完整结果图至 `wiki/assets/bc_mystery_*`；补充实验边界、VLA action expert 启示、工程监控建议，并同步更新 `wiki/index.md`。

## [2026-08-28] 摄取 | Why Does Action Chunking Improve BC?

- 按 `read_raw.md` 精读 arXiv:2608.02547，新增 `wiki/action_policy-action_chunking_why.md`，原始 PDF 保存至 `raw/Why Does Action Chunking Improve Behavioral Cloning Performance in Robotic Control.pdf`。
- 区分 prediction horizon、execution horizon 与 delay，解释 induced delayed policy 如何从 $o_{t-d}$ 对应 chunk 中取出当前动作。
- 将 action chunking 的机制拆为 non-Markov expressivity、基于旧 observation 的 compounding-error 隔离和 implicit ensemble；补充 Theorem 1–2 的直觉、假设与边界。
- 裁剪 Fig.1–10 中 4 组关键图至 `wiki/assets/action_chunking_*`，以 Markdown 复刻 Table 1 主结果与 Table 2 explicit ensemble 对比；同步更新 `wiki/index.md`。

## [2026-09-08] 整理 | AR 解码：softmax / top-k / beam search

- 把 AR action head 推理时的 softmax、top-k / top-p、greedy 与 beam search 写成概念页 `wiki/action_policy-ar_decoding.md`。
- 说明三者不在同一层：softmax 给分布，top-k 裁当前步，beam 做序列级搜索；训练仍是交叉熵，闭环部署默认 greedy。
- 在 `wiki/action_policy-oat.md` 的 AR policy 推理步骤处加入口，并更新 `wiki/index.md`。

## [2026-09-09] 摄取 | GAIA-2 / AD-R1 / DreamerAD 对照

- 按 `read_raw.md` 精读三篇驾驶世界模型，合写 `wiki/world_model-ad_world_models.md`：GAIA-2 做可控多相机生成，AD-R1 治 optimistic bias，DreamerAD 在单步 latent 里做 GRPO。
- PDF 保存至 `raw/`；裁剪 8 张关键图至 `wiki/assets/`（GAIA-2 Fig.1–2，AD-R1 Fig.1–2/4，DreamerAD Fig.1/3–4）。主结果表用 Markdown 复刻。
- 检索到 AD-R1 为 CVPR 2026 Findings Poster、DreamerAD 为 ECCV 2026 且有 GitHub / HF；GAIA-2 有 Wayve 项目页，三篇均无 OpenReview。同步更新 `wiki/index.md`。

## [2026-09-09] 维护 | 动作 Token 与 AR 解码单独成表

- 从 `机器人与 VLA` 拆出 `action_policy-oat`、`action_policy-action_codec`、`action_policy-ar_decoding`，在 `wiki/index.md` 新增大类 `动作 Token 与 AR 解码`。
- 同步 `AGENTS.md` 的大类列表。

## [2026-09-09] 维护 | 钉死 AD-R1 / DreamerAD 的奖励接口

- 纠正 `wiki/world_model-ad_world_models.md`：AD-R1 是 occupancy 滚未来 + 规则算分；DreamerAD 是把 NavSim 闭环分数蒸馏进 reward model。
- 开篇、术语表、对照表和 `wiki/index.md` 摘要一并改掉「奖励来自世界模型本身」的写法。

## [2026-09-09] 维护 | 重裁 ADWorldModels 八张图

- 按 PDF 图块 + 图注框重裁 `wiki/world_model-ad_world_models.md` 的 8 张图：去掉页眉、后接正文和下一块图；AD-R1 Fig.1 补全 (a)(b) 两栏。

## [2026-09-09] 维护 | 写清 GAIA-2 不当 RL 时干什么

- `wiki/world_model-ad_world_models.md` 方法地图：GAIA-2 的正职是数据引擎（造长尾 / 编辑真视频 / 按动作预演），下游喂感知和 IL，而不是空白的「不做 policy RL」。

## [2026-09-09] 维护 | ADWorldModels 改挂世界模型表

- `wiki/index.md`：`world_model-ad_world_models` 从 `自动驾驶与安全` 挪到 `生成式模型与世界模型`，按 2025-03-26 排在 PERSIST 之前。

## [2026-09-09] 维护 | 索引拆成 RL / RL 世界模型 / 生成世界模型

- `wiki/index.md`：原「强化学习、世界模型与策略优化」和「生成式模型与世界模型」拆成三表。RL 跨域归拢（πRL、π0.6、Flow-GRPO、test-time guidance、self-play）；`world_model-ad_world_models` / `world_model-dreamer_v4` 进 `RL 世界模型`；`world_model-generation_persist` 进 `生成世界模型`。FD Loss 留在 `视觉生成与 Flow Matching`。
- 同步 `AGENTS.md` 大类列表，以及相关页的 `## 索引信息`。

## [2026-09-09] 维护 | 后训练并进强化学习表，π0.6 放回具身

- `wiki/index.md`：撤掉 `大模型后训练方法`，与 `强化学习` 合成一张表，加 `域` 列（大模型 / 具身 / 自动驾驶 / 理论）。`embodied-pi_0_6` 放回 `机器人与 VLA`。
- 同步 `AGENTS.md` 和相关页 `## 索引信息`。

## [2026-09-09] 维护 | 钉死 ADWorldModels 的 $\mathcal{M}$ 是状态转移

- `wiki/world_model-ad_world_models.md`：把 $\mathcal{M}$ 写成状态转移核 $p(s'\mid s,a,c)$，明确它不是 policy、不打分。

## [2026-09-09] 维护 | 标明 AD-R1 结果 1 是 occupancy WM 评测

- `wiki/world_model-ad_world_models.md`：RFB 表写清评的是 $\mathcal{M}$ 的未来占用，不是训练曲线，也不是 PDMS。

## [2026-09-10] 维护 | 收回 DreamerAD reward model 的过读

- `wiki/world_model-ad_world_models.md`：20%→87.5 / 满数据 87.7 只说明分数表背不下来、头很快饱和，不能写成「学会了 latent 里好坏差在哪」。

## [2026-09-10] 摄取 | NoRD / Dr. GRPO

- 按 `read_raw.md` 精读 [rl-nord](https://arxiv.org/abs/2602.21172)（CVPR 2026），写 `wiki/rl-nord.md`：弱 SFT 上 GRPO 失效是因为除组内 std；Dr. GRPO 只减均值。
- 嵌入用户提供的官方 advantage 配方表，只保留能核对的版本 / 阶段，并加上 NoRD 一行。裁 Fig.1 / 2 / 3 / 5 至 `wiki/assets/`。
- 同步 `wiki/index.md`（强化学习 / 自动驾驶）和 `wiki/rl-basic.md` 的 std 提示。

## [2026-09-10] 维护 | 写清 DreamerAD 的训练链

- `wiki/world_model-ad_world_models.md`：按黄 / 绿 / 蓝把 Policy、SF-WM、AD-RM、GRPO 钉进 Fig.3；区分 Epona→SF-WM、时间 rollout 与扩散步、8×8 reward 聚合。

## [2026-09-10] 维护 | DreamerAD GRPO 单独成节

- `wiki/world_model-ad_world_models.md`：GRPO 从 Policy 里拆出，和 Policy / SF-WM / AD-RM 并列放在三阶段最后。

## [2026-09-10] 维护 | 写清 DreamerAD 采样链

- `wiki/world_model-ad_world_models.md`：采样从 Policy 拆出；写 Vocabulary Filtering（8192→256）和混合高斯采样；标明 $G$ 条轨迹分别进 SF-WM / AD-RM，两者自己不抽。

## [2026-09-10] 维护 | 钉死 G 条不是训 WM 的仿真数据

- `wiki/world_model-ad_world_models.md`：RL 里的 $G$ 条只进冻结 SF-WM 想象，不进仿真器、不渲真值、不回写 WM。

## [2026-09-10] 维护 | 采样挪到 GRPO 前

- `wiki/world_model-ad_world_models.md`：Policy / SF-WM / AD-RM 先讲模块；采样并入 RL 环，写清 $G$ 条各自想象打分后再 GRPO。

## [2026-09-10] 维护 | 钉死 DreamerAD 的 likelihood 正文没写清

- `wiki/world_model-ad_world_models.md`：softmax logits / $\log\pi_\theta$ / 分类还是 flow 密度，正文都没展开；只钉 $\Gamma$、混合采样和 $\rho_i$。

## [2026-09-10] 维护 | 重写 DreamerAD 启发与不足

- `wiki/world_model-ad_world_models.md`：启发收成转移/打分拆开、单步够规划、仿真只蒸馏、探索半径由 $\mathcal{M}$ 支持集决定；不足收成奖励克隆榜、未测乐观偏差、词表禁止恢复。

## [2026-09-10] 维护 | 把 DreamerAD 改稿偏好写进 read_raw

- `read_raw.md`：补精读判断偏好（钉死 vs 可能、不过读数字、先分对象再写阶段、模块分开、启发收接口）；裁图改为只截画面，不带英文 caption / 长解释。
- `AGENTS.md` 图片规则同步一句。

## [2026-09-10] 维护 | 裁掉 NoRD 图下英文 caption

- 四张 `nord_fig*.png` 去掉 `Figure N. ...` 整段；`read_raw.md` 写明图下那一串英文不要，解释只写在 markdown。

## [2026-09-10] 摄取 | GRPO std 恒等式与 R1-Zero 批判分析

- 按 `read_raw.md` 精读 arXiv:2607.00152 与 arXiv:2503.20783，新增 `wiki/rl-grpo_group_std_identity.md`、`wiki/rl-r1_zero_critical.md`。
- 分开 response length bias、question std bias、finite-group silent mass 与 group-size law；写清 binary reward 边界，以及完整 DAPO 不只 dynamic sampling。
- 裁取两篇关键 Figure 至 `wiki/assets/`，只保留图本身、不带英文 caption；主结果与关键闭式用 Markdown / MathJax 复刻。
- 同步 `wiki/index.md` 强化学习 / 大模型条目；两篇代码均公开，R1-Zero 论文为 COLM 2025，std 恒等式未找到公开接收信息。

## [2026-09-14] 摄取 | OPD 噪声诊断与 OPSA

- 精读 arXiv:2608.31046，新增 `wiki/rl-opsa.md`。拆开 teacher 噪声（只钉 boxed）、高 logp 无梯度、固定负 advantage 复现 OPD、条内熵缩放四步，再写成 OPSA；钉死 $n=1$、不用 verifier / teacher / hint。
- 裁 Fig.1–7 至 `wiki/assets/opsa_fig*.png`，只留图本身。
- 同步 `wiki/index.md` 强化学习 / 大模型；未找到公开会议接收。代码与项目页公开。

## [2026-09-14] 摄取 | DeepSeekMath-V2 自我验证

- 精读 arXiv:2511.22570，新增 `wiki/rl-deepseekmath_v2.md`。分开 verifier / meta-verifier / generator 三个对象，钉死三处乘性 reward（格式归零、编理由归零、$R_Z$ 内部连乘），再写自动打标与三种测试时用法。
- 钉死没给的东西：$n,m,k$、$\alpha/\beta$ 扫参、meta-verification 对最终证明分的消融；Fig.1 的裁判是自家 verifier。
- 裁 Fig.1–3 与 Table 1 至 `wiki/assets/dsm2_*.png`，只留图本身。同步 `wiki/index.md` 强化学习 / 大模型。

## [2026-09-16] 摄取 | 自动驾驶公司格局与商业模式

- 参照 `wiki/industry-ai_company_financing.md` 的表格结构，新增 `wiki/industry-autonomous_driving_companies.md`，分国内整车厂、国内方案供应商、国外三张表。
- 重点章节：华为三级接口（部件 / HI · HI Plus / 鸿蒙智行）对比比亚迪自研加多供应商制衡；写清赛力斯约 10% 抽成与 223.35 亿关联采购，以及华为 / 比亚迪 / Momenta 之间互为供货与持股的交叉关系。
- 追加赛力斯主导问界后的分层影响：区分华为终端渠道收入与引望技术收入，按车型拆解 M5-M9，并量化问界在鸿蒙智行和乾崑体系中的销量暴露。
- 增加华为、比亚迪、小米、蔚来、理想、小鹏、长安、吉利和赛力斯的智驾投入收益表，以及百万辆级自研盈亏平衡模型；未公开的"比亚迪 10 月替换 Momenta"仅作情景分析。
- 单列"能钉死 vs 不能钉死"：450 亿是华为智能汽车解决方案口径而非引望报表，2%+8% 为媒体口径，372 万辆含华为乾崑车型。
- 同步 `wiki/index.md` 自动驾驶与安全大类。

## [2026-09-23] 维护 | R1-Zero 笔记标题补 Dr. GRPO

- `wiki/rl-r1_zero_critical.md` 论文标题与 `wiki/index.md` 条目标题补上 Dr. GRPO。
- 补充 GRPO 按题目组而非全 batch 计算 mean / std 的完整公式、二元奖励例子、policy loss 传导，以及与 Dr. GRPO 的精确区别。

## [2026-10-08] 维护 | 日志按时间接上 9 月

- 9 月条目原先插在文件开头，正文从 5 月排到 8 月 28 日就停了。现按时间顺序接到末尾，内容未改。

## [2026-10-08] 重写 | RL 基础公式推导到 PPO / GRPO

- 将 `wiki/rl-basic.md` 从概念速查扩展为公式推导：MDP、return、Bellman equation、policy-gradient theorem、baseline、TD / GAE、importance sampling、TRPO 动机与 PPO clipping。
- 单独写 LLM 的 token MDP、old policy 与 reference policy 区别，再从 PPO 推到 GRPO 的 per-prompt group advantage、RLOO 等价关系、PPO-style objective、数值例子、std / length bias 与 Dr. GRPO。
- 同步更新 `wiki/index.md` 强化学习条目摘要。

## [2026-10-08] 维护 | 按 RL Overview 补齐 PPO 前置主线

- 参考 Lilian Weng 的 RL overview，为 `wiki/rl-basic.md` 补充 Markov 性、环境联合核与 model-based / model-free、value-based / policy-based、on-policy / off-policy 方法地图。
- 补齐 Bellman 递推、n-step return、$\lambda$-return 和 Actor-Critic 桥梁，明确 PPO 与 GRPO 在方法谱系中的位置。
- 按轨迹 likelihood 推导重写 Policy Gradient 章节，串联 causality、reward-to-go、Policy Gradient Theorem、REINFORCE 和 baseline。
- 更新 `wiki/index.md` 摘要并补充参考资料。

## [2026-10-09] 摄取 | JEPA、V-JEPA 2 / 2.1 与 H-JEPA

- 精读 arXiv:2506.09985、2603.14482、2610.06805，新增 `wiki/world_model-jepa.md`，从 JEPA latent prediction 与 collapse 出发，串联视频规模化、dense feature、action-conditioned MPC 和 hierarchical planning。
- 写清 V-JEPA 2 的两阶段训练与 CEM 规划、V-JEPA 2.1 的 context loss / deep self-supervision、H-JEPA 的多尺度状态动作构造、top-down subgoal 与 inverse-dynamics loss。
- 从三份完整 PDF 裁取 8 张关键方法和实验图至 `wiki/assets/jepa_*.png`，全部移除英文 caption；关键结果复刻为 Markdown 表格。
- 同步 `wiki/index.md` 的 RL 世界模型分类；V-JEPA 2.1 为 ECCV 2026 Poster，另外两篇未找到已确认会议接收信息。

## [2026-10-12] 摄取 | MOPD 多教师 On-Policy Distillation

- 精读 arXiv:2606.30406，生成 `wiki/training-mopd.md`，整理三阶段 pipeline、reverse-KL / policy-gradient / Top-$k$ 目标、same-origin teacher 稳定性与多轮能力整合。
- 复刻 Qwen3-30B-A3B、MiMo-V2-Flash、loss variant 和 multi-round 结果表；从 PDF 裁取 Fig.1、Fig.2、Fig.3 至 `wiki/assets/`，去除英文 caption。
- 保存原始 PDF 至 `raw/`，并将页面加入 `wiki/index.md` 的强化学习分类。

## [2026-10-12] 维护 | 统一 wiki 页面命名规范

- 在 `read_raw.md` 中定义 `<分类前缀>-<主题短名>.md`：类别和论文短名之间使用连字符，短名内部使用 snake_case。
- 按索引分类明确 `training-`、`rl-`、`world_model-`、`vision_generation-`、`embodied-`、`ad-`、`agent-` 等前缀及容易混淆的边界。
- 批量迁移历史 wiki 页面名称，同步更新 `wiki/index.md`、正文 Wikilink、Markdown link、阅读计划和日志中的文件引用。

## [2026-10-13] 维护 | 调整 Flow Matching 与 Action Policy 分类

- 将 Flow Matching 入门页最终命名为 `action_policy-flow_matching_5min.md`，归入 Action Policy。
- 将 OAT、ActionCodec、AR Decoding、Action Chunking 与 RTC 页面统一改为 `action_policy-` 前缀，并在 `wiki/index.md` 中单列“Action Policy”分类。
- 全库同步更新相关 Wikilink、Markdown link、阅读计划与维护规则。

## [2026-10-13] 维护 | 合并生成模型索引

- 将“视觉生成与 Flow Matching”并入“生成世界模型”，统一收纳 Generation PERSIST 与 Visual Generation FD Loss。
- 同步更新 `AGENTS.md` 的索引分类清单。

## [2026-10-15] 摄取 | GLM Infra Agent 与 dense feedback

- 解析 Z.ai 博客，新增 `wiki/training-glm_inference_infrastructure.md`，整理 GLM-5.3-Flash 在十万卡国产加速器集群上的推理适配与约 3 倍吞吐优化。
- 重点拆解 correctness、system behavior、performance 三层 dense feedback，以及 KDA CP 精度、KV Transfer / GIL 并发、Decode kernel 优化三个案例。
- 区分 Agent-assisted infrastructure improvement 与严格 RSI，并补充绝对性能、硬件型号、Agent 自主度和受控对照均未披露的证据边界。
- 保存博客 Fig.1–4 至 `wiki/assets/glm_infra_*.png`，同步更新 `wiki/index.md` 的大模型训练系统与优化分类。

## [2026-10-30] 摄取 | H-Net 动态 Tokenization 与 Scaling

- 解析 Cartesia 博客，新增 `wiki/training-hnet.md`，从 BPE 固定切分出发讲清单层 / 递归 H-Net 的 encoder、dynamic chunking、main network、dechunking 和 decoder 链路。
- 拆解严格匹配的 BPE scaling ladder、两阶段 H-Net 与 SmolLM3 的约 10× 结果，并区分两组实验的控制强度与 compute multiplier 口径。
- 补充 in-context tokenization 不是推理时更新权重，以及 code、OOD code、DNA 和视觉结果各自能支持的结论边界。
- 从网页交互图截取 Fig.1、4、7、11、13、15 至 `wiki/assets/hnet_*.png`，移除英文 caption；同步更新 `wiki/index.md`。

## [2026-11-01] 摄取 | VinePPO 中间状态 Monte Carlo Credit Assignment

- 精读 arXiv:2410.01679，新增 `wiki/rl-vineppo.md`；从语言生成 MDP、PPO critic 与 response-level baseline 的断点出发，推导中间状态 MC value、相邻状态 advantage 和 reasoning-step grouping。
- 复刻四组 Pass@1、两数据集的 $K$ 消融和 wall-clock / 显存口径，区分 policy-training episodes 与额外 auxiliary rollouts，并分析无偏性成立条件、step grouping 近似与 reset 假设。
- 补充 PPO 在 $\lambda=1$ 时的 GAE 退化形式，明确 PPO 与 VinePPO 不仅 value 来源不同；完整 PPO clipping、inner epochs、advantage normalization 与 step 广播不在论文的无偏性证明范围内。
- 从完整 PDF 裁取 Fig.1、2、4、5、6、8 至 `wiki/assets/vineppo_*.png`，移除英文 caption；保存原始 PDF 至 `raw/`，同步更新 `wiki/index.md` 强化学习分类。

## [2026-11-30] 摄取 | OPSD On-Policy Self-Distillation

- 精读 arXiv:2601.18734v4（ICML 2026，PMLR 306），新增 `wiki/training-opsd.md`；梳理同模型 privileged teacher、隐式合理化、固定 step-0 teacher（LoRA）、全词表 Forward KL vs. 采样 token PG，以及词表级 pointwise KL clipping。
- 复刻 Table 1–9 核心实验与消融（Avg@12 主表、25 步轨迹、风格 vs. 数学 token KL、散度与全词表消融），明确区分 step 100 与逐榜 peak、Avg@12 与 pass@8 口径，以及超 100 步 collapse、理解门槛与单 seed 边界。
- 从完整 PDF 裁取 Fig.1–5 至 `wiki/assets/opsd_*.png`，全部去除英文 caption；保存原始 PDF 至 `raw/OPSD 2601.18734.pdf`，同步更新 `wiki/index.md` 强化学习分类。

## [2026-11-30] 维护 | 索引单列 On-Policy Distillation（OPD）分类

- 在 `wiki/index.md` 中新增 `## On-Policy Distillation（OPD）` 大类，将 `training-opsd`、`training-mopd`、`rl-opsa`、`training-sft_rl` 从「强化学习」迁出并按发布时间排序。
- 同步更新 `AGENTS.md` 中的索引大类清单。

## [2026-11-30] 新增 | OPD 专题索引页 `index-opd.md`

- 新增 `wiki/index-opd.md`，简要介绍 On-Policy Distillation 的核心动机、GKD-style 与 PG-style 两条公式路线，并整理 13 篇核心论文与博客的演进脉络，明确标注本 wiki 已收录（4 篇）与未收录（9 篇）清单及补读优先级。
- 同步将 `index-opd` 加入 `wiki/index.md` 的 `## On-Policy Distillation（OPD）` 分类。

## [2026-12-01] 摄取 | SuperMimic 可微世界模型规模化人形全身控制

- 精读 arXiv:2610.28480v3（CoRL 2026 Oral），新增 `wiki/embodied-super_mimic.md`；梳理 Dyna 式三阶段联合闭环、确定性 MLP 世界模型与 sim context $\xi$ / 外部噪声 $\eta_t$ 剥离、$k=8$ 自回归拟合、短视界 BPTT（$H=32$）配 GAE critic 与软存活权重 $\hat{c}_t$，以及共享解码器多接口架构。
- 复刻 Table 1、Table A.1、Table A.8 等核心对比与动作分组失败表，拆解 11×–62× 想象吞吐与 64× 一阶梯度红利，并明确标出 BONES-SEED 训练集覆盖口径、跨硬件/数据倍率边界与平地无交互局限。
- 从完整 PDF 裁取 Fig.2–7 至 `wiki/assets/supermimic_*.png`，全部去除英文 caption；保存原始 PDF 至 `raw/SuperMimic 2610.28480.pdf`，同步更新 `wiki/index.md` 机器人与 VLA 分类。

## [2026-12-02] 维护与整理 | 优化 SuperMimic / read_raw 并新增具身专题索引

- 优化 `wiki/embodied-super_mimic.md`：在背景开头补齐 motion tracking 的任务定义、输入输出与难点；统一区分「关节角（rad）」与「3D 空间位置」；修复前置公式引用与公式逐项拆解；按通俗逻辑重写核心方法与实验分析，并补充 MuJoCo Sim-to-Real 两道鸿沟及 SuperMimic 破局原因；插入 DreamerV3 梯度路径对比图至 `wiki/assets/supermimic_vs_dreamerv3_grad.png` 并整理对比小节。
- 更新 `read_raw.md`：将「通俗易懂，文章想表达的内容逻辑比实现细节重要」写入总体目标、核心方法精读、读图要求、风格要求与交付前自检。
- 新增 `wiki/index-embodied.md`：梳理具身智能六大论文主线、具身 VLA 与 GPT-6 Astra / Gemini 4 Argon 等通用大模型的核心差异及四层榜单地图（ERQA / RoboMME / LIBERO-GeoMotion / RobotWorld 等），盘点本 wiki 已收录的 22 篇具身相关页面，并按优先级给出待补论文清单；同步更新 `wiki/index.md`。

## [2026-12-14] 新增 | RUA（Robot-Use Agent）专题索引

- 新增 `wiki/index-embodied-agent.md`，按 Harness 设计、模型后训练、程序自我改进、推理与系统效率四条路线整理 14 项工作及精读顺序。
- 对照 PEAR、Fast-RUA、Neso 的训练与评测范围，结合 JustRUA 和 Robota-RSI 区分模型权重与可复用程序各自承载的经验。
- 在 `wiki/index.md` 的「机器人与 VLA」下新增 RUA 子标题，在 `wiki/index-embodied.md` 补充专题入口；未移动图片。

## [2026-12-14] 维护 | 合并具身智能与 RUA 专题索引

- 将 RUA 专题并入 `wiki/index-embodied.md`，统一大模型与 VLA 的分工说明、论文清单和阅读路线，区分已有的 22 篇笔记与待精读的 14 项 RUA 工作。
- 核对原专题表格和链接后移除独立页，保留 `wiki/index.md` 的 RUA 子标题并直接链接到合并后的章节；未移动图片。

## [2026-12-14] 维护 | 拆分 VLA 与具身基础、Robot-Use Agent 两份索引

- `wiki/index-embodied.md` 保留动作表示、数据与预训练、策略后训练、全身控制四个方向的 21 篇笔记，以及操作与跟踪评测。
- `wiki/index-embodied-agent.md` 按「具身大脑 / 通用大模型直控」和「长程编排与 Agent Harness」组织，收录 Harness VLA 笔记、直控评测和 14 项 RUA 工作。
- 两页分别维护论文清单、阅读路线和索引信息；`wiki/index.md` 分别直达两页，Harness VLA 条目归入 RUA 子标题。未移动图片。

## [2026-12-14] 摄取 | PEAR：在仿真中用任务成败训练 Robot-Use Agent

- 新增 `wiki/embodied-pear.md`，区分末端位姿增量与关节控制，解释组内优势、异步梯度校正、三阶段课程及真机迁移的条件，核对完整 RoboDojo 评测和 YAM 失败记录。
- 归档 `raw/PEAR 2611.18562v2.pdf`（21 页）。从 PDF 裁出 Fig.1 上部、2、3、4、7a–b、9 至 `wiki/assets/pear_*.png`；Markdown 复刻 Table 2、3，节选或汇总 Table 1、5、7，试渲染两条编号公式及行内公式。
- 在 `wiki/index.md` 的 RUA 分组收录精读，更新 `wiki/index-embodied-agent.md` 的阅读状态、动作接口和训练成本口径。已找到项目、代码与权重，未找到公开接收信息。

## [2026-12-14] 维护 | 建立专题索引规范，按四条研究路线整理 RUA

- 新增 `read_index.md`，在 `AGENTS.md` 和 `read_raw.md` 接入专题维护流程。以论文主要研究问题确定归属，阅读优先级与收录状态分开维护。
- 重整 `wiki/index-embodied-agent.md`：直控与分层协作作为背景，按 Harness 设计、原生能力后训练、程序自我改进、推理与系统效率组织阅读清单。原 14 项工作加 Harness VLA 共 15 项，另列 8 篇直控与评测读物。
- 补充成功率、阶段进度、跨本体迁移和单位成功成本的读法，保留跨论文对照，更新 `wiki/index.md` 摘要。未移动图片。

## [2026-12-14] 维护 | 精简 RUA 专题索引

- `wiki/index-embodied-agent.md` 开头改为「技术路线、核心问题、代表工作」四行表，点击路线直达论文清单。
- 压缩背景、评测和论文对比，保留 15 项研究工作、8 篇基础读物及精读链接；同步 `wiki/index.md` 摘要，未移动图片。

## [2026-12-14] 维护 | 调整 RUA 专题导读

- `wiki/index-embodied-agent.md` 保留研究方向表，围绕能力来源与使用代价串联四条路线。导读只说明 RUA 与 VLA 的关系，各组清单补一句研究重点。
- 同步 `wiki/index.md` 摘要，未移动图片。

## [2026-12-14] 维护 | 按研究方向合并已读与待读清单

- `read_index.md` 规定每个方向共用一张阅读表，首列标明阅读状态，读完在原行补笔记链接，优先级单独保留。
- 统一 `wiki/index-embodied-agent.md`、`wiki/index-embodied.md` 和 `wiki/index-opd.md`，共 66 项：已读 25 项、待读 39 项、基础笔记 2 项。
- `wiki/index.md` 新增三处阅读清单直达链接。已核对表格、本地链接和页内锚点，未移动图片。

## [2026-12-14] 新增 | Robot-Use Agent 评测集与评估方法

- 新增 `wiki/embodied-rua-benchmarks.md`，按能力解释 14 个评测集，结合 Astra 和 PEAR 的实验区分答题、整项成功、阶段进度、重复执行稳定性与真机迁移。
- `wiki/index-embodied-agent.md` 的评测表改为分节导航，`wiki/index.md` 在 RUA 下新增入口。保留原有论文阅读状态，未移动图片。

## [2026-12-14] 维护 | RUA Benchmark 改为数据与场景速查

- `wiki/embodied-rua-benchmarks.md` 按 LIBERO 系列、其他机器人操作、离线问答整理 14 个评测集，列出数据量、场景、机器人和仿真平台，移除模型成绩和算分教程。
- 同步 `wiki/index-embodied-agent.md` 导航与 `wiki/index.md` 摘要，未移动图片。

## [2026-12-14] 维护 | 按任务难点图解 RUA Benchmark

- `wiki/embodied-rua-benchmarks.md` 按场景理解、操作泛化、精细动作与双臂协作、记忆与长任务分组，用 RoboDojo 和 RobotWorld 对照综合操作与跨本体任务。
- 从 LIBERO-Plus、LIBERO-GeoMotion、RoboMME、RoboDojo 论文原图裁出 4 组任务画面，存入 `wiki/assets/`，补中文图注和来源；同步 `wiki/index-embodied-agent.md` 与 `wiki/index.md`。

## [2026-12-14] 维护 | 具身任务 Benchmark 作为共享基础资料

- `wiki/embodied-rua-benchmarks.md` 改为通用评测导读，先说明离线问答、仿真闭环、真机闭环及规模单位，再按能力介绍评测集。保留原路径和 4 组图。
- `wiki/index.md` 将入口移至「机器人与 VLA」，`wiki/index-embodied.md` 与 `wiki/index-embodied-agent.md` 共同引用。

## [2026-12-14] 维护 | RoboDojo 仿真与真机对照表

- `wiki/embodied-rua-benchmarks.md` 的 RoboDojo 仿真、真机改为同表两行，按规模、平台和任务构成对照。同步 `wiki/index.md` 入口，未移动图片。

## [2026-12-15] 维护 | PEAR 的跨任务泛化

- `wiki/embodied-pear.md` 开篇突出仿真课程、回合成败奖励和短任务向长任务的迁移，限定与 π0.5 对比的测试条件。同步 `wiki/index.md` 摘要，未移动图片。

## [2026-12-15] 维护 | 论文精读用一句话开篇

- `read_raw.md` 明确标题下只写一句具体结论，优先保留用户原意，实验数字留在正文。同步精简 `wiki/embodied-pear.md` 导读与 `wiki/index.md` 摘要，未移动图片。

## [2026-12-15] 维护 | 拆解 PEAR 的策略梯度公式

- `wiki/embodied-pear.md` 从单个 token 的梯度贡献讲到整批更新，区分回合优势、异步采样修正和逐步归因。`wiki/index.md` 增加直达链接，未改动精读规范或图片。

## [2026-12-15] 摄取 | Fast-RUA：工具、短示范与仿真试错

- 新增 `wiki/embodied-fast_rua.md`，拆解三维测量、短程序示范与 GRPO 的分工，对照 PEAR 区分训练成本、单轮决策耗时和跨环境泛化，注明真机版使用的额外仿真数据。
- 读取 v3 完整 PDF（13 页），裁取 Fig.2–6 至 `wiki/assets/`，用 Markdown 复刻 Table 1–2。检查了公式（1）–（3）与行内公式的渲染、图片和链接。
- 同步 `wiki/index.md` 和 `wiki/index-embodied-agent.md`，在后训练方向将原条目标为已读，更新效率对照与阅读建议。

## [2026-12-15] 索引 | X-Harness 与 Skydive

- `wiki/index-embodied-agent.md` 在 Harness Engineering 下将 X-Harness 前置为原论文条目主名，新增 Skydive 产品与 Tutor 真机演示报道。两项均为待读，`wiki/index.md` 补充该方向的直达链接。

## [2026-12-15] 摄取 | X-Harness：离线写程序，运行时按需补救

- 新增 `wiki/embodied-x_harness.md`，从倒瓶、插销和双臂舀豆解释七组设计实验，区分离线闭环与在线接管、已知任务换布局与新任务泛化、录像回放与真机执行。
- 读取 v2 全文 37 页，按 PDF 编号裁取 Fig.2、3、5a–b、8a–b、9、14b、18 至 `wiki/assets/`。用 Markdown 整理 Table 1、2、31 和附录 G 的关键对照，检查图片、公式及链接。
- 更新 `wiki/index.md` 和 `wiki/index-embodied-agent.md`，将 Harness Engineering 原条目标为已读，补充与 Fast-RUA 的调用时机对照。

## [2026-12-15] 维护 | 精简 Fast-RUA 方法讲解

- `wiki/embodied-fast_rua.md` 按输入输出、三维工具、双模式 SFT、闭环 RL 重排方法，用四组消融区分训练步数与单轮生成成本，补充 OpenRUA 对照。
- 同步 `wiki/index.md` 摘要和 `wiki/index-embodied-agent.md` 的阅读重点与跳转链接。沿用原有五张配图，未修改 `read_raw.md`。

## [2026-12-15] 维护 | 精简论文精读指南

- `read_raw.md` 合并重复模板和自检清单，要求开篇一句话点题、方法先讲做法再讲原因、消融先列对照再解释结果。
- 保留关键公式的七条讲解要求、原文编号、改写标注和排版检查。常规交互流程可直接用图或步骤说明。

## [2026-12-16] 摄取 | Astranomy：同一个 Astra 怎样控制机械臂

- 新增 `wiki/embodied-astranomy.md`，对比直控、持续会话和监督 Cosmos，区分全量评测和子集消融，解释几何换算、动作表示、历史、工具与推理成本。
- 依据 NVIDIA 在线报告（CoRL 2026 LBR，官网 arXiv 仍待发布，未找到独立 PDF），从 Fig.13、18、23、25 的原图或视频取图至 `wiki/assets/`。整理 Table 2、3、A1–A4、A7–A11 的关键对照。公开实现的协议差异注明二手来源。
- 更新 `wiki/index.md` 和 `wiki/index-embodied-agent.md`，在 Harness Engineering 原行标记已读，补充与 Fast-RUA 的工具对照。

## [2026-12-16] 维护 | Fast-RUA 的训练与部署效率对比

- 更新 `wiki/embodied-fast_rua.md` 第 5 节，对照 PEAR 的 RL 算力、输出长度和推理预算，再用 Astranomy 的放笔任务拆解调用次数、等待、执行和费用。区分真机演示与仿真均值。
- 保留 SFT 和 GRPO 核心公式，用表格说明交互耗时。同步总索引和 RUA 专题，沿用已有配图。
- 在部署对比表补入 PEAR 的 LIBERO-only 和追加 RoboDojo 训练两个版本，区分 Fig.5 的延迟估算与 RoboLab 实测成功率。
- 在 `wiki/embodied-fast_rua.md` 补充双卡、每回合 20 次调用的推理费用估算，区分单回合 GPU 费用与含失败重试的每次成功成本。
- 将 PEAR 和 Fast-RUA 的 GPU 费用估算直接列入部署对比表，注明 PEAR 追加 RoboDojo 训练后沿用原延迟假设。

## [2026-12-16] 评测 | 具身模型参评任务与主要榜单前五

- 在 `wiki/embodied-rua-benchmarks.md` 增加模型选榜指引和 Astra 的具体任务，区分直接发动作、调用工具和监督执行。
- 按赛道整理 RoboDojo、RoboLab-120、RoboMME、RoboTwin 2.0 前五与方法，另列 LIBERO-Plus 原作者基线前五。
- 同步总索引、VLA 和 RUA 专题入口，保留原有配图。
- 补充 RoboDojo 与 RoboTwin 参评方法及来源，区分系列设计和可核实的参评配置。
- 将参评模型和 Astra 的任务实例移到对应评测集介绍之后，更新总索引和 RUA 专题链接。
- RoboDojo 仿真 Agent 榜分列公司、方法、基座和成绩；按官方 JSON 补齐分项成功率，DeepSeek 总成功率取 0.83%。
- 给五个榜单标题补上对应的能力分类，同步页内导航与具身专题链接。
- 按 RoboDojo 官方榜单补齐仿真常规策略榜、真机榜前五的公司或团队，区分 π0.5 的开发方和评测方。
- 补齐 RoboLab-120、RoboMME、RoboTwin 2.0 和 LIBERO-Plus 其余 7 张表的公司或团队，注明 RoboMME 代提交和 LIBERO-Plus 微调配置的归属。

## [2026-12-21] 论文精读 | π₁ 动作原生预训练

- 根据 `raw/pi1.pdf`（33 页）新增 `wiki/embodied-pi_1.md`，区分通用长任务评测、专项微调和跨本体零样本迁移。
- 裁取图 3、5、7、13、17，复刻图 11、17 数据与表 2 节选，解释物理任务时域的双重门槛。
- 更新总索引和具身基础专题的预训练清单、评测口径与阅读路线；未移动原始资料。

## [2026-12-21] 复读 | π₁ 的训练目标、纠错与证据边界

- 按 `read_raw_old.md` 重读报告，改写 `wiki/embodied-pi_1.md`，补充动作与视频的监督路径、优势分位、实机失败恢复和复现实验设计。区分原文式（1）与帮助理解的整理式。
- 新增图 2、图 10 装袋片段和图 16，摘录图 14 的问答得分与时延。同步总索引及具身专题，注明 §4 与图 7 的时域口径差异。

## [2026-12-23] 精读补充 | π₁ 从原始轨迹到策略训练

- 重写 `wiki/embodied-pi_1.md` 的训练主线，核对 CAIP、EgoLAP、MEM、Knowledge Insulation 和 Self-Flow，区分前作制样方法、π₁ 披露的机制与原理示例。
- 补充 CAIP 表 7、训练依赖图、分布回报与条件动作的算例、动作视频联合训练伪代码和驾驶 WAM 对照建议。沿用原有 8 张裁图，同步总索引与具身专题。

## [2026-12-23] 重构 | 按 read_raw.md 重写 π₁ 精读页（四大核心技术主线）

- 重写 `wiki/embodied-pi_1.md`，修正此前叙事割裂与结构散乱问题，完整保留已核验的实验结果、消融、纠错案例与局限分析。
- 围绕四大核心技术点重组正文：1) 四类数据源与 CAIP/EgoLAP/MEM 离线标签制造管线；2) ViT-g/16（L1 + CAIP 对比 + 稠密几何）与纯文本 Qwen3-8B 动作原生预训练及 Knowledge Insulation；3) 分布式 V/Q 离线 TD 学习、连续优势分位 $q \in [0,1]$ 条件化及与 GRPO 对照；4) 统一 Generation Expert 的动作-视频联合流匹配、不对称注意力掩码、高噪声视频时间表与 Self-Flow。
- 沿用 `wiki/assets/` 下已核验的 8 张无英文 caption 裁图（Fig.2/3/5/7/10/13/16/17），同步更新 `wiki/index.md` 与 `wiki/index-embodied.md` 对应摘要及章节锚点。

## [2026-12-23] 维护 | 对齐 read_raw.md 标题结构并补齐推理/跨本体技术剖析

- 按 `read_raw.md` §2 重整 `wiki/embodied-pi_1.md` 全文一级/二级标题层级，去除“核心技术一/二/三/四”扁平命名。
- 在 `# 核心方法精读` 下补齐原本遗漏的两项关键技术剖析：**多层级异步推理、双记忆（Rolling KV Cache + Plan/Object Memory）与实时加速（Reasoning-effort token + DFlash）**，以及**零样本跨本体迁移的底层接口支撑**。
- 细化 CAIP 三塔 + 两阶段文本条件注意力池化 + Sigmoid 对比学习机理与 Mermaid 架构图（附 CAIP 原文 Fig. 2 链接）；因当前会话本地 PowerShell 终端挂起，CAIP Fig. 2 与 π₁ Fig. 4 裁图待终端恢复后补入 `wiki/assets/`。同步更新 `wiki/index-embodied.md` 章节锚点。

## [2026-12-23] 补图 | 裁入 CAIP Fig. 2 与 π₁ Fig. 4 原文架构图

- 从 CAIP（arXiv:2606.17256）第 3 页与 `raw/pi1.pdf` 第 6 页高分辨率裁取无英文 caption 的原图：`wiki/assets/caip_fig2_arch.png` 与 `wiki/assets/pi1_fig4_reasoning.png`。
- 通过局部编辑将两张原图嵌入 `wiki/embodied-pi_1.md` 第 2.1 节与第 5 节，替换原 Mermaid 占位示意图并配中文图注。

## [2026-12-23] 精炼补充 | 重组 π₁ 数据来源、模块分工与 Plan/Memory GT 来源

- 通过局部编辑重组 `wiki/embodied-pi_1.md` 第 1 节：补全四类数据源的“输入 → 监督输出”、对应训练的网络模块（ViT / 8B 主干 / Generation Expert / Value Expert）及公开前作量级参考。
- 新增“4 类数据源 × 5 类监督任务”对应矩阵，并在第 1.3 节写清任务级 Plan & Object Memory 的两层 GT 构造（人类标注子任务 $l_{0:T}$ 与成败底座 + 离线 LLM/VLM 压缩合成）。

## [2026-12-25] 论文精读 | Amazon FAR Ora（ROMA）实时长上下文原生动作模型

- 拉取远端 `origin/main` 最新改动（`bf90312..735825f`）。
- 依据 Amazon FAR 官方在线报告页（`https://ora-omni.github.io/`）、Apache 2.0 开源代码（`amazon-far/ora`，核验 `fsq_action.py` / `fsq/quantizer.py` / `eviction.py`）与官方 `timing.json` 日志，新增 `wiki/embodied-ora.md`（注明技术报告 PDF、训练与 RL 代码尚为 `coming soon`，未找到公开接收信息；并与 UCSD Hao AI Lab 的同名工具框架 ORA 作明确区分）。
- 完整拆解固定 5-token $\mu$-law FSQ（`levels=(8,8,8,8)`，60 bits）、167 ms 前瞻延迟补偿、Qwen3.5-9B 混合注意力（24 层 GDN + 8 层 Full-Attn）训练—推理同构 KV 淘汰、Agentic DAgger、1.5M 序列 Megatron Mid-Training（含 10% Action-History Masking）、端到端 Dr. GRPO（29 项 ABC 45.3%→72.6%，104 项 20.2%→46.3%）及 9 项通用 VLM 保持与早停退化诊断。
- 拉取 4 张官方真机实拍图至 `wiki/assets/`（`ora_fig1_real_bimanual.jpg`、`ora_fig2_bread_tongs.jpg`、`ora_fig3_outdoor_yam.jpg`、`ora_fig4_stack_recovery.jpg`），同步更新 `wiki/index.md` 与 `wiki/index-embodied-agent.md`。

## [2026-12-25] 补图 | 截取 Ora 官方项目页 7 张交互式方法架构与实验原图

- 通过本地无头 Chrome（2× 高清渲染）截取 `https://ora-omni.github.io/` 上 7 张交互式官方原图（去除英文 `<figcaption>` 段落说明）并保存至 `wiki/assets/`：`ora_fig_arch.png`（单流自回归架构）、`ora_fig_timing.png`（167 ms 前瞻延迟补偿时序）、`ora_fig_cache.png`（两级记忆与 KV 淘汰曲线）、`ora_fig_data.png`（训练数据构成）、`ora_fig_rl_gains.png`（RL 前后 29 项 ABC 成功率）、`ora_fig_rl_behavior.png`（30 Hz Token 流行为迁移）与 `ora_fig_speed.png`（B200 BF16 延迟分布）。
- 通过局部编辑将 7 张官方原图嵌入 `wiki/embodied-ora.md` 对应方法与实验章节，替换原方法总览 Mermaid 占位图并统一编号为 Fig.1–Fig.11。

## [2026-12-31] 整理 | 精炼 Environment Scaling for Closed-loop RL 方案页并入库

- 精简重构 `wiki/rl-environment-scale.md`（533 行 → 结论导向精炼版）：去除第一人称对话口吻（“我会/我建议/你们”等）与 URL 中的 `utm_source=chatgpt.com` 参数，修正缺失章节号，补全页末 `## 索引信息` 并链接站内 `[PEAR](./embodied-pear.md)` 与 `[OAT](./action_policy-oat.md)`。
- 保留全部核心技术结论：3DGS+Mesh+可选 Diffusion 组合、六大核心链路（资产管理、NuRec+GS-LiDAR 吞吐与多传感器一致性、RoMA 式场景编排、L2 Reactive 交互、五层自动质检、RSI 闭环）、A–G 仿真一致性验证、6 项 P0/P1 调研清单与首阶段分工/三大实验/四大指标。
- 同步将 `rl-environment-scale` 收录至 `wiki/index.md`（`强化学习` 分类，`域: 自动驾驶`）。

## [2026-12-31] 论文精读 | RoMA（NTU S-Lab）基于环境规模化的零样本 VLM 机器人策略

- 下载并通读 `raw/roma.pdf`（`arXiv:2611.41797v1`, 26 页, 2026-11-30），按 `read_raw.md` 新规范（原图优先 + 方法总览含训练过程表）新建 `wiki/embodied-roma.md`（并与 Amazon FAR 的 `embodied-ora.md` 做同名区分）。
- 完整解析 Coding Agent 合成 5,000 个 SAPIEN 环境（五件套单文件程序 + 起始/目标/反例三重校验 `check()`）、Eq. (1) 标定射线方程与腕部闭环精修（抓握中位误差 0.7 cm）、单帧+`NOTES`+多动作原语、恢复分支 SFT + 20 步 GRPO（冻结 ViT + 自生成 QA 共训）、100→5,000 环境缩放曲线（$R^2=0.98$, +45.0 pt）、LIBERO-Pro / RoboLab-120 / 真机 PiPER+Pika 零样本迁移、2×H100 延迟对比（快 PEAR 8.9×）与 7 项通用配对保持及暗光鲁棒性。
- 从 PDF 高分辨率裁取 8 张无英文 caption 原图至 `wiki/assets/`（`roma_fig1_overview.png`、`roma_fig3_check_pipeline.png`、`roma_fig4_envs_mosaic.png`、`roma_fig5_ray_math.png`、`roma_fig7_env_scaling.png`、`roma_fig10_calibrated_rays.png`、`roma_fig11_real_robot.png`、`roma_fig12_dim_light.png`）并逐张视觉核验。
- 同步更新 `wiki/index.md`、`wiki/index-embodied-agent.md` 与 `wiki/rl-environment-scale.md` 交叉链接。

## [2026-12-31] 新增笔记 | 3DGS 基础原理与 Tile-based 渲染管线

- 新增 `wiki/vision_generation-3dgs.md`：整理 3DGS 作为闭环 RL 环境规模化底座的基础原理，去除对话口吻与追踪参数，统一为 Obsidian MathJax 公式，补充完整的 6 步 **Tile-based 可微光栅化渲染生成图片逻辑**（视锥裁剪 → 3D→2D 投影与 $3\sigma$ 包围盒 → SH 求值 → $16\times 16$ Tile 深度排序 → 逐像素 Alpha Compositing → 透射率早停与反向重放），并关联 `wiki/rl-environment-scale.md`。
- 同步收录至 `wiki/index.md` 的 `生成世界模型` 大类（按发布时间 `2023-08` 置顶）。

## [2026-12-31] 补图 | 裁入 3DGS 原始论文（SIGGRAPH 2023）5 张核心原图

- 下载 `raw/3dgs.pdf`（`arXiv:2308.04079`，14 页）并高分辨率（300 DPI）裁取 5 张无英文 caption 原图至 `wiki/assets/`：`3dgs_fig2_pipeline.png`（整体优化与光栅化主流程）、`3dgs_fig3_gaussians_vis.png`（缩小 60% 的各向异性高斯核可视化）、`3dgs_fig4_clone_split.png`（Clone/Split 自适应密度控制）、`3dgs_fig10_anisotropy.png`（各向异性 vs 各向同性消融）与 `3dgs_fig12_novel_view.png`（少重叠新视角伪影）。
- 通过局部编辑嵌入 `wiki/vision_generation-3dgs.md` 对应章节，替换训练流程 Mermaid 占位图并配中文图注。
