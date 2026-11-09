# GLM 如何用 Infra Agent 构建自己的推理基础设施

> **核心不是“模型会写高性能 kernel”，而是把资深系统工程师的诊断过程改造成 Agent 可调用的 dense feedback loop：每次修改都能快速回答算得对不对、时间花在哪里、优化在什么条件下有效。**

原文：[Toward Recursive Self-Improvement: How GLM Built Its Own Inference Infrastructure](https://z.ai/blog/glm-built-its-inference-infrastructure)，Z.ai，2026-09-17。

# 1. 发生了什么？

Z.ai 称，GLM-5.3 驱动的 Infra Agent 参与了 GLM-5.3-Flash 推理系统的适配、调试和优化：

- **硬件规模**：超过 10 万张国产 AI 加速卡；
- **模型要求**：新架构、最长 1M-token context、多模态请求；
- **工程环境**：显存容量和带宽受限，kernel 与软件生态尚不成熟；
- **交付周期**：从首次跑通到 production-ready 少于两周；
- **性能结果**：相对初始 baseline，端到端吞吐提高约 3 倍；
- **线上规模**：博客称匿名模型 Ox-Alpha 上线 OpenCode 和 OpenRouter 后，6 天处理超过 62 万亿 token。

![](assets/glm_infra_fig1_throughput.png)

**Fig.1｜累计优化轨迹。** 横轴是从首次跑通开始的开发天数，纵轴是相对 W8A8 baseline 的端到端 throughput。T+13 达到 3.22×；曲线反映整套系统的累计结果，不是每项技术彼此独立的加速比。

图中的优化顺序是：

| 阶段 | 累计吞吐 | 主要变化 |
| --- | ---: | --- |
| T+0 | 1.00× | W8A8 baseline |
| T+1 | 1.21× | Async scheduling |
| T+2 | 1.42× | Sort kernel optimization |
| T+3 | 1.41× | Hierarchical cache；此步略有回退 |
| T+4 | 1.97× | Layer Split |
| T+5 | 2.49× | Context parallel |
| T+7 | 2.67× | KV transfer overlap |
| T+8 | 2.67× | Mixed-precision cache quantization |
| T+10 | 2.85× | Prefill dequant kernel |
| T+11 | 3.01× | Fused activation + quantization |
| T+13 | 3.22× | Linear attention |

> 这组数字能证明团队在该硬件、模型和 workload 上完成了快速迭代；但博客没有给出绝对 tokens/s、并发、输入输出长度分布、功耗、硬件型号或成本，因此不能独立复现“与主流 NVIDIA GPU 相当”的结论。

# 2. 推理栈做了哪些优化？

博客列出的生产栈包括：

| 技术 | 解决的问题 | 代价或约束 |
| --- | --- | --- |
| Linear Attention / LM Head 的 intra-node tensor parallelism | 单卡显存或算力不足，把大算子拆到节点内多卡 | 引入 collective communication 和切分后的数值一致性问题 |
| Context Parallelism | 1M context 无法由单设备高效容纳和计算 | 不同 context shard 的 recurrent state 必须正确传播、合并 |
| ReplaySSM | 用重复计算换取更少的 memory-bandwidth 压力 | 单个 kernel 的计算时间可能先变差 |
| W8A8 | 权重和 activation 都量化为 8 bit，降低显存与带宽 | 需要校准数值误差，并融合 dequant / activation |
| INT8 / FP8 / BF16 mixed-precision cache | 按精度敏感性压缩不同 cache | cache 格式转换和 kernel 路径更复杂 |
| Layer Split | 将层或阶段拆开，缓解设备内存与调度压力 | 引入新的流水和通信边界 |
| EPD disaggregation | 将 Encode、Prefill、Decode 拆到不同资源池 | 需要 KV transfer、跨阶段调度和负载均衡 |

原文没有展开 EPD 的拓扑、路由策略和资源配比，因此不能仅凭博客判断它相对常见 Prefill–Decode disaggregation 的具体增量。能确定的是，多模态 Encode 被单列为服务阶段，Prefill 与 Decode 也独立调度；这样可分别适配三个阶段截然不同的算力、带宽和延迟特征。

# 3. 为什么只给 Agent 代码仓库和端到端指标不够？

推理系统的一个回归可能来自：

- kernel 数值错误；
- 某种 shape 下 kernel 变慢；
- accelerator 空闲；
- collective communication 阻塞；
- KV transfer 提交太晚；
- Python thread 被 GIL 卡住；
- scheduler 没有及时推进请求；
- microbenchmark 变快，但抢占资源后端到端反而变慢。

“accuracy test failed”“TTFT 上升 30%”或“output throughput 下降 20%”只能说明结果坏了，不能告诉 Agent 哪一层错了。即使 Agent 能读完整仓库，也难以从单一总指标反推出 kernel、通信、线程和 serving orchestration 之间的动态因果关系。

资深工程师真正依赖的是一个逐层缩小范围的过程：

1. 先固定 workload 和 acceptance criteria；
2. 用阶段对照确定问题属于 Prefill、Decode 还是 transfer；
3. 用 trace / runtime event 找到未重叠或等待区间；
4. 沿 call chain 定位具体线程、C++ binding 或 kernel；
5. 构造最小测试验证假设；
6. 最后回到完整服务，确认局部收益没有造成新回归。

博客的工作重点，是把这套隐性的诊断经验变成 Agent 能重复执行的接口。

# 4. Dense feedback：不是日志越多越好

![](assets/glm_infra_fig2_feedback_loop.png)

**Fig.2｜Sparse feedback 与 dense feedback。** 左侧 Agent 每次都要等待 full run，只得到最终结果；右侧在代码修改和 end-to-end acceptance 之间插入 correctness、system behavior 和 performance 三类验证接口。

博客所说的 dense feedback 有三个必要属性：

## 4.1 Local：反馈能归因到局部对象

反馈应尽量绑定到具体对象，例如：

- 某组 engine launch 参数；
- 某次 code change；
- 某个 kernel 和 input shape；
- 某个 thread 或 execution interval；
- 某条 code path；
- 同一请求优化前后的具体输出差异。

“fusion 后精度下降”仍然太粗；“请求 $q$ 在 shape $s$ 下，CP path 的第 $i$ 个输出超过 tolerance”才足以驱动最小复现。

## 4.2 Cheap and timely：每个假设都能低成本验证

能用 kernel unit test 回答的问题，不应每次重新部署整套服务；能用 local microbenchmark 回答的问题，也不应等待长时间 load test。短反馈周期使 Agent 能尽早抛弃错误方向。

## 4.3 Objective：有可证伪的判断标准

runtime correlation 只能提示可能原因，不能证明 root cause。最终判断依赖：

- reference implementation；
- numerical tolerance；
- controlled experiment；
- 同 workload 下可比较的性能指标；
- 修改前后的 regression test。

因此 dense feedback 不是把 trace、日志全部塞进 context，而是让 Agent 根据当前 hypothesis 选择正确的观测和实验。

# 5. 三层反馈分别回答什么？

| 反馈层 | 核心问题 | 典型工具 | 不能单独证明什么 |
| --- | --- | --- | --- |
| Correctness | 算得对不对？ | reference kernel、partitioned / unpartitioned 对照、误差 tolerance、最小复现 | 数值正确不代表端到端更快 |
| System behavior | 时间花在哪里？ | runtime log、execution trace、runtime event、thread state | 时间相关性不等于某段代码是根因 |
| Performance | 哪种方案在什么条件下更好？ | microbenchmark、compute / transfer overlap、end-to-end load test | microbenchmark 变快不保证 serving 变快 |

local validation 负责淘汰错误或无效修改；end-to-end acceptance 负责确认局部收益能穿透整个系统，并且没有在真实 workload 下引入新回归。两者不能互相替代。

# 6. 案例一：从 Context Parallel 定位 KDA 数值误差

## 6.1 为什么普通 kernel test 覆盖不到？

Context Parallelism（CP）把长序列切到多个 device。此时 KDA 不只是对本地 token 做计算，还要跨 context shard 传播和合并 recurrent state。未切分实现正确，不代表切分路径正确。

团队先建立：

> inference parallel configuration → 实际调用的 kernel → 输入如何切分 → 输出如何对齐

的映射，再让 Agent 对同一输入比较 CP 与 non-CP execution path。差异将诊断范围从“整个模型精度不对”缩到 KDA 的 state propagation / merge。

核心计算被简化为：

```python
M = tl.dot(M_chunk, M)     # 合并不同 shard 的状态变换
S_next = tl.dot(M, S) + H  # 更新下一 shard 的初始状态
```

原实现即使输入为 FP32，`tl.dot` 仍默认用 TF32 以换取速度。单次误差可能不大，但矩阵变换跨 shard 反复合并，在长 context 下会累计。

修复是显式指定：

```python
input_precision="tf32x3"
```

`tf32x3` 用三次 TF32 Tensor Core 运算逼近更高精度结果，在保留大部分 Tensor Core 性能的同时减少累计误差。

## 6.2 这个案例真正说明什么？

关键贡献不是 Agent 知道 `tf32x3`，而是反馈系统给出了一条可追踪证据链：

1. deployment config 映射出应该检查哪些 kernel；
2. CP / non-CP 对照暴露差异；
3. 差异集中在 state merge；
4. precision 分析提出 TF32 累积误差假设；
5. regression test 检验修复；
6. 再回目标部署做 model-level accuracy 与 serving acceptance。

博客称相关精度修复已 upstream 到 Flash Linear Attention PR #1180，但公开检索未稳定定位到该 PR 页面；能查到的是更早加入 KDA / GDN Context Parallel 支持的 [PR #691](https://github.com/fla-org/flash-linear-attention/pull/691)。因此这里把 #1180 保留为原文陈述，不将其当作已独立核验的外部证据。

# 7. 案例二：KV Transfer 慢，根因却是 Python GIL

## 7.1 用受控场景先隔离问题

工程师定义三个场景：

1. Prefill only；
2. Prefill + KV Transfer；
3. Decode only。

acceptance criterion 是同 workload 下，Prefill + KV Transfer 相对 Prefill-only 的性能差距不超过 5%。实测部分场景超过 20%，因此问题被限制到 KV Transfer 新增的 overhead 或 concurrency interaction。

trace 进一步显示：Mooncake Transfer 的 Python-side execution 从未与 DeepEP 的 `dispatch/combine` 区间重叠。

## 7.2 为什么异步 transfer 没有形成 overlap？

沿 Python/C++ call chain 排查后，Agent 发现 DeepEP v1.2.1 的：

- `intranode_dispatch`；
- `intranode_combine`

进入 C++ 后没有显式释放 Python GIL；其中 dispatch 为获取 received-token count，还会在 CPU 上等待 GPU 返回。

进入 C++ **不会自动释放 GIL**。DeepEP 调用持锁等待时，同一进程内负责 Mooncake Transfer 的 Python thread 无法及时取得 GIL，transfer task 连提交都被延迟。底层 transfer engine 即使支持 asynchronous execution，上层没有及时 enqueue，也不可能与 GPU compute 重叠。

同版本的 `internode_dispatch` 已显式释放 GIL，而且注释写明这样做是为了避免 CPU wait 阻塞其他线程的 KV transfer。这形成了很强的代码内对照。

![](assets/glm_infra_fig3_kv_transfer.png)

**Fig.3｜修复前后 timeline。** 修复前 Mooncake thread 先等待 GIL，KV transfer 要到 GPU execute 后段才启动；释放 GIL 后，任务提交提前，transfer 与 compute 获得更大重叠区间。

修复后，Prefill + KV Transfer 相对 Prefill-only 的 gap 从超过 20% 降到 1% 以下。证据链覆盖：

$$
\text{end-to-end discrepancy}
\rightarrow
\text{timeline anomaly}
\rightarrow
\text{GIL-held code path}
\rightarrow
\text{controlled fix}
\rightarrow
\text{original acceptance test}.
$$

这个案例尤其重要，因为它说明性能瓶颈不一定在“慢 kernel”内部，而可能发生在 Python task submission、C++ binding 和 GPU asynchronous execution 的边界。

# 8. 案例三：kernel 变快不等于系统更快

## 8.1 “Optimization skeleton”是什么？

SGLang、Flash Linear Attention、DeepGEMM 等项目的手写 kernel 中包含大量隐性经验。Infra Agent 从跨代码库、语言和硬件的已有实现中提取：

- 适用的 input shape / hardware condition；
- tiling 和 memory-access transformation；
- register、shared memory 与 occupancy 约束；
- 与其他 compute / transfer task 的资源竞争；
- microbenchmark 与 end-to-end 验证证据。

这些不是可无条件复制的 recipe，而是带 applicability condition 的 optimization skeleton。新 kernel 从 skeleton 产生候选方案，再用当前硬件上的实验决定保留或拒绝；有效结论和适用边界反过来更新 skeleton library。

## 8.2 KDA Decode kernel 的优化轨迹

![](assets/glm_infra_fig4_kernel_evolution.png)

**Fig.4｜相对 v0 的 kernel speedup。** ReplaySSM 首先以更多计算换带宽，令单 kernel 从 1.00× 降到 0.90×；division optimization 把性能恢复到 1.00×；最后消除重复计算后达到 1.71×。

关键发现是原实现沿 $V$ dimension 切成四个 tile，导致同一 FP32 normalization 和 gating computation 被重复四次。最终版本：

1. 把这些 tile 合并到同一个 thread block；
2. 让共享中间量保存在 register；
3. 用一次 warp-level reduction 代替各 tile 的重复计算；
4. 牺牲部分并行度，换取消除冗余计算。

相对 v2，这一步得到 1.71× speedup。它不是“并行越多越好”，而是在 compute-bound 条件下，减少重复 FP32 计算比保留更多 tile parallelism 更重要。

博客还特别强调：单 kernel 获得更多资源可能挤压同时运行的 KV Transfer kernel，最终使 pipeline 变慢。因此优化目标必须包含实际 workload 下的 overlap 和端到端 serving gain，不能只看 isolated kernel latency。

# 9. 人、Agent 与实验环境如何分工？

| 角色 | 主要职责 |
| --- | --- |
| 工程师 | 定义目标、workload、系统边界和 acceptance criteria；审查数值语义、并发、架构与 production risk |
| Infra Agent | 阅读代码与 trace，提出 hypothesis，修改代码，设计和运行局部实验，根据结果保留、修正或拒绝方案 |
| 实验环境 | 提供 reference、unit test、microbenchmark、runtime event、trace 和 end-to-end load test |

> Agent 不是替代了完整工程组织，而是接管了“假设—改动—实验—归因”循环中大量可执行部分；人仍决定优化什么、什么风险不能接受、什么结果才允许上线。

从工程角度看，最难资产也不只是模型权重，而是这套 validation interface：

- 没有可归因 feedback，强模型只能盲目改代码；
- 有了稳定的 test / trace / benchmark，模型能力才能转化为可验收产出；
- 验证过的经验进入 skeleton library 后，下一轮适配的搜索起点会更好。

# 10. 这算不算 Recursive Self-Improvement？

严格说，**不算**。

Recursive Self-Improvement 通常意味着系统能自主改变自身设计、训练 successor，并持续完成能力提升闭环。这个案例中：

- 优化对象是 GLM-5.3-Flash 的 inference infrastructure，不是基础模型训练算法或权重；
- 目标、边界、acceptance criteria 由人设定；
- critical change 和 production risk 仍由工程师审查；
- 博客没有显示 Agent 自主决定下一代模型架构、训练数据或训练目标；
- 推理加速会降低生成数据、评测和部署成本，可能间接加快下一代模型研发，但这只是 RSI 的 enabling condition。

更准确的称呼是：

> **AI-assisted self-hosting infrastructure improvement**：模型参与优化运行自己的系统，这套系统又为模型提供更低成本、更高吞吐的服务与后续研发算力。

它确实形成了一个弱闭环：

$$
\text{更强模型}
\rightarrow
\text{更强 Infra Agent}
\rightarrow
\text{更快、更便宜的推理系统}
\rightarrow
\text{更多使用、实验与工程反馈}.
$$

但最后一步是否能稳定产生“更强的下一代模型”，博客没有给出证据。

# 11. 哪些结论可信，哪些仍需保留？

## 11.1 最有说服力的部分

1. **dense feedback 的工程框架**：与成熟性能工程的方法一致，而且三个案例分别覆盖 correctness、cross-layer concurrency 和 kernel performance。
2. **GIL 案例的因果链**：有场景隔离、timeline、代码对照、明确修改和原 acceptance test，归因相对完整。
3. **kernel 优化不是只看 microbenchmark**：把 resource contention 和 end-to-end gain 纳入目标，是生产推理优化的关键。
4. **Agent 需要 executable environment**：模型能力之外，testability 和 observability 决定 Agent 是否能持续纠错。

## 11.2 博客没有充分披露的部分

1. **缺少绝对性能**：没有 tokens/s、TTFT、TPOT、并发数、序列长度分布和 tail latency。
2. **硬件不可复现**：未公开国产加速卡型号、单卡规格、节点拓扑、编译器和 runtime 版本。
3. **3.22× 的归因有限**：Fig.1 是累计曲线，没有逐项独立 ablation，也没有置信区间。
4. **成本对比不足**：“与主流 NVIDIA GPU 相当”没有硬件价格、功耗、利用率和统一 workload 表。
5. **Agent 自主程度不明确**：没有披露多少 patch 由 Agent 独立完成、工程师介入次数、失败实验数、最终代码占比或与纯人工团队的受控对照。
6. **62 万亿 token 缺少口径**：未说明 input/output、cache-hit token 是否统一计入，也没有按平台拆分。
7. **只展示成功案例**：没有系统报告 Agent 的错误归因、危险修改、回滚率和 review 成本。

因此，博客最值得复用的是工作流，而不是把“两周、三倍、十万卡”直接外推为通用 Agent 生产率。

# 12. 对 Agent 工程的启发

## 12.1 先建设反馈环境，再追求更长的 autonomous run

Agent 长时间自主运行的前提不是更大 context，而是每一步都能低成本获得可证伪信号。一个有 kernel reference、trace query、microbenchmark 和 acceptance test 的短循环，通常比只给仓库和终极 KPI 的长循环可靠。

## 12.2 把 observability 变成 Agent 的 action space

日志和 dashboard 只供人阅读还不够。Agent 需要结构化接口来：

- 固定 workload 并启动实验；
- 查询某个 interval 的 runtime event；
- 对齐优化前后 trace；
- 按 shape 聚合 kernel latency；
- 自动比较数值 tolerance；
- 复跑最小 regression case；
- 把局部候选送入 end-to-end acceptance。

## 12.3 每个优化知识都应附适用边界

“增大 tile”“提高 occupancy”“做更多 fusion”都不是普遍真理。知识条目至少应记录：

| 字段 | 示例 |
| --- | --- |
| 前提 | compute-bound，$V$ tile 间重复 normalization |
| 变换 | 合并 tile，共享中间量，warp reduction |
| 资源变化 | register 增加、parallelism 降低 |
| 局部结果 | v2→v3，1.71× |
| 系统验证 | 是否影响 KV Transfer overlap、吞吐与 tail latency |
| 失效条件 | register pressure 导致 occupancy 过低的 shape |

这样 skeleton library 才是可检验经验，而不是不断增长的“最佳实践”提示词。

## 12.4 人类 review 应集中在高风险边界

Agent 可以大量处理局部搜索，但以下修改仍应提高 review 强度：

- 改变 floating-point semantics；
- 改变跨设备 state merge；
- 释放锁或调整 asynchronous lifetime；
- 修改 memory ownership；
- 更改 scheduling fairness；
- 只在 microbenchmark 上获益、尚未通过实际 workload 的优化。

# 13. 总结

这篇博客表面上讲“GLM 优化了运行自己的推理系统”，真正有价值的内容是一个 Agent 系统工程原则：

> **代码生成不是瓶颈的全部。只有把端到端失败拆成局部、及时、客观的反馈，Agent 才能从猜测代码变成实验驱动的工程主体。**

三个案例共同展示了一条稳定路径：

$$
\text{定义约束}
\rightarrow
\text{隔离场景}
\rightarrow
\text{观察局部行为}
\rightarrow
\text{提出可证伪假设}
\rightarrow
\text{最小修改}
\rightarrow
\text{局部验证}
\rightarrow
\text{端到端验收}.
$$

这距离真正的 RSI 仍很远，但它说明 AI coding agent 的下一阶段竞争点，可能不只是模型能写多少代码，而是谁能把复杂工程系统改造成更适合 Agent 做实验、归因和纠错的环境。

## 索引信息

- 分类：大模型训练系统与优化
- 领域：LLM inference、AI infrastructure、coding agent、performance engineering
- 标签：GLM-5.3、Infra Agent、dense feedback、EPD、KDA、Context Parallelism、KV Transfer、GIL、kernel optimization
