# Astranomy: An Empirical Study of GPT-6 Astra as a Native Robot Policy

> 不做机器人策略微调，GPT-6 Astra 就能看图给出机械臂的抓放动作；让它记住之前试过什么、每动一小步就重新观察，仿真成功率更高，但大部分时间都花在等它做决定。

- **团队**：NVIDIA Seattle Robotics Lab，Jenai Xuning Yang、Ashna Khetan、Shun Zhang
- **发布**：2026-10-14，官网标注 CoRL 2026 LBR，在线技术报告
- **模型**：GPT-6 Astra，默认 `medium` 推理强度；实验只改变推理时的输入、动作接口和交互方式，不更新 Astra 权重。
- [报告全文](https://research.nvidia.com/labs/srl/projects/astranomy/) · [交互录像](https://research.nvidia.com/labs/srl/projects/astranomy/gallery.html) · [三种策略代码](https://github.com/NVlabs/RoboLab/tree/main/policies/ai_native) · [RoboLab 评测环境](https://research.nvidia.com/labs/srl/projects/robolab/)

## 1. 让大模型直接控制机械臂，它到底输出什么？

任务是「把红色小酸奶盒放进红碗」。就算模型认出了酸奶盒和碗，还得解决两个问题：**夹爪应该移到哪个坐标？合拢之后，怎么知道抓住了没有？**

![](assets/astranomy_fig23_yogurt.png)

**[Fig.23｜酸奶任务的起始画面](https://research.nvidia.com/labs/srl/projects/astranomy/#realtime-rollout)。** 从左到右是左肩、右肩、腕部相机。肩部视角看酸奶和碗的相对位置，腕部视角看两根夹指能否夹住盒子。右上角计时器是回放标注。

以默认直控方式为例，一轮交互分三步：

1. **看。** Astra 收到任务指令、三路 RGB 图像和同步测得的机械臂状态，知道手现在在哪、朝哪、夹爪张开多少。
2. **给目标。** 它一次输出一串 `[x, y, z, qw, qx, qy, qz, gripper]`。前三个数是相对机器人底座的**绝对位置**（米），接着四个数用四元数表示朝向，最后一个数是张开（0）或闭合（1）。这不是移动增量，也不是七个关节角。
3. **执行后再看。** 控制器把末端目标换成各关节的运动。每行目标只执行 1/15 秒，时间到了就换下一行，机械臂未必已经到位。整段执行完，模型根据新画面和实测位置决定下一步。

这就是作者说的 **native policy**：Astra 自己决定手该往哪里动，而不是只说「抓酸奶」，让另一个学过抓取的模型完成整套动作。底层关节控制仍由控制器负责。

## 2. 同一个 Astra，自己动手还是监督别人？

| 策略 | 谁决定下一步 | 什么时候重新看画面 | 能记住什么 |
| --- | --- | --- | --- |
| **Direct** 直控 | Astra 直接给出一串末端目标 | 一段执行完再看；90 个任务每段 3–15 步，另 30 个沿用 1–15 步 | 每次 API 调用重新提供最近 3 个时刻的观测，不继承对话 |
| **Agentic** 持续会话 | Astra 在同一个 Codex 会话里每次给一个末端目标 | 同一目标保持 1–5 步就再看 | 保留本回合的图像、计划、动作和反馈 |
| **Orchestrated** 监督 | 在 DROID 数据上微调过的 Cosmos3-Nano-Policy 先提议，Astra 决定放行、修改或接管 | 每次审核 15 步的提议，接管时可改发更短的动作 | 保留有限的历史 |

**[Fig.4、Table 2｜三种策略的最终配置](https://research.nvidia.com/labs/srl/projects/astranomy/#final-configurations)。** 直控也能看到过去约一秒的画面。持续会话多出来的是「上一次我打算怎么抓、实际抓成了什么样」这段经历。

### 全量结果：持续会话成功率最高

[RoboLab-120](./embodied-rua-benchmarks.md#桌面操作与泛化) 在 Isaac Lab 中模拟 DROID 机械臂（Franka Panda + Robotiq 2F-85）。120 个桌面任务，每种 Astra 配置每项跑 5 次，共 600 回合。**成功率**只算整项完成；**平均完成分**也给部分进展计分，满分 100。

| 策略 | 成功率 | 平均完成分 |
| --- | ---: | ---: |
| Astra · Agentic | **74.8%** | **83.6** |
| Astra · Orchestrated | 66.5% | 79.1 |
| Astra · Direct（绝对末端位姿） | 66.3% | 76.7 |
| Lakeside（当时榜单参考） | 51.0% | 65.3 |
| Cosmos3-Nano-Policy 单独执行 | 36.8% | 51.9 |
| π0.5 | 28.0% | 43.4 |

**[Fig.3、Table A1 节选](https://research.nvidia.com/labs/srl/projects/astranomy/#overall-results)。** 其余模型是报告引用的对照，不共享 Astra 的推理预算。任务有动作步数上限，但没有额外的重试次数或实际耗时上限，模型思考时仿真暂停。

- **监督能帮谁？** 加上 Astra，Cosmos 从 36.8% 提到 66.5%；但和 Astra 自己做的 66.3% 几乎一样。组合明显帮到了 Cosmos，没显示出比 Astra 直控更强。
- **接管时在救什么？** Astra 接管了 14.5% 的仿真步。作者把连续接管合并成 4,254 段，用模型归类，其中 64.4% 涉及抓取，20.2% 涉及选错对象或计划。包括预判会犯的错，不能当作实际挽救成功率。[Fig.22](https://research.nvidia.com/labs/srl/projects/astranomy/#when-does-astra-intervene)
- **Agentic 多出的 8.5 个百分点来自哪里？** 它同时改了历史、动作长度和反馈方式，默认还关着可选的代码与图像检查工具。仅凭总分，无法把提升归给其中任何一项。

## 3. 直控为什么这么依赖相机和夹爪几何？

以下消融默认在 **30 个任务、每项 5 次**上进行，覆盖分类、堆叠、换朝向、放入窄口容器等 10 类能力。这里的 72.7% 和 86.0% 是子集成绩，不能直接和上面的全量成绩相减。

| 提示里告诉模型什么 | Direct 成功率 | Agentic 成功率 |
| --- | ---: | ---: |
| 基础信息：机器人、坐标系、控制频率和动作格式 | 19.3% | 83.3% |
| 再给夹爪尺寸和开合方向 | 35.3% | — |
| 再给相机参数和安装位姿，不给夹爪尺寸 | 62.7% | — |
| 相机和夹爪信息都给 | **72.7%** | **86.0%** |

**[Fig.8–10、Table A3｜几何信息消融](https://research.nvidia.com/labs/srl/projects/astranomy/#results-prompt)。** 两列各用自己的基础提示和交互方式，应该沿列看。直控多了 53.4 个百分点，其中只补相机信息就提高了 43.4 个百分点。

**相机参数解决「往哪移」。** 腕部相机的视线和夹爪伸出的方向相差约 18°。夹爪竖直朝下时，相机还斜着往前看。把酸奶盒对准画面中心，手指未必就在它正上方。相机内外参告诉模型怎么看待这个偏差，并没有直接给出酸奶的三维坐标。

**夹爪尺寸解决「停在哪」。** 动作控制的是手腕和夹爪连接处的安装座（法兰），实际接触盒子的是两根手指。夹爪张开并竖直朝下时，指垫中点比安装座低约 13 厘米。如果目标的高度坐标是 5 厘米，发给安装座的高度就得是 18 厘米。

换个朝向，这 13 厘米就不一定沿竖直方向了。报告在 [Fig.8 的夹爪提示](https://research.nvidia.com/labs/srl/projects/astranomy/#prompt-variants)里给出换算方法（原文未编号，为便于理解的整理形式）：

$$
\underbrace{p_{\mathrm{flange}}^*}_{\text{安装座目标}}
=
\underbrace{p_{\mathrm{pad}}^*}_{\text{指垫中点目标}}
-
\underbrace{R(q^*)\,t_{\mathrm{pad}}(g)}_{\text{安装座到指垫的偏移}}
$$

两处位置都用底座坐标系表示。$g$ 是实测闭合程度，决定夹爪自身坐标系下的偏移 $t_{\mathrm{pad}}$；$R(q^*)$ 按目标朝向 $q^*$ 把偏移转到底座坐标系。**减掉它，是从想碰到的点反推手腕该停的位置。** 这一步能算位置，不能保证已经夹稳。

### 为什么不直接让模型输出关节角？

| 让 Astra 输出什么 | Direct | Agentic |
| --- | ---: | ---: |
| 末端的绝对位置、朝向和夹爪开合 | **72.7%** | **86.0%** |
| 七个关节的绝对角度和夹爪开合 | 48.7% | 84.0% |
| 六组控制点，由程序生成平滑的关节轨迹 | 37.3% | — |

**[Fig.6、Table A2｜动作表示](https://research.nvidia.com/labs/srl/projects/astranomy/#action-representation-and-horizon)。** 直控时，给出碗上方的目标位姿，比同时安排七个关节怎么转更容易。改成持续会话、每次给一个目标后，两种表示的差距从 24 缩到 2 个百分点。哪部分来自反馈更频繁、哪部分来自记忆，这组实验没有分开。

即使都控制末端，**以哪里为起点**也有影响。Direct 直接给绝对位姿是 72.7%，在上一个目标上累加增量是 66.0%，相对本轮开始时的实测位姿给偏移是 64.7%。一旦手没到位，「上一个目标」和「手实际所在的位置」就不是同一点。

第三行的 B-spline 想解决的是**少写几个数，也能生成一整段平滑动作**。模型给出六组控制点 $P_1,\ldots,P_6$ 和执行步数 $H$，系统把当前关节角和夹爪状态补作 $P_0$。每组都是七个关节角加一个夹爪值。

$$
C(u)=\sum_{i=0}^{6}N_{i,3}(u)P_i,\qquad
u=\frac{k}{H},\quad k=1,\ldots,H .
$$

**[§3.1.1，原文未编号，为便于理解的整理形式](https://research.nvidia.com/labs/srl/projects/astranomy/#action-representation-and-horizon)。** 第 $k$ 步先算走完了全程的几分之几，再用三次样条基函数 $N_{i,3}$ 给附近控制点分配权重，合成该步目标 $C(u)$。曲线从 $P_0$ 出发、在 $P_6$ 结束，中间控制点只引导弯曲方向，不必逐个经过。前七维经限幅后控制关节，最后一维以 0.5 为阈值控制开合。轨迹平滑，仍可能从物体旁边平滑地划过去。

## 4. 持续会话的价值在记忆，还是工具？

**先看最近一秒发生了什么。** Direct 只看当前时刻，成功率是 49.3%；再补约半秒前和一秒前的画面与状态，升到 72.7%。把时间拉到两秒、增加到五个时刻，成功率是 70.0%。短期运动信息很有用，继续堆画面没有明显收益。

Agentic 又做了一个更小的实验。所有配置都看得到**当前图像、机器人状态和运动反馈**，只改变过去的哪些内容能保留。

| 保留的历史 | 成功次数 | 成功率 |
| --- | ---: | ---: |
| 过去的图像，不保留文字记录 | 13/23 | 56.5% |
| 过去的文字记录，不保留旧图像 | 20/23 | 87.0% |
| 完整文字记录 + 最近几次画面 | 22/23 | 95.7% |
| 完整文字和图像记录 | 23/23 | 100% |

**[Fig.11、Table A4｜历史消融节选](https://research.nvidia.com/labs/srl/projects/astranomy/#results-context)。** 文字里有之前的计划、动作参数和判断。翻旧照片能看到「笔还没进杯子」，翻动作记录还能知道「上次往哪边挪了多少，结果没对准」。这组对照只有 23 次，最后两行只差一次成功。

**再看额外工具。** 关掉 Python 和图像检查，模型仍能看当前画面、记住对话、调用机器人动作接口。打开后，它可以自己写程序计算、放大图像、记笔记。

![](assets/astranomy_fig18_marker.png)

**[Fig.18 左例｜把笔放进杯子](https://research.nvidia.com/labs/srl/projects/astranomy/#tool-use-examples)。** 左边是肩部相机原图，右边是 Astra 截取并放大的局部，用来检查笔尖是否对准杯口。

| 单独改变一项 | Agentic 成功率 | 能读出什么 |
| --- | ---: | --- |
| 开放可选工具并提示使用（Fig.16） | 86.0% → 88.0% | 150 回合都用了 Python 和几何计算，净增 3 次成功 |
| 去掉「先写计划」的要求（Fig.20） | 86.0% → 90.0% | 不要求写计划，模型仍会跟踪哪些子目标已完成 |
| 去掉额外的位姿误差报告（Fig.21） | 85.9% → 85.2% | 仍能用上一轮目标和最新实测状态自行比较 |

[§3.2｜各项独立对照](https://research.nvidia.com/labs/srl/projects/astranomy/#what-does-agentic-scaffolding-contribute)。这些小差距不足以证明哪种设置稳定占优。**这篇更有力的证据是：保留试过的动作和结果有用。** 它没有证明给模型更多通用工具，就能带来同样大的提升。

这和 [Fast-RUA](./embodied-fast_rua.md#2-相比-pear为什么要引入-3d-工具) 的结论不矛盾。这里是给 Astra 一个 Python 工作区，让它自己想办法测；Fast-RUA 直接提供分割和三维测量接口，再训练模型使用。两篇改变的东西不同。

### 能不能看一遍示范就照着做？

![](assets/astranomy_fig13_stack.png)

**[Fig.13｜看示范后按颜色堆积木](https://research.nvidia.com/labs/srl/projects/astranomy/#demonstration-rollout)。** 上排是右肩视角，下排是腕部视角，从左到右是同一次执行的四个时刻。作者先给 Astra 看按 1 Hz 抽取的 36 组三视角画面，它照着把积木从下往上搭成红、蓝、绿、黄。

这是推理时从示范理解任务，没有拿视频更新权重。[Fig.12 的配对实验](https://research.nvidia.com/labs/srl/projects/astranomy/#task-specification)里，视频条件成功率 87.9%，语言指令条件 90.0%，视频条件平均还多用 8.8% 的控制步。**能从示范看懂目标，不等于学到了更高效的动作。**

## 5. 一次只动几步，代价有多大？

| 全量评测中的成功回合 | 每次模型调用平均延迟 | 推理占预计总时长 | 每个成功回合平均 API 费用 |
| --- | ---: | ---: | ---: |
| Direct | 18.56 秒 | 97.0% | 1.96 美元 |
| Agentic | 13.37 秒 | 97.8% | 36.40 美元 |
| Orchestrated | Astra 11.50 秒，Cosmos 2.74 秒 | 94.9% | 17.72 美元 |

**[Table 3、A10](https://research.nvidia.com/labs/srl/projects/astranomy/#timing) 和 [Fig.24、Table A11](https://research.nvidia.com/labs/srl/projects/astranomy/#token-cost)。** 延迟含网络等待，费用按 2026-10-01 的价格估算，只统计有用量记录的成功回合，不计失败尝试的开销。

**单次回复快，整件事反而更慢。** 开头的酸奶任务，Direct 和 Agentic 都是 5 次全成功。Direct 平均问 10.8 次，预计用 4.02 分钟；Agentic 平均问 48.2 次，预计用 9.19 分钟。Fig.23 选出的那次直控录像里，机械臂只动了 5.2 秒，12 次推理却等了 232.6 秒。

**费用高，主要是反复读历史。** Agentic 每个成功回合累计约 3,092 万输入 token，其中约 3,050 万是缓存命中的输入，仅这部分就占 30.50 美元。实际输出约 1.43 万 token，比 Direct 的 2.39 万还少。持续会话省了重新解释的麻烦，但历史会随每次决策重复计费。

两种看似简单的优化都有代价：

- **一次多走几步**：[Fig.7](https://research.nvidia.com/labs/srl/projects/astranomy/#action-horizon-tradeoff) 把直控每段从 3–15 步改为 16–32 步。两种方式都成功过的 23 项任务中，平均调用从 45.84 次减到 17.45 次，但 30 项消融的成功率从 72.7% 降到 66.7%。省下调用，也推迟了发现抓偏的时机。
- **每次想得更久**：[Fig.14–15](https://research.nvidia.com/labs/srl/projects/astranomy/#results-model-type) 中，同一套直控接口换成 Sol、Luna、Opus 5.5，成功率分别为 33.3%、2.0%、25.3%。但把 Astra 自己从 `medium` 调到 `xhigh`，小规模对照里只从 72.7% 到 74.5%，延迟变成 2.6 倍，费用变成 2.2 倍。

## 6. 为什么看出了失败，还是抓不起来？

![](assets/astranomy_fig25_bagels.png)

**[Fig.25｜反复抓空的贝果](https://research.nvidia.com/labs/srl/projects/astranomy/#failure-rollouts)。** 上排看桌面，下排看夹指，从左到右约为执行第 4、15、45、60 秒。Astra 多次判断自己抓空，尝试再往下探。最后两只贝果还在桌上，盘子仍是空的。

**发现错误和知道该怎么改，是两种能力。** 看见夹爪空了，只能确认没抓住；到底是高度不对、两指没跨过边缘，还是合拢时把物体推走了，未必能从同一个视角判断。多给几次重试机会，可能只是多做几次相似的动作。

这也是读这份报告时最重要的边界：**它测的是允许停下来思考时，通用模型能否完成桌面抓放。** 仿真里的 15 Hz 是控制器执行频率，不是 Astra 每秒能决策 15 次。真实环境不会暂停，插接、装配或快速运动目标也不在这组实验里。[§7 局限](https://research.nvidia.com/labs/srl/projects/astranomy/#limitations)

**复现提示。** 据 [Robotics Notebooks 对公开实现的核对](https://imchong.github.io/Robotics_Notebooks/detail.html?id=entity-astranomy)，早期 Agentic 实验曾提供任务进度和成功判据元数据，发布版移除了这些输入，也调整了重置与种子设置。74.8% 是原报告成绩，不是新协议的复测值。复现时需对照 [Agentic README](https://github.com/NVlabs/RoboLab/blob/main/policies/ai_native/agentic/README.md)。

## 索引信息

> 类别：论文笔记 / 机器人与 VLA / RUA（Robot-Use Agent）
> 索引标签：#Astranomy #GPT6-Astra #RUA #Harness #RoboLab #具身智能
