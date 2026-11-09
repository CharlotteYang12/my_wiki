# VLA Action 与 RL 阅读计划

> 主线是“先读业务代码，再用论文和公式解释代码”。前两周只围绕 VLA 的 Action Head、denoise sampling 和 RL loss 展开；后续主题服务于读懂这条链路。

| 周次 | 本周目标 | 时间安排 | 本周产出 | 本周待读论文（额外安排） |
| --- | --- | --- | --- | --- |
| 第 1 周（10h） | 业务代码中的 AR action token 与 OAT 架构。 | **Day 1-2（4h）**：逐行读业务代码中的 observation / language 输入、AR action decoder 与 action token 输出；记录 token sequence、causal mask 和 tensor shape。<br>**Day 3-4（4h）**：理解 OAT 的 action ordering、coarse-to-fine tokenization，以及 `mot/mos` 在业务网络架构中的位置、输入和输出。<br>**Day 5（2h）**：沿一次 action generation 追踪 logits、token sampling、action decode 与执行接口。 | AR action 数据流图；action token / tensor shape 表；OAT 与 `mot/mos` 模块说明；代码入口清单。 | 1. [[action_policy-oat]]（按需查阅 OAT）<br>2. `wiki/embodied-galaxea_g_0_5.md`（额外阅读） |
| 第 2 周（10h） | 业务代码中的 Diffusion Policy 与 Stable Diffusion 相关实现。 | **Day 1-2（4h）**：追踪 action 的 forward noising、noise schedule、训练 target 和 denoiser 输入输出；标注每个 tensor shape。<br>**Day 3-4（4h）**：用 Stable Diffusion 的 VAE latent、condition 注入、denoising scheduler 和 CFG 概念对照代码中的 diffusion policy。<br>**Day 5（2h）**：定位 sampler、每一步 denoise update、action decode 与 log-likelihood 计算；将实现与 $\pi$RL 的 flow policy 记法对齐。 | Diffusion Policy 的训练 / 采样数据流图；与 Stable Diffusion 的模块对照表；sampler、scheduler、action decoder、log-likelihood 的代码入口。 | [[rl-pirl]]（πRL） |
| 第 3 周（10h） | 基础 RL 核心推导与离线 RL。 | **Day 1-2（4h）**：结合 [[rl-basic]]，手推 PPO-Clip 梯度截断与 GAE 的 $\lambda$ bias-variance 权衡。<br>**Day 3-4（4h）**：精读 [[rl-flow_grpo]]，推导无 critic 情况下的 group advantage 与 KL 散度约束。<br>**Day 5（2h）**：精读 [[rl-test_time_gradient_guidance_flow_policies]]，手推 continuous action 与 offline RL 中 Q gradient 的引导逻辑。 | PPO、GRPO、Q-guided flow 的更新方式对照；回填第 1、2 周代码中每个 RL loss 的来源。 | `wiki/training-tempo.md` |
| 第 4 周（10h） | Agent 决策机制与 VLA 整合。 | **Day 1-2（4h）**：精读 [[agent-react]]，分析 Thought → Action → Observation 循环的状态转换与错误纠正。<br>**Day 3-4（4h）**：精读 [[agent-memory_in_the_age_of_ai_agents]]，梳理 short-term context memory 与 long-term memory 的检索、更新与压缩。<br>**Day 5（2h）**：梳理高层 Agent 输出的 subgoal / text embedding 如何作为 condition 注入底层 Flow Action Head。 | Agent goal / memory → VLA condition → Flow Action Head 接口图；一个失败重试案例。 | 不额外安排论文阅读。 |
| 第 5 周（10h） | VAE 入门与 Wan2.1 视频生成 / 世界模型。 | **Day 1-2（4h）**：从零手推 VAE 基础：ELBO、reparameterization trick、KL 散度正则；理解 2D-VAE 到 3D Causal VAE 的 temporal compression。<br>**Day 3-4（4h）**：精读 Wan2.1 架构，弄清 3D DiT 的 spatial-temporal attention、3D RoPE 与 Flow Matching noise schedule。<br>**Day 5（2h）**：整理 VAE latent、condition 注入与 denoising scheduler 如何组成视频生成 pipeline，并与第 2 周的 Diffusion Policy sampler 对照。 | condition → DiT → flow sampling → latent / video 流程图；与 VLA action denoise loop 的共同点和差异。 | 1. *Image Generators are Generalist Vision Learners*<br>2. `wiki/training-muon_scalable.md`（计划末尾的训练系统扩展阅读） |

## 后续待读池

| 方向 | 阅读顺序 | 作用 |
| --- | --- | --- |
| 新资料：视觉理解 | DINO → VGGT → Last ViT → VAE → FasterViT | 第 3、4 周的输入表征与生成基础。 |
| 新资料：RL 与 Agent | `mot/mos 那些` → Perry Dong 的 RL → OpenClaw | 第 5 周。`mot/mos 那些`、Perry Dong 的 RL 需补论文名或链接。 |
| 已有 wiki 页面 | PERSIST、TEMPO、RL 基础、1000 layer RL、RoPE、Muon、Agent memory 等 | 不安排重新阅读；业务代码出现对应概念时按需查阅。 |

robot value model ：aha / robo meter

学下rank loss

wan


# paper reading
C:\Users\Administrator\Documents\llm-wiki\wiki\embodied-galaxea_g_0_5.md
C:\Users\Administrator\Documents\llm-wiki\wiki\training-muon_scalable.md
C:\Users\Administrator\Documents\llm-wiki\wiki\training-tempo.md
Image Generators are Generalist Vision Learners

9.20

NoRD
rl-opsa
rl-deepseekmath_v2	



#config 
Host my-local
    HostName 127.0.0.1
    Port 50001
    User Administrator

Host gitee.com
    HostName gitee.com
    User git
    ProxyJump my-local
    IdentityFile {path_to_key} ####填写个人的私钥地址。注意：记得生成密钥对，并将公钥上传gitee代码仓，流程与黄区codehub一致。
    IdentitiesOnly Yes