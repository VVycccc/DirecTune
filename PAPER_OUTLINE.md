# accelopt-triton 论文大纲

> 基于 2026-06 项目进展 + `METHODOLOGY.md` + `EXPERIMENT_REPORT.md`。✅=已有数据，⏳=待补实验。

## Target & 定位

- **会议**：MLSys / ICML / ASPLOS 系统方向（AccelOpt 系列定位 MLSys 2026）
- **一句话 thesis**：把人类专家算子优化的"隐性招式库"显式形式化为 5 个正交优化方向，用 NCU 硬件反馈驱动 LLM agent 在方向空间上做 beam search + 跨题经验积累，在 KernelBench 上系统性覆盖优化空间（含最高价值但最难自动化的算法等价变换），超越纯生成式 kernel agent 与 torch.compile。

## Title 候选

1. **accelopt-triton: Direction-Organized Beam Search for LLM-driven Triton Kernel Optimization**（主选）
2. Formalizing the Operator Optimization Playbook: Direction-Driven LLM Agents for GPU Kernels
3. From Profile to Patch: Replicating Human Expert Kernel Optimization with LLM Agents

## Abstract（草稿，~200 词）

GPU 算子优化依赖人类专家的 profile-driven 闭环，人力密集、难规模化。现有 LLM kernel agent 多为纯生成式，靠堆资源（强模型 + 多 worker + 多轮 refinement）提正确率，优化阶段弱、搜索盲目同质。本文提出 accelopt-triton：将人类专家招式库形式化为 5 个正交优化方向（① Tile&配置 ② 精度&TC ③ 访存&布局 ④ 融合 ⑤ 算法等价变换），以 NCU 硬件反馈驱动与人类专家同构的 7 步闭环，用方向组织的 beam search 替代盲目 top-k，增量编辑保证正确性不退化，episodic 外循环 + 按算子类型的经验记忆实现跨题泛化。关键洞察：⑤"算得更少"范式收益最高但最难自动化，方向定向采样可系统覆盖——14 题 GEMM+Sum→matvec 等价变换获 17.4×（搜索充分时 35.8×）。KernelBench Level 2 上 20 题中 12 题有效加速，对拍 AKG 纯生成 geomean 2.30× vs 1.51×、胜 8/10。诚实讨论低天花板题预判缺失、Conv 生成、reward hacking 防御等局限。

## 1. Introduction

- **1.1 动机**：算子性能是 DL 系统关键瓶颈；优化高度依赖专家经验，难规模化；LLM 能生成 kernel 但优化空间覆盖差
- **1.2 现状局限**：
  - 纯生成式 agent（AKG / KernelFalcon）靠堆资源，优化阶段弱（KernelFalcon 100% 正确率但 +2.02× 是与自己弱版本比，无方法论优势）
  - 盲目采样 beam 同质化（N 个 patch 都改 tile，无语义多样性）
  - workload dispatch（auto-gpu-kernel 34.93×）依赖参数分布，在固定 shape 的 KernelBench 上不适用
- **1.3 关键观察**：人类专家优化 = profile-driven 闭环 + 隐性招式库；招式可归纳为 5 正交方向；⑤ 算法等价变换最高价值（"算得更少" vs "算得更快"）但最难自动化
- **1.4 本文方法**：accelopt-triton —— 5 方向形式化 + NCU 7 步闭环 + 方向 beam + 增量编辑保正确性 + episodic 跨题经验
- **1.5 贡献清单**：
  1. 形式化 5 优化方向 + 方向驱动 beam（可判适用集 / 定向采样 / 同向去重，治盲目同质）
  2. NCU-driven 7 步优化闭环（与人类专家流程同构复现，Triton + 增量编辑）
  3. 增量编辑正确性保证（search/replace + 4 级 CodeMatcher + 共享验证关卡，治全量重写改坏对的代码）
  4. episodic 外循环 + `by_op_type` 跨题经验记忆（知识泛化，新题冷启动）
  5. KernelBench 系统评测 + ⑤ 等价变换案例研究（14 题）
- **1.6 实验预告**：L2 geomean 2.30× vs AKG 1.51×，胜 8/10 ✅

## 2. Background & Motivation

- **2.1 人类专家算子优化方法论**：性能理论（Roofline / 算术强度）+ 优化模式（招式库）+ 工程流程（7 步闭环）三层 ← `METHODOLOGY.md`
- **2.2 LLM for Kernel Generation 现状**：AKG / CudaForge / KernelAgent / KernelFalcon / auto-gpu-kernel 对比表（← `CLAUDE.md` 项目对比总表）—— 指出共性缺口：招式选择无语义、优化阶段弱
- **2.3 KernelBench 与 workload dispatch 不适用性**：每题固定 shape 无分布可切，只能"算得更快 / 更少" ← work-log 06-04
- **2.4 问题定义**：给定 PyTorch reference + 固定输入形状，生成正确且快的 Triton kernel，度量 fast_p（正确且 speedup > p 的题占比）

## 3. Method: accelopt-triton

- **3.1 系统总览**：baseline profile → 1× seed 生成（L1 v3 / L2+ AKG 前端）→ search → episodic 外循环。**图 1 = 架构图**
- **3.2 5 优化方向形式化**：**表 1 = 5 方向 × 含义 × 手段 × NCU 信号 × 收益量级**；方向分类器（LLM 语义判定适用集，非 op_type 正则，element-wise 跳 ②、memory-bound 跳 ②、compute-bound 跳 ③）
- **3.3 NCU-driven 7 步闭环**：**表 2 = 人类专家步骤 ↔ accelopt-triton 实现 ↔ 代码位置**；bottleneck summary 归纳（memory_bound / register_limited / tensor_core_underused / underutilized）。**图 2 = 闭环数据流**
- **3.4 方向驱动 beam search**：每方向 1 分支 + 1 free_explore 兜底，按分类器优先级（非 latency）截断，同向 patch 去重；对比盲目 top-k breadth 采样
- **3.5 增量编辑与正确性保证**：`unified_editor` 一次推理内分析瓶颈 + 产 search/replace patch；4 级 CodeMatcher（exact / trimmed / whitespace_norm / fuzzy）；共享验证关卡（anti_pytorch → compile → correctness → benchmark）；champion 兜底只接受 >1% 改进。**图 3 = 增量编辑流程**
- **3.6 episodic 外循环 + 跨题经验**：`lessons.json` + `by_op_type` 全局策略库 + plateau 检测；两层经验分离（episode 内短期 / 跨 episode 持久）

## 4. Implementation

- Triton backend，RTX 3090（cuda:0），NCU（passwordless sudo），vendored AKG 前端
- `gen_mode` 路由（L1 v3 / L2+ akg + shim 适配 .pt frozen 权重）
- 容差策略（L1 1e-3 / L2 1e-2 + 大归约维自适应容差）
- 反 PyTorch 检测（22 正则）
- **表 = 模块职责**（main / generator / agents / search / triton_backend / optimize_loop / episode_store）

## 5. Experiments

- **5.0 设置**：KernelBench L1/L2/L3，3090 cuda:0，DS4Pro + GLM-5.2，`--rounds 3 --breadth 2`；基线 = PyTorch eager / torch.compile(default + max-autotune) / AKG 纯生成 / Triton autotune。⏳ **3090 baseline 自跑**（results/ 仅 H100）
- **5.1 主结果**：L2 20 题 ✅ —— 12/20 有效加速（>1.1×），分布 1.07×~17.42×。**表 3 = 逐题加速（两模型最好成绩）**。⏳ 全量 L1/L2/L3 + fast_1/fast_2 汇总
- **5.2 vs AKG 纯生成** ✅：geomean 2.30× vs 1.51×，胜 8/10 —— 证明 search 阶段相对纯生成的增量价值。**表 4 = 对拍**
- **5.3 消融** ⏳：
  - 5.3.1 方向 beam vs 盲目 breadth（前沿方向覆盖率、同质化指标）
  - 5.3.2 NCU on/off（bottleneck summary 对优化方向选择的价值）
  - 5.3.3 增量编辑 vs 全量重写（正确率、改坏率、token 成本）
  - 5.3.4 经验记忆 on/off（跨题泛化、新题冷启动加速）
- **5.4 案例研究** ✅：
  - **14 题 ⑤** GEMM+Sum→matvec（17.42× / 搜索充分时 35.8×，计算量减 ~8000×，"算得更少"范式）← 配 NCU 前后 roofline 对比。**图 5**
  - **01 题 ②** allow_tf32（2.28× vs cuBLAS，低垂果实）
  - **55 题 ①③** 救活慢 kernel（0.86→1.66×）
- **5.5 方向覆盖率分析** ✅⏳：5 方向在 KernelBench 的适用分布，哪些题命中 ⑤（高价值但稀有）
- **5.6 失败分析** ✅：8/20 失败分类 —— 生成质量（LeakyReLU / AvgPool 归约）、convert bug（Swish `x*sigmoid` 丢失乘法）、慢 kernel、Conv 生成失败

## 6. Discussion & Limitations

- **6.1** "算得更少"（⑤）vs "算得更快"（①②③④）范式区分 —— 本文差异化的核心
- **6.2** 低天花板题预判缺失：算术强度预判未实现，L1 激活/pooling 类接近带宽极限的题空耗算力 ← METHODOLOGY gap 1
- **6.3** reward hacking 防御弱：excessive speedup 仅 flag 不拒绝，cuda_event 不防对抗性 stream ← METHODOLOGY gap 2
- **6.4** ⑤ 稳定性靠 LLM 隐式知识，缺结构化"算子→等价算法"知识库 ← METHODOLOGY gap 3
- **6.5** Conv 生成失败：LLM 写不出正确 Triton conv（索引计算复杂），需 im2col+GEMM 模板回退（方案已设计，← `CLAUDE.md` 待解决节）
- **6.6** 工程限制：单 3090、大张量 OOM（23_softmax 6.4GB）、GLM-5.2 慢导致超时

## 7. Related Work

- **LLM kernel 生成**：AKG、CudaForge、KernelAgent、KernelFalcon、auto-gpu-kernel、KernelBench 本身
- **传统编译优化**：TVM/TensorIR、AKG-TVM/MLIR、polyhedral（isl）
- **Autotuning**：ATLAS、FFTW、Triton `@autotune`
- **算子优化理论**：Roofline model、FlashAttention（online algorithm）
- **LLM + 系统**：torch.compile、FlexAttention

## 8. Conclusion

总结 5 项贡献；未来工作：理论层算术强度预判、⑤ 结构化知识库、多 GPU、Conv im2col+GEMM 模板、reward hacking 防御。

---

## 图表清单

| 编号 | 内容 | 状态 |
|---|---|---|
| 图 1 | 系统架构（baseline → seed → search → episodic） | ⏳ 绘制 |
| 图 2 | NCU 7 步闭环数据流 | ⏳ 绘制 |
| 图 3 | 增量编辑流程 + 4 级 CodeMatcher | ⏳ 绘制 |
| 图 4 | 方向 beam vs 盲目 breadth 前沿对比（消融） | ⏳ 实验+绘制 |
| 图 5 | 14 题 ⑤ 前后 NCU roofline | ⏳ 采集 |
| 表 1 | 5 优化方向定义 | ✅（METHODOLOGY） |
| 表 2 | 人类专家 7 步 ↔ 实现 | ✅（METHODOLOGY） |
| 表 3 | 主结果逐题（L2 20 题） | ✅（EXPERIMENT_REPORT） |
| 表 4 | vs AKG 对拍 | ✅（work-log） |
| 表 5 | 消融（4 组） | ⏳ |
| 表 6 | 与现有系统对比 | ✅（CLAUDE.md 总表） |

## 数据现状汇总

- **✅ 已有**：L2 20 题两模型逐题（EXPERIMENT_REPORT）、vs AKG 10 题对拍（work-log）、01/14/55 案例、5 方向定义、7 步闭环映射、系统对比总表
- **⏳ 待补**：3090 baseline（eager + compile max-autotune）、全量 L1/L2/L3 评测、4 组消融、方向覆盖率统计、14 题 NCU 前后对比图

## 写作优先级建议

1. 先把 5.1 主结果 + 5.2 vs AKG + 5.4 案例（14/01/55）写成完整 section（数据已齐，是论文最硬的部分）
2. 补 5.0 的 3090 baseline（机器现成，1-2 天）
3. 跑 5.3 消融（方向 beam / NCU / 增量编辑 / 经验记忆）—— 这是审稿人会问的"各组件价值"
4. 全量 KernelBench 扩展（当前 20 题 → 250 题）—— 工作量大但 fast_p 才是 benchmark 标准指标
