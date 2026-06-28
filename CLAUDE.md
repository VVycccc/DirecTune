# accelopt-triton

统一单路径 GPU 内核生成与优化：baseline → 1× seed 生成 → AccelOpt search（Fuser 已退役）

## 版本演进

| 版本 | git tag | 内容 |
|------|---------|------|
| v4 | `v4` (78a520a) | Search 三角色 beam search（planner→executor→summarizer）+ executor 全量静态 skill（72KB）+ 全量重写重试。Generator 为 AKG v5 全量前端。 |
| v5 | `v5` (7a14472) | Search 统一编辑 agent：融合 planner+executor 为单 agent、动态 skill 检索（72KB→~20KB）、FixCodeGen 增量编辑（默认 search/replace，失败回退全量重写）、移除每轮 summarizer（记忆层靠 episode 边界蒸馏）。`search_mode` 开关保留 classic。 |

> 注：此处 v4/v5 指 **Search 架构版本**；Generator 内部版本号（v3/v5 AKG 前端）独立。

## Quick start

```bash
conda activate forge
cd /home/wangyichen/accelopt-triton

# 一次性优化（原有路径）
python main.py --config config.yaml \
    --problem problems/kb_level1/01_square_matrix_multiplication.json \
    --initial problems/kb_level1/01_square_matrix_multiplication_initial.py \
    --iters 3 --breadth 2 --num-samples 1

# Episodic 外循环优化（新增 opt-in）
python main.py --config config.yaml \
    --problem problems/kb_level1/01_square_matrix_multiplication.json \
    --initial problems/kb_level1/01_square_matrix_multiplication_initial.py \
    --episodes 5 --episode-iters 4

# 或直接用 orchestrator
python optimize_loop.py --config config.yaml --episodes 5 --episode-iters 4
```

API 配置在 `config.yaml` 里，当前使用 DS4Pro (`api.deepseek.com/v1`, model `deepseek-v4-pro`)。

## 规范化输出（实验记录要求）

所有实验运行必须产出结构化日志。默认包含 1+3，明确要求「完整 trace」时才包含 2。

### 1. 流程走到哪一步（默认必须）

输出文件：`output/{exp_name}/{problem_name}/pipeline_status.json`，记录每个阶段的状态、耗时、关键指标。格式同上节。

### 2. 大模型每次返回的结果（仅在明确要求时启用）

按 agent 类型分目录存档每次 LLM 调用的 system/user/response/耗时，目录结构同上一版。

### 3. 错误原因（默认必须）

每个失败点记录结构化错误信息：

```json
{
  "stage": "executor",
  "agent": "executor",
  "plan_id": "plan_0_0",
  "retry": 2,
  "error_type": "validation",
  "error_message": "name 'x' is not defined",
  "root_cause": "LLM dropped helper function get_init_inputs() during rewrite",
  "baseline_has_function": true,
  "generated_has_function": false
}
```

错误分类：`compile_error` | `validation_error` | `llm_error` | `pipeline_error` | `oom_error`

### 实现方式

在 `main.py` 和 `agents.py` 的关键节点插入 `_save_trace()` 调用，统一写入上述结构。实验启动时通过 `config.yaml` 中的 `exp_name` 字段指定实验名称。

## NCU Profiling

已配置 passwordless sudo，无需密码即可采集 GPU 性能计数器：

```bash
# 验证: 无密码提示
sudo -n ncu --version

# 采集 Triton 内核指标（注意: 必须用绝对路径）
sudo -n ncu --csv --target-processes all \
    --log-file=output/ncu_metrics.csv \
    --metrics="sm__cycles_active.avg,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct" \
    /home/wangyichen/miniconda3/envs/forge/bin/python3 script.py
```

关键限制: `sudo ncu` 会修改 PATH，必须使用 Python 解释器的绝对路径（`/home/wangyichen/miniconda3/envs/forge/bin/python3`），不能依赖 `python3` 或 `conda run`。

tileforge 的 `run_ncu.py` 提供了完整的 NCU 采集/解析/prompt 生成工具函数，可直接复用。

### 当前 accelopt-triton 中的 NCU 闭环

- `executor()` 会对成功候选采集 `hw_metrics`，并把结果写回 candidate/result。
- `main.py` 会在 baseline profiling 成功后，额外尝试做一次 baseline NCU 采集。
- `search.select_candidates()` 会保留 `hw_metrics`，使下一轮 planner 能继续看到同一个候选的硬件反馈。
- `agents.py` 会先把原始指标归纳成 **bottleneck summary**（如 `memory_bound` / `register_limited` / `tensor_core_underused` / `underutilized`），再连同原始指标一起喂给 planner 和 summarizer。
- `summarizer` 现在比较 slow/fast kernel 时，也会同时比较 slow/fast profile，从而提炼“瓶颈 → 改动 → 指标变化 → 性能结果”的经验。

### Baseline profiling 兼容性说明

baseline 源码不一定总是直接包含可被正则提取的 `@triton.jit def ...` kernel。当前 `hardware_profiler.py` 已增强为：

- 如果能提取到 kernel 名，就继续按 kernel-name filter 精准采集；
- 如果提取不到，就退化为 **profile 所有实际启动的 kernel**，再优先选 `sm__cycles_active.avg` 最大的热点行做汇总；
- 因此 baseline 即使不是最标准的内联 Triton 写法，也更有机会拿到可用的 NCU 指标，而不是直接跳过。

## 架构：统一单路径入口（baseline → 1× seed 生成 → search）+ 可选 Episodic 外循环

```
main.py（统一入口，单路径；Fuser 已退役）
 ├─ baseline profile def run（PyTorch reference）→ baseline_latency + hw_metrics
 ├─ 1× seed 生成（gen_mode 按路径：level1→v3 / level2+→akg+shim）
 │   ├─ generator.py: generate_kernel() 按 gen_mode 分发
 │   │   ├─ v3 → _generate_kernel_v2(enhanced=True)（accelopt 自己，Designer→Coder→Conductor→FixCodeGen）
 │   │   └─ akg → _generate_kernel_akg（vendored AKG LangGraph + shim 适配 .pt frozen 权重）
 │   │       └─ akg_frontend/  # Vendored AKG akg_agents 包 (350 py, 6.9M)
 │   └─ seed 失败 → 保留 reference，unified_editor full_rewrite 兜底（同 68/53 旧路径）
 ├─ search.py: run_search_episode(initial_candidate=seed) 按 config.search_mode 分支:
 │   ├─ unified (v5 默认): agents.unified_editor() 单 agent 编辑 + 验证环
 │   └─ classic: planner→executor→summarizer 三角色 beam search
 └─ optimize_loop.py  # [opt-in] Episodic 外循环
      ├─ 重复短 episode 调用 run_search_episode()
      ├─ episode_store.py   # 持久化 lessons + champion + plateau 检测
      └─ 跨 episode 经验蒸馏 → steering next episode
```

> 2026-06-27 统一：以前按 `"nn.Module" in initial_code` 分 Fuser/direct 两路，Model 式 level1（91/100，有 nn.Module 但无 .pt 权重）误走 Fuser → Dispatch v3 + Compose 丢 @triton.jit + in-episode 二次 v3 生成（2×）→ GLM-5.2 慢下超时。现统一成单路径（baseline → 1× seed → search），Fuser/Dispatch/Compose 从 main.py 移除。`fuser.py` / `prompts/compose.txt` / `prompts/extract_subgraphs.txt` / `_build_dispatch_plan` / `optimize_loop.py:main_episodic` 已于 2026-06-28 删除（Fuser 完全退役）。level2 不依赖 Fuser——`_generate_kernel_akg` 直接从完整 reference 生成 + shim .pt 权重（06-26 在 30/37/99 验证）。

**Generator（v5 — AKG 全量移植）**:
- `gen_mode: "akg"`（默认）：vendor AKG 的完整 LangGraph 生成前端
- 自包含：`akg_frontend/` 含完整 `akg_agents` 包，无需外部 AKG 仓库
- 工作流：Coder → CodeChecker → Verifier → Conductor → FixCodeGen/Coder/finish
- Skill 系统：AKG 的分层 skill 选择（fundamental → guide → example → case）
- API 桥接：`config.yaml` 的 `model_frontend` → 自动映射到 AKG 环境变量
- 兜底：v1/v2/v3/v4 路径保留，通过 `gen_mode` 切换

**Episodic 外循环**（借鉴 auto-gpu-kernel 的设计）:
- 把每次 Search 视为一个短 episode，重复多次
- Episode 之间通过 `lessons.json` / `LESSONS.md` 持久化可泛化优化经验
- `champion.json` 管理跨 episode 的最佳内核（只接受 >1% 改进）
- `detect_plateau()` 检测停滞并自动调整下一 episode 策略（breadth、iters 等）
- `prompts/planner_system.txt` 和 `summarizer_system.txt` 的 `{past_experiences_section}` / `{past_lessons_context}` 占位符注入跨 episode 知识

**Search 阶段（v5 统一编辑 agent，`search_mode: unified`）**:
- `unified_editor()` 合并 planner+executor 为单 agent：一次推理内分析瓶颈 + 产 search/replace patch，消除自然语言交接损耗
- 多次采样（`breadth`）产生前沿多样性，LLM 调用并行、验证串行（GPU 安全）
- 默认 FixCodeGen 增量编辑（`parse_modifications` + `DiffApplier`），patch 失败或连续验证失败回退全量重写（规则化简，无 Conductor LLM，`unified_fail_threshold` 控制回退次数）
- 动态 skill 检索：`_load_skill_context_dynamic()` 按 op_type 选 skill（72KB→~20KB），替代全量静态；`_derive_op_type` 重读 problem JSON 拿真 op_type
- 移除每轮 summarizer：`_build_experiences_from_results()` 从 change_description 产 experience，记忆层靠 episode 边界蒸馏（optimize_loop 零改动）
- `search_mode: classic` 保留 v4 三角色路径供消融

#### 方向 0：按优化方向组织 beam 前沿（opt-in，`direction_organized_frontier`）

治 v5 breadth 同质 + 给 beam width 语义依据。默认关，开启后仅 unified 模式生效（classic no-op）。三件事，全 gated on `direction_organized_frontier`：

1. **方向分类器**（`agents.py:determine_applicable_directions`，每 episode 1 次 LLM）：按**算子语义**判定 ① Tile/② precision-TC/③ mem-layout/④ fusion/⑤ algo-equiv 哪些适用 + 每方向一句采样指令，按预期收益排序。NCU 瓶颈仅调优先级不作适用性闸门 → noop profiler 下也能判。fallback=全 5 方向（② 含 matmul guard）。prompt=`prompts/direction_classifier_system.txt`。
2. **定向采样**（`unified_editor` 加 `applicable_directions` param）：方向模式每 candidate 采「每适用方向 1 patch + 1 free_explore 兜底」，`branch_id` 带方向标签（`dir_5_algo_equiv`），`asyncio.gather` 并行采（非同质 `_gather_llm`）；legacy 模式原样 `_gather_llm(n=breadth)`。
3. **按方向选前沿**（`search.py:select_candidates_by_direction`，不改共享 `select_candidates`）：每方向留最快 patch，按**分类器优先级**（非 latency）截断到 `direction_max_width`，free_explore 豁免。返回 shape 与 `select_candidates` 一致 → main.py 下游零改动。

**main.py 集成**：`run_search_episode` iter 循环前算一次方向（仅 unified+开关开），传入 `unified_editor`，选择分支 `if applicable_directions:` 切 `select_candidates_by_direction`。`applicable_directions` 仅非 None（即 enabled）时走方向选择，否则原 `select_candidates` —— classic/默认零回归。

**关键决策**：不按 latency 截断方向（早期 latency 是差的假设价值代理，会误杀需多轮解锁的 ⑤）；每 episode 算一次（算子语义稳定，per-iter 瓶颈已由 `_format_hw_profile` 独立喂 unified_editor）。

**验证**（2026-06-26）：14_Gemm_Divide_Sum_Scaling e2e，分类器判 ⑤ algo_equiv 适用且排第一，iter 1 系统性搜到 GEMM+Sum→matvec（champion=`fused_matvec_kernel`，0.1259ms，35.80× vs generator 初始 4.5ms，纯 Triton），比对拍时 breadth 撞上的 33.71× 还快。详见 work-log 2026-06-26。

**已知限制**（MVP）：经验记忆/plateau 检测方向盲（方向模式 `breadth` override 空转）；mid-iteration 超时靠 `search_time_budget` 兜底；方向截断不轮转靠 free_explore 兜底。

#### 增量编辑执行流程（`agents.py:854 unified_editor` → `:771 _unified_edit_one`）

输入 `candidates` 均为已验证正确的 baseline 内核。准备两套 prompt：增量用 `system`（triton_api_ref + skill_context + lessons + 硬件指标解读，`_build_unified_system:682`），回退用 `full_rewrite_system`（skill + executor_system.txt，`:886`）。

```
for each candidate (baseline 内核):
├─ 阶段1 并行采样: _gather_llm async.gather 发 breadth 个 LLM 调用 (temp=0.7)    :910
│              每个产 JSON {modifications:[{old_string,new_string,replace_all,anchor}]}
└─ 阶段2 串行验证: _unified_edit_one (CUDA 不并发安全)                            :916
     ├─ 解析 parse_modifications(resp)                                            :791
     ├─ 应用 DiffApplier.apply_modifications (4级匹配→替换)                       :793
     │    diff.success(applied_count>0)? ──否──→ 全量重写回退
     ├─ 验证 _verify_code (anti_pytorch + compile + correctness + benchmark)    :798
     │    compiled & correct? ──否──→ 全量重写回退
     ├─ 通过 → 返回 edit_mode="incremental" (+NCU hw_metrics)                   :801
     │
     └─ 全量重写回退 (最多 unified_fail_threshold 次):                           :813
          切 executor_system prompt (产完整代码, 非patch) + temp=0.3
          user 拼入失败代码 + 错误 (truncate_error_log)
          _verify_code 共享关卡 → 通过返回 edit_mode="full_rewrite"
          全失败 → 返回 error (baseline 字节不动)
│
select_candidates: 过滤 error/latency=None → 按(baseline,branch)分组选最快 → top-k   search.py:13
```

#### CodeMatcher 4 级匹配（`fix_code_gen.py:67`）

LLM 凭记忆写的 old_string 常与 baseline 有空白/缩进差异，4 级 fallback 提高匹配率（避免频繁回退全量重写）：
- L1 exact（`str.find`）/ L2 trimmed（逐行 strip 滑窗）/ L3 whitespace_normalized（连续空白压单空格）/ L4 fuzzy（SequenceMatcher ≥0.8 **且** best−second ≥0.1 confidence gap 防歧义）
- 辅助：`anchor`（多处相似只改一处时先定位锚点）、`replace_all`、`_detect_conflicts`（old_string 互相包含时警告）
- `match_levels` 记录用了哪级匹配，进结果供调试 + experience（实例：`ue_0_1 ✓ incremental (match={'exact': 2})`）

#### 动态 skill 检索（`agents.py:366 _load_skill_context_dynamic`）

复用 AKG `OperatorSkillCatalog.filter_by_context`（`akg_frontend/.../operator_skill_catalog.py`），7 个 filter AND 过滤：backend / dsl / framework / hardware / operator_type / category_include / category_exclude。**全 fail-open**：context 或 skill 无该字段即放行，只有两边都有值且不匹配才拒绝。
- `_derive_op_type`（`agents.py:340`）重读 problem JSON 拿 op_type（绕过 Problem 丢弃 op_type 的 bug）+ 词表映射（gemm→matmul / reduction→reduce，对齐 AKG 的 operator_patterns）
- 实例：op_type=matmul 时，operator_patterns 标了 attention/elementwise/reduce 的 3 个 skill 被过滤，13→10（basics 标 "all" 放行，未标 operator_patterns 的 7 个 fail-open 放行）
- ⚠️ 隐患：`render_as_markdown` 的 by_cat 只认 {fundamental,reference,guide,example,case}，而 13 个 skill 的 category 是 fundamental/implementation/example/method/fix——implementation/method/fix 类的 content 可能被 render 丢弃。实际注入 prompt 的 content 或少于 coarse_filter 数量，建议跑一次打印 render 输出长度确认（可能解释"search 改进有限"）。

**AKG 归属**（Search 阶段对 AKG 的依赖比 Generator 轻得多）:

| 组件 | 归属 | 耦合方式 |
|------|------|---------|
| skill 内容（13 个 SKILL.md）+ 检索机制（Catalog + 7 filter + render） | AKG | **直接 import** akg_frontend/，运行时依赖 |
| 增量编辑工具（`fix_code_gen.py` CodeMatcher/DiffApplier） | AKG diff_utils.py **移植** | 已脱离 AKG 包，版权 accelopt |
| unified_editor prompt + NCU 反馈 + lessons + op_type 适配 | accelopt 自己 | — |

对比：Generator 阶段 Coder/Conductor/Verifier/FixCodeGen/Skill 全是 vendored AKG 直接 import；Search 只复用 skill + 增量编辑两样，prompt 和反馈环自己写（因要对接 NCU + episode 经验 + RTX 3090，AKG 没有）。去 AKG 依赖时 `fix_code_gen` 不用动，skill 检索需自重写 catalog。

#### 正确率保证机制

增量编辑不"保证改对"，保证"不退化"：
- baseline 已验证正确，增量只替换 old_string，**未改部分天然正确**（接口/helper/imports/索引原封保留）
- 每次改动过 `_verify_code` **共享关卡**（增量与全量重写同一套：anti_pytorch → compile → correctness → benchmark），不过即丢弃
- **champion 兜底**（`episode_store`）：只接受 >1% 改进且 correct，某轮全失败保留旧 champion
- 缩小改动表面积 = 降低弱模型改坏对的代码的概率（治 v4 "全量重写改坏原本对的代码"）
- 局限：保证"不比 baseline 差"，不保证"一定改进"；old_string 4 级匹配全失败 → 回退全量重写

## 模块职责

| 文件 | 职责 | 行数 |
|------|------|------|
| `main.py` | 入口，自动路由 Level 1/2/3，包含可复用 `run_search_episode()` | ~570 |
| `fuser.py` | **[已删除]** 子图分解（1次 LLM 调用）；2026-06-27 统一入口后不再调用，2026-06-28 删除 | — |
| `generator.py` | generate_kernel 统一入口 + v3/akg 分发 + AKG LangGraphTask 全量前端 + shim | ~1350 |
| `agents.py` | classic: Planner/Executor/Summarizer；**v5: unified_editor + 动态 skill 检索 + FixCodeGen 增量编辑** | ~750 |
| `search.py` | 纯 Beam Search + 候选选择 + 经验管理 | ~150 |
| `triton_backend.py` | 编译/计时/正确性/反PyTorch检测 | ~370 |
| **`optimize_loop.py`** | **Episodic 外循环 orchestrator** | ~590 |
| **`episode_store.py`** | **持久化 lessons/champion + plateau 检测 + lesson 蒸馏** | ~510 |
| `akg_frontend/` | **Vendored AKG akg_agents 包** (350 py, 6.9M) | — |

**prompts 可变部分**：每个 prompt 独立一个 .txt，`{var}` 占位符。改 prompt 不需要改代码。

## 配置 (config.yaml)

```yaml
model: {url, model, api_key}    # LLM 配置
iters, breadth, num_samples     # AccelOpt 超参
gen_workers, gen_refinement_rounds  # Generator 超参
problem, initial_solution       # 路径

# Episodic 外循环配置（新增，通过 --episodes 启用）
episodic:
  episodes: 5                   # Episode 数量
  episode_iters: 4              # 每 episode 迭代数
  plateau_window: 3             # 停滞检测窗口
  plateau_marginal_speedup: 1.01
  plateau_high_failure_rate: 0.7
  max_lessons: 50               # 最大持久化经验数

# 方向 0：按优化方向组织 beam 前沿（opt-in，仅 unified 模式生效）
direction_organized_frontier: false   # true 启用 LLM 方向分类 + 定向采样
direction_max_width: 3                # 前沿 carry-forward 上限（按分类器优先级截断）
direction_free_explore: true          # 1 个无约束兜底分支，豁免截断
direction_classifier_temp: 0.3        # 方向分类器 LLM 采样温度
```

批量实验：复制 config.yaml 改参数，循环 `python main.py --config configs/xxx.yaml`。

## 关键设计决策

### Generator v5（默认）：全量 AKG 前端移植

v5 将 AKG 的完整 LangGraph 生成前端 vendor 到 accelopt-triton（`akg_frontend/akg_agents/`），移除对外部 AKG 仓库的依赖。

| 组件 | 来源 | 功能 |
|------|------|------|
| **LangGraphTask** | `akg_frontend/akg_agents/op/langgraph_op/task.py` | LangGraph 编排容器：构建图、准备状态、执行 ainvoke |
| **Coder** | `akg_frontend/akg_agents/core/agent/coder.py` | RAG + local examples → Triton 代码生成 |
| **CodeChecker** | `akg_frontend/akg_agents/op/utils/code_checker.py` | AST/compile/import 静态检查 |
| **KernelVerifier** | `akg_frontend/akg_agents/op/verifier/kernel_verifier.py` | 模板生成验证脚本 → subprocess 隔离运行 |
| **KernelConductor** | `akg_frontend/akg_agents/op/agents/kernel_conductor.py` | Skill 系统诊断 → 路由决策（Coder/FixCodeGen/finish） |
| **FixCodeGen** | AKG 原生（nodes.py 内建） | Search/Replace 增量修复 |
| **Skill 系统** | `akg_frontend/akg_agents/op/skill/` + `core_v2/skill/` | 分层 skill 选择（fundamental→guide→example→case→fix） |
| **Worker 系统** | `akg_frontend/akg_agents/core/worker/` | LocalWorker + DevicePool GPU 管理 |

**工作流（coder_only_workflow）**：
```
Coder → codegen_router → Conductor / CodeChecker
CodeChecker → verifier / FixCodeGen / Coder
FixCodeGen → Verifier
Verifier → END / Conductor
Conductor → Coder / FixCodeGen / END
```

**API 桥接**：`generator.py:_generate_kernel_akg()` 在调用 LangGraphTask 前将 `config.yaml` 的 `model_frontend` 映射到 `AIKG_*` + `AKG_AGENTS_*` 环境变量。

**与旧 pipeline 的关键差异**：
- **自包含**：不依赖外部 AKG 仓库的 sys.path hack
- **完整 skill 系统**：13 个 triton-cuda SKILL.md + 分层选择器
- **AKG 原生 Verifier**：使用 AKG 的模板渲染验证脚本，而非 accelopt 的 `run_isolated_validation`
- **架构**：agent 代码全量 vendor，LLM 调用走 AKG 的 `create_llm_client()` 而非 accelopt 的 `_chat()`

### Generator 正确性
- **反 PyTorch 检测** (`triton_backend.py:anti_pytorch_check`): 22 个正则扫描生成的代码，发现 `torch.relu/matmul/nn.Module` 等即拒绝
- **精炼循环**: v1/v2 完整重写，v3 含 FixCodeGen 增量修复路径
- **Level 2+ 权重可见性**: 转换时提取 Model state_dict，expanded reference 中以具名变量暴露权重形状

### Level 2+ 的 Expanded Reference
`scripts/convert_kb_level2.py` 生成的 reference 包含：
1. 所有权重以 `_weights['key']` 加载，注释标注形状
2. 原始 forward body 展开为显式 `_torch.nn.functional.linear/relu/...` 调用
3. 常量（scaler factor, clamp_min 等）以内联字面量显示

### 容差策略
- Level 1: `rel_tol=1e-3`
- Level 2+: `rel_tol=1e-2`（TF32 TensorCore 精度损失 + 大 K 累积误差）
- `check_correctness` 使用 l2norm 相对 + 绝对组合检查

### GPU 内存
- asyncio Lock 串行化 CUDA 操作（`generator.py:_gpu_lock`）
- 每轮/每次 correctness check 后 `torch.cuda.empty_cache()`
- gen_workers > 1 在大张量问题上可能 OOM

## KernelBench 数据集

### Level 1 (100 题)
`problems/kb_level1/` — 纯数学算子（matmul, relu, softmax 等）
- 无 nn.Module，无权重
- Generator 直接生成 Triton
- 通过率 ~80%，加速 1.1x~1.7x

### Level 2 (100 题)
`problems/kb_level2/` — 融合算子（含 nn.Module 权重）
- Fuser 分解 → Dispatch 每个子图 → Compose 拼接
- Matmul/Gemm 类工作良好（1.3x~90x）
- Conv2d 类 LLM 写不出 Triton

### Level 3 (50 题)
`problems/kb_level3/` — 完整模型（MLP, ResNet, ViT 等）
- 多层 Linear/Conv 权重可达 2.6GB
- Fuser + Dispatch 可拆解，但大规模 Triton 生成受限

### Episodic 外循环设计
- **Opt-in**: `--episodes` 未设置时走原有一次性路径，行为完全不变
- **两层经验分离**: `search.py` 的 `experiences` 是 episode 内短期记忆，`episode_store.py` 的 `lessons.json` 是跨 episode 持久化经验
- **Champion 管理**: 只接受 >1% 改进且 correct 的内核；失败 episode 保留旧 champion；历史完整记录
- **Plateau 检测**: 3 个信号（边际改进、高失败率、champion 停滞），规则驱动无需额外 LLM 调用
- **Prompt 注入**: `{past_experiences_section}`（持久化经验）和 episode 内 `experiences`（短期记忆）在 planner system prompt 中明确分开
- **产物结构**:
  ```
  output/
  ├── episodes/ep_001/{checkpoint_iter*.json, episode_summary.json}
  ├── lessons.json        ← 机器可读
  ├── LESSONS.md          ← 人类可读
  ├── champion.json       ← 跨 episode 最佳内核
  └── episodic_report.json
  ```

## 已知限制

1. **大权重 (2GB+)**: 受 24GB GPU 限制
2. **Fuser dispatch 失败**: 子图 Generator 全部失败时，AccelOpt 回退到直接优化原始 reference
3. **Gen workers > 1**: 串行化 GPU 访问，实际并发度受限于 asyncio Lock
4. **Conv 生成**: LLM 写不出正确的 Triton conv（索引计算复杂），详见「Conv 生成」节。Level 2 conv 融合题受限于权重传递链路，已验证可走通但生成质量取决于模型能力。

---

## 2026-06-11 修复记录：Conv 流水线 Bug + 前后端 API 分离

### API 分离

`config.yaml` 新增 `model_frontend` / `model_backend`，允许 Fuser/Generator/Compose 和 Beam Search 使用不同 API：

```yaml
model_frontend:  # Fuser + Generator + Compose → AutoDL gpt-5.4
model_backend:   # Planner + Executor + Summarizer → DS4Pro
```

不配置时 fallback 到 `model`，向后兼容。

改动文件：`config.yaml`, `fuser.py:137`, `generator.py:465`, `main.py:357`, `optimize_loop.py:505`, `agents.py:217/295/495`

### Conv 流水线 7 项修复

| # | 问题 | 类型 | 文件 | 修复 |
|---|------|------|------|------|
| 1 | `torch.randn(*shape)` 未归一化，符号化 shape 崩溃 | 项目逻辑 | `triton_backend.py:profile()`, `generator.py:_worker_v2/_worker`, `hardware_profiler.py:_build_ncu_bench_wrapper` | 4 处加 `_normalize_shape` 校验 |
| 2 | Fuser prompt 要求符号化 shape `["N","C","H","W"]` | 项目逻辑 | `prompts/extract_subgraphs.txt` | 改为要求具体整数值 |
| 3 | Fuser 返回空数组时崩溃 | 项目逻辑 | `main.py` | 加 fallback：跳过 dispatch/compose，直接 baseline profiling |
| 4 | Fuser dispatch 用全模型 Problem，子图 shape 不匹配 | 项目逻辑 | `main.py` dispatch 段 | 为每个子图构造独立 `Problem(sub_inputs, sub_output, ref_code)` |
| 5 | 验证环境无权重 → `'NoneType' object is not subscriptable` | 项目逻辑 | `triton_backend.py:run_isolated_validation`, `_validation_script`, `generator.py`, `main.py` | 加载 .pt → 按 shape 映射 key → 传入子进程 → 传给 ref_fn 和 kernel_fn |
| 6 | reference_code 缺少 `import torch.nn.functional as F` | 项目逻辑 | `triton_backend.py:run_isolated_validation` | 写入 reference 前自动注入标准 imports |
| 7 | `latency_ms=None` 时 format 崩溃 | 项目逻辑 | `main.py` | `{None:.4f}` → 判断后打 `N/A` |

### 验证结果 (61_ConvTranspose3d_ReLU_GroupNorm)

改前：`randn() crash` → 未进入 Generator
改后：Fuser 提取 2 子图（具体 shape）→ 权重加载+映射成功 → Generator Designer→Coder→Conductor 正常精炼 → 验证通过 → 进入 Search 阶段

剩余问题属于 **LLM 生成质量**（写不出正确的 conv_transpose3d Triton、GroupNorm 数值偏差），非流水线 bug。

---

## 待解决：Conv 生成

### 现状
Level 1 含 37 道 conv 题（50-87）、Level 2 含 10 道 conv 融合题。**全部无法通过 Generator**——LLM 从零写不出正确的 Triton 卷积。

### 根因
卷积需要正确的 stride/padding/dilation 索引计算：
```python
h_in = oh * stride_h + kh * dilation_h - pad_h
w_in = ow * stride_w + kw * dilation_w - pad_w
```
LLM 总是把索引关系搞错，生成的代码要么越界崩溃，要么数值错误——索引计算和乘加逻辑耦合在同一个内核里，复杂度叠加。

### 为什么 KernelAgent 能跑？
KernelAgent 并非有特殊 conv 处理——同样是 LLM 纯生成。差异在于：

| 维度 | KernelAgent | accelopt-triton |
|------|-------------|-----------------|
| 模型 | **GPT-5 / Claude Sonnet 4** | deepseek-v4-pro |
| 并行 worker | **4 个**竞速 | 1 个 |
| 精炼轮数 | **10 轮** | 4 轮 |
| 反 PyTorch 检测 | 同样禁止 torch.conv* | 同样禁止 |
| Conv 模板/分解 | **无** | **无** |

更强的模型 + 更多重试 = 概率上覆盖更多题目，但并非从根本上解决 conv 问题。

### 方案：im2col + GEMM 模板回退

卷积可以等价转换为矩阵乘法：

```
原始: input[N,C,H,W] ⊗ weight[F,C,KH,KW] → output[N,F,OH,OW]

等价:
  im2col: input[N,C,H,W] → matrix[N*OH*OW, C*KH*KW]  (仅索引重排)
  GEMM:   matrix[N*OH*OW, C*KH*KW] × weight[C*KH*KW, F] → output[N*OH*OW, F]
  reshape: output[N*OH*OW, F] → output[N,F,OH,OW]
```

**LLM 写不对索引，但我们可以提供正确的索引计算。** im2col 那步不需要计算，只需正确的索引公式。GEMM 那步用 `tl.dot` 走 TensorCore 加速。分两步拆开，每步都简单正确。

可复用资产：`/home/wangyichen/tilelang/examples/convolution/example_convolution.py` 有完整、已验证的 im2col+GEMM 实现，需翻译为 `@triton.jit`。

**实施路径：**
1. 新建 `conv_templates.py`：翻译 tilelang im2col+GEMM → `@triton.jit`，覆盖 Conv1d/2d/3d + stride/padding/dilation/groups
2. 修复 `scripts/convert_kb_level2.py`：`nn.Conv2d` 被错误展开为 `F.linear`（4D 张量不能传 linear），应保持 `F.conv2d`
3. 在 `generator.py` 添加回退：LLM 全失败 + op_type 是 conv → 自动使用模板
4. Level 2 expanded reference 修复后才能正确验证 conv 融合题

## 与原 AccelOpt 的关系

本项目和 `/home/wangyichen/AccelOpt` 相互独立：
- 去掉了 flashinfer-bench 依赖，直接使用 Triton
- 新增 Fuser + Generator 阶段
- 所有 prompt 从嵌套目录扁平化为独立 .txt
- 配置从分散 JSON 集中到单一 YAML

---

## Generator 接口规范（可替换）

`generate_kernel()` 是 Generator 和 Search 之间的唯一接口，替换时只需保持此签名。

### 函数签名

```python
async def generate_kernel(
    problem: Problem,        # 问题定义（输入/输出形状、dtype、reference）
    baseline_code: str,      # 参考实现源码（PyTorch，供 LLM 理解计算逻辑）
    optimization_plan: str,  # 实现方案（操作链、形状、权重、Triton 实现要点）
    config: dict,            # config.yaml 全量字典
) -> dict | None:
```

### 返回值

```python
# 成功：返回包含正确 Triton 内核的字典
{
    "worker_id": 0,              # int: worker 编号（单 worker 时为 0）
    "code": "...",               # str: 完整 Triton Python 源码
    "latency_ms": 0.405,         # float: 基准测试延迟（毫秒）
    "refinement_rounds": 2,      # int: 精炼轮数（0 = 首轮直接通过）
}

# 失败：返回 None
None
```

### 内部流程（当前实现）

```
_worker()
  ├─ 1. LLM 生成 Triton 代码
  │     model=config["model"]["model"]
  │     system=prompts/executor_system.txt (含 Triton API 参考、硬件参数)
  │     user=prompts/executor_user.txt  (注入 {problem_code}, {kernel_code}, {optimization_plan})
  │     温度=config["gen_temperature"] (首次) / 0.3 (精炼)
  │     max_tokens=20000
  │
  ├─ 2. 反 PyTorch 检测 (anti_pytorch_check)
  │     22 个正则，拒绝 torch.matmul/nn.Module/F.relu 等
  │
  ├─ 3. 编译 (compile_triton)
  │     导入源码 → 查找 def run(*args): 函数
  │     返回 (callable, error_message)
  │
  ├─ 4. 隔离验证 (run_isolated_validation)
  │     子进程中运行 kernel + reference → 对比输出
  │     失败返回 ValidationResult (failure_kind: compile_error/runtime/numerical_mismatch/...)
  │
  ├─ 5. 精炼循环 (最多 config["gen_refinement_rounds"] 轮)
  │     失败反馈 → LLM 修正 → 回到步骤 2
  │
  └─ 6. 基准测试 (benchmark)
        warmup=10, reps=100, CUDA event 测时
```

### 依赖的内部函数

| 函数 | 位置 | 签名 | 用途 |
|------|------|------|------|
| `anti_pytorch_check` | `triton_backend.py:55` | `(code: str) -> str \| None` | 扫描生成代码中的 PyTorch 调用 |
| `compile_triton` | `triton_backend.py:215` | `(source: str) -> tuple[Callable \| None, str \| None]` | 从源码加载 `run()` 函数 |
| `run_isolated_validation` | `triton_backend.py:365` | `(kernel_source, reference_source, problem, rel_tol, abs_tol, ...) -> ValidationResult` | 子进程隔离验证 |
| `benchmark` | `triton_backend.py:224` | `(fn: Callable, *args, warmup, reps, device) -> float` | CUDA event 测延迟 |
| `validate_problem_shapes` | `triton_backend.py:134` | `(problem: Problem) -> tuple[bool, str \| None]` | 验证输入形状合法性 |

### 两个调用点的区别

| | Fuser dispatch (main.py) | Search 阶段 (agents.py) |
|---|---|---|
| `optimization_plan` | `_build_dispatch_plan(sg)` 生成的结构化方案 | Planner LLM 基于当前候选+经验生成的优化方案 |
| `baseline_code` | 子图的 reference_code（PyTorch） | 当前最佳候选的 code（可能是 Triton） |
| 目的 | **从零生成** Triton kernel | **优化现有** Triton kernel |
| 失败处理 | 跳过该子图，最终可能回退到 PyTorch baseline | 保留上一轮候选 |

### 替换要求

替换 `generate_kernel()` 只需保证：
1. **函数签名不变** — `(problem, baseline_code, optimization_plan, config) -> dict | None`
2. **返回值结构不变** — 至少包含 `{"code": str, "latency_ms": float}`
3. **正确性保证** — 返回的 code 必须是已经过验证的正确 Triton 内核
4. **延迟测量** — latency_ms 必须通过 CUDA event 等可靠方式测出
5. **异步** — 保持 `async`，内部 LLM 调用使用 `asyncio.sleep` 做指数退避重试

---

## v5 vs 原始 AKG 对拍工作流（2026-06-25）

### 工作流
- `akg_compare_test.py`：AKG 侧，`LangGraphTask(task_type="profile")` 让 verifier 节点跑 `run_profile`，接住 `coder_code` + `profile_res`（speedup）。`bridge_model_config`（config.yaml → AIKG_* env，绕过 .akg/settings.json 的 deepseek 余额耗尽）+ PATH 修复（forge bin 加到 PATH，解决 subprocess 调 `python` 失败导致 speedup=0.0）。
- `compare_report.py`：主驱动，subprocess 跑 AKG + v5（main.py --rounds 2 --breadth 1），`bench_baseline` 测统一 PyTorch baseline，断点续跑。
- 12 题（8 能生成 + 4 难题 28/30/37/99）。产物 `output/compare/report.md`。

### 结果
- **成功率**：AKG 11/12，v5 **8/12**（v5 不及 AKG）——难题组 0/4 生成出 Triton
- **加速比**（能生成组 8 题）：v5 明显提升 4 题（14/45/55/76）、持平 2 题、略输 2 题
  - 14 题 33×（search 发现 GEMM+Sum→matvec 等价融合，计算量减 8000×，"算得更少"非"算得更快"）
- **v5_passed 判定 bug**（已修）：原 `latency>0` 误判退化为 reference 的题为 passed；改为检查 champion code 含 `@triton.jit`

### 关键发现：level2 用 v3 是接口妥协
v5 level2 generator 用 **v3**（非 AKG 前端），因 AKG 前端与 level2 `.pt` 权重接口不兼容：
- AKG 前端产出 `ModelNew(manual_seed0)`，v5 用 `.pt` frozen 权重（seed42）+ `run_isolated_validation` → 权重不一致 → 验证失败
- → `main.py:235/475` 强制 level2 `gen_mode=v3`
- v3 在 GroupNorm/Softmax 上生成弱 → 难题组退化 reference
- `akg_compare_test` 证明 AKG 前端**能**生成 level2 正确 Triton（给 AKG Model class，AKG 用 seed0 自对齐 Model↔ModelNew，绕过 .pt）

### shim 已实现（2026-06-26）：v5 level2 用 AKG 前端，成功率追平 AKG
`generator.py:_generate_kernel_akg` 加 shim：注入 task_desc（Model class + get_init_inputs）+ `load_state_dict(.pt)` 到 Model 后**按参数顺序+形状 zip copy** 到 ModelNew（绕过 ModelNew 改层名导致 `load_state_dict` key 不匹配）+ `def run(x, *args)` 缓存 `_MODEL`（修复 `_patch_device_in_source` 对 `def run(*args)` 注入 `_dev=x.device` 的 NameError）。`main.py:234` level2 二次生成 gen_mode `v3`→`akg`。
**结果**：v5 成功率 8/12→**11/12（追平 AKG）**，难题组 3/4 生成 Triton（30 追平 1.67×、37 反超 1.92×、99 追平 1.72×，28 多输入接口 bug 除外），加速比 v5 geomean 2.30× vs AKG 1.51×（提升 1.53×，v5 胜 8/10）。
