# accelopt-triton

从 PyTorch 参考实现自动生成并优化 Triton GPU 内核的三阶段流水线：**Fuser → Generator → Search**。

> 本文件是面向读者的项目概述。完整架构、实现细节、代码行号见 [`CLAUDE.md`](./CLAUDE.md)。探索与实验记录见 [`work-log.md`](./work-log.md)。

## 流水线

| 阶段 | 作用 | 输入 → 输出 |
|------|------|------------|
| **Fuser** | LLM 分解 PyTorch `nn.Module` → 可融合子图（按形状去重） | PyTorch Model → 子图 JSON |
| **Generator** | 多 worker 竞速生成 Triton 内核（vendor AKG 生成前端） | 子图 / 参考 → 验证通过的 Triton 内核 |
| **Search** | 增量优化已有正确内核 | Triton 内核 → 更快的 Triton 内核 |

Level 1（纯算子，无 `nn.Module`）跳过 Fuser，直接 Generator → Search；Level 2+（含 `nn.Module` 权重）走完整三阶段。

## Search 阶段（v5 统一编辑 agent）

Search 是流水线的优化阶段，对 Generator 产出的**已验证正确**的 Triton 内核做增量性能优化。

### 设计动机（v4 → v5）

v4 用三角色 beam search（planner → executor → summarizer），三个问题：

1. **交接损耗**：planner 产自然语言方案 → executor 按方案改代码，弱模型在交接中改错
2. **skill 注入失衡**：planner 无 skill / executor 全量塞 72KB（注意力稀释）
3. **全量重写改坏**：executor 失败时全量重写，改坏原本对的代码

v5 重构为单 agent `unified_editor`：一次推理内分析瓶颈 + 产增量 patch，消除交接；动态选 skill；增量优先、改不动才回退全量重写。`search_mode: classic` 保留 v4 三角色路径供消融。

### 增量编辑

"增量修改"是 **search/replace block**（不是 diff）：LLM 输出"把这段旧代码换成这段新代码"，系统在 baseline 上做字符串替换。baseline 已验证正确，未指出的部分不动 → 降低改坏风险。

- `breadth` 个 patch **并行采样**（温度 0.7 求多样性）、**串行验证**（GPU/CUDA 不并发安全）
- patch 匹配失败或验证不过 → 回退全量重写（切另一套 prompt 产完整代码）
- champion 只升不降：改错被验证关卡拦下，baseline 不受影响

增量编辑保证的是"**不退化**"（baseline 兜底 + 验证关卡 + 缩小改动表面积），不是"一定改对"。正确率由共享验证关卡（anti-PyTorch → 编译 → 精度 → 基准测试）和 champion 兜底共同保证。

### 动态 skill 检索

按算子类型（op_type）从 13 个 Triton skill 里选相关的注入 prompt（72KB → ~20KB），替代全量静态加载。op_type=matmul 时过滤掉 attention/elementwise/reduce 的专属指南，13 → 10。检索机制复用 AKG 的 `OperatorSkillCatalog`。

### 与 AKG 的关系

| 阶段 | 复用 AKG 程度 |
|------|--------------|
| Generator | 全量 vendor AKG 生成前端（Coder / Conductor / Verifier / Skill 系统），直接 import |
| Search | 只复用两样：① skill 知识 + 检索（直接 import AKG）② 增量编辑算法（从 AKG `diff_utils.py` 移植，已脱离 AKG）；prompt + NCU 反馈 + 经验环自己写 |

Search 之所以不能全搬 AKG：要对接 accelopt 自己的 NCU 硬件反馈、episode 跨轮经验、RTX 3090 目标硬件——这些 AKG 没有。

## 快速开始

```bash
conda activate forge
cd /home/wangyichen/accelopt-triton

# Level 1 单题优化
python main.py --config config.yaml \
    --problem problems/kb_level1/01_square_matrix_multiplication.json \
    --initial problems/kb_level1/01_square_matrix_multiplication_initial.py \
    --rounds 3 --breadth 2 --num-samples 1

# Episodic 外循环（跨 episode 持久化经验 + champion）
python optimize_loop.py --config config.yaml --rounds 20 --episode-span 4
```

API 配置在 `config.yaml`。GPU 约束：默认只用 RTX 3090（`CUDA_VISIBLE_DEVICES=0`）。

## 数据集

KernelBench：Level 1（100 题纯算子）/ Level 2（100 题融合算子，含 `nn.Module` 权重）/ Level 3（50 题完整模型）。`problems/kb_level{1,2,3}/`。

## 文档

- [`CLAUDE.md`](./CLAUDE.md) — 完整架构 + Search 阶段实现细节（增量编辑执行流程、CodeMatcher 4 级匹配、共享验证关卡、全量回退、动态 skill 检索、AKG 归属、正确率保证机制）、模块职责、设计决策
- [`work-log.md`](./work-log.md) — 按日期记录的探索方向、设计决策、实验结果、v4→v5 重构思路
