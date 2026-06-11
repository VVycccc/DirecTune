---
name: triton-cuda-patterns-optimization
category: guide
---

# Triton CUDA — Patterns, Optimization & Performance

---
name: triton-cuda-patterns
description: "Triton CUDA 三大核心编程模式（向量/逐元素、归约、矩阵乘法）的标准实现范式和代码模板。适用于需要快速确定算子属于哪种编程模式、或需要了解各模式基本代码结构的 CUDA 内核代码生成场景"
category: method
version: "1.0.0"
metadata:
  backend: cuda
  dsl: triton_cuda
  operator_patterns: "elementwise, reduce, matmul"
structure:
  child_skills:
    - triton-cuda-elementwise
    - triton-cuda-reduce
    - triton-cuda-matmul
---

# Triton CUDA 编程模式

## 3.1 向量操作模式

适用于元素级运算：加法、乘法、激活函数等。

### 标准代码结构

```python
@triton.jit
def vector_add_kernel(a_ptr, b_ptr, c_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    c = a + b
    
    tl.store(c_ptr + offsets, c, mask=mask)
```

### 适用算子
- 算术运算: add, mul, sub, div
- 激活函数: relu, sigmoid, tanh（需用 `tl.extra.cuda.libdevice.tanh`）, gelu
- 数学函数: exp, log, sqrt, pow

### 关键要点
- 使用一维索引和偏移
- 边界处理用 `mask`
- 简单直接的数据流：加载 → 计算 → 存储

## 3.2 归约模式

适用于求和、最大值、最小值等聚合操作。

### 标准代码结构

```python
@triton.jit
def reduction_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    # 加载数据
    data = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    
    # 块内归约
    block_sum = tl.sum(data, axis=0)
    
    # 原子操作写回全局内存
    tl.atomic_add(output_ptr, block_sum)
```

### 适用算子
- 基础归约: sum, mean, max, min
- 归一化: softmax, logsoftmax, layernorm, batchnorm
- 统计: variance, std

### 关键要点
- 块内归约：使用 `tl.sum`, `tl.max` 等
- 原子操作：使用 `tl.atomic_add` 等写回全局内存
- 数值稳定性：减去最大值防止溢出（见 triton-cuda-reduce）

## 3.3 矩阵乘法模式

适用于矩阵乘法等多维块计算。

### 标准代码结构

```python
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    # 获取程序 ID
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # 初始化累加器
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # K 维度循环
    for k in range(0, K, BLOCK_SIZE_K):
        # 创建块指针
        a_block_ptr = tl.make_block_ptr(
            base=a_ptr, shape=(M, K), strides=(stride_am, stride_ak),
            offsets=(pid_m * BLOCK_SIZE_M, k),
            block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_K), order=(1, 0)
        )
        b_block_ptr = tl.make_block_ptr(
            base=b_ptr, shape=(K, N), strides=(stride_bk, stride_bn),
            offsets=(k, pid_n * BLOCK_SIZE_N),
            block_shape=(BLOCK_SIZE_K, BLOCK_SIZE_N), order=(1, 0)
        )

        # 加载数据块
        a = tl.load(a_block_ptr, boundary_check=(0, 1))
        b = tl.load(b_block_ptr, boundary_check=(0, 1))

        # 矩阵乘累加
        accumulator += tl.dot(a, b)

    # 存储结果（需显式转换类型，匹配输出 dtype）
    c = accumulator.to(c_ptr.dtype.element_ty)
    c_block_ptr = tl.make_block_ptr(
        base=c_ptr, shape=(M, N), strides=(stride_cm, stride_cn),
        offsets=(pid_m * BLOCK_SIZE_M, pid_n * BLOCK_SIZE_N),
        block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_N), order=(1, 0)
    )
    tl.store(c_block_ptr, c, boundary_check=(0, 1))
```

### Host 侧启动

```python
class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a, b):
        M, K = a.shape
        K2, N = b.shape
        assert K == K2
        c = torch.empty((M, N), device=a.device, dtype=a.dtype)

        BLOCK_M, BLOCK_N, BLOCK_K = 128, 256, 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        matmul_kernel[grid](
            a, b, c, M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
            BLOCK_SIZE_M=BLOCK_M,
            BLOCK_SIZE_N=BLOCK_N,
            BLOCK_SIZE_K=BLOCK_K,
        )
        return c
```

### 适用算子
- 矩阵运算: matmul, bmm (batch matmul), linear
- 卷积: conv2d, conv3d（im2col 变换后）
- 其他多维计算

### 关键要点
- **2D Grid**: 使用 `grid=(grid_m, grid_n)` 二维并行
- **分块计算**: 将大矩阵分成小块，减少内存占用
- **K 维度循环**: 累加多个部分乘积
- **block_ptr**: 使用 `tl.make_block_ptr` 简化 2D 数据访问
- **Tensor Core**: 使用 `tl.dot` 自动利用 Tensor Core

## 模式选择指南

| 算子类型 | 推荐模式 | 关键特征 |
|---------|---------|---------|
| Element-wise | 向量操作模式 | 逐元素独立计算 |
| Reduction | 归约模式 | 需要聚合多个值 |
| MatMul/Conv | 矩阵乘法模式 | 多维块计算，2D Grid |
| Attention | 归约 + 矩阵乘法 | 组合模式，见 triton-cuda-attention |

## 最佳实践

1. **选择合适的模式**: 根据算子特性选择基础模式
2. **优化块大小**: 平衡并行度和资源占用
3. **注意边界**: 使用 mask 处理不规则形状
4. **数值稳定性**: 对于 reduce 类算子特别注意
5. **内存访问**: 优化数据布局，提高缓存命中率
6. **利用硬件特性**: 使用 num_warps/num_stages 优化流水线

---

---
name: triton-cuda-optimization
description: "Triton CUDA 性能优化通用策略、API 限制说明和调试技巧汇总。适用于需要提升 GPU 内核性能、遇到编译/运行错误需要排查、或需要了解 CUDA 平台限制的内核代码生成和优化场景"
category: method
version: "1.0.0"
metadata:
  backend: cuda
  dsl: triton_cuda
structure:
  child_skills:
    - triton-cuda-memory
    - triton-cuda-grid-config
    - triton-cuda-debugging
---

# Triton CUDA 性能优化指南

## 1. 性能优化策略

### 1.1 块大小选择

- **原则**: 平衡并行度与资源占用
- **建议**: 使用 2 的幂次（256, 512, 1024）
- **GPU 考量**: 需要足够多的 warp 来隐藏延迟

### 1.2 Warp 和 Stage 调优

CUDA 后端特有的两个重要参数：

- **num_warps**: 每个 block 的 warp 数量（每个 warp = 32 个线程）
  - 小 BLOCK_SIZE：使用较少的 warp (2-4)
  - 大 BLOCK_SIZE：使用较多的 warp (4-8)
  - MatMul：通常使用 4-8 个 warp

- **num_stages**: 软件流水线级数
  - 更多的 stage 可以更好地隐藏内存延迟
  - 但会占用更多共享内存
  - 通常 2-5 之间选择

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 1024}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_SIZE': 512}, num_warps=2, num_stages=4),
    ],
    key=['n_elements'],
    restore_value=['output_ptr'],  # 必须：列出所有输出指针参数名
)
```

### 1.3 内存访问优化

- **合并访问 (Coalesced Access)**: 同一 warp 内的线程应访问连续内存地址
- **2D数据**: 优先使用 `tl.make_block_ptr` 配合 `boundary_check`
- **步幅设计**: 仔细设计 stride 参数，错误设置会严重影响性能
- **数据布局**: 保持内存访问的连续性和局部性

### 1.4 算子拆分策略

- **复杂算子**: 拆分为多个简单 kernel，避免单个 kernel 过于复杂
- **融合策略**: 适度融合以减少全局内存读写（如 fused attention）
- **平衡**: CUDA 后端融合通常比 NPU 更有效，但仍需注意 register pressure

### 1.5 Occupancy 优化

GPU 利用率（Occupancy）是性能的关键指标：

- **寄存器使用**: 减少每个线程的寄存器使用量，增加并发 block 数
- **共享内存**: 合理使用共享内存，不超过硬件限制
- **Block 大小**: 选择能整除 SM 最大线程数的 block 大小

## 2. 数值稳定性

### 2.1 防溢出处理

**Softmax 数值稳定化**:
```python
# 减去最大值防止 exp 溢出
max_val = tl.max(scores, axis=0)
scores = scores - max_val
p = tl.exp(scores)  # CUDA 后端直接使用 tl.exp
```

### 2.2 防负值开方

```python
# 方差计算前确保非负
variance = tl.maximum(variance, 0.0)
std = tl.sqrt(variance + eps)
```

### 2.3 精度提升

- **使用 float32 进行累加**: 即使输入是 float16/bfloat16
- **最后再转换**: 计算完成后再转回目标精度
- **TF32**: Ampere+ GPU 上可使用 TF32 加速 MatMul

```python
accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
# ... 累加计算 ...
result = tl.cast(accumulator, output_dtype)
```

## 3. API 使用限制

### 3.1 禁止使用的语法

**禁止使用**: `return`, `break`, `continue`, `lambda`

Triton 内核是一次性执行完整逻辑，不支持提前返回或跳转语句。

```python
# 错误：使用 return
@triton.jit
def kernel(ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= n:
        return  # 编译错误！

# 正确：使用 mask
@triton.jit
def kernel(ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    data = tl.load(ptr + offsets, mask=mask, other=0.0)
    # ... 所有代码都在同一层级执行
```

### 3.2 tl.constexpr 正确用法

- **仅在内核参数中使用**: `BLOCK_SIZE: tl.constexpr`
- **不可在 host 侧使用**: 启动函数中不可用 tl.constexpr

### 3.3 输出张量创建规范

- 正确：使用 `torch.empty` 或 `torch.empty_like`
- 错误：避免 `torch.zeros` 或 `torch.ones`（避免不必要的初始化开销）

### 3.4 Conv 类卷积算子编写注意

torch module 中的卷积算子生成会包含一个随机权重 weight，为保证 triton 实现的结果一致，需要在 host 侧代码中生成对应的 weight：

```python
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def triton_kernel():
    pass

def triton_host():
    args = ...
    weight = nn.Conv2d(**args).weight.to(device)
```

具体的参数和 `nn` 中调用的 module 要与 torch 保持一致，device 设置为 `"cuda"`。调用 triton 之前会固定相同的随机种子，只需正确创建类的实例并导出权重。

## 4. 性能检查清单

### 内存访问
- [ ] 内存访问是否合并（coalesced）？
- [ ] 是否使用了 2D block_ptr 优化多维数据访问？
- [ ] 是否保证了内存访问的连续性？

### 并行度配置
- [ ] BLOCK_SIZE 是否为 2 的幂？
- [ ] num_warps 是否合理（2-8）？
- [ ] num_stages 是否合理（2-5）？

### 算子设计
- [ ] 复杂算子是否需要拆分？
- [ ] 是否合理使用了算子融合？
- [ ] 是否使用了 autotune？

### 数值稳定性
- [ ] Reduce 操作是否有防溢出处理？
- [ ] 是否使用 float32 进行中间累加？
- [ ] 是否处理了除零、负数开方等边界情况？

## 最佳实践总结

1. **Autotune**: 使用 autotune 搜索最优 BLOCK_SIZE、num_warps、num_stages
2. **内存合并**: 确保同一 warp 内线程访问连续地址
3. **Tensor Core**: MatMul 类算子启用 allow_tf32
4. **流水线**: 通过 num_stages 隐藏内存延迟
5. **数值稳定**: 使用 float32 累加，减去最大值防溢出
6. **Occupancy**: 平衡寄存器和共享内存使用

---

---
name: triton-cuda-memory
description: "CUDA GPU 内存访问优化策略，包括共享内存利用、合并访存、Bank Conflict 避免和数据布局优化技巧。适用于内存带宽受限、需要优化全局内存访问效率、或处理大规模数据的 CUDA 内核性能优化场景"
category: implementation
version: "1.0.0"
metadata:
  backend: cuda
  dsl: triton_cuda
---

# 内存访问优化

内存访问是 GPU 性能的关键瓶颈。本文档提供 Triton CUDA 的内存访问优化策略。

---

## 1. GPU 内存层次

### 内存带宽和延迟

| 内存类型 | 带宽 (A100) | 延迟 | 容量 |
|---------|-------------|------|------|
| 寄存器 | ~19 TB/s | 1 cycle | 256 KB/SM |
| 共享内存 | ~19 TB/s | ~20 cycles | 164 KB/SM |
| L2 缓存 | ~5 TB/s | ~100 cycles | 40 MB |
| 全局内存 (HBM) | ~2 TB/s | ~400 cycles | 40/80 GB |

### 优化原则

- **减少全局内存访问**: 利用共享内存和寄存器
- **合并访问 (Coalesced Access)**: 同一 warp 内线程访问连续地址
- **提高 L2 缓存命中率**: 通过 Grouped Ordering 等技术

---

## 2. 合并访问 (Coalesced Access)

### 什么是合并访问？

当同一 warp 中的 32 个线程访问连续的内存地址时，GPU 可以将这些请求合并为一次或少量内存事务，大幅提高带宽利用率。

```python
# 正确：合并访问（连续地址）
@triton.jit
def coalesced_kernel(input_ptr, output_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)  # 连续偏移
    mask = offsets < n
    data = tl.load(input_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, data, mask=mask)

# 错误：非合并访问（跳跃地址）
@triton.jit
def strided_kernel(input_ptr, output_ptr, n, stride, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # 每个线程跳跃 stride 个元素，导致非合并访问
    strided_offsets = offsets * stride
    mask = strided_offsets < n
    data = tl.load(input_ptr + strided_offsets, mask=mask)
```

---

## 3. 块大小选择策略

### 调优原则
- **平衡并行度与资源占用**，避免过大或过小
- **BLOCK_SIZE** 常用值：128, 256, 512, 1024
- 过小：并行度不足，无法充分利用 warp
- 过大：寄存器/共享内存溢出，occupancy 下降

### 推荐设置
- **Element-wise 算子**：BLOCK_SIZE = 1024 或 512
- **Reduce 算子**：BLOCK_SIZE = triton.next_power_of_2(n_cols)
- **MatMul 算子**：BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 32-64

---

## 4. 2D 数据内存访问优化

### 优先使用 `tl.make_block_ptr`

对于 2D 数据（如矩阵），**优先使用 `tl.make_block_ptr` 配合 `boundary_check`**，可自动优化内存合并。

```python
@triton.jit
def matmul_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    
    # 创建 2D Block Pointer
    A_block_ptr = tl.make_block_ptr(
        base=A_ptr,
        shape=(M, K),
        strides=(stride_am, stride_ak),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),  # Row-major
    )
    
    # 使用 boundary_check 自动处理边界
    a = tl.load(A_block_ptr, boundary_check=(0, 1))
```

### Stride 设计要点
- **仔细设计 stride 参数**，错误设置会严重影响性能
- **连续访问**：确保内存访问的连续性和局部性
- **行主序 (Row-major)**: PyTorch 默认，stride(0) > stride(1)

---

## 5. 连续内存的一维访问优化

### 推荐方案：转连续后用一维访问

```python
class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input_tensor):
        # 非连续张量转为连续（一次性开销）
        if not input_tensor.is_contiguous():
            input_tensor = input_tensor.contiguous()
        
        output_tensor = torch.empty_like(input_tensor)
        n_elements = input_tensor.numel()
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        
        elementwise_kernel[grid](
            input_tensor, output_tensor, 
            n_elements, 
            BLOCK_SIZE=1024
        )
        return output_tensor
```

### 性能对比

| 方案 | 优势 | 劣势 |
|------|------|------|
| **`.contiguous()` + 一维访问** | 合并访问，缓存友好 | 一次性内存拷贝开销 |
| **stride 访问** | 无需拷贝 | 非合并访问，累积开销大 |

**建议**：非连续张量先调用 `.contiguous()` 转换，再用一维访问，整体性能更优。

---

## 6. L2 缓存优化

### Grouped Ordering

对于 MatMul 等 2D 算子，通过分组遍历提高 L2 缓存命中率：

```python
# 标准遍历：L2 缓存利用率低
pid_m = pid // num_pid_n
pid_n = pid % num_pid_n

# Grouped Ordering：L2 缓存利用率高
GROUP_SIZE_M = 8
num_pid_in_group = GROUP_SIZE_M * num_pid_n
group_id = pid // num_pid_in_group
first_pid_m = group_id * GROUP_SIZE_M
group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
pid_n = (pid % num_pid_in_group) // group_size_m
```

### swizzle2d

```python
task_m, task_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, GROUP_SIZE)
```

---

## 7. 软件流水线 (Software Pipelining)

### num_stages 参数

通过 `num_stages` 控制预取级数，隐藏内存延迟：

- **num_stages=2**: 最少的共享内存使用
- **num_stages=3-4**: 通常最优
- **num_stages=5+**: 可能超出共享内存限制

```python
@triton.autotune(
    configs=[
        triton.Config({...}, num_stages=2, num_warps=4),
        triton.Config({...}, num_stages=3, num_warps=4),
        triton.Config({...}, num_stages=4, num_warps=8),
    ],
    key=[...],
    restore_value=['output_ptr'],  # 必须：列出所有输出指针参数名
)
```

---

## 8. 最佳实践

### Element-wise 算子
1. 转连续：`input.contiguous()`
2. 一维访问：`ptr + offsets`
3. BLOCK_SIZE = 1024

### 2D 算子（MatMul、Attention）
1. 使用 `tl.make_block_ptr`
2. 配合 `boundary_check`
3. Grouped Ordering 优化 L2 缓存
4. 合理设置 num_stages

### 避免的陷阱
- 非连续张量直接用 stride 访问
- BLOCK_SIZE 设置过大导致 occupancy 下降
- 忘记边界检查导致越界访问
- 忽略 L2 缓存优化

---

## 9. 调试建议

### 性能问题排查
1. 检查张量是否连续：`tensor.is_contiguous()`
2. 检查内存访问是否合并
3. 使用 Nsight Compute 分析内存带宽利用率
4. 检查 occupancy 是否合理

### 常见错误
- **内存访问越界**：检查 mask 和 boundary_check
- **性能不佳**：检查合并访问和 L2 缓存优化
- **结果错误**：检查 stride 计算是否正确

---

---
name: triton-cuda-grid-config
description: "Grid/Block 配置策略，包括线程块大小选择、SM 占用率优化和大 shape 算子处理方案。适用于需要确定 CUDA kernel 启动参数、优化 GPU 并行效率、或处理超大规模数据的内核代码生成场景"
category: implementation
version: "1.0.0"
metadata:
  backend: cuda
  dsl: triton_cuda
---

# Grid 配置策略

Grid 配置是 Triton Kernel 启动的关键。本文档提供 Triton CUDA 的 Grid 配置策略和大 shape 处理方案。

---

## 1. Grid 设置规范

### 维度格式
- **Grid 必须是 tuple 类型**，最多 3 维
- 支持的格式：`(x,)`, `(x, y)`, `(x, y, z)`

```python
# 正确
grid = (100,)
grid = (100, 200)
grid = (100, 200, 50)

# 错误
grid = 100  # 必须是 tuple
grid = [100, 200]  # 必须是 tuple，不能是 list
```

### 使用 lambda（autotune 场景）

当使用 autotune 时，grid 必须使用 lambda：

```python
# autotune 时必须使用 lambda
grid = lambda meta: (triton.cdiv(M, meta['BLOCK_SIZE_M']) * triton.cdiv(N, meta['BLOCK_SIZE_N']),)

# 非 autotune 时可以直接计算
grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
```

---

## 2. 1D Grid 配置

### Element-wise 算子

最常见的配置方式：每个 block 处理 BLOCK_SIZE 个元素。

```python
n_elements = input_tensor.numel()
BLOCK_SIZE = 1024
grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

kernel[grid](input_tensor, output_tensor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
```

### 逐行处理（Reduce 类算子）

每个 block 处理一行或多行：

```python
n_rows, n_cols = x.shape
BLOCK_SIZE = triton.next_power_of_2(n_cols)

# 方式 1：每行一个 block
grid = (n_rows,)

# 方式 2：限制并行度（grid stride loop）
num_programs = min(n_rows, 65535)
grid = (num_programs,)
```

---

## 3. 2D Grid 配置

### MatMul 类算子

使用 2D Grid 进行行列双向并行：

```python
BLOCK_M, BLOCK_N = 128, 256
grid_m = triton.cdiv(M, BLOCK_M)
grid_n = triton.cdiv(N, BLOCK_N)

# 方式 1：2D Grid
grid = (grid_m, grid_n)

# 方式 2：1D Grid（更灵活，支持 Grouped Ordering）
grid = (grid_m * grid_n,)
```

### 1D vs 2D Grid

| 特性 | 1D Grid | 2D Grid |
|------|---------|---------|
| 灵活性 | 高（支持 Grouped Ordering） | 低 |
| 代码复杂度 | 需要手动计算 pid_m, pid_n | 直接获取 |
| L2 缓存优化 | 容易实现 | 不易实现 |
| 推荐场景 | MatMul（需要缓存优化） | 简单 2D 算子 |

**推荐**: 对于 MatMul 类算子，使用 1D Grid + Grouped Ordering。

---

## 4. 大 Shape 处理：Grid Stride Loop

### 问题描述

CUDA GPU 对 grid 大小也有限制（通常 2^31 - 1 per dimension），但更重要的是，过大的 grid 会导致：
- 启动开销增加
- 资源浪费（每个 block 只处理少量数据）

### Grid Stride Loop 方案

每个 block 通过循环处理多个数据块：

```python
@triton.jit
def grid_stride_kernel(
    input_ptr, output_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    
    # Grid stride loop
    for block_start in range(pid * BLOCK_SIZE, n_elements, num_pids * BLOCK_SIZE):
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        
        data = tl.load(input_ptr + offsets, mask=mask)
        result = compute(data)
        tl.store(output_ptr + offsets, result, mask=mask)

# 限制 grid 大小
MAX_GRID = 65535
num_blocks = min(triton.cdiv(n_elements, BLOCK_SIZE), MAX_GRID)
grid = (num_blocks,)
grid_stride_kernel[grid](input_tensor, output_tensor, n_elements, BLOCK_SIZE=1024)
```

### Softmax 的 Grid Stride Loop

```python
@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride,
                   n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)

    # 每个 block 处理多行
    for row_idx in tl.range(row_start, n_rows, row_step):
        # 处理第 row_idx 行...
        pass

# 限制程序数量
num_programs = min(32, n_rows)
softmax_kernel[(num_programs, 1, 1)](...)
```

---

## 5. Batch 维度处理

### 3D Grid

对于 batch 操作，可以使用第三个维度：

```python
# batch matmul
batch_size = Q.shape[0]
grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), batch_size)

@triton.jit
def batch_kernel(...):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    batch_idx = tl.program_id(2)
```

### Flatten Batch

将 batch 维度展平为 1D：

```python
# 将 (batch, M, N) 展平
x_flat = x.view(-1, N)  # (batch * M, N)
total_rows = batch_size * M
grid = (total_rows,)
```

---

## 6. 最佳实践总结

### Element-wise 算子
1. 1D Grid：`(triton.cdiv(n_elements, BLOCK_SIZE),)`
2. BLOCK_SIZE = 1024
3. 大 shape 使用 grid stride loop

### Reduce 算子
1. 1D Grid：`(n_rows,)` 或 `(min(n_rows, max_programs),)`
2. BLOCK_SIZE = triton.next_power_of_2(n_cols)
3. Grid stride loop 处理多行

### MatMul 算子
1. 1D Grid + Grouped Ordering（推荐）
2. 或 2D Grid（简单场景）
3. 使用 autotune 搜索最优配置

### Attention 算子
1. 1D Grid：按查询位置并行
2. 或 3D Grid：(seq_len / BLOCK, heads, batch)

---

## 7. 常见错误和解决方案

### 错误 1: Grid 参数类型错误
```python
# 错误
grid = 1024  # 必须是 tuple
grid = [1024]  # 必须是 tuple

# 正确
grid = (1024,)
```

### 错误 2: Autotune 时未使用 lambda
```python
# 错误：autotune 时直接计算 grid
grid = (triton.cdiv(M, BLOCK_M),)  # BLOCK_M 未知

# 正确：使用 lambda
grid = lambda meta: (triton.cdiv(M, meta['BLOCK_SIZE_M']),)
```

### 错误 3: Grid 过大导致性能下降
```python
# 不推荐：每个元素一个 block
grid = (n_elements,)

# 推荐：合理的 block 大小
grid = (triton.cdiv(n_elements, 1024),)
```

---

## 8. 性能调优建议

### Grid 大小选择
1. **足够大**: 充分利用所有 SM（A100 有 108 个 SM）
2. **不过大**: 避免不必要的启动开销
3. **经验值**: Grid 大小通常为 SM 数量的 2-4 倍以上

### 负载均衡
1. 确保每个 block 处理相近的工作量
2. Grid stride loop 天然负载均衡
3. MatMul 的 Grouped Ordering 需要注意边界组的大小

### 与 Autotune 配合
1. Grid 使用 lambda 引用 autotune 参数
2. 不同的 BLOCK_SIZE 会导致不同的 Grid 大小
3. Autotune 会自动搜索最优组合
