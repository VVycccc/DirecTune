# DirecTune

DirecTune is a research prototype for generating and optimizing Triton GPU kernels from PyTorch reference implementations. The current code path is a unified single-path pipeline:

```text
PyTorch reference / initial solution
  → baseline profiling
  → one seed Triton kernel generation
  → DirecTune Search
  → fastest verified candidate
```

The core idea is to separate **getting a correct kernel** from **systematically optimizing an already-correct kernel**. The generator only needs to produce a valid seed; the search stage then improves it with verified incremental edits.

> This README is the public-facing overview. Detailed implementation notes and experiment history live in [`CLAUDE.md`](./CLAUDE.md) and `/home/wangyichen/work-log.md`.

## Current pipeline

| Stage | Purpose | Notes |
|---|---|---|
| **Baseline profiling** | Measure the PyTorch/reference implementation and optionally collect NCU metrics | Produces the latency/profile used by search prompts. |
| **Seed generation** | Generate one verified Triton seed kernel | Level 1 can use DirecTune's v3 generator; Level 2+ uses the vendored AKG frontend with a weight-loading shim. |
| **Search** | Optimize the verified seed | Default path is the v5 `unified_editor`; the v4 classic planner/executor/summarizer path is still available for ablation. |

Older Fuser/Dispatch/Compose and episodic outer-loop paths have been retired from the main flow. Search now starts from a single verified seed and directly calls `run_search_episode()`.

## Search stage

Search is the main DirecTune contribution. It takes a verified Triton kernel and repeatedly proposes small changes, validates them, and carries forward the fastest correct candidates.

### Default mode: unified editor

The default search mode is:

```yaml
search_mode: unified
direction_organized_frontier: false
```

In this mode, one LLM agent (`unified_editor`) handles both planning and editing:

```text
current candidate kernel
  + latency / hardware profile
  + short-term search experience
  + relevant Triton skills
  → LLM proposes search/replace modifications
  → patch is applied to the verified kernel
  → anti-PyTorch check, compile, correctness check, benchmark
  → successful candidates enter beam selection
```

This replaces the older v4 `planner → executor → summarizer` handoff. The goal is to reduce natural-language handoff loss and avoid full-file rewrites unless they are needed as a fallback.

### Incremental editing and safety

The LLM usually returns search/replace blocks rather than a full rewritten file. DirecTune applies them with a multi-level matcher:

1. exact match,
2. trimmed-line match,
3. whitespace-normalized match,
4. fuzzy match with confidence checks.

Every edited kernel goes through the same validation gate:

```text
anti-PyTorch scan → compile → numerical correctness → latency benchmark → optional NCU metrics
```

If incremental editing fails, DirecTune can fall back to a full rewrite for a bounded number of attempts. If all attempts fail, the original candidate is kept. This gives the search a **best-so-far / no-regression** property: a bad patch should not replace the current best verified kernel.

### Direction-organized frontier

DirecTune also has an opt-in direction mode:

```yaml
direction_organized_frontier: true
direction_max_width: 3
direction_free_explore: true
```

This mode addresses a common beam-search failure mode: multiple LLM samples often explore the same kind of change, such as only tuning block sizes. Direction mode makes the search budget cover distinct expert optimization ideas.

The current direction set is:

| Direction | Meaning |
|---|---|
| `tile_config` | Tile size, block shape, `num_warps`, `num_stages` |
| `precision_tc` | Precision choices and Tensor Core usage, e.g. TF32 / fp16 paths |
| `mem_layout` | Memory layout, coalescing, cache behavior, load/store patterns |
| `fusion` | Avoid intermediate tensors by fusing adjacent operations |
| `algo_equiv` | Algebraic or algorithmic equivalence that computes less work |

When direction mode is enabled:

1. A direction classifier runs once per search episode and selects applicable directions for the current operator.
2. For each applicable direction, `unified_editor` sends a direction-specific prompt asking the LLM to focus on that optimization idea.
3. Each direction branch receives a label such as `dir_2_precision_tc` or `dir_5_algo_equiv`.
4. Candidate selection keeps the fastest valid candidate per direction, then truncates by direction priority instead of letting one short-term-fast direction occupy the whole beam.
5. An optional `free_explore` branch remains unconstrained as a fallback.

This turns `breadth` from "try several random patches" into "try several semantically different optimization moves".

### Direction statistics

`direction_store.py` records per-operator direction outcomes:

- patches sampled,
- patches that passed validation,
- candidates that survived selection,
- best speedup versus the seed,
- number of runs sampled.

This is currently a persistence and logging layer only. It does **not** yet change search decisions. The intended next step is to use these empirical statistics to calibrate future direction priorities.

### Classic mode

The earlier v4-style mode is still available:

```yaml
search_mode: classic
```

It uses:

```text
planner → executor → summarizer
```

- planner proposes natural-language optimization plans,
- executor generates full Triton implementations,
- summarizer extracts experience from slow/fast candidate pairs,
- beam selection keeps the fastest valid candidates.

This path is mainly useful for ablations and comparisons with the v5 unified editor.

## Quick start

```bash
conda activate forge
cd /home/wangyichen/DirecTune

CUDA_VISIBLE_DEVICES=0 python main.py --config config.yaml \
  --problem problems/kb_level1/01_square_matrix_multiplication.json \
  --initial problems/kb_level1/01_square_matrix_multiplication_initial.py \
  --rounds 3 --breadth 2 --num-samples 1
```

Direction-organized search can be run with a config that enables `direction_organized_frontier`, for example `config_direction.yaml` if present:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --config config_direction.yaml \
  --problem problems/kb_level2/14_Gemm_Divide_Sum_Scaling.json \
  --initial problems/kb_level2/14_Gemm_Divide_Sum_Scaling_initial.py \
  --rounds 3 --breadth 2 --num-samples 1
```

GPU profiling note: NCU collection uses passwordless `sudo ncu` on this machine. When profiling with NCU, use the absolute Python interpreter path because `sudo` changes `PATH`.

## Configuration highlights

| Key | Purpose |
|---|---|
| `search_mode` | `unified` by default; set to `classic` for the v4-style three-agent path. |
| `rounds` / `iters` | Number of search iterations. |
| `breadth` | Number of patch samples in legacy unified mode; in direction mode, direction branches replace ordinary same-prompt sampling. |
| `num_samples` | Number of executor samples per plan in classic mode. |
| `topk_candidates` | Beam width for ordinary latency-based selection. |
| `unified_fail_threshold` | Maximum full-rewrite fallback attempts after an incremental edit fails. |
| `direction_organized_frontier` | Enables direction-specific prompting and direction-aware frontier selection. |
| `direction_max_width` | Maximum number of real direction branches carried forward. |
| `direction_free_explore` | Adds an unconstrained exploration branch in direction mode. |
| `direction_stats_path` | Path for persisted direction outcome statistics. |

## Dataset

DirecTune uses KernelBench-style tasks:

- `problems/kb_level1/`: single operators without weights,
- `problems/kb_level2/`: fused operators with `nn.Module` weights,
- `problems/kb_level3/`: larger model fragments.

Each task provides a PyTorch reference, input shapes, and expected output behavior. Generated kernels are rejected unless they compile and match the reference within the configured tolerance.

## Repository map

| File / directory | Role |
|---|---|
| `main.py` | Unified entry point and `run_search_episode()` loop. |
| `generator.py` | Seed kernel generation, including the vendored AKG frontend path. |
| `agents.py` | Unified editor, classic planner/executor/summarizer, direction classifier, validation glue. |
| `search.py` | Beam candidate selection, including direction-aware selection. |
| `direction_store.py` | Persistent direction outcome statistics. |
| `triton_backend.py` | Compilation, validation, benchmarking, and anti-PyTorch checks. |
| `hardware_profiler.py` | NCU metric collection and parsing. |
| `akg_frontend/` | Vendored AKG agent frontend used by the generator and skill system. |
| `prompts/` | Prompt templates. |
| `skills/` | Triton optimization skill material. |
| `problems/` | KernelBench problem definitions and frozen weights. |

## Documentation

- [`CLAUDE.md`](./CLAUDE.md): detailed architecture notes, implementation details, and current limitations.
- [`EXPERIMENT_REPORT.md`](./EXPERIMENT_REPORT.md): earlier Level 1 / Level 2 experimental summary.
- `/home/wangyichen/work-log.md`: chronological development notes and experiment logs.
