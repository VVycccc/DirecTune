"""自测 shim：调 _generate_kernel_akg 生成 30 题（GroupNorm），验证 shim 能否让
AKG 的 ModelNew(seed0) 对齐 .pt 权重通过 run_isolated_validation + benchmark。
不跑完整 main.py 流程，隔离测 shim。"""
import asyncio
import sys
import yaml

sys.path.insert(0, ".")
from generator import _generate_kernel_akg
from triton_backend import load_problem, compile_triton, benchmark, compare_outputs
import torch

# 模型桥接 + PATH（同 akg_compare_test）
import os
from pathlib import Path
forge_bin = str(Path(sys.executable).parent)
os.environ["PATH"] = forge_bin + os.pathsep + os.environ.get("PATH", "")
cfg = yaml.safe_load(open("config.yaml"))
mf = cfg.get("model_frontend") or cfg.get("model")
for k in ("AIKG_BASE_URL", "AIKG_API_KEY", "AIKG_MODEL_NAME",
          "AKG_AGENTS_BASE_URL", "AKG_AGENTS_API_KEY", "AKG_AGENTS_MODEL_NAME"):
    os.environ[k] = ""
os.environ["AIKG_BASE_URL"] = mf["url"]
os.environ["AIKG_API_KEY"] = mf["api_key"]
os.environ["AIKG_MODEL_NAME"] = mf["model"]
os.environ["AKG_AGENTS_BASE_URL"] = mf["url"]
os.environ["AKG_AGENTS_API_KEY"] = mf["api_key"]
os.environ["AKG_AGENTS_MODEL_NAME"] = mf["model"]


async def main():
    prob = load_problem("problems/kb_level2/30_Gemm_GroupNorm_Hardtanh.json")
    result = await _generate_kernel_akg(prob, prob.reference, "Generate correct Triton kernel", cfg)
    if not result or not result.get("code"):
        print("=== 生成失败 ===")
        return
    code = result["code"]
    open("/tmp/shim_code_30.py", "w").write(code)  # 存 code 供检查
    print(f"\n=== shim 自测结果 ===")
    print(f"code {len(code)} chars | @triton.jit={'@triton.jit' in code} | def run={'def run' in code} | shim={'.pt weights aligned' in code}")

    fn, err = compile_triton(code)
    if fn is None:
        print(f"compile 失败: {err}")
        return
    # 用 triton_profile（和 search _verify_code 完全一致）—— 这是真正的验证
    from triton_backend import profile as triton_profile, adaptive_rel_tol
    pr = triton_profile(code, prob, timeout_seconds=120, rel_tol=adaptive_rel_tol(prob))
    print(f"triton_profile: compiled={pr.compiled} correct={pr.correct} latency={pr.latency_ms}")
    print(f"  error: {pr.error}")
    # 对比：直接 compare_outputs（自测用，传整个 reference）
    ref_fn, _ = compile_triton(prob.reference)
    torch.manual_seed(42)
    x = torch.randn(1024, 8192, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        ro = ref_fn(x)
        co = fn(x)
    ok, msg = compare_outputs((co,), (ro,), rel_tol=1e-2)
    print(f"compare_outputs(整个reference): {ok} | {msg}")


if __name__ == "__main__":
    asyncio.run(main())
