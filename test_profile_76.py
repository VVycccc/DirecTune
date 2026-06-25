"""自测：复用 76 题已存的 coder_code 直接调 run_profile，验证 PATH 修复 + profile 链路。
不重新生成（省 ~150K token）。"""
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/wangyichen/accelopt-triton")
sys.path.insert(0, "/home/wangyichen/akg/akg_agents/python")

# 修 PATH（forge bin）+ 桥接模型（同 akg_compare_test.bridge_model_config）
forge_bin = str(Path(sys.executable).parent)
os.environ["PATH"] = forge_bin + os.pathsep + os.environ.get("PATH", "")
import yaml
mf = (yaml.safe_load(open(ROOT / "config.yaml")).get("model_frontend")
      or yaml.safe_load(open(ROOT / "config.yaml")).get("model"))
for k in ("AIKG_BASE_URL", "AIKG_API_KEY", "AIKG_MODEL_NAME",
          "AKG_AGENTS_BASE_URL", "AKG_AGENTS_API_KEY", "AKG_AGENTS_MODEL_NAME"):
    os.environ[k] = ""
os.environ["AIKG_BASE_URL"] = mf["url"]
os.environ["AIKG_API_KEY"] = mf["api_key"]
os.environ["AIKG_MODEL_NAME"] = mf["model"]
os.environ["AKG_AGENTS_BASE_URL"] = mf["url"]
os.environ["AKG_AGENTS_API_KEY"] = mf["api_key"]
os.environ["AKG_AGENTS_MODEL_NAME"] = mf["model"]

from akg_agents.op.verifier.kernel_verifier import KernelVerifier
from akg_agents.core.worker.manager import get_worker_manager, register_local_worker
from akg_agents.op.config.config_validator import load_config
from akg_compare_test import extract_akg_task_desc


async def main():
    akg = json.load(open(ROOT / "output/compare_selftest/76_Gemm_Add_ReLU/akg.json"))
    coder_code = akg["coder_code"]
    prob = json.load(open(ROOT / "problems/kb_level2/76_Gemm_Add_ReLU.json"))
    task_desc = extract_akg_task_desc(prob["reference"])
    log_dir = str(ROOT / "output/compare_selftest/76_Gemm_Add_ReLU/profile_test")
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    print(f"coder_code: {len(coder_code)} chars, task_desc: {len(task_desc)} chars")

    await register_local_worker([0], backend="cuda", arch="a100")
    config = load_config("triton_cuda", backend="cuda")
    config["log_dir"] = log_dir
    verifier = KernelVerifier(
        op_name="akg_76_test", framework_code=task_desc, task_id="0",
        framework="torch", dsl="triton_cuda", backend="cuda", arch="a100",
        config=config, bench_type="kernelbench",
    )
    wm = get_worker_manager()
    worker = await wm.select(backend="cuda", arch="a100")
    verifier.worker = worker
    try:
        res = await verifier.run_profile(
            task_info={"coder_code": coder_code}, current_step=0, device_id=-1,
            profile_settings={"run_times": 50, "warmup_times": 5},
        )
        print("profile_res:", json.dumps(
            {k: res.get(k) for k in ("gen_time", "base_time", "speedup")}, default=str))
        print(f"→ gen={res.get('gen_time')} us, base={res.get('base_time')} us, speedup={res.get('speedup')}")
    finally:
        await wm.release(worker)


if __name__ == "__main__":
    asyncio.run(main())
