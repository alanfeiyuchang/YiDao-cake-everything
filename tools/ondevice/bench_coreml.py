"""四个 Core ML 模型在这台 Mac 上各要多久。用法： bench_coreml.py [gpu|all|cpu] [模型名,…]"""
import sys, time, os
import numpy as np
import coremltools as ct

units = {"gpu": ct.ComputeUnit.CPU_AND_GPU, "all": ct.ComputeUnit.ALL, "cpu": ct.ComputeUnit.CPU_ONLY}[sys.argv[1] if len(sys.argv) > 1 else "gpu"]
names = sys.argv[2].split(",") if len(sys.argv) > 2 else ["enc", "dit", "vae", "geo"]
root = os.path.expanduser("~/yidao-od/ml")
total = 0
for name in names:
    chk = np.load(f"{root}/{name}.check.npz")
    feed = {k: chk[k] for k in chk.files if k != "ref"}
    t0 = time.time(); m = ct.models.MLModel(f"{root}/{name}.mlpackage", compute_units=units); load = time.time() - t0
    ts = []
    for _ in range(4):
        t0 = time.time(); out = m.predict(feed)["out"]; ts.append(time.time() - t0)
    best = min(ts[1:]); total += best * (5 if name == "dit" else 1)
    print(f"{name}: 装入 {load:.1f} 秒，第一次 {ts[0]:.2f}，之后 {best:.3f} 秒，和 PyTorch 相关 {np.corrcoef(out.ravel(), chk['ref'].ravel())[0,1]:.5f}", flush=True)
    del m
print(f"合计（dit 算 5 步）{total:.2f} 秒")
