#!/usr/bin/env python3
"""训练好的两个小模型 → CoreML（fp16）。
  python convert.py table table.pt TableNet.mlpackage
  python convert.py interior interior.pt InteriorNet.mlpackage
"""
import sys

import coremltools as ct
import numpy as np
import torch

from models import InteriorNet, TableNet

kind, src, dst = sys.argv[1:4]
ck = torch.load(src, map_location="cpu")
if kind == "table":
    m = TableNet(base=ck["base"])
    ex = torch.zeros(1, 4, 256, 256)
else:
    m = InteriorNet(k=ck["k"])
    ex = torch.zeros(1, 3, 128, 128)
m.load_state_dict(ck["state"])
m.eval()
traced = torch.jit.trace(m, ex)
ml = ct.convert(traced, inputs=[ct.TensorType(name="x", shape=ex.shape, dtype=np.float32)],
                outputs=[ct.TensorType(name="y", dtype=np.float32)],
                minimum_deployment_target=ct.target.iOS17, compute_precision=ct.precision.FLOAT16)
ml.save(dst)
print("saved", dst)
