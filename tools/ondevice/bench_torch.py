"""Mac 上用 PyTorch（MPS）跑一遍，分段计时：看 Apple 芯片的 GPU 上大概什么量级。用法：bench_torch.py 抠图.png [输出.glb]"""
import sys, time, torch
from PIL import Image
import hy
pipe = hy.load()
T = {}
def sync():
    torch.mps.synchronize()
def timed(mod, name):
    f = mod.forward
    def g(*a, **k):
        sync(); t = time.time(); r = f(*a, **k); sync()
        T[name] = T.get(name, 0) + time.time() - t
        return r
    mod.forward = g
timed(pipe.conditioner.main_image_encoder, "图像编码"); timed(pipe.model, "DiT")
im = Image.open(sys.argv[1]).convert("RGBA")
for rep in range(3):
    T.clear(); sync(); t0 = time.time()
    mesh = pipe(image=im, num_inference_steps=5, octree_resolution=256, num_chunks=20000, generator=torch.manual_seed(1), output_type="trimesh")[0]
    sync(); dt = time.time() - t0
    print(f"第 {rep} 遍：共 {dt:.2f} 秒 = 图像编码 {T['图像编码']:.2f} + DiT（5 步）{T['DiT']:.2f} + 解码取网格 {dt - T['图像编码'] - T['DiT']:.2f}", flush=True)
if len(sys.argv) > 2:
    mesh.export(sys.argv[2])
