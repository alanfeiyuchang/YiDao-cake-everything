"""手机上那套生成流程的「标准答案」：只用 numpy + 四个 Core ML 模型（不碰 PyTorch），手机端的 Swift 照着这个写、对着这个核。

    抠好的透明底方图 → 居中留边、垫白底、缩到 518 → enc → 5 步采样（dit）→ vae → 任意点问里外（geo）

用法： gen.py 抠图.png 输出前缀 [种子=1] [步数=5] [格数=64]
写出：前缀.npz（形状特征 feats、粗格子上的值 grid）、前缀.obj（粗格子直接出的网格，自己的坐标：y 朝上，正面朝 +z）
"""
import os
import sys
import time

import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/yidao-od/ml")
SIDE, LATENTS, QUERIES = 518, 512, 16384
BOX = 1.01          # 生成模型活动的范围：每个轴 -1.01 ~ 1.01
BORDER = 0.15
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
SCALE = 1.0188137142395404      # 潜变量的缩放（已经做进 vae 模型里了，这里只是备忘）
_models = {}


def model(name, units="gpu"):
    import coremltools as ct
    if name not in _models:
        u = {"gpu": ct.ComputeUnit.CPU_AND_GPU, "all": ct.ComputeUnit.ALL, "cpu": ct.ComputeUnit.CPU_ONLY}[units]
        _models[name] = ct.models.MLModel(f"{ROOT}/{name}.mlpackage", compute_units=u)
    return _models[name]


def prepare(rgba):
    """透明底的图 → [1,3,518,518]。物体的外接框放大到占边长的 85%，居中，垫白底。"""
    a = np.asarray(rgba.convert("RGBA"))
    ys, xs = np.nonzero(a[..., 3])
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h, w = y1 - y0, x1 - x0
    k = SIDE * (1 - BORDER) / max(h, w)
    h2, w2 = max(int(h * k), 1), max(int(w * k), 1)
    crop = Image.fromarray(a[y0:y1, x0:x1], "RGBA").resize((w2, h2), Image.LANCZOS)
    c = np.asarray(crop).astype(np.float32)
    out = np.full((SIDE, SIDE, 3), 255, np.float32)
    oy, ox = (SIDE - h2) // 2, (SIDE - w2) // 2
    al = c[..., 3:] / 255
    out[oy:oy + h2, ox:ox + w2] = c[..., :3] * al + 255 * (1 - al)
    x = (out / 255 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32), out.astype(np.uint8)


def sample(cond, seed=1, steps=5, guidance=5.0, note=None):
    """一致性流匹配：时刻从 0 走到 1，每步 x += Δσ · 速度。steps 步要跑 steps 次 dit。"""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((1, LATENTS, 64)).astype(np.float32)
    # 官方的时刻表：1000 档里等间隔取，5 步是 0、199/999、399/999、599/999、799/999，最后到 1
    sig = [max(i * 1000 / steps - 1, 0) / 999 for i in range(steps)] + [1.0]
    for i in range(steps):
        v = model("dit").predict({"x": x, "t": np.array([sig[i]], np.float32), "cond": cond, "guidance": np.array([guidance], np.float32)})["out"]
        x = x + (sig[i + 1] - sig[i]) * v
    return x


def query(feats, pts):
    """pts [N,3]（生成模型自己的坐标）→ 每个点的值：正 = 在里面。"""
    out = np.empty(len(pts), np.float32)
    for s in range(0, len(pts), QUERIES):
        q = np.zeros((1, QUERIES, 3), np.float32)
        n = min(QUERIES, len(pts) - s)
        q[0, :n] = pts[s:s + n]
        out[s:s + n] = model("geo").predict({"queries": q, "feats": feats})["out"][0, :n, 0]
    return out


def grid_points(n):
    ax = np.linspace(-BOX, BOX, n + 1, dtype=np.float32)
    return np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3), ax


def generate(png, seed=1, steps=5, n=64, note=print):
    t = [time.time()]
    lap = lambda: (t.append(time.time()), t[-1] - t[-2])[1]
    image, shown = prepare(Image.open(png))
    cond = model("enc").predict({"image": image})["out"]
    a = lap()
    x = sample(cond, seed, steps)
    b = lap()
    feats = model("vae").predict({"latents": x})["out"]
    c = lap()
    pts, ax = grid_points(n)
    g = query(feats, pts).reshape(n + 1, n + 1, n + 1)
    d = lap()
    note(f"看图 {a:.2f} 秒，采样 {steps} 步 {b:.2f} 秒，解码 {c:.2f} 秒，粗格子 {n + 1}³ 个点 {d:.2f} 秒；里面占 {(g > 0).mean() * 100:.1f}%，值的范围 {g.min():.2f} ~ {g.max():.2f}")
    return feats, g, ax, shown


def main():
    png, out = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 64
    feats, g, ax, shown = generate(png, seed, steps, n)
    np.savez(out + ".npz", feats=feats, grid=g)
    Image.fromarray(shown).save(out + ".in.png")
    from skimage import measure
    V, F, _, _ = measure.marching_cubes(g, 0.0, spacing=(ax[1] - ax[0],) * 3)
    V += ax[0]
    with open(out + ".obj", "w") as f:
        f.write("".join(f"v {a:.5f} {b:.5f} {c:.5f}\n" for a, b, c in V) + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))
    print(f"{out}.obj：{len(V)} 个顶点，{len(F)} 个三角形")


if __name__ == "__main__":
    main()
