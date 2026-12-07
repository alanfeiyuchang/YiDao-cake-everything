#!/usr/bin/env python3
"""训练「看照片猜切面材质」的小模型。老师是 xps 上的 Qwen-Image-Edit（yidao_server 的 /interior）：
gen_data.py 让它给一批东西各画了一张切面材质，这里把这些答案压成小模型学得会的形式：

  平均颜色（3 个数） + 纹理反差（1 个数） + 纹理像 K 种样板里的哪一种

K 种样板 = 把老师画的所有材质按「纹理长什么样」（粗细、方向）聚成 K 类，每类挑最居中的一张，
去掉颜色只留明暗起伏，拼成一条图存下来（手机上按 颜色 ×（1 + 反差 × 样板）合成贴图）。

  python train_interior.py <素材目录> <输出.pt> <样板图.png> [--epochs 40] [--cv 4]
"""
import argparse
import glob
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from models import InteriorNet

K = 6
SIDE = 128
BG = 226


def portrait(img, rnd=None):
    """照片 → 跟手机上一样的「证件照」：裁到物体刚好占满、底色统一成浅灰。rnd 给了就加随机变化。"""
    a = np.asarray(img).astype(np.float32)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(edge, axis=0)
    obj = np.abs(a - bg).sum(axis=2) > 40
    ys, xs = np.where(obj)
    if len(xs) < 50:
        return None
    mask = Image.fromarray((obj * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))
    flat = Image.composite(img, Image.new("RGB", img.size, (BG, BG, BG)), mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.14
    if rnd:
        side *= rnd.uniform(0.95, 1.25)
        cx += rnd.uniform(-0.05, 0.05) * side
        cy += rnd.uniform(-0.05, 0.05) * side
    box = tuple(int(v) for v in (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
    out = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (BG, BG, BG))
    out.paste(flat.crop(box), (0, 0))   # PIL 的 crop 出界的地方是黑的，下面补回底色
    pad = Image.new("L", out.size, 0)
    pad.paste(255, (max(-box[0], 0), max(-box[1], 0), min(out.width, img.width - box[0]), min(out.height, img.height - box[1])))
    out = Image.composite(out, Image.new("RGB", out.size, (BG, BG, BG)), pad)
    if rnd:
        if rnd.random() < 0.5:
            out = out.transpose(Image.FLIP_LEFT_RIGHT)
        out = out.rotate(rnd.uniform(-25, 25), resample=Image.BILINEAR, fillcolor=(BG, BG, BG))
        # 手机上东西在照片里只有一百来个像素：先缩小再放大，模拟那种糊。
        small = rnd.choice([40, 56, 72, 96, 128])
        out = out.resize((small, small), Image.BILINEAR)
    out = out.resize((SIDE, SIDE), Image.BILINEAR)
    x = np.asarray(out).astype(np.float32) / 255
    if rnd:
        gain = np.array([rnd.uniform(0.8, 1.2) * rnd.uniform(0.95, 1.05) for _ in range(3)], np.float32)
        x = np.clip(x * gain, 0, 1) ** rnd.uniform(0.85, 1.2)
    return x


def detail(tex):
    """材质图 → 去掉颜色、去掉大范围明暗之后的起伏（均值 0、标准差 1）和反差（起伏 / 平均亮度）。"""
    a = np.asarray(tex.convert("RGB")).astype(np.float32) / 255
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32)
    d = lum - lum.mean()
    std = float(d.std())
    return d / max(std, 1e-4), std / max(float(lum.mean()), 0.05), a.reshape(-1, 3).mean(axis=0)


def descriptor(d):
    """纹理长什么样：四个频段的能量 × 横竖两个方向。"""
    f = np.abs(np.fft.fftshift(np.fft.fft2(d))) ** 2
    n = d.shape[0]
    yy, xx = np.mgrid[-n // 2:n // 2, -n // 2:n // 2]
    r = np.sqrt(xx ** 2 + yy ** 2)
    out = []
    for lo, hi in ((1, 4), (4, 12), (12, 32), (32, 128)):
        band = (r >= lo) & (r < hi)
        out.append(np.log(f[band & (np.abs(xx) >= np.abs(yy))].sum() + 1e-6))
        out.append(np.log(f[band & (np.abs(xx) < np.abs(yy))].sum() + 1e-6))
    v = np.array(out, np.float32)
    return v - v.mean()


def kmeans(x, k, seed=0):
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)]
    for _ in range(50):
        lab = np.argmin(((x[:, None] - c[None]) ** 2).sum(-1), axis=1)
        for j in range(k):
            if (lab == j).any():
                c[j] = x[lab == j].mean(axis=0)
    return lab, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("bank")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bank-only", action="store_true", help="只重新出样板图，不训练")
    ap.add_argument("--cv", type=int, default=4, help="分成几份轮流测")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"   # 模型和素材都很小，CPU 就够；MPS 上这个网络反传会报错
    names = json.load(open(os.path.join(a.data, "objects.json")))
    items = []
    for f in sorted(glob.glob(os.path.join(a.data, "interiors", "*.png"))):
        key = os.path.basename(f)[:-4]
        img = Image.open(os.path.join(a.data, "objects", key + ".jpg")).convert("RGB")
        if portrait(img) is None:
            continue
        d, contrast, mean = detail(Image.open(f))
        items.append({"key": key, "name": names.get(key, "?"), "img": img, "d": d, "contrast": contrast, "mean": mean})
    desc = np.stack([descriptor(it["d"]) for it in items])
    desc = (desc - desc.mean(0)) / (desc.std(0) + 1e-6)
    lab, cent = kmeans(desc, K)
    bank = []
    for j in range(K):
        idx = np.where(lab == j)[0]
        if len(idx) == 0:
            bank.append(np.zeros((256, 256), np.float32))
            continue
        # 代表：离这一类中心最近的几张里，起伏最「均匀」的那张（四阶矩最小）——
        # 老师偶尔会画出一道黑杠、几个亮点，那种图平铺到切面上很扎眼，不能当样板。
        # 也不能是大块的明暗（一道宽条纹）：那种平铺出来一眼就看出是重复的。
        def lowpart(d):
            f = np.abs(np.fft.fft2(d)) ** 2
            n = d.shape[0]
            fy, fx = np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n, indexing="ij")
            return float(f[(fx ** 2 + fy ** 2) < 16].sum() / f.sum())
        near = idx[np.argsort(((desc[idx] - cent[j]) ** 2).sum(-1))[:6]]
        best = near[np.argmin([float((items[i]["d"] ** 4).mean()) + 12 * lowpart(items[i]["d"]) for i in near])]
        # 整类都是这种「光滑、只有大块明暗」的材质（玻璃、塑料瓶）：那就给一张平的，切面光光的更像。
        smooth = lowpart(items[best]["d"]) > 0.25
        bank.append(np.zeros((256, 256), np.float32) if smooth else items[best]["d"])
        if smooth:
            print(f"样板 {j} 用平的（大块明暗占 {lowpart(items[best]['d']) * 100:.0f}%）", flush=True)
        print(f"样板 {j}：{len(idx)} 张，代表 = {items[best]['name']}；有 " + "、".join(sorted({items[i]['name'] for i in idx})[:8]), flush=True)
    # 样板存成一条灰度图：128 = 0，一个标准差 = 40 级。
    strip = np.concatenate([np.clip(128 + 40 * b, 0, 255) for b in bank], axis=1).astype(np.uint8)
    Image.fromarray(strip).save(a.bank)
    for it, l in zip(items, lab):
        it["k"] = int(l)
    if a.bank_only:   # 只重新挑样板（分类不变，所以不用重新训练）
        return

    def target(it):
        return np.concatenate([it["mean"], [min(it["contrast"] * 4, 1.0)]]).astype(np.float32)

    def heuristic(it):
        """不用模型、按表皮颜色凑的老办法（Builder.swift 里 Interior.procedural 用的公式）。"""
        x = portrait(it["img"])
        obj = np.abs(x - BG / 255).sum(axis=2) > 0.16
        skin = x[obj].mean(axis=0) if obj.any() else np.array([0.5, 0.5, 0.5], np.float32)
        gray = skin.mean()
        return (skin * 0.65 + gray * 0.35) * 0.5 + np.array([0.96, 0.94, 0.88], np.float32) * 0.5

    def fit(train, test, epochs, seed=1, every=5):
        """训练一个模型。返回（模型，[(轮数, 测试集颜色差, 样板选对率)…]）。
        素材只有一百多张：骨干的归一化层不动、学习率压得很低，主要学头；靠随机裁剪 / 旋转 / 变糊 / 变色撑数据量。"""
        torch.manual_seed(seed)
        model = InteriorNet(k=K, pretrained=True).to(dev)
        opt = torch.optim.AdamW([{"params": model.features.parameters(), "lr": 2e-5},
                                 {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=1e-2)
        rnd = random.Random(seed)
        train = list(train)
        curve = []
        if test:
            tx = torch.tensor(np.stack([portrait(it["img"]) for it in test])).permute(0, 3, 1, 2).to(dev)
            tt = torch.tensor(np.stack([target(it) for it in test])).to(dev)
            tk = torch.tensor([it["k"] for it in test]).to(dev)
        for ep in range(1, epochs + 1):
            model.train()
            model.features.eval()
            rnd.shuffle(train)
            for i in range(0, len(train), 16):
                batch = train[i:i + 16]
                x = torch.tensor(np.stack([portrait(it["img"], rnd) for it in batch])).permute(0, 3, 1, 2).to(dev)
                t = torch.tensor(np.stack([target(it) for it in batch])).to(dev)
                k = torch.tensor([it["k"] for it in batch]).to(dev)
                y = model(x)
                loss = (4 * F.smooth_l1_loss(y[:, :3].contiguous(), t[:, :3].contiguous(), beta=0.05)
                        + F.l1_loss(y[:, 3].contiguous(), t[:, 3].contiguous()) + 0.3 * F.cross_entropy(y[:, 4:].contiguous(), k))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if test and (ep % every == 0 or ep == epochs):
                model.eval()
                with torch.no_grad():
                    y = model(tx)
                curve.append((ep, float(torch.abs(y[:, :3] - tt[:, :3]).mean()) * 255, float((y[:, 4:].argmax(1) == tk).float().mean())))
        model.eval()
        return model, curve

    # 先看它在「没见过的东西」上到底行不行：按东西的种类分成几份轮流当测试（同一种东西，比如两个苹果，不会一份训练一份测试）。
    kinds = sorted({it["name"] for it in items})
    random.Random(0).shuffle(kinds)
    folds = [set(kinds[i::a.cv]) for i in range(a.cv)]
    curves, olds, rows = [], [], []
    for f, held in enumerate(folds):
        train = [it for it in items if it["name"] not in held]
        test = [it for it in items if it["name"] in held]
        model, curve = fit(train, test, a.epochs)
        curves.append(curve)
        olds.append((np.mean([np.abs(heuristic(it) - it["mean"]).mean() for it in test]) * 255, len(test)))
        with torch.no_grad():
            y = model(torch.tensor(np.stack([portrait(it["img"]) for it in test])).permute(0, 3, 1, 2).to(dev)).cpu().numpy()
        rows += [(it, r) for it, r in zip(test, y)]
        print(f"第 {f + 1}/{a.cv} 份（{len(train)} 张训练，{len(test)} 张测试）：" + "  ".join(f"{ep}轮 {c:.1f}" for ep, c, _ in curve), flush=True)
    n = sum(c for _, c in olds)
    old = sum(v * c for v, c in olds) / n
    best = None
    for j in range(len(curves[0])):
        color = sum(curves[f][j][1] * olds[f][1] for f in range(a.cv)) / n
        acc = sum(curves[f][j][2] * olds[f][1] for f in range(a.cv)) / n
        print(f"{curves[0][j][0]:3d} 轮：没见过的东西上颜色离老师平均差 {color:.1f}/255，纹理样板选对 {acc * 100:.0f}%", flush=True)
        if best is None or color < best[1]:
            best = (curves[0][j][0], color, acc)
    print(f"没见过的东西上（{n} 张，轮流测），切面颜色离老师的平均差：老办法 {old:.1f}/255 → 小模型 {best[1]:.1f}/255（{best[0]} 轮）", flush=True)
    rnd = random.Random(5)
    for it, row in rnd.sample(rows, min(20, len(rows))):
        print(f"  {it['name']:<22} 老师 {np.round(it['mean'] * 255).astype(int)}  小模型 {np.round(row[:3] * 255).astype(int)}  老办法 {np.round(heuristic(it) * 255).astype(int)}", flush=True)

    # 最后用全部素材、按上面挑出来的轮数训练要装进手机的那个。
    model, _ = fit(items, [], best[0])
    torch.save({"state": model.state_dict(), "k": K}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
