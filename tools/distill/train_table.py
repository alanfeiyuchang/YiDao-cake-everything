#!/usr/bin/env python3
"""训练「补桌面」的小模型。素材是 gen_data.py 让 FLUX 画的一批俯视桌面照片：
随机裁一块、随机挖几个像「东西压着的地方 + 影子」那样的洞，让小模型把洞补回去——正确答案就是原图。

  python train_table.py <素材目录> <输出.pt> [--iters 6000]
"""
import argparse
import glob
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageDraw, ImageFilter

from models import TableNet

S = 256


def random_mask(rnd):
    """1 = 洞。一到三个东西：每个是一个转过角度的椭圆 / 圆角方块（脚印），旁边拖一片影子。"""
    m = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(m)
    for _ in range(rnd.choice([1, 1, 1, 2, 2, 3])):
        cx, cy = rnd.uniform(60, S - 60), rnd.uniform(60, S - 60)
        rx, ry = rnd.uniform(18, 62), rnd.uniform(18, 62)
        layer = Image.new("L", (S, S), 0)
        ld = ImageDraw.Draw(layer)
        if rnd.random() < 0.5:
            ld.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
        else:
            ld.rounded_rectangle([cx - rx, cy - ry, cx + rx, cy + ry], radius=rnd.uniform(2, 14), fill=255)
        # 影子：往一个方向挪一点再画一遍。
        a = rnd.uniform(0, 6.283)
        for t in (0.35, 0.7, 1.0):
            sx, sy = np.cos(a) * rx * t * rnd.uniform(0.3, 1.0), np.sin(a) * ry * t * rnd.uniform(0.3, 1.0)
            ld.ellipse([cx - rx + sx, cy - ry + sy, cx + rx + sx, cy + ry + sy], fill=255)
        layer = layer.rotate(rnd.uniform(0, 180), center=(cx, cy))
        m = Image.fromarray(np.maximum(np.asarray(m), np.asarray(layer)))
    return (np.asarray(m.filter(ImageFilter.MaxFilter(3))) > 127).astype(np.float32)


def sample(images, rnd):
    img = rnd.choice(images)
    w, h = img.size
    s = rnd.randint(256, min(w, h, 900))
    x, y = rnd.randint(0, w - s), rnd.randint(0, h - s)
    crop = img.crop((x, y, x + s, y + s)).resize((S, S), Image.LANCZOS)
    if rnd.random() < 0.5:
        crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
    crop = crop.rotate(rnd.choice([0, 90, 180, 270]))
    a = np.asarray(crop).astype(np.float32) / 255
    # 手机拍出来的桌面贴图没这么清楚：随机糊一点、亮暗和色温随机偏一点。
    if rnd.random() < 0.6:
        a = np.asarray(crop.filter(ImageFilter.GaussianBlur(rnd.uniform(0.3, 1.6)))).astype(np.float32) / 255
    a = np.clip(a * np.array([rnd.uniform(0.75, 1.2) * rnd.uniform(0.94, 1.06) for _ in range(3)], np.float32), 0, 1)
    a = a ** rnd.uniform(0.8, 1.25)
    return a.astype(np.float32), random_mask(rnd)


def make_input(y, m):
    """y: B×3×H×W，m: B×1×H×W（1 = 洞）。洞里填洞外的平均色。手机上也是这么喂的。"""
    known = 1 - m
    mean = (y * known).sum(dim=(2, 3), keepdim=True) / known.sum(dim=(2, 3), keepdim=True).clamp(min=1)
    return torch.cat([y * known + mean * m, m], dim=1)


class VGG(torch.nn.Module):
    def __init__(self):
        super().__init__()
        f = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.DEFAULT).features.eval()
        self.parts = torch.nn.ModuleList([f[:4], f[4:9], f[9:16]])
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        h = (x - self.mean) / self.std
        out = []
        for p in self.parts:
            h = p(h)
            out.append(h)
        return out


def gram(f):
    b, c, h, w = f.shape
    f = f.reshape(b, c, h * w)
    return f @ f.transpose(1, 2) / (c * h * w)


def psnr_hole(a, b, m):
    mse = (((a - b) ** 2) * m).sum() / (m.sum() * 3).clamp(min=1)
    return float(-10 * torch.log10(mse))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--base", type=int, default=32)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    files = sorted(glob.glob(os.path.join(a.data, "tables", "*.jpg")))
    images = [Image.open(f).convert("RGB") for f in files]
    # 每 10 张留 1 张不参加训练，用来看补得怎么样。
    test = [im for i, im in enumerate(images) if i % 10 == 9]
    train = [im for i, im in enumerate(images) if i % 10 != 9]
    print(f"{len(train)} 张训练，{len(test)} 张测试", flush=True)
    rnd = random.Random(0)
    trnd = random.Random(123)
    tests = [sample(test, trnd) for _ in range(96)]
    ty = torch.tensor(np.stack([t[0] for t in tests])).permute(0, 3, 1, 2).to(dev)
    tm = torch.tensor(np.stack([t[1] for t in tests]))[:, None].to(dev)

    model = TableNet(base=a.base).to(dev)
    print(f"参数 {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)
    vgg = VGG().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=6e-4, total_steps=a.iters, pct_start=0.05)
    t0 = time.time()
    for it in range(1, a.iters + 1):
        batch = [sample(train, rnd) for _ in range(a.batch)]
        y = torch.tensor(np.stack([b[0] for b in batch])).permute(0, 3, 1, 2).to(dev)
        m = torch.tensor(np.stack([b[1] for b in batch]))[:, None].to(dev)
        out = model(make_input(y, m))
        l1 = (torch.abs(out - y) * m).sum() / (m.sum() * 3).clamp(min=1)
        fo, fy = vgg(out), vgg(y)
        perc = sum(F.l1_loss(p, q) for p, q in zip(fo, fy))
        style = sum(F.l1_loss(gram(p), gram(q)) for p, q in zip(fo, fy))
        loss = l1 + 0.08 * perc + 60 * style
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 500 == 0 or it == a.iters:
            model.eval()
            with torch.no_grad():
                x = make_input(ty, tm)
                p = torch.cat([model(x[i:i + 16]) for i in range(0, len(x), 16)])
                base = psnr_hole(x[:, :3], ty, tm)
                mine = psnr_hole(p, ty, tm)
            model.train()
            print(f"{it:5d} loss {loss.item():.4f}（l1 {l1.item():.4f} perc {perc.item():.3f} style {style.item() * 60:.4f}）"
                  f" | 测试集洞里 PSNR：只填平均色 {base:.2f} dB → 模型 {mine:.2f} dB | {time.time() - t0:.0f}s", flush=True)
    torch.save({"state": model.state_dict(), "base": a.base}, a.out)
    # 存一张对照图：上 = 喂进去的，中 = 模型补的，下 = 原图。
    model.eval()
    with torch.no_grad():
        x = make_input(ty[:8], tm[:8])
        p = model(x)
    rows = [torch.cat(list(t), dim=2) for t in (x[:, :3], p, ty[:8])]
    sheet = (torch.cat(rows, dim=1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(sheet).save(os.path.splitext(a.out)[0] + "_test.jpg", quality=90)
    print("saved", a.out)


if __name__ == "__main__":
    main()
