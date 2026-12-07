"""两个蒸馏出来的小模型的结构。训练（train_*.py）和转 CoreML（convert.py）共用。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class TableNet(nn.Module):
    """补桌面上的洞。输入 4 通道 256×256：RGB（洞里填的是洞外的平均色）+ 遮罩（1 = 洞）；输出补好的 RGB。
    带跳连的小 U-Net，没有归一化层（CoreML 上省事）。最深一层加空洞卷积和「整张图的平均特征」，
    这样洞中间也知道这张桌子大体是什么颜色、什么走向。约 250 万参数。"""

    def __init__(self, base=32, depth=4):
        super().__init__()
        mult = [1, 2, 4, 6, 8][: depth + 1]
        c = [base * m for m in mult]
        self.depth = depth
        self.enc = nn.ModuleList([block(4, c[0])] + [block(c[i], c[i + 1]) for i in range(depth)])
        self.mid = nn.Sequential(
            nn.Conv2d(c[-1], c[-1], 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(c[-1], c[-1], 3, padding=4, dilation=4), nn.ReLU(inplace=True))
        self.ctx = nn.Sequential(nn.Conv2d(c[-1], c[-1], 1), nn.ReLU(inplace=True))
        self.mid2 = block(c[-1], c[-1])
        self.dec = nn.ModuleList([block(c[i + 1] + c[i], c[i]) for i in range(depth - 1, -1, -1)])
        self.out = nn.Conv2d(c[0], 3, 3, padding=1)

    def forward(self, x):
        skips = []
        h = x
        for i, e in enumerate(self.enc):
            if i > 0:
                h = F.avg_pool2d(h, 2)
            h = e(h)
            skips.append(h)
        h = self.mid(h)
        h = self.mid2(h + self.ctx(h.mean(dim=(2, 3), keepdim=True)))
        for i, d in enumerate(self.dec):
            h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
            h = d(torch.cat([h, skips[self.depth - 1 - i]], dim=1))
        m = x[:, 3:4]
        rgb = (x[:, :3] + self.out(h)).clamp(0, 1)
        return x[:, :3] * (1 - m) + rgb * m


class InteriorNet(nn.Module):
    """看一样东西的照片（浅灰底，128×128，0…1 的 RGB），猜它切开之后里面的材质：
    输出 [平均颜色 3 个数, 纹理反差 1 个数, 属于 K 种纹理样板里哪一种的打分 K 个数]。
    骨干是 ImageNet 上训好的 MobileNetV3-small（它本来就认得苹果、盒子、罐子），只换了头。"""

    def __init__(self, k=8, pretrained=False):
        super().__init__()
        import torchvision
        weights = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        net = torchvision.models.mobilenet_v3_small(weights=weights)
        self.features = net.features
        # 头除了骨干的特征，还直接拿到「这东西表皮的平均颜色」（3 个数）：素材只有一百多张，
        # 让它从表皮颜色出发去改，比凭空猜颜色稳。
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(576 + 3, 128), nn.Hardswish(), nn.Dropout(0.3), nn.Linear(128, 4 + k))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        h = self.features((x - self.mean) / self.std).mean(dim=(2, 3))
        # 不是底色（浅灰 0.886）的像素算「东西」。
        obj = ((x - 0.886).abs().sum(dim=1, keepdim=True) > 0.16).float()
        skin = (x * obj).mean(dim=(2, 3)) / (obj.mean(dim=(2, 3)) + 1e-4)   # 用平均不用求和：半精度下数不会太大
        y = self.head(torch.cat([h, skin], dim=1))
        return torch.cat([torch.sigmoid(y[:, :4]), y[:, 4:]], dim=1)
