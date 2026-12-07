"""把 Hunyuan3D-2mini-turbo 拆成四个 Core ML 模型（手机上依次跑）：

  enc  抠好的图 [1,3,518,518]（已减均值除方差）→ 图像特征 [1,1370,1536]
  dit  带噪潜变量 [1,512,64] + 时刻 + 图像特征 → 速度 [1,512,64]（每步跑一次，共 5 步）
  vae  潜变量 [1,512,64] → 形状特征 [1,512,1024]（只跑一次）
  geo  查询点 [1,N,3] + 形状特征 → 每个点在里面还是外面 [1,N,1]

用法： convert.py enc|dit|vae|geo|all [输出目录]      （默认 ~/yidao-od/ml）
每个模型转完都拿同一份随机输入和 PyTorch 对一遍数。
"""
import os
import sys
import time

import numpy as np
import torch

import hy

QUERIES = 16384  # geo 一次查这么多个点


class Enc(torch.nn.Module):
    """DINOv2-giant，输入边长固定 518（正好是它训练时的 37x37 格，位置编码不用插值）。"""

    def __init__(self, pipe):
        super().__init__()
        self.m = pipe.conditioner.main_image_encoder.model

    def forward(self, image):
        m, e = self.m, self.m.embeddings
        heads = m.config.num_attention_heads
        x = e.patch_embeddings.projection(image).flatten(2).transpose(1, 2)
        x = torch.cat([e.cls_token, x], dim=1) + e.position_embeddings
        split = lambda t: t.unflatten(-1, (heads, -1)).transpose(1, 2)
        for layer in m.encoder.layer:
            h = layer.norm1(x)
            a = layer.attention.attention
            h = torch.nn.functional.scaled_dot_product_attention(split(a.query(h)), split(a.key(h)), split(a.value(h)))
            h = layer.attention.output.dense(h.transpose(1, 2).flatten(2))
            x = x + h * layer.layer_scale1.lambda1
            h = layer.mlp.weights_in(layer.norm2(x))
            h1, h2 = h.chunk(2, dim=-1)
            h = layer.mlp.weights_out(torch.nn.functional.silu(h1) * h2)
            x = x + h * layer.layer_scale2.lambda1
        return m.layernorm(x)


class DiT(torch.nn.Module):
    def __init__(self, pipe):
        super().__init__()
        self.m = pipe.model

    def forward(self, x, t, cond, guidance):
        return self.m(x, t, {"main": cond}, guidance=guidance)


class VAE(torch.nn.Module):
    def __init__(self, pipe):
        super().__init__()
        self.m = pipe.vae

    def forward(self, latents):
        return self.m(latents / self.m.scale_factor)


class Geo(torch.nn.Module):
    """普通的交叉注意力（官方的 FlashVDM 省算法是在它上面挑一部分潜变量，结果近似相同）。"""

    def __init__(self, pipe):
        super().__init__()
        self.m = pipe.vae.geo_decoder
        self.embed = pipe.vae.fourier_embedder

    def forward(self, queries, feats):
        g = self.m
        q = g.query_proj(self.embed(queries))
        lat = g.latents_proj(feats) if g.downsample_ratio != 1 else feats
        x = g.cross_attn_decoder(q, lat)
        if g.enable_ln_post:
            x = g.ln_post(x)
        return g.output_proj(x)


def plain_rearrange(x, pattern, **kw):
    """einops 在记录计算图时会留下一堆动态形状运算，Core ML 转不了；这里换成写死的等价写法。"""
    if pattern == "B H L D -> B L (H D)":
        return x.permute(0, 2, 1, 3).flatten(2)
    if pattern == "B L (K H D) -> K B H L D":
        return x.unflatten(-1, (kw["K"], kw["H"], -1)).permute(2, 0, 3, 1, 4)
    raise ValueError(pattern)


def samples(name):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)
    if name == "enc":
        return {"image": r(1, 3, hy.SIDE, hy.SIDE)}
    if name == "dit":
        return {"x": r(1, hy.LATENTS, 64), "t": torch.tensor([0.5]), "cond": r(1, hy.TOKENS, 1536) * 2, "guidance": torch.tensor([5.0])}
    if name == "vae":
        return {"latents": r(1, hy.LATENTS, 64)}
    return {"queries": torch.rand(1, QUERIES, 3, generator=g) * 2 - 1, "feats": r(1, hy.LATENTS, 1024)}


def build(name, pipe):
    m = {"enc": Enc, "dit": DiT, "vae": VAE, "geo": Geo}[name](pipe)
    if name == "dit":
        import hy3dgen.shapegen.models.denoisers.hunyuan3ddit as mod
        mod.rearrange = plain_rearrange
    if name == "geo":
        from hy3dgen.shapegen.models.autoencoders.attention_processors import CrossAttentionProcessor
        pipe.vae.geo_decoder.set_cross_attention_processor(CrossAttentionProcessor())
    return m.float().eval()


def convert(name, pipe, out):
    import coremltools as ct

    model = build(name, pipe)
    feed = samples(name)
    with torch.no_grad():
        ref = model(*feed.values()).numpy()
        if name == "enc":
            official = pipe.conditioner.main_image_encoder.model.float()(feed["image"]).last_hidden_state.numpy()
            print(f"[enc] 手写的前向和官方的差 {np.abs(official - ref).max():.5f}", flush=True)
        t0 = time.time()
        traced = torch.jit.trace(model, tuple(feed.values()), check_trace=False)
    print(f"[{name}] 记录计算图 {time.time() - t0:.0f} 秒", flush=True)
    t0 = time.time()
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name=k, shape=tuple(v.shape)) for k, v in feed.items()],
        outputs=[ct.TensorType(name="out")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
    )
    path = f"{out}/{name}.mlpackage"
    ml.save(path)
    print(f"[{name}] 转换 {time.time() - t0:.0f} 秒 → {path}", flush=True)
    got = ml.predict({k: v.numpy() for k, v in feed.items()})["out"]
    err = np.abs(got - ref)
    print(f"[{name}] 和 PyTorch 对数：最大差 {err.max():.4f}，平均差 {err.mean():.5f}，数值范围 ±{np.abs(ref).max():.2f}，"
          f"相关 {np.corrcoef(got.ravel(), ref.ravel())[0, 1]:.6f}", flush=True)
    np.savez(f"{out}/{name}.check.npz", ref=ref, **{k: v.numpy() for k, v in feed.items()})


def main():
    which = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else hy.ROOT + "/ml"
    os.makedirs(out, exist_ok=True)
    pipe = hy.load(device="cpu", dtype=torch.float32)
    for name in ["enc", "dit", "vae", "geo"] if which == "all" else which.split(","):
        convert(name, pipe, out)


if __name__ == "__main__":
    main()
