"""手机端精修实验的公共部分：从本地权重装 Hunyuan3D-2mini-turbo，输入改成 518 像素。
环境在 ~/yidao-od（venv、hy3d 源码、w/ 权重），不进仓库。"""
import os, sys, torch
ROOT = os.path.expanduser("~/yidao-od")
os.environ.setdefault("HY3DGEN_MODELS", ROOT + "/hf")
os.makedirs(ROOT + "/hf/tencent", exist_ok=True)
if not os.path.exists(ROOT + "/hf/tencent/Hunyuan3D-2mini"):
    os.symlink(ROOT + "/w", ROOT + "/hf/tencent/Hunyuan3D-2mini")
sys.path.insert(0, ROOT + "/hy3d")
SIDE = 518          # 原版 1022（5330 个图像 token）；518 = 1370 个，质量看不出差别，算力少四倍多
TOKENS = (SIDE // 14) ** 2 + 1
LATENTS = 512


def load(device="mps", dtype=torch.float16, side=SIDE):
    from torchvision import transforms
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2mini", subfolder="hunyuan3d-dit-v2-mini-turbo", use_safetensors=True, variant="fp16", device=device, dtype=dtype)
    pipe.enable_flashvdm()
    enc = pipe.conditioner.main_image_encoder
    enc.transform = transforms.Compose([transforms.Resize(side, transforms.InterpolationMode.BILINEAR, antialias=True), transforms.CenterCrop(side), transforms.Normalize(mean=enc.mean, std=enc.std)])
    enc.num_patches = (side // 14) ** 2 + (1 if enc.use_cls_token else 0)
    pipe.image_processor.size = side
    return pipe
