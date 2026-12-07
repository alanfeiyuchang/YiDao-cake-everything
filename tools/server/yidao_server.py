#!/usr/bin/env python3
"""「一刀」的高质量档：手机扫完之后，把手机自己猜不好的两样东西交给这台机器画。

  POST /interior   请求体 = 一样东西的照片（抠出来的小图，JPEG / PNG）
                   回 512x512 PNG：把它切开之后「里面」的材质贴图，四边能接上（可以平铺）。
  POST /table      请求体 = 俯视的桌面图，RGBA PNG，alpha = 0 的地方是被东西挡住、没拍到的
                   回同样大小的 RGB PNG：挡住的地方按桌面的纹理接着画出来。
  GET  /health     回 ok

  POST /refine              请求体 = 手机打的包（照片 + 抠图 + 主物件的范围，格式见 App 里的 Refine.swift）
                            回 {"id": 任务号}；任务在后台跑（refine_job.py：8189 上的 TRELLIS.2 生成细节，再和手机的模型取交集）。
                            同一时间只跑一个，新的来了旧的停掉。
                            手机一扫完就先交包（这时它自己的模型还没建好），生成和手机建模同时进行；
                            包里直接带着 hull.bin 也行（那就不等下面这一步）。
  POST /refine/<id>/hull    手机的模型建好了，补交上来（二进制网格）。生成完了就等它，等到了才对齐、合成。
  POST /refine/<id>/cancel  不要了（手机发现主物件是个方盒子，或者用户重新扫了）。
  GET  /refine/<id>         回 {"state": running / done / failed, "stage": 做到哪了, "note": 说明}
  GET  /refine/<id>/mesh    done 之后取网格（二进制：[顶点数 u32][三角形数 u32][xyz float32…][abc int32…]）

自己不装模型：用这台机器上已经在跑的 ComfyUI（127.0.0.1:8188）里的 Qwen-Image-Edit 2511 + 8 步 Lightning，
跟 thirdeye-predict 用的是同一套，所以不多占显存，也不用动别的服务。

  ~/ComfyUI/venv/bin/python yidao_server.py --port 8790
  ~/ComfyUI/venv/bin/python yidao_server.py --interior crop.png out.png     # 不起服务，单跑一张
  ~/ComfyUI/venv/bin/python yidao_server.py --table table.png out.png
"""
import argparse
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, ImageFilter

COMFY = "http://127.0.0.1:8188"

MODELS = {
    "unet": "qwen_image_edit_2511_fp8mixed.safetensors",
    "clip": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
    "vae": "qwen_image_vae.safetensors",
    "lora": "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
}

# 试下来的经验：
# 1. 这个模型不肯直接画「一整张匀的材质」，画的总是「在原位把东西切开」——那就顺着它，材质从出图里取（见 interior()）。
# 2. 提示词里不要举例子（「面包是面包芯、水果是果肉…」）：举了它就照着例子画，巧克力、肥皂切开都成了面包芯。
#    只说「露出它真正的内部材质和颜色」，它自己认得出是什么东西。
INTERIOR_PROMPT = (
    "Cut the object in this photo cleanly in half with a very sharp knife, and show the flat cut face "
    "turned straight toward the camera, exposing what this specific object is really made of inside: "
    "its true inner material, in its true color. "
    "The cut face is large and fills the same area the object fills now. "
    "Keep the object in the same place and at the same size, keep the same plain background, "
    "soft even lighting, photorealistic, no knife, no hands, no text."
)

# 桌面：挡住的地方先用周围的颜色糊上，再让模型把糊的地方画清楚（跟 thirdeye-predict 一个思路，
# 留纯灰的话模型会把灰当成内容，或者在洞里摆一件自己想出来的东西）。
TABLE_PROMPT = (
    "This is a photo of a table top seen from directly above. "
    "Some parts of it are blurry smooth color smears with no detail: things that stood there were removed. "
    "Redraw only the blurry parts as a sharp, photorealistic continuation of the same table surface: "
    "the same material and color, the same wood grain or pattern at the same scale, "
    "and any lines, seams or stripes continue straight through. "
    "The table is completely empty: do not add any objects, do not add shadows or stains. "
    "Keep the same lighting. Do not change the sharp parts."
)

gpu_lock = threading.Lock()


def http(method, path, data=None, headers=None, timeout=600):
    req = urllib.request.Request(COMFY + path, data=data, method=method, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def png_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def upload(image, name):
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{name}"\r\n'
        "Content-Type: image/png\r\n\r\n"
    ).encode() + png_bytes(image) + (
        f"\r\n--{boundary}\r\n"
        'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
        f"--{boundary}--\r\n"
    ).encode()
    reply = http("POST", "/upload/image", body,
                 {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return json.loads(reply)["name"]


def workflow(prompt, image_name, mask_name, seed, megapixels):
    """mask_name 为 None = 整张重画（只拿原图当参考）；否则只在遮罩里画。"""
    m = MODELS
    scale = {"upscale_method": "lanczos", "megapixels": megapixels, "resolution_steps": 16}
    w = {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": m["clip"], "type": "qwen_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "4": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["1", 0], "lora_name": m["lora"], "strength_model": 1.0}},
        "5": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["4", 0], "shift": 3.0}},
        "6": {"class_type": "CFGNorm", "inputs": {"model": ["5", 0], "strength": 1.0}},
        "7": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "8": {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["7", 0], **scale}},
        "9": {"class_type": "TextEncodeQwenImageEditPlus",
              "inputs": {"clip": ["2", 0], "prompt": prompt, "vae": ["3", 0], "image1": ["8", 0]}},
        "10": {"class_type": "TextEncodeQwenImageEditPlus",
               "inputs": {"clip": ["2", 0], "prompt": "", "vae": ["3", 0], "image1": ["8", 0]}},
        "11": {"class_type": "FluxKontextMultiReferenceLatentMethod",
               "inputs": {"conditioning": ["9", 0], "reference_latents_method": "index_timestep_zero"}},
        "12": {"class_type": "FluxKontextMultiReferenceLatentMethod",
               "inputs": {"conditioning": ["10", 0], "reference_latents_method": "index_timestep_zero"}},
        "13": {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["3", 0]}},
        "14": {"class_type": "KSampler",
               "inputs": {"model": ["6", 0], "seed": seed, "steps": 8, "cfg": 1.0,
                          "sampler_name": "euler", "scheduler": "simple",
                          "positive": ["11", 0], "negative": ["12", 0],
                          "latent_image": ["13", 0], "denoise": 1.0}},
        "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["3", 0]}},
        "16": {"class_type": "SaveImage", "inputs": {"images": ["15", 0], "filename_prefix": "yidao"}},
    }
    if mask_name:
        w["20"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": ["6", 0], "strength": 1.0}}
        w["21"] = {"class_type": "LoadImage", "inputs": {"image": mask_name}}
        w["22"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["21", 0], **scale}}
        w["23"] = {"class_type": "ImageToMask", "inputs": {"image": ["22", 0], "channel": "red"}}
        w["24"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["13", 0], "mask": ["23", 0]}}
        w["14"]["inputs"]["model"] = ["20", 0]
        w["14"]["inputs"]["latent_image"] = ["24", 0]
    return w


def run_comfy(prompt, image, mask, megapixels, seed=None):
    tag = uuid.uuid4().hex[:8]
    image_name = upload(image, f"yidao_in_{tag}.png")
    mask_name = upload(mask, f"yidao_mask_{tag}.png") if mask is not None else None
    body = json.dumps({
        "prompt": workflow(prompt, image_name, mask_name,
                           random.randrange(1 << 31) if seed is None else seed, megapixels),
        "client_id": "yidao",
    }).encode()
    reply = json.loads(http("POST", "/prompt", body, {"Content-Type": "application/json"}))
    if "prompt_id" not in reply:
        raise RuntimeError(f"ComfyUI 没接受这个任务：{json.dumps(reply)[:800]}")
    pid = reply["prompt_id"]
    t0 = time.time()
    while True:
        time.sleep(0.3)
        hist = json.loads(http("GET", f"/history/{pid}"))
        if pid not in hist:
            if time.time() - t0 > 600:
                raise RuntimeError("等了 10 分钟还没出图")
            continue
        entry = hist[pid]
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            raise RuntimeError(f"ComfyUI 执行出错：{json.dumps(status)[:800]}")
        images = entry.get("outputs", {}).get("16", {}).get("images", [])
        if not images:
            raise RuntimeError("执行完了但没有输出图")
        img = images[0]
        query = urllib.parse.urlencode({
            "filename": img["filename"], "subfolder": img.get("subfolder", ""),
            "type": img.get("type", "output"),
        })
        return Image.open(io.BytesIO(http("GET", "/view?" + query))).convert("RGB")


def blur_fill(rgb, missing):
    """把缺的像素用周围已知的颜色糊上：半径从小到大一圈圈往里填，离已知区域越远越糊。"""
    known = (~missing).astype(np.float32)
    color = rgb.astype(np.float32) * known[..., None]
    out = rgb.astype(np.float32).copy()
    todo = missing.copy()
    for radius in (3, 6, 12, 24, 48, 96, 192):
        if not todo.any():
            break
        w = np.asarray(Image.fromarray((known * 255).astype(np.uint8))
                       .filter(ImageFilter.GaussianBlur(radius))).astype(np.float32) / 255.0
        c = np.stack([
            np.asarray(Image.fromarray(color[..., k].astype(np.uint8))
                       .filter(ImageFilter.GaussianBlur(radius))).astype(np.float32)
            for k in range(3)], axis=2)
        ok = todo & (w > 0.04)
        out[ok] = c[ok] / w[ok][:, None]
        todo &= ~ok
    if todo.any():
        out[todo] = rgb[~missing].mean(axis=0) if (~missing).any() else 128
    smooth = np.asarray(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
                        .filter(ImageFilter.GaussianBlur(10))).astype(np.float32)
    out[missing] = smooth[missing]
    return np.clip(out, 0, 255).astype(np.uint8)


def tileable(img):
    """把一张材质图改成四边能接上的：跟自己平移半张之后的版本按「离边多远」混在一起。
    中间用原图，越靠边越多用平移过的那张（它的边正好是原图的中间，是连续的）。"""
    a = np.asarray(img).astype(np.float32)
    n = a.shape[0]
    b = np.roll(a, (n // 2, n // 2), axis=(0, 1))
    t = (np.arange(n) + 0.5) / n
    edge = np.minimum(t, 1 - t) * 2            # 边上 0，正中 1
    ramp = np.clip((edge - 0.12) / 0.5, 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    w = np.minimum(ramp[:, None], ramp[None, :])[..., None]
    # 两张混在一起对比度会掉，按权重补回来（两个不相关的信号混合，方差按 w²+(1-w)² 缩）。
    mean = a.mean(axis=(0, 1), keepdims=True)
    mixed = (a - mean) * w + (b - mean) * (1 - w)
    mixed = mixed / np.sqrt(w * w + (1 - w) * (1 - w)) + mean
    return Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8))


def interior(data, size=512, seed=None, megapixels=0.7, raw=None):
    """一样东西的照片（浅色纯底）→ 切面材质贴图。返回 (PNG 字节, 秒)。

    模型不肯直接画「一整张匀的材质」，它画的总是「在原来的位置把东西切开」；那就顺着它：
    让它原位切开，再从原来物体轮廓的里面挑最匀、颜色最有代表性的一小块（躲开皮、核、籽），放大做成能平铺的贴图。"""
    with gpu_lock:
        t0 = time.time()
        src = Image.open(io.BytesIO(data)).convert("RGB")
        a = np.asarray(src).astype(np.float32)
        edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
        bg = np.median(edge, axis=0)
        # 先把照片裁到物体刚好占满（出图里切面就大，能取到的材质也多）。
        d0 = np.abs(a - bg).sum(axis=2) > 40
        ys_, xs_ = np.where(d0)
        if len(xs_) > 50:
            x0, x1, y0, y1 = xs_.min(), xs_.max() + 1, ys_.min(), ys_.max() + 1
            src = src.crop((int(x0), int(y0), int(x1), int(y1)))
        side = int(max(src.size) * 1.16)
        sq = Image.new("RGB", (side, side), tuple(int(v) for v in bg))
        sq.paste(src, ((side - src.width) // 2, (side - src.height) // 2))
        sq = sq.resize((768, 768), Image.LANCZOS)
        out = run_comfy(INTERIOR_PROMPT, sq, None, megapixels, seed)
        if raw:
            out.save(raw)
        w, h = out.size
        g = 96
        small = np.asarray(out.resize((g, g), Image.BILINEAR).filter(ImageFilter.GaussianBlur(1.2))).astype(np.float32)
        # 原图里物体占的地方（跟底色差得多的像素），往里收一圈躲开皮。
        diff = np.abs(np.asarray(sq.resize((g, g), Image.BILINEAR)).astype(np.float32) - bg).sum(axis=2)
        inside = Image.fromarray(((diff > 40) * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))
        box, best = None, None
        for shrink, k in ((7, g // 6), (5, g // 8), (3, g // 10)):
            core = np.asarray(inside.filter(ImageFilter.MinFilter(shrink))) > 127
            # 出图里已经变回底色的地方（模型把东西画小了、挪了）也不算。
            core &= np.abs(small - bg).sum(axis=2) > 24
            if core.sum() < k * k:
                continue
            typical = np.median(small[core], axis=0)
            for y0 in range(0, g - k, 2):
                for x0 in range(0, g - k, 2):
                    if core[y0:y0 + k, x0:x0 + k].mean() < 0.97:
                        continue
                    win = small[y0:y0 + k, x0:x0 + k].reshape(-1, 3)
                    # 越匀越好、颜色越有代表性越好；跟底色太像的扣分（模型把东西画小了的时候，窗口会落在背景上）。
                    v = (win.std(axis=0).sum() + 0.6 * np.abs(win.mean(axis=0) - typical).sum()
                         + 0.5 * max(0.0, 70 - np.abs(win.mean(axis=0) - bg).sum()))
                    if best is None or v < best:
                        best, box = v, (x0 * w // g, y0 * h // g, (x0 + k) * w // g, (y0 + k) * h // g)
            if box:
                break
        if box is None:     # 没找到物体（整张都是底色之类）：退回取正中间
            box = (w * 3 // 8, h * 3 // 8, w * 5 // 8, h * 5 // 8)
        out = out.crop(box).resize((size, size), Image.BICUBIC)
        # 压掉大范围的明暗（光照不匀），只留材质本身的纹理。
        a = np.asarray(out).astype(np.float32)
        low = np.asarray(out.filter(ImageFilter.GaussianBlur(size / 9))).astype(np.float32)
        a = a - low + low.mean(axis=(0, 1), keepdims=True)
        out = tileable(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))
        return png_bytes(out), time.time() - t0


def table(data, megapixels=1.0, seed=None):
    """俯视桌面图（alpha = 0 是洞）→ 补好的 RGB。返回 (PNG 字节, 秒)。"""
    with gpu_lock:
        t0 = time.time()
        src = Image.open(io.BytesIO(data)).convert("RGBA")
        a = np.asarray(src)
        rgb, missing = a[..., :3].copy(), a[..., 3] < 128
        h, w = missing.shape
        if not missing.any():
            return png_bytes(Image.fromarray(rgb)), 0.0
        mask = Image.fromarray((missing * 255).astype(np.uint8))
        grown = mask.filter(ImageFilter.MaxFilter(9))
        soft = grown.filter(ImageFilter.GaussianBlur(5))
        soft = Image.fromarray(np.maximum(np.asarray(soft), np.asarray(mask)))
        holes = blur_fill(rgb, np.asarray(grown) > 127)
        out = run_comfy(TABLE_PROMPT, Image.fromarray(holes), soft.convert("RGB"), megapixels, seed)
        out = np.asarray(out.resize((w, h), Image.LANCZOS)).astype(np.float32)
        alpha = (np.asarray(soft).astype(np.float32) / 255.0)[..., None]
        merged = rgb.astype(np.float32) * (1 - alpha) + out * alpha
        return png_bytes(Image.fromarray(np.clip(merged, 0, 255).astype(np.uint8))), time.time() - t0


# ---------- 精修 ----------

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = os.path.join(HERE, "jobs")
TRELLIS_PY = os.path.expanduser("~/ComfyUI-trellis/.venv/bin/python")
jobs_lock = threading.Lock()
running = {"id": None, "proc": None}


def write_status(d, state, stage, note=""):
    with open(d + "/status.json.tmp", "w") as f:
        json.dump({"state": state, "stage": stage, "note": note}, f, ensure_ascii=False)
    os.replace(d + "/status.json.tmp", d + "/status.json")


def start_refine(data):
    if data[:4] != b"YDR1":
        raise ValueError("不是精修的包")
    jid = time.strftime("%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    d = os.path.join(JOBS, jid)
    os.makedirs(d)
    with open(d + "/payload.bin", "wb") as f:
        f.write(data)
    write_status(d, "running", "排队")
    with jobs_lock:
        old = running["proc"]
        if old is not None and old.poll() is None:
            old.terminate()     # 它自己会把 8189 上的任务停掉、把状态写成 failed
            try:
                old.wait(timeout=20)
            except subprocess.TimeoutExpired:
                old.kill()
        log = open(d + "/log.txt", "w")
        running["proc"] = subprocess.Popen([TRELLIS_PY, os.path.join(HERE, "refine_job.py"), d], stdout=log, stderr=subprocess.STDOUT)
        running["id"] = jid
        running["used"] = time.time()
    # 只留最近几次的（每次几十 MB）
    for name in sorted(os.listdir(JOBS))[:-6]:
        shutil.rmtree(os.path.join(JOBS, name), ignore_errors=True)
    return jid


def add_hull(jid, data):
    d = os.path.join(JOBS, jid)
    if not os.path.isdir(d):
        return False
    with open(d + "/hull.bin.tmp", "wb") as f:
        f.write(data)
    os.replace(d + "/hull.bin.tmp", d + "/hull.bin")
    return True


def cancel_refine(jid):
    with jobs_lock:
        if running["id"] == jid and running["proc"] is not None and running["proc"].poll() is None:
            running["proc"].terminate()
            return True
    return False


def warm():
    """手机开始扫描了：模型要是已经被放掉，趁扫描这半分钟先装回来（refine_job.py --warm）。五分钟内用过就不用。"""
    with jobs_lock:
        busy = running["proc"] is not None and running["proc"].poll() is None
        last = running.get("used")
        if busy or (last and time.time() - last < 300):
            return False
        running["used"] = time.time()
    os.makedirs(JOBS, exist_ok=True)
    log = open(os.path.join(HERE, "warm.log"), "a")
    subprocess.Popen([TRELLIS_PY, os.path.join(HERE, "refine_job.py"), "--warm"], stdout=log, stderr=subprocess.STDOUT)
    return True


def idle_unload():
    """精修用的大模型留在 8189 的内存里（下一次快二十来秒）；闲了半小时就让它放掉，别一直占着。"""
    while True:
        time.sleep(30)
        with jobs_lock:
            busy = running["proc"] is not None and running["proc"].poll() is None
            if busy:
                running["used"] = time.time()
            due = not busy and running.get("used") and time.time() - running["used"] > 1800
            if due:
                running["used"] = None
        if due:
            try:
                req = urllib.request.Request("http://127.0.0.1:8189/free", data=b'{"unload_models": true, "free_memory": true}',
                                             headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=10).read()
                sys.stderr.write(f"{time.strftime('%H:%M:%S')} 闲了半小时，让 8189 把精修的模型放掉了\n")
            except Exception as e:
                sys.stderr.write(f"{time.strftime('%H:%M:%S')} 让 8189 放模型没成：{e}\n")


def refine_status(jid):
    d = os.path.join(JOBS, jid)
    try:
        with open(d + "/status.json") as f:
            st = json.load(f)
    except (OSError, ValueError):
        return None
    if st.get("state") == "running":
        with jobs_lock:
            alive = running["id"] == jid and running["proc"] is not None and running["proc"].poll() is None
        if not alive:
            time.sleep(0.3)     # 可能刚好写完最后一笔
            try:
                with open(d + "/status.json") as f:
                    st = json.load(f)
            except (OSError, ValueError):
                pass
            if st.get("state") == "running":
                st = {"state": "failed", "stage": "", "note": "任务意外退出了（看 jobs/%s/log.txt）" % jid}
    return st


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s %s\n" % (time.strftime("%H:%M:%S"), self.client_address[0], fmt % args))

    def reply(self, code, body, content_type="text/plain; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, b"ok")
            return
        if self.path == "/warm":
            started = warm()
            sys.stderr.write(f"{time.strftime('%H:%M:%S')} /warm {'开始预热' if started else '不用（正忙或者刚用过）'}\n")
            self.reply(200, b"warming" if started else b"warm")
            return
        m = re.fullmatch(r"/refine/([0-9a-f-]+)(/mesh)?", self.path)
        if not m:
            self.reply(404, b"not found")
            return
        if m.group(2):
            try:
                with open(os.path.join(JOBS, m.group(1), "mesh.bin"), "rb") as f:
                    self.reply(200, f.read(), "application/octet-stream")
            except OSError:
                self.reply(404, b"not ready")
            return
        st = refine_status(m.group(1))
        if st is None:
            self.reply(404, b"no such job")
        else:
            self.reply(200, json.dumps(st, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        url = urllib.parse.urlparse(self.path)
        if length <= 0 or length > (150_000_000 if url.path == "/refine" else 20_000_000):
            self.reply(400, b"bad length")
            return
        data = self.rfile.read(length)
        m = re.fullmatch(r"/refine/([0-9a-f-]+)/(hull|cancel)", url.path)
        if m:
            ok = add_hull(m.group(1), data) if m.group(2) == "hull" else cancel_refine(m.group(1))
            sys.stderr.write(f"{time.strftime('%H:%M:%S')} {url.path} {'好' if ok else '没有这个任务'}\n")
            self.reply(200 if ok else 404, b"ok" if ok else b"no such job")
            return
        if url.path == "/refine":
            try:
                jid = start_refine(data)
                sys.stderr.write(f"{time.strftime('%H:%M:%S')} /refine 收到 {length / 1e6:.1f} MB，任务 {jid}\n")
                self.reply(200, json.dumps({"id": jid}).encode(), "application/json")
            except Exception as e:
                sys.stderr.write(f"{time.strftime('%H:%M:%S')} /refine 失败：{e}\n")
                self.reply(500, str(e).encode())
            return
        q = urllib.parse.parse_qs(url.query)
        seed = int(q["seed"][0]) if "seed" in q else None
        try:
            if url.path == "/interior":
                out, secs = interior(data, seed=seed)
            elif url.path == "/table":
                out, secs = table(data, seed=seed)
            else:
                self.reply(404, b"not found")
                return
            sys.stderr.write(f"{time.strftime('%H:%M:%S')} {url.path} 完成，{secs:.1f} 秒\n")
            self.reply(200, out, "image/png")
        except Exception as e:
            sys.stderr.write(f"{time.strftime('%H:%M:%S')} {url.path} 失败：{e}\n")
            self.reply(500, str(e).encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--interior", nargs=2, metavar=("IN", "OUT"))
    ap.add_argument("--table", nargs=2, metavar=("IN", "OUT"))
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    for pair, fn in ((args.interior, interior), (args.table, table)):
        if pair:
            with open(pair[0], "rb") as f:
                out, secs = fn(f.read(), seed=args.seed)
            with open(pair[1], "wb") as f:
                f.write(out)
            print(f"完成，{secs:.1f} 秒，{len(out)} 字节")
    if args.interior or args.table:
        return
    threading.Thread(target=idle_unload, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
