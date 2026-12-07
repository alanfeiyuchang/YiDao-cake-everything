#!/usr/bin/env python3
"""一次精修任务。yidao_server.py 收到手机的包之后起这个子进程（用 ~/ComfyUI-trellis/.venv 的 python）。

  refine_job.py <任务目录>        目录里已经有 payload.bin（手机传上来的包，格式见 App 里的 Refine.swift）

做的事：拆包 → 挑一张最合适的照片抠成透明底 → 交给 8189 上的 TRELLIS.2 生成 → refine.py 对齐、和手机的轮廓壳取交集
→ 检查结果可不可信 → 写 mesh.bin。每一步都把进度写进 status.json（服务那边读了转给手机）。
不可信就写 failed，手机接着用它自己的模型。
"""
import json, os, signal, struct, subprocess, sys, time, urllib.request, zlib
import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refine

HOME = os.path.expanduser("~")
COMFY = "http://127.0.0.1:8189"
COMFY_DIR = f"{HOME}/ComfyUI-trellis"
COMFY_START = (f"cd {COMFY_DIR} && nohup setsid .venv/bin/python main.py --listen 127.0.0.1 --port 8189 "
               f"--disable-auto-launch > {HOME}/trellis-install/comfy8189.log 2>&1 < /dev/null &")


class Job:
    def __init__(self, d):
        self.dir = d
        self.t0 = time.time()
        self.prompts = set()    # 排在 8189 上的任务号（被取消时要去撤掉、打断）
        self.state = "running"
        self.later = []         # 结果交出去之后再做的事（画调试图）

    def status(self, state, stage, note=""):
        self.state = state
        tmp = self.dir + "/status.json.tmp"
        with open(tmp, "w") as f:
            json.dump({"state": state, "stage": stage, "note": note, "seconds": round(time.time() - self.t0, 1)}, f, ensure_ascii=False)
        os.replace(tmp, self.dir + "/status.json")
        self.log(f"[{state}] {stage} {note}")

    def log(self, *a):
        print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------- 拆包 ----------

def unpack(path, out):
    raw = open(path, "rb").read()
    if raw[:4] != b"YDR1":
        raise ValueError("不是精修的包")
    i, names = 4, []
    while i + 4 <= len(raw):
        n = struct.unpack_from("<I", raw, i)[0]; i += 4
        name = raw[i:i + n].decode(); i += n
        n = struct.unpack_from("<I", raw, i)[0]; i += 4
        data = raw[i:i + n]; i += n
        if "/" in name or name.startswith("."):
            raise ValueError("包里的名字不对")
        if name.endswith(".mask"):
            try:
                data = zlib.decompress(data, -15)   # 苹果的 .zlib = 不带头的 deflate
            except zlib.error:
                data = zlib.decompress(data)
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)
        names.append(name)
    return names


# ---------- 挑照片、抠图 ----------

def pick_view(scan, views, centre, note):
    """挑给大模型看的那一张：把东西拍全了、稍微俯视（大模型见得最多的角度）、花纹最多最清楚的一面。"""
    best, rows = None, []
    some = any(os.path.exists(f"{scan}/kf{v.k}.detail.jpg") for v in views)
    for v in views:
        if not v.whole:
            continue
        d = v.t - centre
        el = float(np.degrees(np.arcsin(d[1] / np.linalg.norm(d))))
        off = max(0.0, 8 - el, el - 40)
        im = np.asarray(Image.open(f"{scan}/kf{v.k}.jpg").convert("L").resize((v.w, v.h), Image.BILINEAR), np.float32)
        g = ndimage.gaussian_gradient_magnitude(im, 1.0)
        core = ndimage.binary_erosion(v.mask, iterations=3)
        if core.sum() < 200:
            continue
        s = float(g[core].sum()) * float(np.exp(-(off / 12) ** 2))
        if some and not os.path.exists(f"{scan}/kf{v.k}.detail.jpg"):
            s *= 0.6    # 手机隔一张才带一张特写；没带特写的抠出来糊，尽量不挑
        rows.append((s, v.k, el))
        if best is None or s > best[0]:
            best = (s, v)
    rows.sort(reverse=True)
    note("挑照片（分数 / 编号 / 俯角）：" + "  ".join(f"{s:.0f}/{k}/{el:.0f}°" for s, k, el in rows[:6]))
    return best[1] if best else None


def cutout(scan, meta, k, hull, centre, out_png, note):
    """第 k 张照片里的主物件抠成透明底的方图（有特写就用特写，清楚得多），转到「上」朝上。"""
    f = meta["frames"][k]
    v = refine.View(scan, k, f, down=1)
    if not refine.restrict([v], hull):
        return False
    obj = v.mask
    det = f.get("detail")
    if det and os.path.exists(f"{scan}/kf{k}.detail.jpg"):
        x0, y0, s = det[0], det[1], det[2]
        im = Image.open(f"{scan}/kf{k}.detail.jpg").convert("RGB")
        dw, dh = im.size
        big = Image.fromarray((obj * 255).astype(np.uint8)).resize((int(round(v.w * s)), int(round(v.h * s))), Image.BILINEAR)
        ox, oy = int(round(x0 * s)), int(round(y0 * s))
        base = np.asarray(big.crop((ox, oy, ox + dw, oy + dh))) >= 128
        m = base
        if len(det) > 5 and det[5] and os.path.exists(f"{scan}/kf{k}.detail.mask"):
            dm = np.frombuffer(open(f"{scan}/kf{k}.detail.mask", "rb").read(), np.uint8)
            if dm.size == dw * dh:
                dm = dm.reshape(dh, dw) > 0
                near = ndimage.binary_dilation(base, iterations=max(4, int(0.02 * max(dw, dh))))
                dm &= near
                lab, n = ndimage.label(dm)
                if n > 1:
                    ids = np.unique(lab[base & dm])
                    dm = np.isin(lab, ids[ids > 0])
                if dm.sum() > 0.6 * base.sum():
                    m = dm
    else:
        im = Image.open(f"{scan}/kf{k}.jpg").convert("RGB")
        m = obj
    if m.sum() < 400:
        return False
    # 小窟窿补上（抠图上的噪点）；大的洞留着（把手中间那种是真的洞）
    holes = ndimage.binary_fill_holes(m) & ~m
    lab, n = ndimage.label(holes)
    if n:
        size = np.bincount(lab.ravel())
        small = np.isin(lab, np.nonzero(size < 0.004 * m.sum())[0]) & holes
        m = m | small
    alpha = ndimage.gaussian_filter(m.astype(np.float32), 1.0)
    rgba = np.dstack([np.asarray(im), (alpha * 255).astype(np.uint8)])
    # 世界的「上」在照片里朝哪：转到朝上
    x, y, _, _ = v.project(np.array([centre, centre + [0, 0.05, 0]]))
    theta = float(np.degrees(np.arctan2(x[1] - x[0], -(y[1] - y[0]))))
    r = Image.fromarray(rgba, "RGBA").rotate(theta, expand=True, resample=Image.BICUBIC)
    bb = r.getchannel("A").point(lambda a: 255 if a > 24 else 0).getbbox()
    if not bb:
        return False
    r = r.crop(bb)
    side = int(max(r.size) * 1.1)
    sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sq.paste(r, ((side - r.width) // 2, (side - r.height) // 2))
    note(f"抠图：第 {k} 张{'（特写）' if det else ''}，物体 {r.size[0]}×{r.size[1]} 像素，转了 {theta:.0f}°")
    sq.resize((1024, 1024), Image.LANCZOS).save(out_png)
    return True


# ---------- TRELLIS（8189 上的 ComfyUI） ----------

def comfy(path, body=None, timeout=30):
    req = urllib.request.Request(COMFY + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        return json.loads(raw) if raw else {}


def gpu_free_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()[0]
    used, total = [int(x) for x in out.split(",")]
    return total - used


def comfy_ready(job, wait=150):
    """8189 活着吗？死了（上一个任务把显存撑爆会让它整个退出）就拉起来。"""
    try:
        comfy("/queue", timeout=5)
        return True
    except OSError:
        pass
    job.log("8189 没在跑，拉起来")
    subprocess.run(["bash", "-c", COMFY_START])
    t0 = time.time()
    while time.time() - t0 < wait:
        time.sleep(3)
        try:
            comfy("/queue", timeout=5)
            job.log(f"8189 起来了，{time.time() - t0:.0f} 秒")
            return True
        except OSError:
            pass
    return False


def workflow(image, label, pipeline, seed=42):
    return {
        "1": {"class_type": "Trellis2LoadModel", "inputs": {
            "modelname": "microsoft/TRELLIS.2-4B", "backend": "sdpa", "device": "cuda", "low_vram": True,
            # 模型留在内存里（low_vram 下占的是内存不是显存，用到哪个才搬上显卡），下一次省十几秒；
            # 闲了十分钟 yidao_server 会让 8189 把它们放掉。
            "keep_models_loaded": True,
            "conv_backend": "flex_gemm", "sparse_backend": "xformers",
            "use_reconviagen": False, "pixal3d_multiview": False}},
        "2": {"class_type": "Trellis2LoadImageWithTransparency", "inputs": {"image": image}},
        "3": {"class_type": "Trellis2PreProcessImage", "inputs": {
            "image": ["2", 2], "padding": 0, "remove_background": False, "max_size": 1024}},
        "4": {"class_type": "Trellis2MeshWithVoxelGenerator", "inputs": {
            "pipeline": ["1", 0], "image": ["3", 0], "seed": seed, "pipeline_type": pipeline,
            # 步数：试过 8/8/6 和 12/12/12 出来的形状看不出差别（差别主要来自随机种子），省大约 10 秒。
            # 颜色只在对齐的时候用来认朝向，不用画得多细。
            "sparse_structure_steps": 8, "shape_steps": 8, "texture_steps": 6,
            "max_num_tokens": 49152, "max_views": 4, "sparse_structure_resolution": 32,
            "generate_texture_slat": True, "use_tiled_decoder": True, "sampler": "euler",
            "fill_holes": True, "hole_iterations": 1, "hole_fill_algorithm": "flood_fill",
            "keep_only_shell": True}},
        # 这里的 resolution 要和生成时的体素格一致：512 的结果按 1024 烘贴图会是全黑的。
        "5": {"class_type": "Trellis2OvoxelExportToGLB", "inputs": {
            "mesh": ["4", 0], "resolution": 512 if pipeline == "512" else 1024,
            "texture_size": 512, "target_face_num": 200000}},
        "6": {"class_type": "Trellis2ExportMesh", "inputs": {
            "trimesh": ["5", 0], "filename_prefix": f"yidao/{label}", "file_format": "glb"}},
    }


def submit(job, image, label, pipeline, seed):
    """排上一次生成，不等它。返回 (8189 上的任务号 或 None, 出了什么事)。8189 上有别的活（预热）就排在它后面。"""
    if not comfy_ready(job):
        return None, "8189 起不来"
    try:
        resp = comfy("/prompt", {"prompt": workflow(image, label, pipeline, seed)}, timeout=60)
    except OSError as e:
        return None, f"8189 没接上：{e}"
    pid = resp.get("prompt_id")
    if not pid:
        return None, f"8189 没接受任务：{json.dumps(resp)[:300]}"
    job.prompts.add(pid)
    return pid, ""


def collect(job, pid, timeout=600):
    """等一次生成出结果。返回 (glb 路径 或 None, 出了什么事)。"""
    t0, fails = time.time(), 0
    try:
        while time.time() - t0 < timeout:
            time.sleep(0.5)
            try:
                h = comfy(f"/history/{pid}")
                fails = 0
            except OSError:
                fails += 1
                if fails >= 8:
                    return None, "8189 中途退出了（多半是显存不够）"
                continue
            if not h:
                continue
            hist = h[pid]
            if hist.get("status", {}).get("status_str") != "success":
                msg = ""
                for m in hist.get("status", {}).get("messages", []):
                    if m[0] == "execution_error":
                        msg = f"{m[1].get('node_type')}: {(m[1].get('exception_message') or '')[:200]}"
                return None, "生成出错 " + msg
            for out in hist.get("outputs", {}).values():
                for item in out.get("3d", []):
                    glb = os.path.join(COMFY_DIR, "output", item.get("subfolder", ""), item["filename"])
                    if os.path.exists(glb):
                        return glb, f"{time.time() - t0:.0f} 秒"
            return None, "生成完了但没找到文件"
        return None, "生成超时"
    finally:
        job.prompts.discard(pid)


def drop(job, pid):
    """8189 上这一次生成不要了：还排着就撤掉，正在跑就打断。"""
    try:
        comfy("/queue", {"delete": [pid]}, timeout=5)
        q = comfy("/queue", timeout=5)
        if any(item[1] == pid for item in q.get("queue_running", [])):
            comfy("/interrupt", {}, timeout=5)
    except Exception:
        pass
    job.prompts.discard(pid)


def warm():
    """预热：手机一开始扫描就来叫一声。模型闲久了会被放掉，重新装要二十来秒；趁扫描的这半分钟先随便生成一个小的，
    等照片传上来的时候模型已经在内存里了。只在 8189 开着、又没活的时候做。"""
    import glob, random
    img = f"{COMFY_DIR}/input/yidao/warm.png"
    if not os.path.exists(img):
        return print(time.strftime("%H:%M:%S"), "预热：还没有可用的图（跑成过一次精修之后才有）", flush=True)
    try:
        q = comfy("/queue", timeout=5)
    except OSError:
        return print(time.strftime("%H:%M:%S"), "预热：8189 没开着，不管", flush=True)
    if q["queue_running"] or q["queue_pending"]:
        return print(time.strftime("%H:%M:%S"), "预热：8189 正忙，不用", flush=True)
    for old in glob.glob(f"{COMFY_DIR}/output/yidao/warm_*"):
        try:
            os.remove(old)
        except OSError:
            pass
    free = gpu_free_mib()
    if free < 5000:
        return print(time.strftime("%H:%M:%S"), f"预热：显卡没空（只剩 {free} MiB）", flush=True)
    w = workflow("yidao/warm.png", "warm", "512", seed=random.randrange(1 << 30))
    w["4"]["inputs"].update(sparse_structure_steps=3, shape_steps=3, texture_steps=2)
    w["5"]["inputs"].update(target_face_num=20000)
    resp = comfy("/prompt", {"prompt": w}, timeout=30)
    print(time.strftime("%H:%M:%S"), "预热：开始了" if resp.get("prompt_id") else f"预热：没接受 {json.dumps(resp)[:200]}", flush=True)


def main():
    if sys.argv[1] == "--warm":
        return warm()
    d = os.path.abspath(sys.argv[1])
    job = Job(d)

    me = os.getpid()

    def cancelled(*_):
        # 对齐时开的那些子进程也继承了这个处理函数（进程池收工时就是发这个信号），它们直接退出就行。
        if os.getpid() != me:
            os._exit(0)
        # 被新任务顶掉 / 服务要关：把 8189 上正在跑的那个也停掉
        for pid in list(job.prompts):
            drop(job, pid)
        if job.state == "running":
            job.status("failed", "", "被新的任务顶掉了")
        os._exit(1)

    signal.signal(signal.SIGTERM, cancelled)
    try:
        run(job)
    except Exception as e:
        import traceback
        traceback.print_exc()
        job.status("failed", "", f"出错：{str(e)[:200]}")
    for f in job.later:
        try:
            f()
        except Exception as e:
            job.log("调试图没画成：", e)


def run(job):
    d = job.dir
    job.status("running", "整理照片")
    unpack(d + "/payload.bin", d)
    os.remove(d + "/payload.bin")
    meta, views = refine.load_views(d)
    # 手机一扫完就把照片传上来了，它自己的模型要再过几十秒才建好：这边先粗雕一个顶着用，生成和手机建模同时进行。
    early = not os.path.exists(d + "/hull.bin")
    if early:
        box = meta.get("object") or {}
        if "lo" not in box:
            return job.status("failed", "", "没认出主物件")
        guide = refine.rough_hull(views, box["lo"], box["hi"], meta["tableY"])
        if guide is None:
            return job.status("failed", "", "粗雕不出主物件")
    else:
        guide = refine.read_mesh(d + "/hull.bin")
        guide.remove_duplicated_vertices(); guide.remove_degenerate_triangles()
    hv = np.asarray(guide.vertices)
    centre = (hv.min(0) + hv.max(0)) / 2
    size = hv.max(0) - hv.min(0)
    job.log(f"{len(meta['frames'])} 张照片，{'电脑粗雕的' if early else '手机的'}模型 {len(guide.triangles)} 个三角形，{size[0] * 100:.0f}×{size[1] * 100:.0f}×{size[2] * 100:.0f} 厘米")
    views = refine.restrict(views, guide, job.log)
    if len(views) < 6:
        return job.status("failed", "", "能用的照片太少")
    v = pick_view(d, views, centre, job.log)
    if v is None:
        return job.status("failed", "", "没有一张照片把它拍全")
    label = "job_" + os.path.basename(d)
    os.makedirs(f"{COMFY_DIR}/input/yidao", exist_ok=True)
    png = f"{COMFY_DIR}/input/yidao/{label}.png"
    if not cutout(d, meta, v.k, guide, centre, png, job.log):
        return job.status("failed", "", "抠图失败")
    Image.open(png).save(d + "/cutout.png")
    if not os.path.exists(f"{COMFY_DIR}/input/yidao/warm.png"):
        Image.open(png).save(f"{COMFY_DIR}/input/yidao/warm.png")     # 预热用（见 warm）

    # 用 512 档。1024 档生成出来单看是细一些，可是合成的时候格子是物体的 1/150（杯子上约 0.7 毫米），512 档已经比这细三倍，
    # 多出来的细节留不住：同一次扫描两档各跑一遍，合成后的模型看不出差别，1024 档却要多等 17 秒、多占 6 GB 显存。
    #
    # 同一张照片，大模型每次做出来的不一样，大约只有四成是像样的（见 refine.good）。生成一次才十几秒，所以：
    # 出来一个就对齐、检查，不合格换个随机种子再来，最多三个；对齐要六七秒，这工夫先把下一个排上，合格了再把它撤掉。
    job.status("running", "大模型生成细节")
    free = gpu_free_mib()
    if free < 5000:
        return job.status("failed", "", f"显卡没空（只剩 {free} MiB）")
    seeds = [int(x) for x in os.environ.get("YD_SEEDS", "1,7,3").split(",")]     # YD_SEEDS：调试用，指定依次试哪几个
    image = f"yidao/{label}.png"
    pid, why = submit(job, image, f"{label}_0", "512", seeds[0])
    session, best, tried, nxt = None, None, 0, None
    for i in range(len(seeds)):
        if not pid:
            break
        glb, why = collect(job, pid)
        job.log(f"生成第 {i + 1} 个：{'好了' if glb else '没成'}，{why}")
        nxt = submit(job, image, f"{label}_{i + 1}", "512", seeds[i + 1])[0] if i + 1 < len(seeds) else None
        if glb:
            path = f"{d}/gen{i}.glb"
            os.replace(glb, path)
            if session is None:
                if not os.path.exists(d + "/hull.bin"):
                    job.status("running", "等手机建好模型")
                    t0 = time.time()
                    while not os.path.exists(d + "/hull.bin"):
                        if time.time() - t0 > 300:
                            if nxt:
                                drop(job, nxt)
                            return job.status("failed", "", "一直没等到手机的模型")
                        time.sleep(0.2)
                session = refine.Session(d, d + "/hull.bin", v.k, job.log)
            job.status("running", "对齐")
            c = session.align(path)
            c["path"] = path
            tried += 1
            best = c if best is None else refine.better(best, c)
            if c["good"]:
                break
        if nxt:
            job.status("running", "这个不太像，再生成一个")
        pid = nxt
    else:
        nxt = None
    if nxt:
        drop(job, nxt)
    try:
        os.remove(png)
    except OSError:
        pass
    if best is None:
        return job.status("failed", "", "大模型没生成出来：" + why)
    os.replace(best["path"], d + "/gen.glb")
    if not best["good"]:
        # 没有一个合格的就不换：手机自己的模型是量出来的，不会离谱；不合格的生成结果换上去，照片一贴多半是花的。
        return job.status("failed", "", f"生成了 {tried} 个都不像样（最好的一个：轮廓 {best['loss']:.3f}，朝向偏 {best['turn']:+.0f}°，颜色 {best['ploss']:.3f}）")
    job.log(f"试了 {tried} 个，用合格的那个：朝向偏 {best['turn']:+.0f}°，颜色 {best['ploss']:.3f}")

    job.status("running", "合成")
    stats = session.finish(best, d + "/mesh.bin", debug=d + "/debug", later=job.later)
    stats["tried"] = tried
    with open(d + "/stats.json", "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    # 可不可信：对齐之后影子和抠图差得不比手机的模型多太多、带着颜色画回去和照片对得上、没削掉一大半、没露出一片抠图
    bad = []
    if stats["align_loss"] > refine.fit_limit(stats["hull_loss"]):
        bad.append(f"轮廓对不上（{stats['align_loss']:.3f}，手机的模型 {stats['hull_loss']:.3f}）")
    if stats["photo_loss"] > 0.3:
        bad.append(f"花纹对不上（{stats['photo_loss']:.2f}）")
    if stats["fused_cc"] < 0.45 * stats["hull_cc"]:
        bad.append(f"削掉太多（{stats['hull_cc']:.0f} → {stats['fused_cc']:.0f} 立方厘米）")
    if stats["lost_p90"] > 0.08:
        bad.append(f"盖不住抠图（{stats['lost_p90'] * 100:.0f}%）")
    # 大模型比手机强的只有凹进去的地方；它没找出多少凹陷（体积几乎没变），那换了也只是把手机量准的表面换成它猜的。
    # 精修值得换，是因为手机的轮廓壳把凹进去的地方（杯口、把手）填实了。体积差不到一成，说明这东西没什么凹陷，
    # 换上去形状没好多少，贴图反而会糊（瓶子实测：549 → 514，标签的字从清楚变成发虚）。杯子是 427 → 305。
    if not bad and stats["fused_cc"] > 0.90 * stats["hull_cc"]:
        bad.append(f"和手机的模型差不多（{stats['hull_cc']:.0f} → {stats['fused_cc']:.0f} 立方厘米），不用换")
    if bad:
        return job.status("failed", "", "；".join(bad))
    job.status("done", "", f"第 {v.k} 张照片，生成了 {tried} 个，"
                           f"体积 {stats['hull_cc']:.0f} → {stats['fused_cc']:.0f} 立方厘米，电脑上 {time.time() - job.t0:.0f} 秒")


if __name__ == "__main__":
    main()
