#!/usr/bin/env python3
"""把「大模型从一张照片生成的模型」和「手机从很多张照片雕出来的轮廓壳」合成一个模型。

大模型的毛病是没看见的那面靠猜（会多出把手之类的东西），轮廓壳的毛病是做不出凹陷和浮雕。
这里做三件事：
  1. 对齐：找一个摆法（转角、微倾、三向缩放、平移），让生成模型在每张照片里的影子都落在抠图里、又把抠图盖满。
  2. 削：生成模型（略微放大一点容错）和轮廓壳取交集 —— 壳外面多出来的东西（编出来的把手）全没了，
     壳里面的凹陷（杯口）和浮雕留下。
  3. 验：交集在各张照片里还盖不盖得住抠图；盖不住就说明对齐或生成不可信，不用它。

依赖：numpy scipy trimesh open3d scikit-image pillow（xps 上 ~/ComfyUI-trellis/.venv 里都有）。
用法：refine.py <scan 目录> <hull.obj> <生成的.glb> <生成用的那张照片编号> <输出.obj> [--debug 目录]
"""
import argparse, json, os, sys, time
import numpy as np
from scipy import ndimage, optimize
from PIL import Image


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------- 扫描数据 ----------

class View:
    """一张照片：相机 + 主物件抠图（缩到 1/down）。"""

    def __init__(self, scan, k, f, down=2):
        self.k = k
        c = np.array(f["cam"], np.float64).reshape(4, 4).T  # 列主序 → 相机到世界
        self.R, self.t = c[:3, :3], c[:3, 3]
        self.fx, self.fy, self.cx, self.cy = f["fx"] / down, f["fy"] / down, f["cx"] / down, f["cy"] / down
        self.w, self.h = f["w"] // down, f["h"] // down
        # 手机传上来的包里是 kfN.mask（建模用的前景）；从手机拉回来的存档里只有系统抠图 kfN.subject。
        name = f"{scan}/kf{k}.mask" if os.path.exists(f"{scan}/kf{k}.mask") else f"{scan}/kf{k}.subject"
        m = np.frombuffer(open(name, "rb").read(), np.uint8).reshape(f["h"], f["w"]) > 0
        self.mask = m[:self.h * down, :self.w * down].reshape(self.h, down, self.w, down).mean((1, 3)) >= 0.5
        self.dout = None
        self.whole = True
        self.cap = 6.0      # 轮廓差多少个像素封顶

    def prepare(self):
        self.dout = ndimage.distance_transform_edt(~self.mask).astype(np.float32)
        self.area = max(int(self.mask.sum()), 1)
        # 物体只占画面一小块：「盖没盖满」只在这一小块上算
        ys, xs = np.nonzero(self.mask)
        pad = int(np.ceil(self.cap)) + 4
        self.box = (max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, self.h), max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, self.w)) if len(ys) else (0, self.h, 0, self.w)
        self.mask_c = self.mask[self.box[0]:self.box[1], self.box[2]:self.box[3]]

    def shrunk(self):
        """同一张照片再缩一半（对齐的前半程用：算得快四倍，够把摆法找到八九不离十）。"""
        import copy
        v = copy.copy(self)
        v.fx, v.fy, v.cx, v.cy = self.fx / 2, self.fy / 2, self.cx / 2, self.cy / 2
        v.w, v.h = self.w // 2, self.h // 2
        v.mask = self.mask[:v.h * 2, :v.w * 2].reshape(v.h, 2, v.w, 2).mean((1, 3)) >= 0.5
        v.cap = self.cap / 2
        v.prepare()
        return v

    def project(self, P):
        pc = (P - self.t) @ self.R  # 世界 → 相机（相机朝 -z）
        z = -pc[:, 2]
        ok = z > 0.02
        zz = np.where(ok, z, 1)
        return self.cx + self.fx * pc[:, 0] / zz, self.cy - self.fy * pc[:, 1] / zz, z, ok

    def direction(self, focus):
        d = self.t - focus
        return d / np.linalg.norm(d)


def load_views(scan, down=2):
    meta = json.load(open(scan + "/meta.json"))
    views = []
    for k, f in enumerate(meta["frames"]):
        if not os.path.exists(f"{scan}/kf{k}.mask") and not (f.get("hasSubject") and os.path.exists(f"{scan}/kf{k}.subject")):
            continue
        v = View(scan, k, f, down)
        if v.mask.sum() > 50:
            views.append(v)
    return meta, views


def read_mesh(path):
    """OBJ，或者手机那边的二进制格式（[顶点数 u32][三角形数 u32][xyz float32…][abc int32…]）。"""
    import open3d as o3d
    if not path.endswith(".bin"):
        return o3d.io.read_triangle_mesh(path)
    raw = open(path, "rb").read()
    nv, nt = np.frombuffer(raw, "<u4", 2)
    V = np.frombuffer(raw, "<f4", nv * 3, 8).reshape(-1, 3).astype(np.float64)
    F = np.frombuffer(raw, "<i4", nt * 3, 8 + nv * 12).reshape(-1, 3).copy()
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))


def write_mesh(path, mesh):
    import open3d as o3d
    if not path.endswith(".bin"):
        o3d.io.write_triangle_mesh(path, mesh, write_vertex_normals=False)
        return
    V, F = np.asarray(mesh.vertices, "<f4"), np.asarray(mesh.triangles, "<i4")
    with open(path, "wb") as f:
        f.write(np.array([len(V), len(F)], "<u4").tobytes() + V.tobytes() + F.tobytes())


def silhouette(view, scene):
    """网格在这张照片里的影子（照片缩小后的分辨率）。"""
    import open3d as o3d
    u, v = np.meshgrid(np.arange(view.w) + 0.5, np.arange(view.h) + 0.5)
    d = np.stack([(u - view.cx) / view.fx, -(v - view.cy) / view.fy, -np.ones_like(u)], -1) @ view.R.T
    rays = np.concatenate([np.broadcast_to(view.t, d.shape), d], -1).astype(np.float32)
    return np.isfinite(scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())


def restrict(views, hull, note=None):
    """抠图里不只有主物件（旁边的杂物、别的东西也是「前景」）：只留主物件影子附近的那一片。
    顺便记下这张照片有没有把它拍全（影子碰到画面的边 = 没拍全，对齐的时候不用这张）。"""
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(hull))
    keep = []
    for v in views:
        sil = silhouette(v, scene)
        if sil.sum() < 50:
            continue
        ys, xs = np.nonzero(sil)
        r = int(max(3, round(0.04 * max(np.ptp(ys), np.ptp(xs)))))
        v.whole = bool(ys.min() > 2 and xs.min() > 2 and ys.max() < v.h - 3 and xs.max() < v.w - 3)
        near = ndimage.binary_dilation(sil, iterations=r)
        m = v.mask & near
        # 和影子连着的那几块才算（隔着一条缝的是别的东西）
        lab, n = ndimage.label(m)
        if n > 1:
            ids = np.unique(lab[sil & m])
            m = np.isin(lab, ids[ids > 0])
        v.mask = m
        v.dout = None
        if m.sum() > 50:
            keep.append(v)
    if note:
        note(f"抠图只留主物件：{len(keep)} 张能用，其中 {sum(v.whole for v in keep)} 张拍全了")
    return keep


def rough_hull(views, lo, hi, floor, n=72):
    """手机的模型还没建好的时候，电脑先自己粗雕一个（主物件的范围手机给了）：只用来在照片里圈出主物件、挑照片、抠图。
    范围里撒一格格的点，哪张照片里它落在抠图外面就记一笔，记得少的留下。"""
    import open3d as o3d
    from skimage import measure
    lo, hi = np.array(lo, np.float64), np.array(hi, np.float64)
    pad = 0.15 * (hi - lo) + 0.01
    lo, hi = lo - pad, hi + pad
    lo[1] = floor
    ax = [np.linspace(lo[i], hi[i], n) for i in range(3)]
    pts = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    seen, miss = np.zeros(len(pts), np.int32), np.zeros(len(pts), np.int32)
    for v in views:
        x, y, z, ok = v.project(pts)
        xi, yi = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
        inside = ok & (xi >= 0) & (xi < v.w) & (yi >= 0) & (yi < v.h)
        seen[inside] += 1
        miss[inside] += ~v.mask[yi[inside], xi[inside]]
    occ = ((seen >= 3) & (miss <= np.maximum(1, 0.08 * seen))).reshape(n, n, n)
    lab, k = ndimage.label(occ)
    if k == 0:
        return None
    if k > 1:
        occ = lab == 1 + int(np.argmax(ndimage.sum(occ, lab, range(1, k + 1))))
    f = np.pad(ndimage.gaussian_filter(occ.astype(np.float32), 0.8), 1)
    if f.max() <= 0.5:
        return None
    step = (hi - lo) / (n - 1)
    V, F, _, _ = measure.marching_cubes(f, 0.5, spacing=tuple(step))
    V += lo - step
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F[:, ::-1].copy()))


def spread(views, focus, n, first):
    """挑 n 张方向尽量分散的（从 first 开始，每次挑离已选最远的）。"""
    dirs = np.array([v.direction(focus) for v in views])
    chosen = [first]
    far = 1 - dirs @ dirs[first]
    while len(chosen) < min(n, len(views)):
        i = int(far.argmax())
        chosen.append(i)
        far = np.minimum(far, 1 - dirs @ dirs[i])
    return [views[i] for i in chosen]


# ---------- 摆法 ----------

def rot(yaw, tx, tz):
    cy, sy = np.cos(yaw), np.sin(yaw)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    cx, sx = np.cos(tx), np.sin(tx)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    cz, sz = np.cos(tz), np.sin(tz)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


class Pose:
    """摆法 p = [转角, 倾x, 倾z, ln 缩放x/y/z, 平移x/y/z, 透视]（10 个数）。缩放沿生成模型自己的轴，绕 centre 转。
    透视：大模型是照着一张近距离拍的照片做的，离镜头近的部分在照片里显得大，它就真把那部分做大了。
    它心里的拍摄距离（1/p[9]）和真实距离 d0 不一样时，按到镜头的远近把横向尺寸缩放回来；p[9] = 1/d0 时不动。"""

    def __init__(self, centre, cam):
        self.centre = np.asarray(centre, np.float64)
        d = np.asarray(cam, np.float64) - self.centre
        self.d0 = float(np.linalg.norm(d))
        self.n = d / self.d0

    def start(self, scale):
        return np.array([0, 0, 0, np.log(scale), np.log(scale), np.log(scale), 0, 0, 0, 1 / self.d0], np.float64)

    def apply(self, P, p):
        Q = (P * np.exp(p[3:6])) @ rot(p[0], p[1], p[2]).T + p[6:9]
        q = float(np.clip(p[9], 0, 3 / self.d0))
        depth = Q @ self.n
        k = (1 - depth / self.d0) / np.maximum(1 - depth * q, 0.3)
        return self.centre + depth[:, None] * self.n + (Q - depth[:, None] * self.n) * k[:, None]


def silhouette_loss(P, views, detail=False):
    """生成模型的点：落在抠图外面要罚（它应该在轮廓里面）；抠图里没被点盖到的地方也要罚（它应该把轮廓填满）。
    两项都封顶：编出来的把手只算有限的一笔，不会把整个摆法带歪。"""
    total, rows = 0.0, []
    for v in views:
        cap = v.cap
        x, y, z, ok = v.project(P)
        xi, yi = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
        inside = ok & (xi >= 0) & (xi < v.w) & (yi >= 0) & (yi < v.h)
        d = np.full(len(P), cap, np.float32)
        d[inside] = np.minimum(v.dout[yi[inside], xi[inside]], cap)
        out = float(d.mean()) / cap
        y0, y1, x0, x1 = v.box
        near = inside & (yi >= y0) & (yi < y1) & (xi >= x0) & (xi < x1)
        cov = np.zeros((y1 - y0, x1 - x0), bool)
        cov[yi[near] - y0, xi[near] - x0] = True
        cov = ndimage.binary_dilation(cov, iterations=2 if cap > 4 else 1)
        miss = v.mask_c & ~cov
        if miss.any():
            dc = ndimage.distance_transform_edt(~cov)
            hole = float(np.minimum(dc[v.mask_c], cap).sum()) / cap / v.area
        else:
            hole = 0.0
        total += out + hole
        rows.append((v.k, out, hole))
    return (total / len(views), rows) if detail else total / len(views)


class Photo:
    """生成用的那张照片：生成模型带着它自己的颜色画回这个机位，应该和照片长得一样。
    只靠轮廓分不清朝向（圆杯子转多少度影子都差不多），颜色能分清。"""

    def __init__(self, scan, view, down):
        im = Image.open(f"{scan}/kf{view.k}.jpg").convert("RGB").resize((view.w, view.h), Image.BILINEAR)
        self.view = view
        self.scan = scan
        self.img = ndimage.gaussian_filter(np.asarray(im).astype(np.float32) / 255, (2.0, 2.0, 0))
        self.mask = ndimage.binary_erosion(view.mask, iterations=2)
        # 只在物体那一小块上画、上比
        ys, xs = np.nonzero(view.mask)
        self.box = (max(int(ys.min()) - 10, 0), min(int(ys.max()) + 11, view.h), max(int(xs.min()) - 10, 0), min(int(xs.max()) + 11, view.w))
        self.img_c = self.img[self.box[0]:self.box[1], self.box[2]:self.box[3]]
        self.mask_c = self.mask[self.box[0]:self.box[1], self.box[2]:self.box[3]]

    def loss(self, P, C, dump=None):
        v = self.view
        y0, y1, x0, x1 = self.box
        hh, ww = y1 - y0, x1 - x0
        x, y, z, ok = v.project(P)
        xi, yi = np.rint(x).astype(np.int64) - x0, np.rint(y).astype(np.int64) - y0
        inside = ok & (xi >= 0) & (xi < ww) & (yi >= 0) & (yi < hh)
        pix = yi[inside] * ww + xi[inside]
        zz, cc = z[inside], C[inside]
        order = np.lexsort((zz, pix))  # 每个像素里最近的排最前
        pix, zz, cc = pix[order], zz[order], cc[order]
        first = np.r_[True, pix[1:] != pix[:-1]]
        depth = np.full(ww * hh, np.inf, np.float32)
        depth[pix[first]] = zz[first]
        depth = ndimage.minimum_filter(depth.reshape(hh, ww), 5)  # 背面的点会从正面的点缝里漏出来，按附近最近的深度挡掉
        front = first & (zz <= depth.ravel()[pix] + 0.004)
        ren = np.zeros((hh * ww, 3), np.float32)
        got = np.zeros(hh * ww, bool)
        ren[pix[front]] = cc[front]
        got[pix[front]] = True
        ren, got = ren.reshape(hh, ww, 3), got.reshape(hh, ww)
        # 补缝再糊一下，和照片同样的模糊程度
        wgt = ndimage.gaussian_filter(got.astype(np.float32), 2.0)
        ren = ndimage.gaussian_filter(ren, (2.0, 2.0, 0)) / np.maximum(wgt, 1e-3)[:, :, None]
        use = self.mask_c & (wgt > 0.15)
        if dump:
            Image.fromarray((np.hstack([self.img_c, ren * (wgt > 0.15)[:, :, None], np.abs(ren - self.img_c) * use[:, :, None]]).clip(0, 1) * 255).astype(np.uint8)).rotate(-90, expand=True).save(dump)
        if use.sum() < 0.3 * self.mask_c.sum():
            return 0.5
        # 比的是「花纹对不对得上」（去掉各自的平均色后的相关程度），不是颜色差多少：
        # 按颜色差算的话，一面空白的白杯壁会比「小猫画歪了几毫米」得分还好，朝向就挑反了。
        a, b = ren[use] - ren[use].mean(0), self.img_c[use] - self.img_c[use].mean(0)
        ncc = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))
        return (1 - ncc) / 2 + 0.3 * float((self.mask_c & ~use).sum()) / max(int(self.mask_c.sum()), 1)


_JOB = {}


def _loss(p, P, C, views, photo):
    Q = _JOB["pose"].apply(P, p)
    return silhouette_loss(Q[::3], views) + _JOB["weight"] * photo.loss(Q, C)


def _expand(q, p):
    r = p.copy(); r[0] = q[0]; r[3:6] = q[1]; r[6:9] = q[2:5]
    return r


def _coarse(deg):
    """一个转角：先把统一缩放和位置凑一凑，回报凑完的得分。（小图）"""
    j = _JOB
    p = j["base"].copy(); p[0] = np.radians(deg)
    q0 = np.array([p[0], p[3], 0, 0, 0])
    sim = np.vstack([q0] + [q0 + np.eye(5)[i] * [0.06, 0.05, 0.005, 0.005, 0.005][i] for i in range(5)])
    r = optimize.minimize(lambda q: _loss(_expand(q, p), j["Pc"], j["Cc"], j["few"], j["photo_lo"]), q0, method="Nelder-Mead",
                          options={"initial_simplex": sim, "xatol": 1e-3, "fatol": 1e-4, "maxfev": 70})
    return float(r.fun), deg, _expand(r.x, p)


def _nm(p, P, C, views, photo, scale, maxfev, tol=1.0):
    j = _JOB
    step = np.array([0.05, 0.03, 0.03, 0.03, 0.03, 0.03, 0.003, 0.003, 0.003, 0.3 / j["pose"].d0]) * scale
    sim = np.vstack([p] + [p + np.eye(10)[i] * step[i] for i in range(10)])
    t = time.time()
    r = optimize.minimize(lambda q: _loss(q, P, C, views, photo), p, method="Nelder-Mead",
                          options={"initial_simplex": sim, "xatol": 1e-4 * tol, "fatol": 1e-6 * tol, "maxfev": maxfev})
    if os.environ.get("YD_PROF"):
        log(f"    走了 {r.nfev} 步（上限 {maxfev}），{time.time() - t:.1f} 秒，得分 {r.fun:.4f}")
    return float(r.fun), r.x


def _fine(p):
    """十个参数全放开：先在小图上（少取点、少用几张）走大半程。"""
    j = _JOB
    return _nm(p, j["Pq"], j["Cq"], j["lo"][:10], j["photo_lo"], 1.0, int(os.environ.get("YD_FINE", 300)), tol=5)


def _polish(p):
    """大图上收尾。（步数试过 160 / 100 / 60：得分只差千分之一，结果的体积差不到 1%，60 步省 3 秒。）"""
    j = _JOB
    return _nm(p, j["P"], j["C"], j["views"], j["photo"], 0.2, int(os.environ.get("YD_POLISH", 60)))


def _map(fn, items):
    """几个核一起算（对齐是纯 numpy，一个核跑太慢）。子进程起不来就老老实实一个个算。"""
    import multiprocessing as mp
    try:
        with mp.get_context("fork").Pool(min(len(items), 24)) as pool:
            return pool.map(fn, items)
    except Exception as e:
        log("并行没起来，改成一个个算：", e)
        return [fn(i) for i in items]


def align(G, C, H, views, photo, pose, note=log, weight=0.5):
    """G = 生成模型表面上的点（自己的坐标，y 朝上，已经挪到自己的中心），C = 这些点的颜色（0~1），H = 轮廓壳的点（世界坐标）。"""
    g0, g1 = G.min(0), G.max(0)
    h0, h1 = H.min(0), H.max(0)
    base = pose.start((h1[1] - h0[1]) / (g1[1] - g0[1]))
    lo = [v.shrunk() for v in views]
    _JOB.update(pose=pose, photo=photo, photo_lo=Photo(photo.scan, lo[0], 4), weight=weight, base=base, P=G, C=C, Pc=G[::2], Cc=C[::2], Pq=G[::3], Cq=C[::3],
                views=views, lo=lo, few=lo[:8])
    if os.environ.get("YD_PROF"):
        j = _JOB
        Q = pose.apply(G, base)
        for name, fn in [("摆 72k 点", lambda: pose.apply(G, base)), ("轮廓 大图14张", lambda: silhouette_loss(Q[::3], views)),
                         ("轮廓 小图10张", lambda: silhouette_loss(Q[::9], lo[:10])), ("颜色 大图", lambda: photo.loss(Q, C)),
                         ("颜色 小图", lambda: j["photo_lo"].loss(Q[::3], C[::3]))]:
            t = time.time()
            for _ in range(20):
                fn()
            note(f"  {name}: {(time.time() - t) / 20 * 1000:.1f} ms")
    coarse = sorted(_map(_coarse, list(range(0, 360, 15))), key=lambda t: t[0])
    note("粗找转角：" + "  ".join(f"{d}°={l:.3f}" for l, d, _ in coarse[:6]))
    starts = []
    for l, d, p in coarse:
        if all(min(abs(d - e[0]), 360 - abs(d - e[0])) >= 40 for e in starts):
            starts.append((d, p))
        if len(starts) == 2:
            break
    fine = _map(_fine, [p for _, p in starts])
    # 小图上分不出高下（差不到一成）的才两个都收尾，不然只收尾好的那个
    order = sorted(range(len(fine)), key=lambda i: fine[i][0])
    keep = [i for i in order if fine[i][0] <= 1.1 * fine[order[0]][0]]
    done = _map(_polish, [fine[i][1] for i in keep])
    starts, fine = [starts[i] for i in keep], done
    best = None
    for (d, _), (fun, x) in zip(starts, fine):
        Q = pose.apply(G, x)
        note(f"  从 {d}° 起：{fun:.4f} = 轮廓 {silhouette_loss(Q[::3], views):.4f} + {weight}×颜色 {photo.loss(Q, C):.4f}（转角 {np.degrees(x[0]) % 360:.1f}°，"
             f"倾 {np.degrees(x[1]):.1f}°/{np.degrees(x[2]):.1f}°，缩放 {np.exp(x[3]):.4f}/{np.exp(x[4]):.4f}/{np.exp(x[5]):.4f}，"
             f"它以为的拍摄距离 {1 / max(x[9], 1e-6) * 100:.0f} cm（真实 {pose.d0 * 100:.0f} cm））")
        if os.environ.get("YD_DUMP"):
            photo.loss(Q, C, f"{os.environ['YD_DUMP']}/photo_{d}.png")
        if best is None or fun < best[0]:
            best = (fun, x)
    Q = pose.apply(G, best[1])
    return best[1], silhouette_loss(Q[::3], views), photo.loss(Q, C)


# ---------- 合成 ----------

def signed_distance(mesh, pts, votes=5):
    """点到网格的带符号距离（里面为负）。网格可能有小破洞，里外用几个方向的射线各数一次交点、少数服从多数。"""
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    q = o3d.core.Tensor(pts.astype(np.float32))
    dist = scene.compute_distance(q).numpy()
    dirs = np.array([[1, 0.013, 0.007], [-1, 0.011, -0.009], [0.012, 1, 0.008], [0.009, -1, -0.013], [0.007, 0.011, 1], [-0.013, 0.008, -1], [0.577, 0.577, 0.577]], np.float32)[:votes]
    inside = np.zeros(len(pts), np.int32)
    for d in dirs:
        rays = np.concatenate([pts.astype(np.float32), np.broadcast_to(d / np.linalg.norm(d), pts.shape).astype(np.float32)], 1)
        inside += scene.count_intersections(o3d.core.Tensor(rays)).numpy() % 2
    return np.where(inside * 2 > votes, -dist, dist)


def unsigned_distance(mesh, pts):
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy()


def _runs(wall, d):
    """每个格子沿方向 d（三个分量都是 0/±1）一直走到格子边上，路上穿过几段墙：返回（是不是单数，有没有碰到墙）。"""
    ax = 1 if d[1] else (0 if d[0] else 2)
    w = np.moveaxis(wall, ax, 0)
    rest = [d[i] for i in range(3) if i != ax]
    odd = np.zeros(w.shape, bool)
    hit = np.zeros(w.shape, bool)
    order = range(w.shape[0] - 2, -1, -1) if d[ax] > 0 else range(1, w.shape[0])

    def shifted(a):
        # 取「往 d 方向走一步」那个格子的值；走出格子的算空的
        out = np.zeros_like(a)
        src = [slice(None)] * 2
        dst = [slice(None)] * 2
        for j, r in enumerate(rest):
            if r > 0:
                src[j], dst[j] = slice(1, None), slice(None, -1)
            elif r < 0:
                src[j], dst[j] = slice(None, -1), slice(1, None)
        out[tuple(dst)] = a[tuple(src)]
        return out

    for i in order:
        nxt = i + (1 if d[ax] > 0 else -1)
        wn = shifted(w[nxt])
        odd[i] = shifted(odd[nxt]) ^ (wn & ~w[i])
        hit[i] = shifted(hit[nxt]) | wn
    return np.moveaxis(odd, 0, ax), np.moveaxis(hit, 0, ax)


def shell_distance(mesh, pts, n, voxel, note=log):
    """生成模型是一层空心薄皮（有的地方是贴得很近的两层）：表面到处有几毫米的小破洞，底面常常整个是敞的。
    要给每个格子判里外。
    1. 灌水：离薄皮一格半以内的当墙（底下那层也当墙），从格子外圈往里灌，灌不到的是里面。表面的位置准，浮雕的沟也都在；
       可是只要有一个洞，水就漏进去，整个里面都成了「外面」。
    2. 所以进了水的格子再复核一遍：朝十三个方向（九个斜着朝上、四个水平；不朝下，敞着的底面就碍不着）各走到头，
       数路上穿过几段墙，单数 = 在里面，少数服从多数；还要大多数方向都被墙挡着（看不到天）。
       小洞只会骗过恰好穿过它的那一两个方向。复核说在里面的，成块的算回里面。
    返回带符号距离：大小用到薄皮的精确距离，正负按上面两步。"""
    seal = 1.5
    tau = seal * voxel
    ug = unsigned_distance(mesh, pts).reshape(n)
    seed = np.zeros(n, bool)
    seed[0], seed[-1], seed[:, -1], seed[:, :, 0], seed[:, :, -1] = True, True, True, True, True
    wall = ug < tau
    floor = wall.copy()
    floor[:, 0, :] = True
    lab, k = ndimage.label(~floor)
    ids = np.unique(lab[seed & ~floor])
    water = np.isin(lab, ids[ids > 0])
    dry = float((~water).mean())

    dirs = [(x, 1, z) for x in (-1, 0, 1) for z in (-1, 0, 1)] + [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]
    votes = np.zeros(n, np.int8)
    sky = np.zeros(n, np.int8)
    for d in dirs:
        odd, hit = _runs(wall, d)
        votes += odd
        sky += ~hit
    # 真在外面的格子，总有一半方向一路畅通看得到天；漏进去的只有正对洞口的一两个方向看得到。
    # （光数单双不够：贴着杯壁外面、正好和茶面一样高的地方，水平看过去茶面那层皮连成一整段墙，也会数成单数。）
    plug = water & (votes * 2 > len(dirs)) & (sky <= 3)
    # 零星几格是擦着墙边数错的，不要；成块的才是漏进去的。
    # （不能用「先收一圈再放一圈」去零星：杯口那一圈瓷是里外两层皮夹着两三格厚的一条缝，一收就没了，杯壁上会被挖出一道沟。）
    lab, k = ndimage.label(plug)
    if k:
        size = ndimage.sum(np.ones(n, np.float32), lab, range(1, k + 1))
        plug = np.isin(lab, 1 + np.flatnonzero(size >= 30))
    if not plug.any():
        d = ndimage.distance_transform_edt(~water) * voxel
        inside = d >= tau
        note(f"里外：灌水灌不到的占 {dry * 100:.1f}%，没有漏进去的，里面共 {inside.mean() * 100:.1f}%")
        return np.where(inside, -ug, ug)
    # 补回来的那一块：洞口那里它和水直接挨着，没有墙隔着，所以它自己不用再往里收
    hole = plug & ndimage.binary_dilation(water & ~plug)  # 洞口：补回来的格子直接挨着水
    water &= ~plug
    d = ndimage.distance_transform_edt(~water) * voxel
    inside = ndimage.binary_fill_holes((d >= tau) | plug)  # 实心里面零星没补上的小空腔也填上（切开会看到）
    mag = ug
    if hole.any():
        # 洞口那一片没有薄皮可依，里外是投票投出来的，边上参差不齐：在洞口附近把里外抹匀，补成一块顺着周围表面的平滑补丁；
        # 那里到表面的距离也改成到这块补丁的距离（原来量的是到洞边薄皮的距离，过零的地方会是一级台阶）。
        near = ndimage.binary_dilation(hole, iterations=6)
        soft = ndimage.gaussian_filter(inside.astype(np.float32), 2.0) > 0.5
        inside = np.where(near, soft, inside)
        dm = np.where(inside, ndimage.distance_transform_edt(inside), ndimage.distance_transform_edt(~inside)) * voxel - 0.5 * voxel
        patch = near & (dm + voxel < ug)
        mag = np.where(patch, np.maximum(dm, 0.1 * voxel), ug)
    note(f"里外：灌水灌不到的占 {dry * 100:.1f}%；复核后补回 {plug.mean() * 100:.1f}%（从破洞漏进去的），洞口 {int(hole.sum())} 格，里面共 {inside.mean() * 100:.1f}%")
    return np.where(inside, -mag, mag)


def splat(view, P, grow=1):
    """点投到一张照片里，返回盖住的像素。"""
    x, y, z, ok = view.project(P)
    xi, yi = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
    inside = ok & (xi >= 0) & (xi < view.w) & (yi >= 0) & (yi < view.h)
    cov = np.zeros((view.h, view.w), bool)
    cov[yi[inside], xi[inside]] = True
    if grow:
        cov = ndimage.binary_dilation(cov, iterations=grow)
    return cov, xi, yi, inside


def fuse(hull, gen, voxel, slack, views, note=log, lap=lambda name: None):
    """轮廓壳 ∩（生成模型放大 slack），再把「削掉之后照片里的抠图盖不住了」的地方按轮廓壳补回来。
    这样合成结果在每张照片里的影子和轮廓壳一样大，和轮廓壳的差别只剩照片影子看不出来的凹陷。"""
    import open3d as o3d
    from skimage import measure
    hv, gv = np.asarray(hull.vertices), np.asarray(gen.vertices)
    lo = np.minimum(hv.min(0), gv.min(0)) - 4 * voxel
    hi = np.maximum(hv.max(0), gv.max(0)) + 4 * voxel
    lo[1] = hv[:, 1].min() - 1.5 * voxel  # 桌面以下不要
    hi[1] = hv[:, 1].max() + 4 * voxel
    n = tuple(int(x) for x in np.ceil((hi - lo) / voxel).astype(int) + 1)
    ax = [lo[i] + np.arange(n[i]) * voxel for i in range(3)]
    pts = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    sh = signed_distance(hull, pts, votes=3).reshape(n)
    lap("手机模型的距离场")
    sg = shell_distance(gen, pts, n, voxel, note)
    lap("生成模型的距离场")
    note(f"格子 {n[0]}×{n[1]}×{n[2]}，每格 {voxel * 1000:.2f} mm")
    # 两边差不多的地方信轮廓壳：它是很多张照片量出来的，表面的位置是准的；生成模型只是「像」，表面会里外晃一两毫米，
    # 照它来的话照片贴上去就对不齐（瓶子上的字出重影）。只有生成模型明显凹进去的地方（杯口、浮雕的沟）才听它的。
    # sg - sh ≈ 这一处生成模型的表面比轮廓壳的表面往里多少。
    size = float((hv.max(0) - hv.min(0)).max())
    tol = float(np.clip(0.012 * size, 0.001, 0.006))
    t = np.clip(((sg - sh) - 0.6 * tol) / tol, 0, 1)
    w = t * t * (3 - 2 * t)
    f = sh + w * (np.maximum(sh, sg - slack) - sh)
    note(f"两边相差不到 {0.6 * tol * 1000:.1f} mm 的地方用手机的表面，超过 {1.6 * tol * 1000:.1f} mm 的用生成的")
    vol = lambda a: float((a < 0).sum()) * voxel ** 3 * 1e6
    stats = {"hull_cc": vol(sh), "gen_cc": vol(sg), "cut_cc": vol(f),
             "gen_outside_hull": float(((sg < 0) & (sh > 0)).sum()) / max(float((sg < 0).sum()), 1)}
    lap("取交集")
    # 补回：削掉的格子里，有哪些在照片里落在「抠图里、但现在没东西盖」的像素上
    occ = f < 0
    removed = (sh < 0) & ~occ
    if removed.any() and views:
        # 两打方向分散的照片就够判断了，不用每张都看
        views = spread(views, (hv.min(0) + hv.max(0)) / 2, 24, 0)
        rim = occ & ~ndimage.binary_erosion(occ)
        Pf = pts[rim.ravel()]
        Pr = pts[removed.ravel()]
        votes = np.zeros(len(Pr), np.int32)
        for v in views:
            cov, _, _, _ = splat(v, Pf, grow=1)
            cov = ndimage.binary_fill_holes(cov)
            bare = ndimage.binary_opening(v.mask & ~cov, iterations=1)
            if not bare.any():
                continue
            x, y, z, ok = v.project(Pr)
            xi, yi = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
            inside = ok & (xi >= 0) & (xi < v.w) & (yi >= 0) & (yi < v.h)
            votes[inside] += bare[yi[inside], xi[inside]]
        back = np.zeros(occ.shape, bool)
        back.ravel()[np.flatnonzero(removed.ravel())[votes >= 2]] = True
        back = ndimage.binary_opening(back, iterations=1)
        f = np.where(back, sh, f)
        stats["restored_cc"] = float(back.sum()) * voxel ** 3 * 1e6
    stats["fused_cc"] = vol(f)
    lap("补回")
    # 只留最大的一块
    lab, k = ndimage.label(f < 0)
    if k > 1:
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, k + 1))
        keep = 1 + int(np.argmax(sizes))
        f = np.where((lab == keep) | (f >= 0), f, voxel)
    f = ndimage.gaussian_filter(f, 0.7)
    f = np.pad(f, 1, constant_values=voxel)
    V, F, _, _ = measure.marching_cubes(f, 0.0, spacing=(voxel,) * 3)
    V += lo - voxel
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F[:, ::-1]))
    lap("出网格")
    return m, stats


def coverage(mesh, views, n=60000):
    """合成后的模型在每张照片里盖住了抠图的多少（没盖住的比例）。"""
    P = np.asarray(mesh.sample_points_uniformly(n).points)
    out = []
    for v in views:
        x, y, z, ok = v.project(P)
        xi, yi = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
        inside = ok & (xi >= 0) & (xi < v.w) & (yi >= 0) & (yi < v.h)
        cov = np.zeros((v.h, v.w), bool)
        cov[yi[inside], xi[inside]] = True
        cov = ndimage.binary_closing(ndimage.binary_dilation(cov, iterations=2), iterations=2)
        out.append(float((v.mask & ~cov).sum()) / v.area)
    return np.array(out)


def raycast(view, mesh, down):
    """从这张照片的机位看网格：每个像素打一条光线。返回（打到的三角形编号，重心坐标，法线朝向相机的程度）。"""
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    W, Hh = view.w * down, view.h * down
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(Hh) + 0.5)
    d = np.stack([(u - view.cx * down) / (view.fx * down), -(v - view.cy * down) / (view.fy * down), -np.ones_like(u)], -1) @ view.R.T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    rays = np.concatenate([np.broadcast_to(view.t, d.shape), d], -1).astype(np.float32)
    r = scene.cast_rays(o3d.core.Tensor(rays))
    tri = r["primitive_ids"].numpy().astype(np.int64)
    hit = np.isfinite(r["t_hit"].numpy())
    nrm = r["primitive_normals"].numpy()
    shade = np.abs((nrm * d).sum(-1))
    return np.where(hit, tri, -1), r["primitive_uvs"].numpy(), shade


def overlay(view, scan, mesh, colors, path, down, clay=None):
    """左：照片；中：生成模型按对齐结果从同一机位画（带它自己的颜色）；右：合成后的素模。绿线 = 抠图边。"""
    im = np.asarray(Image.open(f"{scan}/kf{view.k}.jpg").convert("RGB")).astype(np.float32)
    big = np.kron(view.mask, np.ones((down, down), bool))
    edge = big ^ ndimage.binary_erosion(big)
    panels = [im]
    for m, col in [(mesh, colors)] + ([(clay, None)] if clay is not None else []):
        tri, uv, shade = raycast(view, m, down)
        F = np.asarray(m.triangles)
        ren = im * 0.3
        hit = tri >= 0
        if col is not None:
            f = F[tri[hit]]
            w = np.c_[1 - uv[hit].sum(1), uv[hit]]
            ren[hit] = (col[f] * w[:, :, None]).sum(1) * (0.55 + 0.45 * shade[hit, None])
        else:
            ren[hit] = np.array([225, 220, 205]) * (0.25 + 0.75 * shade[hit, None] ** 1.5)
        ren[edge] = (0, 255, 0)
        panels.append(ren)
    ys, xs = np.nonzero(big)
    y0, y1, x0, x1 = max(ys.min() - 20, 0), ys.max() + 20, max(xs.min() - 20, 0), xs.max() + 20
    both = np.hstack([q[y0:y1, x0:x1] for q in panels]).astype(np.uint8)
    out = Image.fromarray(both).rotate(-90, expand=True)
    out.resize((out.width * 2, out.height * 2), Image.LANCZOS).save(path, quality=90)


class Session:
    """一次精修：照片和手机的模型只读一遍；生成模型可以来好几个（同一张照片换随机种子各生成一次），
    每个各自对齐（`align`），挑一个去合成（`finish`）。"""

    def __init__(self, scan, hull_path, cond, note=log):
        self.scan, self.cond, self.note = scan, cond, note
        self.t0 = time.time()
        self.laps, self.mark = [], time.time()
        meta, views = load_views(scan)
        hull = read_mesh(hull_path)
        hull.remove_duplicated_vertices(); hull.remove_degenerate_triangles()
        self.hull = hull
        self.views = restrict(views, hull, note)
        self.H = np.asarray(hull.sample_points_uniformly(20000).points)
        # 对齐只用拍全了的（加上生成用的那张）
        full = [v for v in self.views if v.whole or v.k == cond]
        if len(full) < 6:
            full = self.views
        self.centre = (self.H.min(0) + self.H.max(0)) / 2
        first = next((i for i, v in enumerate(full) if v.k == cond), 0)
        self.use = spread(full, self.centre, 14, first)
        for v in self.use:
            v.prepare()
        note(f"照片 {len(self.views)} 张里挑 {len(self.use)} 张对齐：{[v.k for v in self.use]}")
        self.hl = silhouette_loss(self.H, self.use)
        self.pose = Pose(self.centre, self.use[0].t)
        self.photo = Photo(scan, self.use[0], 2)
        # 生成用的那张照片是从哪个方向拍的（绕竖轴的角度）
        self.azimuth = float(np.degrees(np.arctan2(self.pose.n[0], self.pose.n[2])))
        self.lap("读")

    def lap(self, name):
        now = time.time()
        self.laps.append(f"{name} {now - self.mark:.1f}")
        self.mark = now

    def align(self, glb_path):
        """一个生成模型摆到照片上。返回一个「候选」（字典）：摆法、得分、它的网格。"""
        import trimesh
        t = time.time()
        gm = trimesh.load(glb_path, force="mesh", process=False)
        GV, GF = np.asarray(gm.vertices, np.float64), np.asarray(gm.faces)
        try:
            gcol = np.asarray(gm.visual.to_color().vertex_colors)[:, :3].astype(np.float32)
        except Exception:
            gcol = np.full((len(GV), 3), 200, np.float32)
        # 表面均匀取点（带颜色，画叠加图用）
        tri = GV[GF]
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        rng = np.random.default_rng(0)
        pick = rng.choice(len(GF), 72000, p=area / area.sum())
        b = rng.random((len(pick), 2)); flip = b.sum(1) > 1; b[flip] = 1 - b[flip]
        w = np.c_[1 - b.sum(1), b]
        G = (tri[pick] * w[:, :, None]).sum(1)
        Gc = (gcol[GF[pick]] * w[:, :, None]).sum(1)
        gc = np.median(G, 0)
        gc[1] = (G[:, 1].min() + G[:, 1].max()) / 2
        p, loss, ploss = align(G - gc, Gc / 255, self.H, self.use, self.photo, self.pose, self.note)
        yaw = float(np.degrees(p[0]) % 360)
        # 大模型是照着那张照片做的，做出来的东西「正面」应该朝着拍照的方向。对齐出来差得远，说明它把朝向理解错了。
        turn = (yaw - self.azimuth + 180) % 360 - 180
        c = {"p": p, "loss": float(loss), "ploss": float(ploss), "yaw": yaw, "turn": float(turn), "GV": GV, "GF": GF, "gcol": gcol, "gc": gc, "glb": glb_path}
        c["fits"] = bool(loss <= fit_limit(self.hl))
        c["good"] = good(c)
        self.note(f"对齐：轮廓 {loss:.4f}（轮廓壳自己 {self.hl:.4f}），颜色 {ploss:.4f}，朝向偏 {turn:+.0f}°，"
                  f"{'合格' if c['good'] else '不合格'}，用时 {time.time() - t:.1f}s")
        self.lap("对齐")
        return c

    def finish(self, c, out_path, debug=None, voxel=None, slack=0.0012, faces=60000, later=None):
        """挑中的那个候选和手机的模型合成，写出网格，返回各项数字。
        `later`：给一个列表的话，调试图不在这里画（要一两秒），把画图的函数放进去，调用的人等结果交出去之后再画。"""
        import open3d as o3d
        note, hull, views, use, pose, p = self.note, self.hull, self.views, self.use, self.pose, c["p"]
        GV, GF, gcol = c["GV"], c["GF"], c["gcol"]
        # 生成模型搬到世界坐标
        W = pose.apply(GV - c["gc"], p)
        gen = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(W), o3d.utility.Vector3iVector(GF))
        if np.exp(p[3:6]).prod() < 0:
            gen.triangles = o3d.utility.Vector3iVector(GF[:, ::-1])
        size = np.asarray(hull.vertices).max(0) - np.asarray(hull.vertices).min(0)
        if voxel is None:
            voxel = float(np.clip(size.max() / 150, 0.0006, 0.004))
        for v in views:
            if v.dout is None:
                v.prepare()
        self.lap("备照片")
        fused, stats = fuse(hull, gen, voxel, slack, views, note, self.lap)
        fused.remove_unreferenced_vertices()
        if len(fused.triangles) > faces:
            fused = fused.simplify_quadric_decimation(faces)
            fused.remove_degenerate_triangles(); fused.remove_unreferenced_vertices()
        fused.compute_vertex_normals()
        self.lap("减面")
        miss_h = coverage(hull, views)
        miss_f = coverage(fused, views)
        lost = np.sort(miss_f - miss_h)
        self.lap("检查")
        stats.update({"align_loss": c["loss"], "photo_loss": c["ploss"], "hull_loss": float(self.hl), "voxel_mm": voxel * 1000,
                      "faces": len(fused.triangles),
                      "lost_median": float(np.median(lost)), "lost_p90": float(lost[int(len(lost) * 0.9)]),
                      "yaw": c["yaw"], "turn": c["turn"], "good": bool(c["good"]), "tilt": [float(np.degrees(p[1])), float(np.degrees(p[2]))],
                      "scale": [float(x) for x in np.exp(p[3:6])], "assumed_cm": float(1 / max(p[9], 1e-6) * 100), "true_cm": pose.d0 * 100,
                      "seconds": round(time.time() - self.t0, 1)})
        write_mesh(out_path, fused)
        self.lap("写")
        note("结果：" + json.dumps(stats, ensure_ascii=False))
        note("各步用时（秒）：" + "  ".join(self.laps))
        scan = self.scan

        def draw():
            os.makedirs(debug, exist_ok=True)
            o3d.io.write_triangle_mesh(debug + "/gen_world.obj", gen)
            for v in use[:3]:
                overlay(v, scan, gen, gcol, f"{debug}/overlay_{v.k}.jpg", 2, fused)

        if debug and later is not None:
            later.append(draw)
        elif debug:
            draw()
        return stats


def good(c):
    """这个生成结果像不像样。同一张照片换个随机种子，大模型有时把细节做对，有时做歪（杯子上的猫头扭到一边去）——
    做歪的合成之后形状看着差不多，照片一贴上去就全是条纹。量过八个种子：贴图干净的三个，朝向都和拍照方向一致（差十来度）、
    颜色得分 0.075~0.105；有条纹的五个，要么朝向转了几十上百度，要么颜色得分在 0.116 以上。"""
    return c["fits"] and abs(c["turn"]) <= 30 and c["ploss"] <= 0.11


def fit_limit(hull_loss):
    """轮廓对得上的门槛：生成的模型比手机的轮廓壳差出这么多，就是对不上（多半生成的不是这个东西）。"""
    return max(1.6 * hull_loss, hull_loss + 0.03)


def better(a, b):
    """两个候选哪个更可取：先看轮廓对不对得上、合不合格，再看朝向对不对，最后看颜色对得怎么样。"""
    ka = (not a["fits"], not a["good"], abs(a["turn"]) > 30, a["ploss"])
    kb = (not b["fits"], not b["good"], abs(b["turn"]) > 30, b["ploss"])
    return a if ka <= kb else b


def run(scan, hull_path, glb_path, cond, out_path, debug=None, voxel=None, slack=0.0012, faces=60000, note=log, stage=lambda s: None, later=None):
    """只有一个生成模型的时候：读、对齐、合成一口气做完。"""
    s = Session(scan, hull_path, cond, note)
    stage("对齐")
    c = s.align(glb_path)
    stage("合成")
    return s.finish(c, out_path, debug, voxel, slack, faces, later)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scan"); ap.add_argument("hull"); ap.add_argument("glb"); ap.add_argument("cond", type=int); ap.add_argument("out")
    ap.add_argument("--debug"); ap.add_argument("--voxel", type=float); ap.add_argument("--slack", type=float, default=0.0012)
    a = ap.parse_args()
    run(a.scan, a.hull, a.glb, a.cond, a.out, a.debug, a.voxel, a.slack)
