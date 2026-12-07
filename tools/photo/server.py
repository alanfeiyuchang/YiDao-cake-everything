#!/usr/bin/env python3
"""一刀的照片建模服务（跑在 Mac 上，端口 8791）。

手机扫描时把高清照片一张张传上来；扫完交上主物件范围，这里起 pgjob（苹果的照片建模）算，
手机隔一会儿来问进度，算完把模型取走。一次只算一个，后来的排队。

    GET  /health                -> yidao-photo …
    POST /photo/<sid>/<n>       照片（JPEG），相机位置放在 X-Pose 头里（JSON）
    POST /photo/<sid>/finish    扫完了：{tableY, focus, lo, hi, scale, photos}
    GET  /photo/<sid>           -> {state, stage, note, fast, fastNote}
    GET  /photo/<sid>/fast      -> 快速版模型（照片缩小、隔张取，十几二十秒就有；fast = true 之后来取）
    GET  /photo/<sid>/result    -> 完整版模型（YDP1，格式见 YiDao/Photos.swift）
    POST /photo/<sid>/cancel    不要了

每次扫描的东西留在 ~/yidao-photo/jobs/<sid>/（照片、OBJ 模型、贴图），最多留 KEEP 个，旧的自动删。
只用标准库。用 tools/photo.sh 开关。
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("YIDAO_PHOTO_PORT", "8791"))
ROOT = os.path.expanduser(os.environ.get("YIDAO_PHOTO_DIR", "~/yidao-photo"))
JOBS = os.path.join(ROOT, "jobs")
HERE = os.path.dirname(os.path.abspath(__file__))
PGJOB = os.path.join(HERE, "pgjob")
EXTRA = os.environ.get("YIDAO_PHOTO_ARGS", "").split()
# 快速版：照片缩到长边 FAST_SIDE、隔张取到 FAST_COUNT 张上下、用预览档。YIDAO_PHOTO_FAST=off 不做。
FAST = os.environ.get("YIDAO_PHOTO_FAST", "on") != "off"
FAST_SIDE = 1536
FAST_COUNT = 40
# 完整版：照片先缩到长边这么大再算（手机传上来的是 3072，原图留在任务目录里）。
# 3072 原样要 130～144 秒，2048 是 99 秒，肉眼几乎看不出差别。YIDAO_PHOTO_SIDE=0 用原图。
FULL_SIDE = int(os.environ.get("YIDAO_PHOTO_SIDE", "2048"))
KEEP = 12
MAX_PHOTO = 40 << 20
MAX_PHOTOS = 400
LIMIT = 25 * 60        # 一次建模最多算这么久（秒）
SID = re.compile(r"^[a-z0-9]{4,16}$")

lock = threading.Lock()
procs = {}            # sid -> Popen
cancelled = set()
queue_lock = threading.Lock()   # 一次只算一个


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def job_dir(sid):
    return os.path.join(JOBS, sid)


def read_status(sid):
    try:
        with open(os.path.join(job_dir(sid), "status.json")) as f:
            return json.load(f)
    except Exception:
        return None


def write_status(sid, state, stage="", note=""):
    d = job_dir(sid)
    tmp = os.path.join(d, "status.tmp")
    try:
        with open(tmp, "w") as f:
            json.dump({"state": state, "stage": stage, "note": note}, f, ensure_ascii=False)
        os.replace(tmp, os.path.join(d, "status.json"))
    except Exception:
        pass


def prune():
    try:
        dirs = sorted((os.path.join(JOBS, n) for n in os.listdir(JOBS)), key=os.path.getmtime)
    except Exception:
        return
    with lock:
        busy = set(procs)
    for d in dirs[:-KEEP]:
        if os.path.basename(d) not in busy:
            shutil.rmtree(d, ignore_errors=True)


def run(sid):
    d = job_dir(sid)
    write_status(sid, "running", "排队")
    with queue_lock:
        if sid in cancelled:
            return
        count = sum(1 for n in os.listdir(d) if n.endswith(".jpg"))
        say(f"{sid} 开始算")
        t0 = time.time()
        steps = []
        if FAST:
            steps.append(("log-fast.txt", ["quick", f"side={FAST_SIDE}", f"every={max(1, round(count / FAST_COUNT))}", "detail=preview"]))
        steps.append(("log.txt", ([f"side={FULL_SIDE}"] if FULL_SIDE > 0 else []) + EXTRA))
        code = 0
        for name, args in steps:
            if sid in cancelled:
                break
            with open(os.path.join(d, name), "w") as log:
                p = subprocess.Popen([PGJOB, d] + args, stdout=log, stderr=subprocess.STDOUT)
                with lock:
                    procs[sid] = p
                try:
                    code = p.wait(timeout=LIMIT)
                except subprocess.TimeoutExpired:
                    p.kill()
                    code = p.wait()
                    if "quick" not in args:
                        write_status(sid, "failed", "", f"算了 {LIMIT // 60} 分钟还没好，停了")
            if "quick" in args:
                say(f"{sid} 快速版{'好了' if code == 0 else '没成'}（{time.time() - t0:.0f} 秒）")
                write_status(sid, "running", "完整版 排队")
        with lock:
            procs.pop(sid, None)
        st = read_status(sid) or {}
        if sid in cancelled:
            say(f"{sid} 被取消")
            shutil.rmtree(d, ignore_errors=True)
            return
        if code != 0 and st.get("state") != "failed":
            write_status(sid, "failed", "", f"建模程序异常退出（{code}），看 {d}/log.txt")
            st = read_status(sid) or {}
        say(f"{sid} {st.get('state')}（{time.time() - t0:.0f} 秒）{st.get('note', '')}")
    prune()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def reply(self, code, body=b"", kind="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self, limit):
        n = int(self.headers.get("Content-Length") or 0)
        if n < 0 or n > limit:
            return None
        return self.rfile.read(n)

    def parts(self):
        p = [x for x in self.path.split("?")[0].split("/") if x]
        if len(p) >= 2 and p[0] == "photo" and SID.match(p[1]):
            return p[1], (p[2] if len(p) > 2 else "")
        return None, ""

    def do_GET(self):
        if self.path.split("?")[0] == "/health":
            return self.reply(200, "yidao-photo ok" if os.access(PGJOB, os.X_OK) else "yidao-photo 但建模程序没编译", "text/plain; charset=utf-8")
        sid, what = self.parts()
        if not sid:
            return self.reply(404)
        d = job_dir(sid)
        if what == "":
            st = read_status(sid)
            if st is None:
                st = {"state": "uploading", "stage": "", "note": ""} if os.path.isdir(d) else {"state": "failed", "stage": "", "note": "Mac 上没有这次扫描"}
            st["fast"] = os.path.isfile(os.path.join(d, "fast.ydp"))
            try:
                with open(os.path.join(d, "fast.json")) as f:
                    st["fastNote"] = json.load(f).get("note", "")
            except Exception:
                pass
            return self.reply(200, st)
        if what in ("result", "fast"):
            path = os.path.join(d, "result.ydp" if what == "result" else "fast.ydp")
            if not os.path.isfile(path):
                return self.reply(404)
            with open(path, "rb") as f:
                return self.reply(200, f.read(), "application/octet-stream")
        self.reply(404)

    def do_POST(self):
        sid, what = self.parts()
        if not sid:
            self.body(MAX_PHOTO)
            return self.reply(404)
        d = job_dir(sid)
        if what.isdigit():
            data = self.body(MAX_PHOTO)
            n = int(what)
            if data is None or n >= 100000 or data[:2] != b"\xff\xd8":
                return self.reply(400)
            try:
                pose = json.loads(self.headers.get("X-Pose") or "")
                assert isinstance(pose, dict) and len(pose.get("cam", [])) == 16
            except Exception:
                return self.reply(400)
            if sid in cancelled or os.path.isfile(os.path.join(d, "meta.json")):
                return self.reply(409)
            os.makedirs(d, exist_ok=True)
            if len(os.listdir(d)) > MAX_PHOTOS * 2:
                return self.reply(413)
            with open(os.path.join(d, f"p{n}.jpg"), "wb") as f:
                f.write(data)
            with open(os.path.join(d, f"p{n}.json"), "w") as f:
                json.dump(pose, f)
            return self.reply(200, {"ok": True})
        data = self.body(1 << 20)
        if data is None:
            return self.reply(400)
        if what == "finish":
            try:
                meta = json.loads(data)
                assert all(k in meta for k in ("tableY", "lo", "hi"))
            except Exception:
                return self.reply(400)
            if not os.path.isdir(d) or sid in cancelled:
                return self.reply(404)
            if os.path.isfile(os.path.join(d, "meta.json")):
                return self.reply(200, {"ok": True})
            with open(os.path.join(d, "meta.json"), "w") as f:
                json.dump(meta, f)
            count = sum(1 for n in os.listdir(d) if n.endswith(".jpg"))
            say(f"{sid} 收齐 {count} 张照片")
            threading.Thread(target=run, args=(sid,), daemon=True).start()
            return self.reply(200, {"ok": True})
        if what == "cancel":
            cancelled.add(sid)
            with lock:
                p = procs.get(sid)
            if p:
                p.terminate()
            elif os.path.isdir(d) and not os.path.isfile(os.path.join(d, "result.ydp")):
                # 还没算或者没算成的才删；算好了的留着（照片和模型都在里面）。
                shutil.rmtree(d, ignore_errors=True)
            return self.reply(200, {"ok": True})
        self.reply(404)


if __name__ == "__main__":
    os.makedirs(JOBS, exist_ok=True)
    if not os.access(PGJOB, os.X_OK):
        say(f"注意：{PGJOB} 还没编译（跑一下 tools/photo.sh）")
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    srv.daemon_threads = True
    say(f"照片建模服务开在 {PORT}，东西放在 {ROOT}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)
