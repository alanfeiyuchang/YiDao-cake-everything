#!/bin/bash
# 照片建模服务（这台 Mac 上跑苹果的 Object Capture 算法，手机扫描时把高清照片传过来）。
# 手机和 Mac 要在同一个网络里；Mac 睡了就没了，重开一下。
#   tools/photo.sh          编译（有改动才编）并开起来；已经开着就只报地址
#   tools/photo.sh stop     关
#   tools/photo.sh restart  重开（改了 server.py / pgjob.swift 之后）
#   tools/photo.sh log      看服务日志
#   tools/photo.sh build    只编译
set -e
cd "$(dirname "$0")/photo"
PORT=8791
ROOT="$HOME/yidao-photo"
PIDFILE="$ROOT/server.pid"
mkdir -p "$ROOT"

build() {
  if [ ! -x pgjob ] || [ pgjob.swift -nt pgjob ]; then
    echo "编译建模程序…"
    swiftc -O pgjob.swift -o pgjob 2>&1 | grep -v "warning:" | grep -v "^ *[|^~]" | head -20 || true
    [ -x pgjob ] || { echo "编译失败"; exit 1; }
  fi
}

stop() {
  if [ -f "$PIDFILE" ]; then
    kill "$(cat "$PIDFILE")" 2>/dev/null && echo "已关" || true
    rm -f "$PIDFILE"
  fi
}

running() { curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q "^yidao-photo"; }

case "$1" in
  stop) stop; exit ;;
  log) tail -n "${2:-40}" "$ROOT/server.log"; exit ;;
  build) build; exit ;;
  restart) stop; sleep 0.5 ;;
esac

build
if running; then echo "已经开着：$(ipconfig getifaddr en0 2>/dev/null):$PORT"; exit; fi
nohup python3 server.py >> "$ROOT/server.log" 2>&1 &
echo $! > "$PIDFILE"
for _ in 1 2 3 4 5 6 7 8 9 10; do
  running && { echo "开了：$(ipconfig getifaddr en0 2>/dev/null):$PORT（日志 $ROOT/server.log）"; exit; }
  python3 -c 'import time; time.sleep(0.3)'
done
echo "没开起来，看 $ROOT/server.log"; exit 1
