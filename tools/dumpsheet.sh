#!/bin/bash
# 回放一次扫描并把每隔一张关键帧的「前景轮廓」拼成四行图，放到 shots/<名字>-rowN.png。
#   tools/dumpsheet.sh <名字> <扫描目录> [启动参数…]
SIM=${YD_SIM:-92C164C0-0875-4083-BD5D-F22D5B3E9653}
NAME=$1; SCAN=$2; shift 2
cd "$(dirname "$0")/.."
YD_MARK="YD play" tools/shot.sh "$NAME" "1 4" -replay "$PWD/$SCAN" -replayStart 5 -replayStill YES -dump YES -dumpStep 2 "$@" >/dev/null
D=$(xcrun simctl get_app_container "$SIM" com.feiyuchang.yidao data)/Documents/dump
T=$(mktemp -d)
# 拼图的小工具（tools/tile.swift），第一次用时编到缓存目录里。
TILE=$HOME/Library/Caches/yidao-tile
[ -x "$TILE" ] && [ "$TILE" -nt tools/tile.swift ] || swiftc -O tools/tile.swift -o "$TILE" || exit 1
for i in $(seq 0 2 38); do [ -f "$D/mask$i.png" ] && sips -Z 480 "$D/mask$i.png" --out "$T/s$i.png" >/dev/null; done
for r in 0 1 2 3; do
  FILES=""; for c in 0 1 2 3 4; do f="$T/s$(( (r * 5 + c) * 2 )).png"; [ -f "$f" ] && FILES="$FILES $f"; done
  [ -n "$FILES" ] && "$TILE" "shots/$NAME-row$r.png" $FILES
done
for i in ${YD_HEIGHTS:-4 16 24 26}; do [ -f "$D/height$i.png" ] && cp "$D/height$i.png" "shots/$NAME-height$i.png"; done
# 模型投回各张照片的对照图：每隔 4 张一张，拼成两行。
for r in 0 1; do
  FILES=""; for c in 0 1 2 3 4; do i=$(( (r * 5 + c) * 4 )); [ -f "$D/hull$i.png" ] && sips -Z 560 "$D/hull$i.png" --out "$T/h$i.png" >/dev/null && FILES="$FILES $T/h$i.png"; done
  [ -n "$FILES" ] && "$TILE" "shots/$NAME-hull$r.png" $FILES
done
cp "$D/table.png" "shots/$NAME-table.png" 2>/dev/null
grep -E "重校|物体|play|选中|划一刀" "shots/$NAME.log" | grep -v 补洞
