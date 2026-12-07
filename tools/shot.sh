#!/bin/bash
# 在模拟器里跑一段剧本并按时间截图到 shots/，不开窗口、不出声（一律 -mute YES）。
#   tools/shot.sh <名字> "<秒 秒 秒…>" [启动参数…]     例：tools/shot.sh cut "12 14 16" -sim cut
# 计时从应用打印「YD ready」开始；YD_MARK="YD play" 可以改成从别的日志行开始（比如建模完成）。日志在 shots/<名字>.log。
SIM=${YD_SIM:-92C164C0-0875-4083-BD5D-F22D5B3E9653}
BUNDLE=com.feiyuchang.yidao
MARK=${YD_MARK:-YD ready}
NAME=$1; TIMES=$2; shift 2
cd "$(dirname "$0")/.."
mkdir -p shots
xcrun simctl terminate "$SIM" "$BUNDLE" >/dev/null 2>&1
rm -f "shots/$NAME.log" shots/$NAME-*.png
xcrun simctl launch --stdout="$PWD/shots/$NAME.log" --stderr="$PWD/shots/$NAME.log" "$SIM" "$BUNDLE" -mute YES "$@" >/dev/null
for i in $(seq 1 240); do grep -q "$MARK" "shots/$NAME.log" 2>/dev/null && break; python3 -c 'import time; time.sleep(0.5)'; done
START=$(python3 -c 'import time; print(time.time())')
for T in $TIMES; do
  python3 -c "import time,sys; d=$START+$T-time.time(); time.sleep(max(d,0))"
  xcrun simctl io "$SIM" screenshot "shots/$NAME-$T.png" >/dev/null 2>&1
done
xcrun simctl terminate "$SIM" "$BUNDLE" >/dev/null 2>&1
ls shots/$NAME-*.png
