#!/bin/bash
# 给真机（默认 AC Duo）编一份并装上。手机锁着能编，但装和启动都要先解锁。
#   tools/device.sh              只编 + 装
#   tools/device.sh build        只编，不装（查真机才编的那部分代码有没有错）
#   tools/device.sh run [参数]    编 + 装 + 启动，并把控制台输出接回来
#   tools/device.sh pull photos   把手机本机照片建模用的照片（Documents/photos，最近一次）拉到 rec/photos/。
#   tools/device.sh pull          把手机上最近一次扫描（Documents/scan）、之后玩的那一段录像（Documents/session）和运行日志拉到 rec/。
#                                 模拟器里原样重放：tools/shot.sh x "3 6 9" -replay "$PWD/rec/scan" -session "$PWD/rec/session"
#                                 （只看建模结果、不放录像：去掉 -session，加 -replayStill YES -replayStart 第几张）
UDID=${YD_DEVICE:-00008160-0014051821D0000A}
BUNDLE=com.feiyuchang.yidao
cd "$(dirname "$0")/.."
if [ "$1" = "pull" ]; then
  if [ "$2" = "photos" ]; then
    # 手机本机照片建模用的那一套照片（最近一次，一两百 MB）：拉回来可以在 Mac 上拿同一份代码重跑
    #   tools/photo/enginetest rec/photos/<编号>
    T=$(mktemp -d)
    xcrun devicectl device copy from --device "$UDID" --domain-type appDataContainer --domain-identifier "$BUNDLE" --source "Documents/photos" --destination "$T/photos" 2>&1 | tail -1
    if ls "$T"/photos/*/meta.json >/dev/null 2>&1; then
      mkdir -p rec && rm -rf rec/photos && mv "$T/photos" rec/photos && for d in rec/photos/*/; do echo "$d：$(ls "$d" | grep -c '\.jpg$') 张照片"; done
    else
      echo "rec/photos 没拉下来（手机上没有本机照片建模的照片，或者断线了），旧的没动"
    fi
    rm -rf "$T"
    exit
  fi
  # 先拉到临时目录，拉全了（有 meta.json，文件数对得上）才换掉 rec/ 里的旧的：
  # 拉到一半断线、或者正撞上手机在写新的一次扫描，都会得到一份前后混在一起的数据。
  mkdir -p rec
  pull() { xcrun devicectl device copy from --device "$UDID" --domain-type appDataContainer --domain-identifier "$BUNDLE" --source "Documents/$1" --destination "$2" 2>&1 | tail -1; }
  for d in scan session; do
    T=$(mktemp -d)
    pull $d "$T/$d" >/dev/null
    if [ -f "$T/$d/meta.json" ]; then
      rm -rf "rec/$d" && mv "$T/$d" "rec/$d" && echo "rec/$d：$(ls rec/$d | wc -l | tr -d ' ') 个文件"
    else
      echo "rec/$d 没拉下来（手机上没有，或者断线了），旧的没动"
    fi
    rm -rf "$T"
  done
  # 这次和上一次运行的日志。
  for f in log.txt log-prev.txt; do
    T=$(mktemp -d); pull $f "$T/$f" >/dev/null; [ -s "$T/$f" ] && mv "$T/$f" "rec/$f"; rm -rf "$T"
  done
  ls -la rec/log*.txt 2>/dev/null
  exit
fi
# 产物放到桌面外面：桌面被 iCloud 同步，新写出来的 .app 会被打上 FinderInfo，签名会被拒。
DERIVED=${DERIVED:-$HOME/Library/Developer/Xcode/DerivedData/YiDao-device}
# 精修用的电脑地址打进包里（server.txt，一行一个，手机按顺序挑第一个连得上的；都连不上就全在手机上算）：
# xps 直连（要 xps 上 sudo ufw allow 8790/tcp 才通）、这台 Mac 中转（tools/relay.sh 开着才通）、xps 的 Tailscale 地址。
# YD_SERVER=off tools/device.sh 装一份完全不联网的；YD_SERVER=地址:端口,地址:端口 换别的。
# 只在这次编译时放进去，编完就删：模拟器的包里没有它，自动测试不会去连电脑。
# xps 的地址不进仓库：写在 tools/local.env 里（YD_XPS=地址:端口,…，没进 git）。没有这个文件就只连这台 Mac 中转。
[ -f tools/local.env ] && . tools/local.env
SERVERS=${YD_SERVER:-"${YD_XPS:+$YD_XPS,}$(ipconfig getifaddr en0):8790"}
trap 'rm -f YiDao/Resources/server.txt YiDao/Resources/photo.txt' EXIT
if [ "$SERVERS" != "off" ]; then echo "$SERVERS" | tr ',' '\n' > YiDao/Resources/server.txt; fi
# 照片建模用的 Mac（tools/photo.sh 开着才通，端口 8791）：这台 Mac 的名字（换了网络地址变了也找得到）和现在的局域网地址。
# YD_PHOTO=off tools/device.sh 不带（手机就不拍高清照片、不找 Mac）；YD_PHOTO=地址:端口,… 换别的。
PHOTO=${YD_PHOTO:-"$(scutil --get LocalHostName).local:8791,$(ipconfig getifaddr en0):8791"}
if [ "$PHOTO" != "off" ]; then echo "$PHOTO" | tr ',' '\n' > YiDao/Resources/photo.txt; fi
# 编译不指定哪台手机（generic）：指定的话手机锁着就编不了。
# 手机上生成精修模型用的四个网络（~/yidao-od/mlc，3.5 GB）会一起打进包；YD_ML=off tools/device.sh 不带（包只有 50 MB，精修走电脑）。
xcodegen generate >/dev/null || exit 1
LOG=$(mktemp)
xcodebuild -project YiDao.xcodeproj -scheme YiDao -configuration Debug \
  -destination "generic/platform=iOS" -derivedDataPath "$DERIVED" -allowProvisioningUpdates build >"$LOG" 2>&1
if ! grep -q "BUILD SUCCEEDED" "$LOG"; then
  grep -E "error" "$LOG" | sort -u | head -40
  echo "BUILD FAILED"
  rm -f "$LOG"
  exit 1
fi
rm -f "$LOG"
if [ "$1" = "build" ]; then echo "BUILD OK"; exit; fi
xcrun devicectl device install app --device "$UDID" \
  "$DERIVED/Build/Products/Debug-iphoneos/YiDao.app" 2>&1 | tail -2
if [ "$1" = "run" ]; then
  shift
  xcrun devicectl device process launch --console --terminate-existing --device "$UDID" -- "$BUNDLE" "$@"
fi
