#!/bin/bash
# 给模拟器编一份并装上（不启动、不开窗口）。默认用开着的「Duo TEST」。
SIM=${YD_SIM:-92C164C0-0875-4083-BD5D-F22D5B3E9653}
DERIVED=${DERIVED:-$HOME/Library/Developer/Xcode/DerivedData/YiDao-sim}
cd "$(dirname "$0")/.."
xcodegen generate >/dev/null || exit 1
LOG=$(mktemp)
xcodebuild -project YiDao.xcodeproj -scheme YiDao -configuration Debug \
  -destination "id=$SIM" -derivedDataPath "$DERIVED" build >"$LOG" 2>&1
if ! grep -q "BUILD SUCCEEDED" "$LOG"; then
  grep -E "error" "$LOG" | sort -u | head -40
  echo "BUILD FAILED"
  rm -f "$LOG"
  exit 1
fi
grep -E "warning: (var|unused|result|immutable|initialization)" "$LOG" | sed 's/.*YiDao\///' | sort -u | head -8
rm -f "$LOG"
xcrun simctl install "$SIM" "$DERIVED/Build/Products/Debug-iphonesimulator/YiDao.app" && echo "installed"
