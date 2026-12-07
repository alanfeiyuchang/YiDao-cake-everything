#!/bin/bash
# 手机连不上 xps 的 8790 端口时（xps 的防火墙没放行），在这台 Mac 上开个中转：
# 手机连「这台 Mac 的局域网地址:8790」，Mac 经 SSH 转给 xps 上的 yidao_server。
# Mac 睡眠或换网络后要重开。一劳永逸的办法是在 xps 上执行：sudo ufw allow 8790/tcp
#   tools/relay.sh        开（已经开着就不重复开）
#   tools/relay.sh stop   关
PORT=8790
if [ "$1" = "stop" ]; then pkill -f "ssh -f -N -L 0.0.0.0:$PORT:127.0.0.1:$PORT" && echo "已关"; exit; fi
if curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q ok; then echo "已经开着：$(ipconfig getifaddr en0):$PORT"; exit; fi
ssh -f -N -L 0.0.0.0:$PORT:127.0.0.1:$PORT xps && echo "开了：$(ipconfig getifaddr en0):$PORT"
