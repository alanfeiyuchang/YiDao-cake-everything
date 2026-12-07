#!/bin/bash
# 在 xps 上把「一刀」的服务挂起来（已经在跑就先停掉旧的）。日志在 ~/yidao-server/server.log。
# 用法（在 Mac 上）：scp tools/server/*.py tools/server/start.sh xps:yidao-server/ && ssh xps 'bash ~/yidao-server/start.sh'
cd ~/yidao-server || exit 1
for pid in $(pgrep -f "yidao_server.py --port"); do kill "$pid"; done
sleep 1
nohup ~/ComfyUI/venv/bin/python yidao_server.py --port 8790 > server.log 2>&1 &
sleep 2
curl -s http://127.0.0.1:8790/health && echo
