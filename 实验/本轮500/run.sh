#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export PATH="$PWD/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
O=结果/本轮500
while [ ! -f 候选/本轮500/千问44.pt ] || [ ! -f 候选/本轮500/局部44.pt ]; do
 if grep -q Traceback "$O"/{千问,局部}.log; then exit 1; fi
 sleep 10
done
sleep 2
python -u -m 实验.本轮500.select >"$O"/开发.log 2>&1
python -u -m 实验.本轮500.select 正式 >"$O"/新模型.log 2>&1
while [ ! -f "$O/基准/预测.json" ]; do
 if grep -q Traceback "$O"/基准.log; then exit 1; fi
 sleep 10
done
python -m 实验.本轮500.finish
python -m 实验.本轮500.report >"$O"/核分.log 2>&1
