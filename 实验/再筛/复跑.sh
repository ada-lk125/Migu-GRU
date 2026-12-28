#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export PATH="$PWD/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
if test -f 结果/再筛/固定.json; then echo "已有固定权重，请在另一个项目副本空目录中重跑";exit 1;fi
mkdir -p 数据/再筛 候选/再筛 结果/再筛
run(){ python -m "实验.再筛.$@"; }
run setup
run check
run embed
run pick final
run audit
shasum -a 256 -c 结果/再筛/训练锁.txt
for s in 42 43 44; do run fit "$s";done
run fit
run 题面
run predict
run report
