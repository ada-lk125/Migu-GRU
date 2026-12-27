"""重载发布文件，只用开发题做逐题一致性与单线程 CPU 耗时检查。"""

import gzip
import json
import subprocess
import sys
import time
import platform
import numpy as np
import torch
from GRU.训练 import ROOT, BASE, DEV, read, PATHS, sha
from 实验.交叉验证 import truth
from 预测 import make

DEST = ROOT / "结果"
METHODS = ("关键词", "A3", "轻量", "候选")


def run(name):
    rows = read(DEV)
    texts = [r["input"] for r in rows]
    torch.set_num_threads(1)
    start = time.perf_counter()
    f = make(name)
    load_ms = (time.perf_counter() - start) * 1000
    answers = [f([q])[0] for q in texts]
    assert answers == f(texts)
    durations = []
    for _ in range(5):
        for q, ref in zip(texts, answers):
            t = time.perf_counter_ns()
            out = f([q])[0]
            durations.append(time.perf_counter_ns() - t)
            assert out == ref
    print(
        json.dumps(
            dict(
                load_ms=round(load_ms, 2),
                ns=durations,
                paths=answers,
                ms=(np.percentile(durations, [50, 95]) / 1e6).round(3).tolist(),
            )
        )
    )


def validate_saved():
    """从逐题文件重算，不用缓存概率或原始日志。"""
    from 实验.研究统计 import metrics

    summary = json.loads((DEST / "研究统计.json").read_bytes())
    for title, file in [("折外", BASE), ("开发", DEV)]:
        rows = read(file)
        assert sha(file) == summary["训练SHA256" if title == "折外" else "开发SHA256"]
        with gzip.open(DEST / f"{title}对照.jsonl.gz", "rt") as stream:
            results = [json.loads(s) for s in stream]
        assert len(rows) == len(results)
        for r, a in zip(rows, results):
            assert all(r[k] == a[k] for k in r)
        y = truth(rows)
        methods = {
            "同底稿原合并": "原合并",
            "轻量": "融合均分",
            "候选": "三路加权0.35",
            "扩展校准": "扩展校准",
            "顺序": "顺序",
            "并行": "路径均分",
            "并集": "两路并集",
        }
        ref = np.array([[k in r["同底稿原合并"] for k in PATHS] for r in results])
        for name, col in methods.items():
            if name not in results[0]:
                continue
            p = np.array([[k in r[name] for k in PATHS] for r in results])
            assert metrics(y, p, ref) == summary[title]["三种子"][col], (title, name)
        if title == "开发" and all("A3" in r for r in results):
            saved = json.loads((DEST / "开发测速.json").read_bytes())["方法"]
            baseline = np.array([[k in r["A3"] for k in PATHS] for r in results])
            for name in METHODS:
                p = np.array([[k in r[name] for k in PATHS] for r in results])
                assert metrics(y, p, baseline) == saved[name]["统计"]
                assert len(saved[name]["ns"]) == 5 * len(rows)
        print(title, len(rows), "逐题复算通过")


def main():
    from 实验.研究统计 import metrics

    validate_saved()
    rows = read(DEV)
    y = truth(rows)
    results = {}
    with gzip.open(DEST / "开发对照.jsonl.gz", "rt") as stream:
        expected = [json.loads(line) for line in stream]
    assert [r["id"] for r in expected] == [r["id"] for r in rows]
    for name in METHODS:
        data = subprocess.check_output([sys.executable, "-B", "-m", "实验.复核", name], cwd=ROOT)
        results[name] = json.loads(data)
    compiled = {}
    for name, v in results.items():
        answers = v.pop("paths")
        for r, a in zip(expected, answers):
            assert a and len(a) == len(set(a)) and set(a) <= set(PATHS)
            if name in ("轻量", "候选"):
                assert set(r[name]) == set(a)
            r[name] = a
        compiled[name] = np.array([[p in q for p in PATHS] for q in answers])
    ok = lambda p: (p == y).all(1)
    base = ok(compiled["A3"])
    for name, p in compiled.items():
        results[name]["统计"] = metrics(y, p, compiled["A3"])
        for key, ix in [("改对", ~base & ok(p)), ("改错", base & ~ok(p))]:
            results[name][key] = [r["id"] for r, b in zip(rows, ix) if b]
    with gzip.open(DEST / "开发对照.jsonl.gz", "wt") as f:
        for r in expected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report_data = dict(
        设备=platform.machine() + " CPU 单线程 " + platform.platform(),
        次数="101题，预热1轮，5轮单题计时，ns原始纳秒，ms为P50和P95。独立进程加载，不含解释器和公共依赖启动。",
        统计列="整题对/总数/多项漏/多项数/单项多选/单项数/比A3改对/比A3改错/Micro-F1/Macro-F1",
        方法=results,
    )
    (DEST / "开发测速.json").write_text(json.dumps(report_data, ensure_ascii=False) + "\n")
    for n, v in results.items():
        print(n, v["统计"], v["load_ms"], v["ms"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--只复算"]:
        validate_saved()
    elif len(sys.argv) == 2:
        run(sys.argv[1])
    else:
        main()
