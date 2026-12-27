"""下载完成后在开发题上核对批次、模型分数与输出顺序。传“缓存”只隔离测试分类头。"""

import sys, shutil
from unittest.mock import patch
import numpy as np
from .推理 import WORK, prepare, txt, read, js, spec, finish, weights, saved, lookup
from .联判 import dev, inspectdev, combine, sets
from .共用 import LAB, OUT, dump


def recipe():
    modes = {
        k: spec(k)
        for k in [
            "A3",
            "三路",
            "三路补",
            "关键词",
            "合读-清-协同",
            "合读-清-合",
            "合读-清-字",
            "合读-审-协同",
            "新标",
            "组分",
            "整合",
            "小鹰两标",
            "中文-清-全",
        ]
    }
    modes["联合"] = dict(底座="整合", 意见={"4专项生成": 0.20, "4直出示例": 0.18, "4选择": 0.16})
    modes["查"] = dict(底座="新标", 条件="纠偏", 复查="原规则")
    return modes


def cache_test(rows, modes, dest):
    from .表征 import cached

    n = len(rows)

    def features(k, q):
        import torch

        return torch.from_numpy(cached(k.rstrip("+"), k.endswith("+"))[-n:].astype("float32"))

    def original(q):
        return dict(np.load(WORK / "开发原分.npz"))

    def chinese(name, q):
        x = np.load(WORK / "中文" / f"{name}.npz")
        return x["p"], x["count"]

    with (
        patch("实验.进阶.表征.textvec", features),
        patch("实验.进阶.推理.baseline", original),
        patch("实验.进阶.中文.infer", chinese),
    ):
        prepare(rows, modes, dest)


def check(mode, modes=None):
    if modes is None:
        modes = recipe()
    dest = WORK / "复现" / mode
    rows = [dict(id=r["id"], input=r["input"]) for r in dev()]
    missing = [name for name in weights(modes) if not lookup(name).exists()]
    assert not missing, missing
    args = inspectdev()
    if mode == "缓存":
        cache_test(rows, modes, dest)
    else:
        prepare(rows, modes, dest)
    if (dest / "候选.json").exists():
        old = js(WORK / "开发候选组.json")
        new = js(dest / "候选.json")
        assert old == new, [(i, j, k) for i, (j, k) in enumerate(zip(old, new)) if j != k]
    # 大模型逐项打分另行核实，这里比较固定意见下的分类与合成。只读取开发阶段已保存的逐题意见。
    for k in args[1]:
        shutil.copyfile(WORK / f"{k}.json", dest / f"{k}.json")
    for s in ("4", "9"):
        vec = {}
        for m in ("0", "1", "2"):
            key = f"语境{s}-{m}-lse-审"
            source = WORK / f"向量/{key}.npz"
            if not source.exists():
                continue
            x = np.load(source)
            vec[key] = x["p"].mean(0)
            vec[key + "数"] = x["count"].mean(0)
        if vec:
            np.savez(dest / f"读句{s}.npz", **vec)
    pred, scores = finish(dest)
    out = {}
    for k, v in modes.items():
        a, b = combine(*args, v)
        assert pred[k] == [[LAB[j] for j in line] for line in sets(a)], k
        out[k] = dict(差值=float(np.max(abs(b - scores[k]))), 整题重现=len(rows))
        print(k, out[k], flush=True)
    dump(OUT / ("开发复现" + mode + ".json"), out)


if __name__ == "__main__":
    check(sys.argv[1])
