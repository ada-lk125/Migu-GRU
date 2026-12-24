"""复算历史分组，默认逐题检查 A3、F5 和关键词。"""

import argparse
import json
from collections import Counter
from statistics import mean

import torch

from GRU.训练 import PATHS, dataset, make, predict, read
from GRU.预处理 import clean
from 对照 import METHODS, predictor
from 研究.排序 import F5


def metrics(gold, preds):
    def counts(rows):
        return Counter(p for row in rows for p in row)

    if len(gold) != len(preds):
        raise ValueError("预测数量与标注数量不一致")
    g = counts(gold)
    a = counts(preds)
    h = counts(x & y for x, y in zip(gold, preds))

    def scores(x, y, t):
        return [
            t / y if y else None,
            t / x if x else None,
            2 * t / (x + y) if x + y else None,
        ]

    per = {p: scores(g[p], a[p], h[p]) for p in g}
    macro = [
        mean(z for z in col if z is not None) if any(z is not None for z in col) else None
        for col in zip(*per.values())
    ]
    correct = sum(x == y for x, y in zip(gold, preds))
    return dict(
        n=len(gold),
        正确=correct,
        准确率=correct / len(gold),
        多项漏选=sum(len(x) > 1 and bool(x - y) for x, y in zip(gold, preds)),
        单项多选=sum(len(x) == 1 and len(y) > 1 for x, y in zip(gold, preds)),
        micro=scores(g.total(), a.total(), h.total()),
        macro=macro,
    )


def verify():
    assert PATHS == [
        r["path"] for r in json.loads(open_catalog())["normalized_endpoint_paths"]
    ]
    assert len(set(PATHS)) == 80
    val = read("共享数据/验证.jsonl")
    assert len(set((r["组"], r["id"]) for r in val)) == len(val) == 798
    for version in ("10123", "old", "revised"):
        rows = dataset(version)
        assert (
            len(rows)
            == len({r["id"] for r in rows})
            == (10123 if version == "10123" else 9903)
        )
        for r in rows:
            y = r["target"].splitlines()
            assert (
                r["id"]
                and clean(r["input"])
                and y
                and len(y) == len(set(y))
                and set(y) <= set(PATHS)
            ), r["id"]
        texts = {clean(r["input"]) for r in rows}
        print(
            version,
            Counter(len(r["target"].splitlines()) for r in rows),
            "归一后重复",
            len(rows) - len(texts),
            "验证重合",
            Counter(r["组"] for r in val if clean(r["input"]) in texts),
        )
    for r in val:
        assert r["id"] and clean(r["input"])
        for k in ("g", "A0", "A3", "F5"):
            assert r[k] and len(r[k]) == len(set(r[k])) and set(r[k]) <= set(PATHS)
    return val


def open_catalog():
    from GRU.训练 import ROOT

    return (ROOT / "共享数据/维度目录.json").read_text()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--weights")
    options.add_argument("--method", choices=METHODS)
    from pathlib import Path

    parser.add_argument("--extra", type=Path)
    a = parser.parse_args()
    if a.extra and not a.method:
        parser.error("额外参数需要指定对照方法")
    torch.set_num_threads(1)
    rows = verify()
    if a.weights:
        ck = torch.load(a.weights, weights_only=True, map_location="cpu")
        assert ck["paths"] == PATHS
        net = make(ck["config"]["kind"], ck["v"])
        net.load_state_dict(ck["state"])

        def run(texts):
            return [[PATHS[i] for i in x] for x in predict(net, ck["v"], texts)]

        f = ck["config"]["fold"]
        if f >= 0:
            val = [r for r in dataset(ck["config"]["data"]) if r["fold"] == f]
            print(
                "折外",
                metrics(
                    [set(r["target"].splitlines()) for r in val],
                    list(map(set, run([r["input"] for r in val]))),
                ),
            )
            return
        methods = {"重训": run}
    elif a.method:
        methods = {a.method: predictor(a.method, a.extra)}
    else:
        m = F5()
        methods = {
            "A3": m.base.predict,
            "F5": lambda ts: [m.predict(t) for t in ts],
            "A0": predictor("keyword"),
        }
    for group in dict.fromkeys(r["组"] for r in rows):
        rs = [r for r in rows if r["组"] == group]
        if a.weights and group != "开发":
            continue
        for name, fn in methods.items():
            preds = list(map(set, fn([r["input"] for r in rs])))
            assert len(preds) == len(rs)
            if name in ("A3", "A0", "F5"):
                diff = [r["id"] for r, y in zip(rs, preds) if set(r[name]) != y]
                if diff:
                    raise ValueError((group, name, diff))
            print(group, name, metrics([set(r["g"]) for r in rs], preds))


if __name__ == "__main__":
    main()
