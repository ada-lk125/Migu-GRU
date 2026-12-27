"""冻结向量、三路、条件加减、检索四类对照。只访问开发题及训练折外，不读正式问题或答案。"""

import numpy as np
from .共用 import (
    WORK,
    OUT,
    LAB,
    dev,
    y,
    base,
    extra,
    js,
    dump,
    metrics,
    decode,
    diff,
    sets,
    ids,
    read,
    DATA,
)
from .搭配 import effects
from .向量学习 import probe, splits


def branch_models():
    return [
        "小鹰+-0-lse-原",
        "小鹰+-0-lse-补",
        "小鹰+-0-lse-校",
        "小鹰+-0-lse-清",
        "小鹰+-0-bce-清",
        "小鹰-0-lse-清",
        "小鹰+-02-joint-清",
    ]


def heads(branch, fold):
    s = "" if fold < 0 else f"-{fold}"
    z = np.load(WORK / "向量" / f"{branch}{s}.npz")
    return z["p"].mean(0)


def options(fold):
    r = "" if fold < 0 else f"-{fold}"
    a = {k: heads(k, fold) for k in branch_models()}
    a["统一口径均分"] = np.mean([a[k] for k in a if k.endswith("-清")], 0)
    a["两种标法均分"] = 0.5 * (a["小鹰+-0-lse-校"] + a["统一口径均分"])
    choices = {
        name: {k: v for k, v in np.load(WORK / "搭配" / f"{name}{r}.npz").items() if k != "pos"}
        for name in ["3-校-50", "1-清-50", "3-清-50", "3-清-85"]
    }
    side = choices["3-清-50"]
    for k, P in a.items():
        yield k, decode(P, 0.4)
        if k in ("统一口径均分", "两种标法均分", "小鹰+-0-lse-清"):
            for nm, sp in choices.items():
                yield k + "-" + nm, effects(P, sp)
    if fold < 0:
        orig = dict(np.load(WORK / "开发原分.npz"))
        p3 = orig["三路"]
        yield "三路", decode(p3, 0.35)
        yield "三路原样+条件", effects(p3, side, 0.35)


def stats(g, p):
    x = probe(g, p.astype(float), 0.5)
    for name, arr in [
        ("单比分", [3]),
        ("赛程比分", [2, 3]),
        ("单赛程", [2]),
        ("单视频", [30]),
        ("事件视频", [5, 30]),
        ("单事件", [5]),
        ("单场统计", [6]),
        ("球员统计", [12]),
    ]:
        subset = g[:, arr].all(1) & (g.sum(1) == len(arr))
        x[name] = [int((p[subset] == g[subset]).all(1).sum()), int(subset.sum())]
    return x


def main():
    rows = dev()
    g = y(rows)
    pred = dict(options(-1))
    ref = pred["三路"]
    report = {"开发": {k: {**stats(g, p), **diff(g, p, ref, rows)} for k, p in pred.items()}}
    print("开发", flush=True)
    for k, p in pred.items():
        d = metrics(g, p)
        print(k, *[d[f] for f in ("ok", "multiok", "miss", "extra")], flush=True)
    dump(OUT / "条件分类开发.json", report)
    if not (WORK / "向量" / "小鹰+-0-bce-清-2.npz").exists():
        return
    parts = []
    rows = []
    for f in range(3):
        r, _, ix = splits(f)
        rows.extend([r[i] for i in ix])
        parts.append(dict(options(f)))
    G = y(rows)
    clean = {q["id"]: q for q in read(DATA / "复核训练集.jsonl")}
    mask = np.array([q["id"] in clean for q in rows])
    g_c = y([clean[q["id"]] for q in rows if q["id"] in clean])
    same = np.array([q["id"] in clean and q["target"] == clean[q["id"]]["target"] for q in rows])
    report = {}
    for k in parts[0]:
        ans = np.concatenate([p[k] for p in parts])
        report[k] = dict(
            原口径=stats(G, ans), 修订口径=stats(g_c, ans[mask]), 两种口径一致=stats(G[same], ans[same])
        )
        print(k, *[r["ok"] for r in report[k].values()], flush=True)
    dump(OUT / "条件分类折外.json", report)


if __name__ == "__main__":
    main()
