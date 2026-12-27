"""开发阶段比较，留一个题源检验设置敏感性。不给正式题提供从答案选设置的入口。"""

import json
from collections import Counter
import numpy as np
from .共用 import WORK, OUT, dev, y, ids, sets, LAB, metrics, diff, decode, js, dump, sha
from .入口对照 import stats, heads
from .搭配 import effects


def lift(records):
    A = np.zeros((len(records), len(LAB)))
    for i, r in enumerate(records):
        A[i, r["路径"]] = 1
    return A


def indirect(records, temp=1.5, length=0.0, strict=False):
    """两次换序后按原选项对齐，换算为每个路径被所选集合包含的权重。"""
    P = np.zeros((len(records), len(LAB)))
    for i, r in enumerate(records):
        z = np.array(r["分数"], float)
        if strict and len(set(z.argmax(1))) > 1:
            continue
        b = np.array(list(map(len, r["候选"])), float)
        z = (z.mean(0) - length * (b - 1)) / temp
        a = np.exp(z - z.max())
        a /= a.sum()
        for opt, w in zip(r["候选"], a):
            P[i, opt] += w
    return P


def dev_results(paths):
    rows = dev()
    evidence = {}
    for arg in paths:
        f = WORK / f"{arg}.json"
        if not f.is_file():
            continue
        z = js(f)["记录"]
        assert [r["id"] for r in z] == [r["id"] for r in rows]
        evidence[arg] = z
    return evidence


def groups():
    return np.array([r["id"].split("-")[0] for r in dev()])


def collect():
    V = dict(np.load(WORK / "开发原分.npz"))
    P = {k: V[k].astype(float) for k in ["A3", "三路", "关键词"]}
    P["三路补"] = np.load(WORK / "补三路.npy").mean(0)[-1]
    for k, fn in [
        ("小鹰", "小鹰+-0-lse-清"),
        ("小鹰旧", "小鹰+-0-lse-校"),
        ("小鹰朴素", "小鹰-0-lse-清"),
        ("小鹰平衡", "小鹰+-0-bce-清"),
        ("小鹰组合", "小鹰+-02-joint-清"),
    ]:
        P[k] = heads(fn, -1)
    P["小鹰平均"] = np.mean([P[k] for k in ("小鹰", "小鹰朴素", "小鹰平衡", "小鹰组合")], 0)
    P["小鹰两标"] = 0.5 * (P["小鹰平均"] + P["小鹰旧"])
    for sub, fmt in [("中文", "p"), ("合读", "z")]:
        z = {}
        for nm in sorted((WORK / sub).glob("*.npz")):
            if "-K" in nm.name or nm.stem.endswith(("_0", "_1", "_2")):
                continue
            label = (
                nm.stem.split("-")[0] + "-" + nm.stem.split("-")[1]
                if sub == "中文"
                else "-".join(nm.stem.split("_")[:2])
            )
            val = np.load(nm)[fmt]
            if sub == "中文":
                if nm.stem.endswith("-42"):
                    P["中文-" + label] = val
            z.setdefault(label, []).append(val)
        for lab, ps in z.items():
            if len(ps) == 3:
                P[("中文-三次" if sub == "中文" else sub + "-") + lab] = np.mean(ps, 0)
    return P


def conditional(k):
    return {a: v for a, v in np.load(WORK / f"搭配/{k}.npz").items() if a != "pos"}


def candidates(P):
    q = P["三路"]
    sy = conditional("3-清-50")
    bb = P["小鹰两标"]
    for name, t in [
        ("三路", 0.35),
        ("三路补", 0.35),
        ("A3", 0.5),
        ("关键词", 0.5),
        ("小鹰平均", 0.4),
        ("小鹰两标", 0.4),
    ]:
        yield name, decode(P[name], t)
    for name in P:
        if name.startswith(("合读-", "中文-")):
            yield name, decode(P[name], 0.4)
    yield "三路复查", effects(q, sy, 0.35)
    yield "小鹰复查", effects(bb, conditional("1-清-50"))
    for k in ("合读-清-合", "合读-清-协同", "中文-补-全", "中文-清-全", "中文-清-计数", "中文-清-均衡"):
        if k not in P:
            continue
        for name, p in [("文字+语义", 0.5 * (P[k] + bb)), ("加原版", 0.4 * P[k] + 0.35 * bb + 0.25 * q)]:
            yield name + k, decode(p, 0.4)
            yield name + k + "复查", effects(p, sy, 0.4)


def llm_mix(p, d, r, rule):
    if rule == "一致":
        return ((decode(p, 0.4).astype(int) + d + (r >= 0.5)) >= 2).astype(float)
    if rule == "辅判":
        return 0.62 * p + 0.23 * d + 0.15 * r
    if rule == "平衡":
        return 0.45 * p + 0.35 * d + 0.20 * r
    if rule == "重判":
        return 0.35 * p + 0.45 * d + 0.20 * r
    if rule == "先直出":
        return 0.6 * p + 0.4 * d
    if rule == "先选择":
        return 0.65 * p + 0.35 * r
    if rule == "谨慎":
        return 0.7 * p + 0.2 * d + 0.1 * r
    raise ValueError(rule)


def basic_mixed(P, W, size):
    dn = str(size) + "直出示例"
    rn = str(size) + "选择"
    if dn not in W or rn not in W:
        return
    d = lift(W[dn])
    r = indirect(W[rn])
    side = conditional("3-清-50")
    for key in ["三路", "小鹰平均", "小鹰两标", "中文-补-全", "合读-清-合", "中文-清-全"]:
        if key not in P:
            continue
        p = P[key]
        for rule in ("辅判", "平衡", "先直出", "先选择"):
            val = llm_mix(p, d, r, rule)
            nm = key + "-" + str(size) + "-" + rule
            yield nm, decode(val, 0.40)
            yield nm + "查", effects(val, side, 0.40)


def tab(pred, costs=None):
    g = y(dev())
    folds = groups()
    assert len(set(folds)) == 8
    names = list(pred)
    if costs is None:
        costs = {k: len(k) for k in names}
    a = np.stack(list(pred.values()))
    assert a.dtype == bool and a.shape[1:] == g.shape
    correct = (a == g).all(2)
    extra = (a.sum(2) > 1) & (g.sum(1) == 1)
    wrong = ~correct
    ref = pred.get("三路", decode(np.load(WORK / "开发原分.npz")["三路"], 0.35))
    pick = []
    summary = {}
    from collections import defaultdict

    sg = defaultdict(list)
    for f in sorted(set(folds)):
        mask = folds == f
        ok = correct[:, ~mask].sum(1)
        order = sorted(
            range(len(names)),
            key=lambda i: (-int(ok[i]), int(extra[i, ~mask].sum()), costs[names[i]], names[i]),
        )
        for rank, i in enumerate(order):
            sg[names[i]].append(rank + 1)
        i = order[0]
        pick.append(
            dict(
                组=f,
                用其余题选=names[i],
                其余全对=int(ok[i]),
                留组全对=int(correct[i, mask].sum()),
                留组总数=int(mask.sum()),
            )
        )
        for idx, name in enumerate(names):
            summary.setdefault(name, {})[f] = int(correct[idx, mask].sum())
    result = {
        k: dict(
            **stats(g, r),
            **diff(g, r, ref, dev()),
            按题源=summary[k],
            留组平均名次=float(np.mean(sg[k])),
            成本序=costs[k],
        )
        for k, r in pred.items()
    }
    order = sorted(
        names,
        key=lambda k: (-result[k]["ok"], result[k]["留组平均名次"], result[k]["extra"], costs[k], k),
    )
    return dict(结果=result, 排序=order, 留组选择=pick, 留组选择合计=sum(r["留组全对"] for r in pick))


def show(run, top=8):
    print("留组", run["留组选择合计"])
    for n in run["排序"][:top]:
        s = run["结果"][n]
        print(n, *[s[k] for k in ("ok", "multiok", "miss", "extra")], round(s["留组平均名次"], 1))


def quick():
    P = collect()
    W = dev_results(["4直出", "4直出示例", "4选择", "4选择示例"])
    res = dict(candidates(P))
    mix = dict(basic_mixed(P, W, 4))
    res.update({k: lift(r).astype(bool) for k, r in W.items()})
    for k, z in [("基本", res), ("合用", mix)]:
        if z:
            r = tab(z)
            dump(WORK / ("探索" + k + ".json"), r)
            show(r, 6)


if __name__ == "__main__":
    quick()
