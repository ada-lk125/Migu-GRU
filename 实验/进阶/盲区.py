"""训练内部只检查迁移风险。抽样不按任何模型的错误、分数或输出过滤。"""

import numpy as np
from collections import Counter
from .共用 import (
    OUT,
    WORK,
    read,
    DATA,
    ids,
    base,
    dump,
    js,
    rawkey,
    integer,
    txt,
    LAB,
    decode,
    sets,
    y,
    metrics,
)
from .问法 import short_examples
from .向量学习 import splits
from .入口对照 import heads
from .搭配 import effects


def key(q):
    z = ids(q)
    if z in ((2,), (3,), (30,)):
        return "高频"
    if len(z) == 1:
        return "其他单项"
    return "多项"


def draw():
    clean = {q["id"]: q for q in read(DATA / "复核训练集.jsonl")}
    used = {rawkey(q["input"]) for q in short_examples()}
    deny = {q["id"] for q in short_examples()}
    cases = []
    for kind in ("高频", "其他单项", "多项"):
        ct = Counter()
        need = {"高频": 48, "其他单项": 64, "多项": 48}[kind]
        cap = {"高频": 16, "其他单项": 6, "多项": 10}[kind]
        for r in sorted(base(), key=lambda v: integer("audit-partition-903:" + v["id"])):
            if key(r) != kind or ct[ids(r)] >= cap:
                continue
            if r["id"] in deny or r["id"] not in clean or r["target"] != clean[r["id"]]["target"]:
                continue
            s = rawkey(r["input"])
            if s in used:
                continue
            ct[ids(r)] += 1
            used.add(s)
            cases.append(r)
            if sum(ct.values()) == need:
                break
        assert sum(ct.values()) == need
    assert len({q["id"] for q in cases}) == 160
    return cases


def compact(P, side):
    # 覆盖不同门槛下的独立选择与条件预测。缺少搭配示例的两条路径也可同时选择。
    a = effects(P, side, 0.4)
    b = effects(P, side, 0.4, 0.45, 0.30)
    active = [sets(z) for z in [a, b, decode(P, 0.38), decode(P, 0.18)]]
    bags = []
    for i, row in enumerate(P):
        top = np.argsort(-row, kind="stable")[:5].tolist()
        main = top[0]
        rel = sorted(
            ((v[i], int(k.split("-")[1])) for k, v in side.items() if k.split("-")[0] == str(main)),
            reverse=True,
        )
        pool = []

        def add(l):
            z = sorted(set(map(int, l)))
            if z and z not in pool and len(z) <= 5:
                pool.append(z)

        for v in active:
            add(v[i])
        add([top[0]])
        add([top[1]])
        add(top[:2])
        add([top[2]])
        if rel:
            add([main, rel[0][1]])
        add([main, top[2]])
        add([top[3]])
        bags.append(pool[:8])
    return bags


def locked():
    cases = draw()
    D = {r["id"]: i for i, r in enumerate(cases)}
    bags = [None] * len(cases)
    scores = np.zeros((len(cases), 80))
    res = np.zeros_like(scores, dtype=bool)
    for f in (0, 1, 2):
        rows, tr, ix = splits(f, "清")
        pos = [k for k, j in enumerate(ix) if rows[j]["id"] in D]
        assert not any(rows[i]["id"] in {rows[ix[j]]["id"] for j in pos} for i in tr)
        indices = [D[rows[ix[k]]["id"]] for k in pos]
        p = np.mean(
            [
                heads(s, f)[pos]
                for s in ("小鹰+-0-lse-校", "小鹰+-0-lse-清", "小鹰+-02-joint-清", "小鹰-0-lse-清")
            ],
            0,
        )
        side = {k: v[pos] for k, v in np.load(WORK / "搭配" / f"3-清-50-{f}.npz").items() if k != "pos"}
        for i, v in zip(indices, compact(p, side)):
            bags[i] = v
        scores[indices] = p
        res[indices] = effects(p, side)
    assert all(v for v in bags)
    meta = {
        "目的": "补看开发集没覆盖的需求。来自原训练的折外诊断，不能当成额外独立考题。固定示例和复核调整过的题已排除。",
        "抽取": "原训练题按编号加固定盐哈希排序，分层限额，不看预测结果。每项预测只用其余两折训练的分类头。",
        "ids": [q["id"] for q in cases],
        "类型": dict(Counter(key(q) for q in cases)),
        "折外基线": metrics(y(cases), res),
        "有正确选项": sum(list(ids(q)) in b for q, b in zip(cases, bags)),
    }
    dump(OUT / "训练内风险样本.json", meta)
    dump(WORK / "训练内候选.json", bags)
    np.savez_compressed(WORK / "训练内分数.npz", p=scores, pred=res)
    print(meta["类型"], meta["折外基线"], meta["有正确选项"])


if __name__ == "__main__":
    locked()
