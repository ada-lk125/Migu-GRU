"""把同一题的三折预测对齐。不同口径只比较都未改标、从未拿该折拟合的实例。"""

import numpy as np
from .共用 import (
    WORK,
    DATA,
    OUT,
    SEEDS,
    js,
    dump,
    read,
    lookup,
    dev,
    base,
    extra,
    txt,
    ids,
    y,
    sets,
    diff,
    metrics,
    decode,
)
from .入口对照 import stats


def brief(rows, prob):
    true = y(rows)

    def calc(A):
        return {**stats(true, A), "条件错误": int(((true & ~A).any(1) & (A & ~true).any(1)).sum())}

    return {s: calc(decode(p)) for s, p in zip(["42", "43", "44", "合并"], [*prob, prob.mean(0)])}


def load(variant, f):
    stem, mode = variant.split("_")
    path = lambda s: WORK / "合读" / (f"{stem}_{mode}_{s}_小鹰+" + ("" if f == -1 else f"_{f}") + ".npz")
    if not all(path(s).exists() for s in SEEDS):
        return
    items = [dict(np.load(path(s))) for s in SEEDS]
    pos = items[0]["pos"]
    assert all(np.array_equal(pos, v["pos"]) for v in items)
    for s in SEEDS:
        meta = js(path(s).with_suffix(".json"))
        assert meta["更新"] == (1092 if f == -1 else 756)
    return pos, np.stack([v["z"] for v in items]), np.stack([v["p"] for v in items])


def selected():
    return {
        "原": base(),
        "校": read(DATA / "小修训练集.jsonl"),
        "清": read(DATA / "复核训练集.jsonl"),
        "审": read(lookup("稽核训练集.jsonl")),
    }


def same(pool, data):
    D = {q["id"]: q for q in pool}
    for rows in data:
        mapping = {q["id"]: q for q in rows}
        D = {
            i: q
            for i, q in D.items()
            if i in mapping and q["target"] == mapping[i]["target"] and q["input"] == mapping[i]["input"]
        }
    return [j for j, q in enumerate(pool) if q["id"] in D]


def main():
    vs = ["清_字", "清_合", "清_协同", "校_协同", "原_协同", "审_协同"]
    pool = base() + dev() + extra()
    d = selected()
    all_s = same(base(), list(d.values()))
    da = same(pool, [d["审"], d["清"]])
    db = same(pool, [d["清"]])
    reports = {}
    pred = {}
    for var in vs:
        seq = load(var, -1)
        if seq is None:
            continue
        pos, z, p = seq
        assert [pool[i]["id"] for i in pos] == [q["id"] for q in dev()]
        row = {"开发": brief(dev(), z), "开发无条件复查": brief(dev(), p)}
        reports[var] = row
        blocks = [load(var, f) for f in range(3)]
        if any(q is None for q in blocks):
            continue
        positions = np.concatenate([b[0] for b in blocks])
        assert len(set(positions)) == len(positions)
        for f, b in enumerate(blocks):
            assert all(pool[i]["fold"] == f for i in b[0])
        Z = np.empty((3, len(pool), 80))
        Z.fill(np.nan)
        Z[:, positions] = np.concatenate([b[1] for b in blocks], 1)
        pred[var] = Z
        for label, ix in [("共同", all_s), ("清审共同", da), ("清", db)]:
            if label == "清" and not var.startswith("清_"):
                continue
            if label == "清审共同" and var[0] not in "清审":
                continue
            ref = {q["id"]: q for q in d["清"]}
            rows = [ref[pool[i]["id"]] for i in ix]
            row[label] = brief(rows, Z[:, ix])
    gain = {}
    for a, b in [
        ("清_字", "清_合"),
        ("清_合", "清_协同"),
        ("校_协同", "清_协同"),
        ("原_协同", "清_协同"),
        ("清_协同", "审_协同"),
    ]:
        if a not in pred or b not in pred:
            continue
        rows = [pool[i] for i in all_s]
        A, B = (decode(pred[k][:, all_s].mean(0)) for k in (a, b))
        g = y(rows)

        def cmp(idx):
            x, y_ = ((q == g).all(1)[idx] for q in (A, B))
            return [int(t) for t in (idx.sum(), x.sum(), y_.sum(), (y_ & ~x).sum(), (x & ~y_).sum())]

        gain[a + "→" + b] = {
            "总计": cmp(g.any(1)),
            "单项": cmp(g.sum(1) == 1),
            "多项": cmp(g.sum(1) > 1),
            "纯比分": cmp((g.sum(1) == 1) & g[:, 3]),
            "赛程比分": cmp((g.sum(1) == 2) & g[:, 3] & g[:, 2]),
        }
    for k, r in reports.items():
        print(k, [r[t]["合并"]["ok"] for t in r])
    for k, v in gain.items():
        print(k, *v.values())
    out = {
        "对照": "相同三折，按稳定原标签检查。开发全量三种子和折外其余两折三种子各自评分，同题同门槛合并后再判整题。只用于诊断。",
        "共同条数": len(all_s),
        "共同口径": "原、校、清、审同时在内，原话标签均未变。",
        "清审共同条数": len(da),
        "四组模型": reports,
        "变化顺序": ["题数", "原答对", "后答对", "改对", "改错"],
        "同题变化": gain,
    }
    dump(OUT / "字符与语义折外.json", out)


if __name__ == "__main__":
    main()
