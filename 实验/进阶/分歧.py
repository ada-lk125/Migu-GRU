"""只在训练集内部，按未见过本折的模型与原始标注之间的分歧找复核线索。"""

import numpy as np
from collections import Counter
from .共用 import WORK, OUT, ids, base, full, y, txt, read, DATA, LAB, code, jl, sha, decode, sets, dump


def review():
    rows = read(DATA / "复核训练集.jsonl")
    order = {v["id"]: n for n, v in enumerate(rows)}
    p = np.zeros((len(rows), 80))
    n = np.zeros((len(rows), 1))
    heads = ("小鹰+-0-lse-清", "小鹰+-02-joint-清", "小鹰-0-lse-清", "小鹰+-0-lse-校")
    for k in heads:
        for f in (0, 1, 2):
            z = np.load(WORK / "向量" / f"{k}-{f}.npz")
            ix = {i: order[v] for i, v in enumerate(z["ids"]) if v in order}
            assert all(rows[j]["fold"] == f for j in ix.values())
            p[list(ix.values())] += z["p"].mean(0)[list(ix.keys())]
            n[list(ix.values())] += 1
    assert np.all(n == len(heads))
    p /= n
    pred = decode(p, 0.4)
    t = y(rows)
    wrong = np.any(t != pred, 1)
    uncertain = np.max(np.abs(p - t.astype(float)), 1)
    cand = []
    for i in np.argsort(-uncertain, kind="stable"):
        if wrong[i]:
            cand.append(
                dict(
                    行=int(i),
                    id=rows[i]["id"],
                    原话=rows[i]["input"],
                    原=code(rows[i]),
                    分歧=",".join(map(str, np.where(pred[i])[0])),
                    程度=round(float(uncertain[i]), 4),
                )
            )
    jl(WORK / "分歧.jsonl", cand)
    meta = {
        "训练集": sha(DATA / "复核训练集.jsonl"),
        "预测头": heads,
        "不一致": len(cand),
        "单项分歧": int((wrong & (t.sum(1) == 1)).sum()),
        "多项分歧": int((wrong & (t.sum(1) > 1)).sum()),
        "高分歧阈值": 0.9,
        "高分歧": sum(q["程度"] >= 0.9 for q in cand),
        "常见分歧": Counter(q["原"] + "→" + q["分歧"] for q in cand).most_common(30),
    }
    dump(OUT / "训练内分歧.json", meta)
    print(meta, flush=True)


if __name__ == "__main__":
    review()
