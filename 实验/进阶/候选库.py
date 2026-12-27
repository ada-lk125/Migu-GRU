"""只用题面和预测组成备选集合。候选加入不同单选、双选及分支共识。"""

import itertools, sys
import numpy as np
from .共用 import OUT, WORK, LAB, DATA, read, js, ids, y, dev, txt, decode, metrics, sets, dump


def baseline(texts):
    from 预测 import make
    from GRU.推理 import GRUPredictor
    from GRU.融合 import mask
    from GRU.训练 import forward
    from GRU.融合 import sequence
    from 关键词.推理 import predictor
    import torch

    with torch.inference_mode():
        net = GRUPredictor()
        seq = forward(net.seq, net.v, "seq", texts)
        S, S1, first = sequence(seq["seq_logits"], seq["seq_offsets"])
        p = forward(net.par, net.v, "B", texts)["B"]
        raw, bi, a = zip(*[net.one(t, True) for t in texts])
        assert np.array_equal(mask(raw), S)
        c = make("候选")
        P = c.score(texts)
        return dict(
            A3=mask(a),
            顺=S,
            顺分=S1,
            首=first,
            并=mask(bi),
            并分=p,
            关键词=mask(predictor()(texts)),
            三路=P,
        )


def bags(base, h):
    clean = read(DATA / "复核训练集.jsonl")
    g = y(clean).astype(float)
    freq = np.einsum("ij,ik->jk", g, g, optimize=False)
    assert np.array_equal(np.diag(freq), g.sum(0)) and np.isfinite(freq).all()
    np.fill_diagonal(freq, 0)
    freq /= np.maximum(1, freq.sum(1, keepdims=True))
    result = []
    for i, score in enumerate(h):
        a3 = base["A3"][i].astype(float)
        old = base["三路"][i]
        seq = base["顺分"][i]
        bi = base["并分"][i]
        key = base["关键词"][i].astype(float)
        v = old * 0.35 + score * 0.32 + seq * 0.08 + bi * 0.07 + a3 * 0.1 + key * 0.08
        rank = np.argsort(-v, kind="stable")[:6]
        items = []

        def add(x):
            cand = sorted({int(a) for a in x})
            if cand and len(cand) <= 5 and cand not in items:
                items.append(cand)

        for z, t in [(old, 0.35), (a3, 0.5), (score, 0.4), (v, 0.35)]:
            add(np.where(z >= t)[0].tolist() or [int(z.argmax())])
        add([rank[0]])
        add([rank[1]])
        add(rank[:2])
        add([rank[2]])
        # 只从训练共现和各模型结果构造组合，不查题目答案。
        if freq[rank[0]].max() >= 0.20:
            add([rank[0], freq[rank[0]].argmax()])
        for z in [base["并"][i], base["顺"][i], key]:
            add(np.flatnonzero(z))
        add([rank[0], rank[2]])
        add([rank[3]])
        result.append(items[:9])
    return result


def prep():
    import torch

    torch.set_num_threads(1)
    q = dev()
    loc = WORK / "开发原分.npz"
    if not loc.exists():
        np.savez_compressed(loc, **baseline(txt(q)))
    b = dict(np.load(loc))
    h = np.load(WORK / "向量/小鹰+-0-lse-补.npz")["p"][0]
    pools = bags(b, h)
    dump(WORK / "开发候选组.json", pools)
    print("候选包含", sum(list(ids(z)) in x for z, x in zip(q, pools)), len(q), flush=True)
    print("三路", metrics(y(q), decode(b["三路"], 0.35)))
    print("A3", metrics(y(q), b["A3"]))


if __name__ == "__main__":
    prep()
