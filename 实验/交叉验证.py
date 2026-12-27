"""训练二层分类器并在未用于拟合的折上复核。先运行 python -m GRU.训练。"""

import argparse
import numpy as np
import torch
from GRU.训练 import BASE, DEV, OUT, SEEDS, read, ids, load, forward, validate
from GRU.融合 import sequence, features, predict, fit, mask


def pack(rows, out, fold, seed):
    src = out / f"{fold}-{seed}"
    with np.load(str(src) + "-seq.npz") as one, np.load(str(src) + "-B.npz") as two:
        assert (one["id"] == two["id"]).all()
        byid = {k: i for i, k in enumerate(one["id"].tolist())}
        ix = [byid[r["id"]] for r in rows]
        s = sequence(one["seq_logits"], one["seq_offsets"])
        return features([r["input"] for r in rows], *[a[ix] for a in s], two["B"][ix])


def compute(rows, out, seed):
    text = [r["input"] for r in rows]
    prediction = {}
    for k in ("seq", "B"):
        net, v = load(out / f"R-{seed}-{k}.pt")
        prediction.update(forward(net, v, k, text))
    return features(
        text, *sequence(prediction["seq_logits"], prediction["seq_offsets"]), prediction["B"]
    )


def truth(rows):
    return mask([ids(r) for r in rows])


def report(y, p):
    single = y.sum(1) == 1
    return [
        int((p == y).all(1).sum()),
        len(y),
        int(((y & ~p).any(1) & ~single).sum()),
        int((~single).sum()),
        int(((p.sum(1) > 1) & single).sum()),
        int(single.sum()),
    ]


def stack(rows, out, seed, outer):
    fitx = []
    fity = []
    for f in range(3):
        if outer == f:
            continue
        # 对外折 i，二层学习的样本来自 j，底层只用余下的 k 折训练。
        block = [r for r in rows if r["fold"] == f]
        sub = "K" + str(f) if outer is None else "I" + str(3 - f - outer)
        x, keep = pack(block, out, sub, seed)
        fitx.append(x[keep])
        fity.append(truth(block)[keep])
    return fit(np.concatenate(fitx), np.concatenate(fity))


def collect(rows, out, seed, dev):
    byid = {r["id"]: i for i, r in enumerate(rows)}
    answers = {}
    for f in range(3):
        test = [r for r in rows if r["fold"] == f]
        ix = [byid[r["id"]] for r in test]
        g = stack(rows, out, seed, f)
        x, k = pack(test, out, "K" + str(f), seed)
        ps, methods = predict(x, k, *g)
        for m, p in dict(**methods, prob=ps, parallel=x[:, :, 4], seqscore=x[:, :, 3]).items():
            answers.setdefault(m, np.zeros((len(rows), 80), dtype=p.dtype))[ix] = p
    w, b = stack(rows, out, seed, None)
    np.savez(out / f"融合-{seed}.npz", coef=w, bias=b)
    x, k = compute(dev, out, seed)
    ps, methods = predict(x, k, w, b)
    for split, items, output in [
        ("折外", rows, answers),
        ("开发", dev, dict(**methods, prob=ps, parallel=x[:, :, 4], seqscore=x[:, :, 3])),
    ]:
        np.savez_compressed(out / f"{split}-{seed}.npz", id=[r["id"] for r in items], **output)
        y = truth(items)
        print(
            seed, split, {m: report(y, p) for m, p in output.items() if p.dtype == bool}, flush=True
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=type(BASE), default=BASE)
    ap.add_argument("--out", type=type(OUT), default=OUT)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a = ap.parse_args()
    torch.set_num_threads(1)
    rows = read(a.data)
    validate(rows)
    dev = read(DEV)
    for seed in a.seeds:
        collect(rows, a.out, seed, dev)
