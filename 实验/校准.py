"""让同一校准器学习卷积和语义分数的可信度。底层只传折外分数。"""

from functools import lru_cache
import numpy as np
import torch
from GRU.训练 import BASE, DEV, OUT, ROOT, SEEDS, read
from 实验.交叉验证 import pack, compute, truth, report
from GRU.融合 import fit, predict, mask, decode


def extend(x, valid, conv, semantic):
    extra = []
    valid = valid.copy()
    for p in (conv, semantic):
        v = np.partition(p, -5, axis=1)
        valid |= (p >= v[:, -5:][:, :1]) & (p > 0)
        log = np.log(np.clip(p, 1e-6, 1) / np.clip(1 - p, 1e-6, 1)).clip(-10, 10) / 5
        extra.extend([p, log, *[np.broadcast_to(v[:, j, None], p.shape) for j in (-1, -2)]])
    return np.concatenate((x, np.stack(extra, axis=2)), axis=2), valid


def experiment(seed):
    rows, dev = read(BASE), read(DEV)
    folds = [[r for r in rows if r["fold"] == i] for i in range(3)]
    index = {r["id"]: i for i, r in enumerate(rows)}
    held = np.zeros((len(rows), 80), "f")

    @lru_cache(None)
    def inputs(i, split):
        part = dev if i == 3 else folds[i]
        x, k = compute(part, OUT, seed) if i == 3 else pack(part, OUT, split, seed)
        probs = []
        for name in ("卷积", "语义"):
            with np.load(ROOT / f"data/{name}/{split}-{seed}.npz") as d:
                ix = {key: j for j, key in enumerate(d["id"].tolist())}
                probs.append(d["prob"][[ix[r["id"]] for r in part]])
        return extend(x, k, *probs)

    for h in range(4):
        xs, ys = [], []
        for j in range(3):
            if j == h:
                continue
            split = "K" + str(j) if h == 3 else "I" + str(3 - j - h)
            x, k = inputs(j, split)
            xs.append(x[k])
            ys.append(truth(folds[j])[k])
        w, b = fit(np.concatenate(xs), np.concatenate(ys))
        ps = predict(*inputs(h, "R" if h == 3 else "K" + str(h)), w, b)[0]
        if h < 3:
            held[[index[r["id"]] for r in folds[h]]] = ps
        else:
            np.savez(OUT / f"校准-{seed}.npz", coef=w, bias=b)
        inputs.cache_clear()
    return ps, held


if __name__ == "__main__":
    torch.set_num_threads(1)
    z = [experiment(s) for s in SEEDS]
    for i, (name, items) in enumerate([("开发", read(DEV)), ("折外", read(BASE))]):
        q = [v[i] for v in z]
        print(
            name,
            [report(truth(items), mask(decode(p, 0.35))) for p in [*q, np.mean(q, 0)]],
            flush=True,
        )
        np.savez_compressed(OUT / (name + "-校准.npz"), id=[r["id"] for r in items], p=q)
