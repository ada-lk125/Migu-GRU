"""在真问题上单独训练“还要不要查别的”。普通答案保持原先，只有证据支持时才采纳叠加训练的次项。"""

import numpy as np, torch
from torch.nn import functional as F
from .共用 import y, OUT, dump, dev, WORK, metrics, decode, diff, lookup, js
from .表征 import allx
from .迁移 import hold
from .向量学习 import splits


def fit(parts, g, reg=0.7):
    X = torch.cat(parts, 1)
    a = X.mean(0)
    delta = X - a
    r = delta.square().sum(1).mean().sqrt()
    features = delta / r
    logit = torch.zeros(X.shape[1] + 1, requires_grad=True)
    target = torch.from_numpy(g.sum(1) > 1).float()
    w = ((1.0 - target).sum() / target.sum()).sqrt()
    opt = torch.optim.LBFGS([logit], max_iter=56, line_search_fn="strong_wolfe")

    def cost():
        opt.zero_grad()
        q = features @ logit[:-1] + logit[-1]
        loss = (
            F.binary_cross_entropy_with_logits(q, target, pos_weight=w, reduction="sum")
            + 0.5 * reg * logit[:-1].square().sum()
        )
        loss.backward()
        return loss

    opt.step(cost)
    return dict(bias=(logit[-1] - a @ logit[:-1] / r).detach(), weights=logit[:-1].detach() / r)


def estimate(parts, model):
    return (torch.cat(parts, 1) @ model["weights"] + model["bias"]).sigmoid().numpy()


def adaptive(p, q, count, mode):
    # 保留原来的首项。只对其余项调整采信比例，不借助任何原话、球队名或特定路径。
    first = np.arange(len(p)), np.argmax(p, 1)
    score = np.maximum(p, q)
    val = np.clip(count, 0.0, 1.0)[:, None]
    if mode == "原":
        return p
    if mode == "叠":
        return q
    if mode == "插值":
        z = p + (score - p) * val
    if mode == "门控":
        z = score * (0.52 + val * 0.96)
    if mode == "等权":
        z = (p + q) * 0.5
    if mode == "缓和":
        z = score * (0.7 + 0.54 * val)
    z = np.minimum(z, p[first][:, None])
    z[first] = np.maximum(p[first], 0.5)
    assert np.isfinite(z).all()
    return z


def evaluate():
    torch.set_num_threads(1)
    sub = WORK / "迁移"
    A = [allx(k)[:, 0].contiguous() for k in ("小鹰+", "小鹰", "bge")]
    keys = ("原", "叠", "等权", "插值", "门控", "缓和")
    records = {}
    for line in ("诊断", "开发"):
        if line == "诊断":
            rows, tr, va, _ = hold()
            h = np.load(sub / "小鹰+诊断_原.npz")
        else:
            rows, tr, va = splits(-1, "审")
            h = np.load(WORK / "向量/小鹰+-0-lse-审.npz")
        r = np.load(sub / f"小鹰+{line}_叠0.25.npz")
        assert np.array_equal(h["pos"], va) and np.array_equal(r["pos"], va)
        p = h["p"].mean(0)
        q = r["p"].mean(0)
        g = y(rows)
        test = g[va]
        model = fit([a[tr] for a in A], g[tr])
        pred = estimate([a[va] for a in A], model)
        if line == "开发":
            torch.save(model, sub / "项数.pt")
        counts = test.sum(1)
        rec = dict(
            训练=len(tr),
            题量=len(va),
            单项判为单项=int(((pred < 0.5) & (counts == 1)).sum()),
            多项判为多项=int(((pred >= 0.5) & (counts > 1)).sum()),
            整题={},
        )
        for mode in keys:
            z = adaptive(p, q, pred, mode)
            res = decode(z)
            rec["整题"][mode] = dict(
                **metrics(test, res), **diff(test, res, decode(p), [rows[i] for i in va])
            )
            b = rec["整题"][mode]
            print(
                line,
                mode,
                "总",
                b["ok"],
                "单",
                b["singleok"],
                "多",
                b["multiok"],
                "多加",
                b["extra"],
                flush=True,
            )
        records[line] = rec
        np.savez_compressed(sub / f"项数{line}.npz", count=pred, pos=va)
    dump(OUT / "组合项数对照.json", records)


if __name__ == "__main__":
    evaluate()
