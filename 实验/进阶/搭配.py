"""条件分类器。已知要查甲，再比较包含乙和不含乙的原话。路对只根据训练频数确定。"""

from pathlib import Path
import time
import torch, numpy as np
from torch.nn import functional as F
from .向量学习 import splits
from .表征 import allx, textvec
from .共用 import y, OUT, WORK, lookup, dump, js, metrics, decode, dev, LAB

SUB = Path("搭配")


def fit(x, g, power=0.5, reg=0.9, min_n=12):
    y_ = torch.from_numpy(g).float()
    freq = (y_.T @ y_).long()
    pairs = [
        (i, j)
        for i in range(len(LAB))
        for j in range(len(LAB))
        if i != j and int(freq[i, j]) >= min_n and int(freq[i, i] - freq[i, j]) >= min_n
    ]
    model = []
    # 二分类头与主分类器独立。正例权重使用训练中负正比的幂，控制少见的搭配被大量单项题淹没的问题。
    for i, j in pairs:
        f = y_[:, i] > 0
        xt = x[f]
        t = y_[f, j]
        center = xt.mean(0)
        ds = xt - center
        scale = (ds.square().sum(1).mean()).sqrt().clamp_min(0.001)
        # 归一为相同整体尺度；保留长短语在不同骨干上的方向。
        X = ds / scale
        lo = int(t.sum())
        hi = len(t) - lo
        ratio = (hi / lo) ** power
        a = torch.zeros(x.shape[1], requires_grad=True)
        b = torch.tensor(float(np.log(lo * ratio / hi)), requires_grad=True)
        opt = torch.optim.LBFGS([a, b], max_iter=36, tolerance_grad=1e-6, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(set_to_none=True)
            s = X @ a + b
            loss = F.binary_cross_entropy_with_logits(
                s, t, pos_weight=torch.tensor(ratio), reduction="sum"
            ) + reg * 0.5 * (a @ a)
            loss.backward()
            return loss

        opt.step(closure)
        model.append(
            dict(
                i=i,
                j=j,
                pos=lo,
                neg=hi,
                w=a.detach() / scale,
                b=b.detach() - center @ a.detach() / scale,
                weight=ratio,
            )
        )
    return model


def apply(x, model):
    if len(model) == 0:
        return {}
    z = x @ torch.stack([q["w"] for q in model], 1) + torch.stack([q["b"] for q in model])
    assert torch.isfinite(z).all()
    return {f"{q['i']}-{q['j']}": z[:, k].sigmoid().numpy() for k, q in enumerate(model)}


def effects(P, side, cut=0.4, up=0.58, down=0.19):
    # 保留主分类器选择的首项。若相应二分类头信号足够强，只校验一次附加项，不循环补标签。
    top = P.argmax(1)
    answer = decode(P, cut)
    for name, score in side.items():
        i, j = map(int, name.split("-"))
        sel = top == i
        answer[sel & (score >= up), j] = True
        answer[sel & (score < down), j] = False
    return answer


def assess(g, side):
    out = {}
    for name, s in side.items():
        i, j = map(int, name.split("-"))
        p = g[:, i] & g[:, j]
        n = g[:, i] & ~g[:, j]
        out[name] = dict(
            双选=int(p.sum()),
            单边=int(n.sum()),
            双选漏=int((s[p] < 0.5).sum()),
            单边多=int((s[n] >= 0.5).sum()),
            低于低门槛=int((s[p] < 0.19).sum()),
            高于高门槛=int((s[n] >= 0.58).sum()),
        )
    return out


def infer(key, X):
    z = torch.load(lookup(SUB / f"{key}.pt"), weights_only=True, map_location="cpu")
    return apply(torch.cat([X[k] for k in z["kinds"]], 1), z["model"])


def run():
    torch.set_num_threads(1)
    dest = WORK / SUB
    dest.mkdir(parents=True, exist_ok=True)
    kinds = ("小鹰+", "小鹰", "bge")
    feats = {k: allx(k)[:, 0] for k in kinds}
    summary = {}
    for use in [kinds, ("小鹰+",)]:
        x = torch.cat([feats[k] for k in use], 1)
        for v in ["校", "清"]:
            for h in [0.5, 0.85]:
                key = f"{len(use)}-{v}-{int(h * 100)}"
                all_ = dict()
                tm = time.time()
                for fold in (-1, 0, 1, 2):
                    qs, train, test = splits(fold, v)
                    g = y(qs)
                    model = fit(x[train], g[train], h)
                    name = key if fold < 0 else key + f"-{fold}"
                    if fold == -1:
                        torch.save(dict(kinds=use, model=model), dest / f"{key}.pt")
                        all_["组成"] = [
                            {k: v for k, v in r.items() if k not in ("w", "b")} for r in model
                        ]
                    p = apply(x[test], model)
                    np.savez_compressed(dest / f"{name}.npz", pos=test, **p)
                    all_[str(fold)] = assess(g[test], p)
                summary[key] = all_
                dump(OUT / "搭配学习.json", summary)
                print(key, len(model), all_["-1"].get("3-2"), round(time.time() - tm, 1), flush=True)


if __name__ == "__main__":
    run()
