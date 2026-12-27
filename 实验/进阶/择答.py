"""用训练区的三折预测训练整套路径的打分器。只用分数、数量与路径间的条件关系，不用题号或实体。"""

import sys, time, itertools
from pathlib import Path
from collections import Counter
import torch, numpy as np
from torch.nn import functional as F
from .共用 import (
    LAB,
    WORK,
    OUT,
    DATA,
    SEEDS,
    read,
    lookup,
    dump,
    js,
    y,
    dev,
    txt,
    metrics,
    sha,
    decode,
    sets,
)
from .向量学习 import splits
from .入口对照 import stats

B = Path("择答")
SHORT = ["小鹰+-0-lse-清", "小鹰+-02-joint-清", "小鹰-0-lse-清", "小鹰+-0-bce-清"]
BASE = ["小鹰+-0-lse-校", "小鹰+-0-lse-审"]


# 候选仅由分支分数排序，永远不给打分器补入真值。
def options(score, k=5):
    order = np.argsort(-score, axis=1, kind="stable")[:, :k]
    comb = [list(c) for n in range(1, 4) for c in itertools.combinations(range(k), n)]
    select = np.zeros((len(comb), k), bool)
    for i, v in enumerate(comb):
        select[i, v] = True
    return order, select


def features(P, C, side):
    seed = np.mean(P, axis=0)
    rank, choose = options(seed)
    full = np.arange(len(seed))
    vrow = full[:, None]
    k = len(choose)
    n = len(seed)
    size = choose.sum(1).astype("float32")
    pred = rank[:, None, :].repeat(k, axis=1)
    flags = np.broadcast_to(choose, (n, k, len(rank[0])))

    # 约束只是枚举备选，选中集可以跳过平均分最高的路径。
    def cols():
        yield np.broadcast_to(size > 1, (n, k))
        yield np.broadcast_to(size > 2, (n, k))
        yield flags[:, :, 0]
        for prob, count in zip(P, C):
            x = prob[vrow, rank]
            xclip = x.clip(1.0e-5, 1.0 - 1.0e-5)
            z = np.log(xclip / (1.0 - xclip)).clip(-8.0, 8.0)
            yield np.einsum("ij,lj->il", z, choose)
            yield np.einsum("ij,lj->il", x - 0.45, choose)
            lo = np.where(flags, x[:, None, :], 1.0).min(2)
            hi = np.where(~flags, x[:, None, :], 0.0).max(2)
            yield lo
            yield hi
            yield (lo >= 0.4) & (hi < 0.4)
            yield (lo >= 0.2) & (hi < 0.2)
            yield (count[:, None] - 0.5) * (size[None] > 1)
        # 对首选路径附带的条件关系，计算添加次项的净支持度。
        prob = np.zeros_like(seed)
        known = np.zeros_like(seed)
        for key, v in side.items():
            i, j = map(int, key.split("-"))
            used = rank[:, 0] == i
            prob[used, j] = v[used]
            known[used, j] = 1
        ok = known[vrow, rank]
        add = prob[vrow, rank]
        yield (flags * ok[:, None, :]).sum(2) * flags[:, :, 0]
        yield (flags * add[:, None, :]).sum(2) * flags[:, :, 0]
        yield flags[:, :, 0] * (np.where(flags, 0, add[:, None, :]).max(2))
        yield flags[:, :, 0] * ((~flags) & (add[:, None, :] > 0.55)).any(2)

    feats = np.stack([v.astype(np.float32) for v in cols()], -1)
    assert np.isfinite(feats).all()
    return feats, rank, choose


def references(g, rank, choose):
    t = g[np.arange(len(g))[:, None], rank]
    present = (t.sum(1) == g.sum(1)) & (t.sum(1) <= 3)
    match = (t[:, None, :] == choose[None, :, :]).all(2) & present[:, None]
    assert np.all(match.sum(1) <= 1)
    return np.where(present, match.argmax(1), -1)


def training_parts(key, fold):
    train_type = "审"
    qs, tr, ix = splits(fold, train_type)
    # 只在用于训练且被该折留出的记录上拟合打分器。
    if fold >= 0:
        clean = {r["id"]: r for r in read(lookup("稽核训练集.jsonl"))}
        keep = np.array([k for k, i in enumerate(ix) if qs[i]["id"] in clean])
        targets = y([clean[qs[i]["id"]] for i in ix[keep]])
        assert not set(ix[keep]) & set(tr)
    else:
        keep = np.arange(len(ix))
        targets = y([qs[i] for i in ix])
    P = []
    C = []
    suffix = "" if fold < 0 else f"-{fold}"

    def add(data):
        result = []
        for stem in data:
            z = np.load(WORK / "向量" / f"{stem}{suffix}.npz")
            assert np.array_equal(z["pos"], ix)
            result.append((z["p"].mean(0)[keep], z["count"].mean(0)[keep]))
        p, c = map(lambda v: np.mean(v, 0), zip(*result))
        P.append(p)
        C.append(c)

    add(SHORT)
    add(BASE)

    def gru(ver):
        parts = []
        for s in SEEDS:
            suffix = "" if fold < 0 else f"_{fold}"
            z = np.load(WORK / "合读" / f"{ver}_协同_{s}_小鹰+{suffix}.npz")
            assert np.array_equal(z["pos"], ix)
            parts.append((z["z"][keep], z["count"][keep]))
        p, c = (np.mean(v, 0) for v in zip(*parts))
        P.append(p)
        C.append(c)

    if "字" in key:
        gru("清")
    if "重" in key:
        gru("审")
    if "境" in key:
        add(["语境4-1-lse-审", "语境4-2-lse-审"])
    z = np.load(WORK / "搭配" / f"3-清-50{suffix}.npz")
    assert np.array_equal(z["pos"], ix)
    side = {k: v[keep] for k, v in z.items() if k != "pos"}
    f, r, a = features(P, C, side)
    return f, r, a, targets


def fit(sets_, power):
    # 一道题就是一行训练信号。仅改变多项题在训练目标中的分量。
    X = []
    Y = []
    sizes = []
    ntotal = 0
    for f, r, a, g in sets_:
        answer = references(g, r, a)
        ok = answer >= 0
        ntotal += len(ok)
        X.append(f[ok])
        Y.append(answer[ok])
        sizes.append(g[ok].sum(1))
    X = torch.from_numpy(np.concatenate(X))
    target = torch.from_numpy(np.concatenate(Y))
    weight = torch.from_numpy(np.where(np.concatenate(sizes) > 1, power, 1.0).astype("float32"))
    # 以同题所有选项的均值为中心，旁支作正则化。
    X = X - X.mean(1, keepdim=True)
    scale = X.std((0, 1)).clamp_min(0.12)
    X = X / scale
    w = torch.zeros(len(scale), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=45, line_search_fn="strong_wolfe")

    def step():
        opt.zero_grad(set_to_none=True)
        logits = (X.flatten(0, 1) @ w).view(len(X), -1)
        loss = (F.cross_entropy(logits, target, reduction="none") * weight).sum() + 5.0 * w.square().sum()
        loss.backward()
        return loss

    opt.step(step)
    return (w.detach() / scale).numpy(), len(target), ntotal


def score(feats, rank, choose, w, bias=0):
    s = np.einsum("ijk,k->ij", feats, w) + bias * (choose.sum(1)[None, :] > 1)
    assert np.isfinite(s).all()
    best = choose[s.argmax(1)]
    A = np.zeros((len(s), len(LAB)), bool)
    A[np.arange(len(A))[:, None], rank] = best
    q = np.exp(s - s.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    B = np.zeros_like(A, dtype=float)
    B[np.arange(len(A))[:, None], rank] = np.einsum("ij,jk->ik", q, choose)
    return A, B, s


def apply(key, multiplier, P, C, side):
    x = np.load(lookup(B / f"{key}.npz"))
    return score(*features(P, C, side), x[f"w{multiplier}"])


def train(key):
    torch.set_num_threads(1)
    t = time.time()
    temp = WORK / B
    temp.mkdir(exist_ok=True)
    sets_ = [training_parts(key, j) for j in (0, 1, 2)]
    f, r, a, g = training_parts(key, -1)
    meta = {
        "训练": "三折逐条用其余两折训练的模型打分，整套路径按备选集合做交叉熵。分类器和本层均未用开发答案拟合。",
        "三折": [len(v[-1]) for v in sets_],
        "配置": key,
        "开发候选含正确": int((references(g, r, a) >= 0).sum()),
        "开发表": {},
    }
    results = {}
    for power in (1, 3, 6):
        w, n, total = fit(sets_, power)
        assert total == 9906
        meta.update(训练候选含正确=n, 训练记录=total)
        results[f"w{power}"] = w
        A, heat, z = score(f, r, a, w)
        results[f"pred{power}"] = A
        results[f"heat{power}"] = heat
        meta["开发表"][str(power)] = stats(g, A)
        print(key, power, n, metrics(g, A), int(time.time() - t), flush=True)
    np.savez_compressed(temp / f"{key}.npz", **results)
    dump(OUT / f"择答{key}.json", meta)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        train(key)
