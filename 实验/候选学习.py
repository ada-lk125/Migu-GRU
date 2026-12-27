"""折外学习路径权重和完整答案概率，训练时不把参考答案加入候选。"""

import gzip, json, itertools
from collections import defaultdict
import numpy as np
import torch
from GRU.训练 import BASE, DEV, ROOT, read, PATHS
from GRU.融合 import mask, decode
from 实验.交叉验证 import truth, report
from 实验.回归200 import OUT
from 实验.答案判别 import bags


def index(train):
    y = truth(train).astype("f")
    n = len(train)
    inv = defaultdict(list)
    docs = []
    for i, row in enumerate(train):
        b = bags(row["input"])
        docs.append(b)
        for s in sorted(b):
            inv[s].append(i)
    inv = {k: np.array(v) for k, v in inv.items() if len(v) < 0.25 * n}
    w = {k: np.log((2 + n) / (1 + len(v))) for k, v in inv.items()}
    norm = np.sqrt([max(sum(w.get(s, 0) for s in sorted(b)), 1) for b in docs])
    return inv, w, norm, n, y


def retrieval(train, texts, bank=None):
    inv, w, norm, n, y = bank if bank is not None else index(train)
    out = []
    for q in texts:
        b = bags(q)
        sim = np.zeros(n)
        for s in sorted(b):
            if s in inv:
                sim[inv[s]] += w[s]
        sim /= norm * np.sqrt(max(1, sum(w.get(s, 0) for s in sorted(b))))
        idx = np.argsort(-sim, kind="stable")[:8]
        weights = np.maximum(sim[idx], 0.0001) ** 4
        out.append((weights @ y[idx]) / weights.sum())
    return np.array(out, dtype="f")


def cached(dev):
    with gzip.open(ROOT / ("结果/开发对照.jsonl.gz" if dev else "结果/折外对照.jsonl.gz"), "rt") as f:
        pred = [json.loads(l) for l in f]
    rows = read(DEV if dev else BASE)
    assert all(
        p["id"] == r["id"] and p["target"] == r["target"] for p, r in zip(pred, rows, strict=True)
    )
    probs = np.zeros((len(rows), 80, 4), "f")
    for i, q in enumerate(pred):
        # 旧记录另存了正确标签的分数。只取实际预测并集，不能通过是否留分泄露答案。
        for l in set(q["轻量"]) | set(q["候选"]):
            probs[i, PATHS.index(l)] = q["分数_轻量卷积语义候选"][l]
    return probs


def data():
    train = read(BASE)
    dev = read(DEV)
    for mode, rows in [("折外", train), ("开发", dev)]:
        x = cached(mode == "开发")
        prob = np.zeros((len(rows), 80), "f")
        for f in [-1] if mode == "开发" else [0, 1, 2]:
            idx = [i for i, r in enumerate(rows) if r.get("fold", -1) == f]
            prob[idx] = retrieval([r for r in train if r["fold"] != f], [rows[i]["input"] for i in idx])
        np.savez_compressed(OUT / (mode + "特征.npz"), x=x, knn=prob)
        print(mode, "knn", report(truth(rows), mask(decode(prob, 0.4))), flush=True)


def inputs(mode, ibm=True):
    with np.load(OUT / (mode + "特征.npz")) as z:
        x = z["x"]
        k = z["knn"]
    p = [x[:, :, i] for i in range(4)] + [k]
    if ibm:
        p.append(np.load(ROOT / "结果/语义新" / f"{mode}.npy"))
    return np.stack(p, axis=2)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit(X, Y, penalty):
    X = torch.tensor(X, dtype=torch.float32)
    Y = torch.tensor(Y, dtype=torch.float32)
    w = torch.zeros(X.size(1), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=110, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(X @ w, Y, reduction="sum")
            + penalty * w.square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


def features(x):
    """每题约 4~10 个候选，按全部输入分支的概率和最高分差比较。"""
    center = x[:, :, 3] * 0.55 + x[:, :, 4:].mean(2) * 0.25 + x[:, :, 0] * 0.2
    keep = (center >= np.partition(center, -4, axis=1)[:, -4, None]) & (center > 0)
    keep |= (x > 0.18).any(2)
    keep[np.arange(len(x)), center.argmax(1)] = True
    i, j = np.where(keep)
    raw = x[i, j]
    top = x.max(1)[i]
    cnt = (x >= 0.35).sum(1)[i] / 3
    z = np.concatenate(
        [
            raw,
            raw**0.5,
            raw == top,
            top - raw,
            cnt,
            (raw == top) * raw,
            raw * cnt,
            np.ones((len(i), 1)),
        ],
        1,
    )
    return (i, j), z.astype("f")


def pathpredict(x, w):
    idx, z = features(x)
    p = np.zeros(x.shape[:2], "f")
    p[idx] = sigmoid(np.einsum("ij,j->i", z, w))
    return p


def groups(x):
    """组级比较单项、前3项子集、分支实际输出。某个没见过的组合仍能进入候选。"""
    p = 0.55 * x[:, :, 3] + 0.2 * x[:, :, 0] + 0.25 * x[:, :, 4:].mean(2)
    top = np.argsort(-p, axis=1)[:, :3]
    pools = defaultdict(list)
    for i, r in enumerate(top):
        sets = {tuple(sorted(v)) for k in [1, 2, 3] for v in itertools.combinations(r.tolist(), k)}
        for b in x[i].T:
            v = tuple(np.flatnonzero(b >= 0.35).tolist()) or (int(b.argmax()),)
            if len(v) <= 4:
                sets.add(v)
        for v in sorted(sets):
            pools[i].append(v)
    pairs = [(i, v) for i, opts in pools.items() for v in opts]
    ix = np.array([i for i, _ in pairs], int)
    m = mask([v for _, v in pairs])
    width = x.shape[-1]
    feats = [np.ones((len(ix), 1)), m.sum(1)[:, None]]
    for k in range(width):
        a = x[ix, :, k]
        low = np.where(m, a, 1).min(1)
        other = np.where(m, 0, a).max(1)
        exact = ((a >= 0.35) == m).all(1)
        feats.append(
            np.stack(
                [
                    low,
                    other,
                    low * other,
                    np.sqrt(low),
                    np.sqrt(other),
                    exact,
                    (a * m).sum(1),
                    ((1 - a) * m).sum(1),
                    np.abs(a - m).sum(1),
                ],
                1,
            )
        )
    return ix, m, np.concatenate(feats, 1).astype("f")


def choose(ix, s):
    start = np.r_[0, np.where(np.diff(ix))[0] + 1]
    return np.minimum.reduceat(
        np.where(s == np.maximum.reduceat(s, start)[ix], np.arange(len(s)), len(s)), start
    )


def train(ibm):
    torch.set_num_threads(1)
    x = inputs("折外", ibm)
    dev = inputs("开发", ibm)
    assert np.isfinite(x).all() and np.isfinite(dev).all()
    y = truth(read(BASE))
    g = truth(read(DEV))
    idx, z = features(x)
    w = fit(z, y[idx], 1.0)
    ii, mm, f = groups(x)
    exact = (mm == y[ii]).all(1)
    ww = fit(f, exact, 1.0)
    print("候选覆盖", len(set(ii[exact])), len(y))
    scores = pathpredict(dev, w)
    i, m, h = groups(dev)
    v = choose(i, np.einsum("ij,j->i", h, ww))
    chosen = m[v]
    runs = {}
    out = OUT / ("六路" if ibm else "五路")
    out.mkdir(exist_ok=True)
    np.savez(out / "权重.npz", path=w, group=ww)
    for name, ps in {
        "原三路": dev[:, :, 3],
        "等权": dev[:, :, [0, 1, 2] + list(range(4, dev.shape[-1]))].mean(2),
        "加权": 0.65 * dev[:, :, 3] + 0.35 * dev[:, :, 4:].mean(2),
        "逐项学习": scores,
    }.items():
        for t in [0.25, 0.35, 0.45, 0.55]:
            runs[name + str(t)] = report(g, mask(decode(ps, t)))
    runs["整组学习"] = report(g, chosen)
    pred = {
        k: [np.flatnonzero(r).tolist() for r in arr]
        for k, arr in [("整组学习", chosen), ("逐项学习", mask(decode(scores, 0.35)))]
    }
    print(runs)
    (out / "开发.json").write_text(
        json.dumps(
            dict(
                结果=runs, 训练覆盖=int(exact.sum()), 开发覆盖=int((m == g[i]).all(1).sum()), 逐题=pred
            ),
            ensure_ascii=False,
        )
    )
    np.savez(out / "开发.npz", scores=scores, group=chosen)


if __name__ == "__main__":
    import sys

    if "prepare" in sys.argv:
        data()
    train("ibm" in sys.argv)


class Pipeline:
    def __init__(self, ibm=True):
        from 预测 import make

        self.base = make("候选")
        self.base.semantic_head = self.base.semantic
        self.base.semantic = None
        self.bank = index(read(BASE))
        if ibm:
            from 实验.语义新 import make as semantic

            self.ibm = semantic()
        self.tuned = None
        self.a3 = make("A3")


def live(texts, ibm=True, cache=None):
    """上线特征和折外记录保持同一遮罩。既不需要正确答案，也不读取历史预测。"""
    from GRU.卷积 import logits

    cache = cache or Pipeline(ibm)
    seq = cache.base
    with torch.inference_mode():
        a = seq.score(texts)
        b = np.mean([logits(*m, texts).sigmoid().numpy() for m in seq.conv], 0)
        c = seq.semantic_head(texts)
        d = 0.5 * a + 0.25 * (b + c)
    use = mask(decode(d, 0.35)) | mask(decode(a, 0.35))
    x = []
    for v in (a, b, c, d):
        keep = np.zeros_like(v, dtype="f")
        keep[use] = [round(float(s), 5) for s in v[use]]
        x.append(keep)
    x.append(retrieval(None, texts, cache.bank))
    if ibm:
        cache.components = cache.ibm.components(texts)
        x.append(cache.components["融合"])
    return np.stack(x, 2)


def choices(x):
    assert np.isfinite(x).all()
    n = x.shape[-1]
    with np.load(OUT / ("六路" if n == 6 else "五路") / "权重.npz") as weights:
        p = pathpredict(x, weights["path"])
        i, m, h = groups(x)
        z = np.einsum("ij,j->i", h, weights["group"])
        assert np.isfinite(p).all() and np.isfinite(z).all()
        v = choose(i, z)
    return {
        "等权": x[:, :, [0, 1, 2] + list(range(4, n))].mean(2),
        "加权": 0.65 * x[:, :, 3] + 0.35 * x[:, :, 4:].mean(2),
        "逐项学习": p,
        "整组学习": m[v].astype("f"),
    }
