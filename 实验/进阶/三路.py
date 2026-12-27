"""成对训练。只更换每轮 56 个样本位置，其余原文、权重起点、词表和梯度步数均不变。"""

import sys, time, hashlib, random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from GRU import 训练, 卷积, 语义, 融合
from GRU.预处理 import clean, encode
from .共用 import (
    base,
    full,
    dev,
    txt,
    y,
    ids,
    LAB,
    WORK,
    ROOT,
    DATA,
    OUT,
    DEP,
    SEEDS,
    metrics,
    dump,
    jl,
    sha,
    decode,
    idxs,
    lookup,
)

SUB = Path("三路")


def freeze():
    f = WORK / "固定顺序BGE.npy"
    if not f.exists():
        torch.set_num_threads(1)
        语义.check_model()
        tok, enc = 语义.load_encoder()
        n = len(base())
        x = 语义.encode(txt(base() + dev()), tok, enc, True)[:, 2]
        add = 语义.encode(txt(full()[n:]), tok, enc)[:, 2]
        vec = torch.cat([x[:n], add, x[n:]], dim=0)
        np.save(f, vec.numpy())
    return torch.from_numpy(np.load(f))


def params(m):
    h = hashlib.sha256()
    for p in m.state_dict().values():
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def pair(a):
    kind, seed, fold = a
    torch.set_num_threads(1)
    old = base()
    all_ = full()
    assert all_[: len(old)] == old
    oldrows = [q for q in old if q["fold"] != fold]
    exrows = [q for q in all_[len(old) :] if q["fold"] != fold]
    rows = oldrows + exrows
    n = len(oldrows)
    sem = kind == "语义"
    voc = {c: i + 2 for i, c in enumerate(sorted(set("".join(clean(q["input"]) for q in oldrows))))}
    qs = [encode(t, voc) for t in txt(rows)]
    Y = torch.from_numpy(y(rows)).float()
    labels = [list(ids(q)) for q in rows]
    cnt = Y[:n].sum(0)
    w = ((n - cnt) / cnt.clamp_min(1)).sqrt().clamp(1, 8)
    if sem:
        features = freeze()
        m = {q["id"]: i for i, q in enumerate(all_)}
        X = features[[m[q["id"]] for q in rows]]
        center, scale = X[:n].mean(0), X[:n].std(0).clamp_min(0.01)
        X = (X - center) / scale

    def run(added):
        name = ("补" if added else "原") + ("-R" if fold < 0 else "-K" + str(fold)) + f"-{seed}-{kind}"
        path = WORK / SUB / (name + ("齐" if sem else "") + ".pt")
        src = sha(DATA / "进阶训练集.jsonl")
        if path.exists():
            ck = torch.load(path, weights_only=True, map_location="cpu")
            assert ck["config"]["来源"] == src
            return ck["config"]
        path.parent.mkdir(exist_ok=True, parents=True)
        torch.manual_seed(seed)
        rng = random.Random(seed)
        if sem:
            net = 语义.make_head(X.shape[1], 256)
            with torch.no_grad():
                net[-1].bias.copy_(((cnt + 0.1) * w / (n - cnt + 0.1)).log())
        elif kind == "卷积":
            net = 卷积.ConvGRU(len(voc) + 2, len(LAB))
        else:
            net = 训练.build(voc, kind)
        start = params(net)
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.002 if sem else 0.003, weight_decay=0.02 if sem else 0.01
        )
        order = hashlib.sha256()
        counts = np.zeros(len(rows), int)
        progress = []
        step = 0
        epochs = 24 if sem else 12
        t = time.monotonic()
        for e in range(epochs):
            ix = idxs(n, added, seed, e)
            if sem:
                batches = [b.tolist() for b in torch.randperm(n).split(256)]
            else:
                perm = list(range(n))
                rng.shuffle(perm)
                perm.sort(key=lambda i: len(qs[i]) // 6)
                batches = [perm[i : i + 128] for i in range(0, n, 128)]
                rng.shuffle(batches)
            order.update(str(batches).encode())
            losses = []
            for batch in batches:
                b = ix[batch].tolist()
                counts[b] += 1
                opt.zero_grad(set_to_none=True)
                data = X[b] if sem else [qs[i] for i in b]
                if kind == "seq":
                    loss = net.loss(data, [labels[i] for i in b])
                else:
                    loss = F.binary_cross_entropy_with_logits(net(data), Y[b], pos_weight=w)
                loss.backward()
                if not sem:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
                opt.step()
                step += 1
                losses.append(loss.item())
            progress.append(round(float(np.mean(losses)), 7))
        assert counts.sum() == n * epochs and counts[:n].min() > 0 and counts[n:].sum() == added * epochs
        same = None
        if not added and fold < 0:
            if sem:
                from safetensors.torch import load_file

                ref = load_file(ROOT / f"候选/语义/R-{seed}.safetensors")
                same = all(torch.equal(p, ref[k]) for k, p in net.state_dict().items())
            else:
                match = "卷积/R-" + str(seed) if kind == "卷积" else f"拟合/R-{seed}-{kind}"
                ref = torch.load(ROOT / f"候选/{match}.pt", weights_only=True, map_location="cpu")
                same = params(net) == hashstate(ref["state"])
        conf = dict(
            name=name,
            来源=src,
            n=n + added,
            seen=int(counts.sum()),
            new=int(counts[n:].sum()),
            multi=int(counts[Y.sum(1).numpy() > 1].sum()),
            seed=seed,
            起点=start,
            抽样位序=order.hexdigest(),
            最终=params(net),
            对旧权重逐字节一致=same,
            epoch=epochs,
            step=step,
            loss=progress,
            sec=round(time.monotonic() - t, 1),
        )
        ck = dict(config=conf, state=net.state_dict(), kind=kind, paths=LAB, vocab=voc)
        if sem:
            ck.update(center=center, scale=scale)
        torch.save(ck, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print(name, conf["sec"], same, flush=True)
        return conf

    x = run(0)
    z = run(len(exrows))
    assert all(x[k] == z[k] for k in ["起点", "抽样位序", "seed", "seen", "step", "epoch"])
    return [x, z]


def hashstate(st):
    h = hashlib.sha256()
    for p in st.values():
        h.update(p.numpy().tobytes())
    return h.hexdigest()


def train(fold=-1, jobs=3):
    with ProcessPoolExecutor(jobs) as pool:
        records = [
            q
            for pair0 in pool.map(
                pair, [(k, s, fold) for s in SEEDS for k in ("seq", "B", "卷积", "语义")]
            )
            for q in pair0
        ]
    dump(OUT / ("三路训练-" + str(fold) + ".json"), records)


def reader(prefix, seed, kind):
    ck = torch.load(
        lookup(SUB / (f"{prefix}-{seed}-{kind}" + ("齐" if kind == "语义" else "") + ".pt")),
        weights_only=True,
        map_location="cpu",
    )
    assert ck["paths"] == LAB
    v = ck["vocab"]
    if kind == "语义":
        net = 语义.make_head(len(ck["center"]), 256)
    elif kind == "卷积":
        net = 卷积.ConvGRU(len(v) + 2, len(LAB))
    else:
        net = 训练.build(v, kind)
    net.load_state_dict(ck["state"])
    net.eval()
    if kind == "语义":
        return net, ck["center"], ck["scale"]
    return net, v


@torch.inference_mode()
def core(prefix, s, texts, x):
    a = 训练.forward(*reader(prefix, s, "seq"), "seq", texts)
    b = 训练.forward(*reader(prefix, s, "B"), "B", texts)["B"]
    seq, p, f = 融合.sequence(a["seq_logits"], a["seq_offsets"])
    xx, valid = 融合.features(texts, seq, p, f, b)
    conv = 卷积.logits(*reader(prefix, s, "卷积"), texts).sigmoid().numpy()
    net, c, d = reader(prefix, s, "语义")
    sem = net((x - c) / d).sigmoid().numpy()
    return xx, valid, conv, sem


def combine(xx, valid, conv, sem, weights):
    p = 融合.predict(xx, valid, *weights)[0]
    return np.stack([p, conv, sem, 0.5 * p + 0.25 * (conv + sem)])


def evaluate():
    torch.set_num_threads(1)
    d = dev()
    x = freeze()[-len(d) :]
    g = y(d)
    rec = {}
    for var in ["原", "补"]:
        P = []
        for s in SEEDS:
            v = np.load(ROOT / f"候选/拟合/融合-{s}.npz")
            p = combine(*core(var + "-R", s, txt(d), x), (v["coef"], v["bias"]))
            P.append(p)
        P = np.stack(P)
        np.save(WORK / f"{var}三路.npy", P)
        rec[var] = {
            name: {
                k: metrics(g, decode(pr[i], t))
                for i, (k, t) in enumerate(zip(["轻量", "卷积", "语义", "三路"], [0.35, 0.4, 0.4, 0.35]))
            }
            for name, pr in zip(["42", "43", "44", "合并"], [*P, P.mean(0)])
        }
        print(var, [z["三路"]["ok"] for z in rec[var].values()], rec[var]["合并"]["三路"], flush=True)
    dump(OUT / "三路开发.json", rec)


if __name__ == "__main__":
    torch.set_num_threads(1)
    opt = sys.argv[1] if len(sys.argv) > 1 else "train"
    if opt == "freeze":
        freeze()
    if opt == "align":
        freeze()
        for seed in SEEDS:
            pair(("语义", seed, -1))
    if opt == "train":
        train(int(sys.argv[2]) if len(sys.argv) > 2 else -1)
    if opt == "eval":
        evaluate()
