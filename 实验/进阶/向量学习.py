"""固定公开编码器，观察不同位置和损失对少见路径、整组答案、组合数的影响。"""

import sys, time
from pathlib import Path
from collections import Counter
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from .共用 import (
    OUT,
    WORK,
    DATA,
    LAB,
    SEEDS,
    js,
    dump,
    jl,
    read,
    base,
    dev,
    extra,
    y,
    ids,
    decode,
    metrics,
    lookup,
    sha,
)
from .表征 import allx

SUB = Path("向量")


def probe(g, p, cut=0.4):
    ans = decode(p, cut)
    m = metrics(g, ans)
    frequent = g[:, [2, 3, 10, 30]].any(1) & (g.sum(1) == 1)
    rare = (g.sum(1) == 1) & ~frequent
    m.update(少见数=int(rare.sum()), 少见对=int((ans[rare] == g[rare]).all(1).sum()))
    return m


def splits(fold=-1, ver="补"):
    a = base()
    b = dev()
    pool = a + b + extra()
    train = list(range(len(a))) + list(range(len(a) + len(b), len(pool)))
    test = list(range(len(a), len(a) + len(b)))
    if fold >= 0:
        test = [i for i in train if pool[i]["fold"] == fold]
        train = [i for i in train if pool[i]["fold"] != fold]
    if ver == "原":
        train = [i for i in train if i < len(a)]
    elif ver in ("清", "校", "审"):
        path = {
            "清": DATA / "复核训练集.jsonl",
            "校": DATA / "小修训练集.jsonl",
            "审": lookup("稽核训练集.jsonl"),
        }[ver]
        clean = {r["id"]: r for r in read(path)}
        train = [i for i in train if pool[i]["id"] in clean]
        for i in train:
            pool[i] = clean[pool[i]["id"]]
    elif ver != "补":
        raise ValueError(ver)
    assert not set(train) & set(test)
    return pool, np.array(train), np.array(test)


def multiloss(z, g):
    zero = z[:, 0:1] * 0

    def lse(x):
        return torch.logsumexp(torch.cat([x, zero], 1), dim=1)

    return (lse(z - 1000 * g) + lse(-z - 1000 * (1 - g))).mean()


def make(width, kind, num):
    return nn.Sequential(
        nn.Dropout(0.16), nn.Linear(width, 256), nn.GELU(), nn.Dropout(0.25), nn.Linear(256, 81 + num)
    )


def scores(h, comb):
    prob = h[:, :80].sigmoid()
    count = h[:, 80].sigmoid()
    if h.shape[1] > 81:
        a = h[:, 81:].softmax(1) @ comb
        prob = prob * 0.65 + a * 0.35
    return prob, count


def fit(x, truth, fit_i, test_i, s, kind, epochs=18):
    torch.manual_seed(s)
    train = x[fit_i]
    center = train.mean(0)
    scale = train.std(0).clamp_min(0.001)
    X = (train - center) / scale
    val = (x[test_i] - center) / scale
    g = torch.from_numpy(truth[fit_i]).float()
    counts = g.sum(0)
    w = ((len(g) - counts) / counts.clamp_min(1)).sqrt().clamp(1, 8)
    mult = (g.sum(1) > 1).float()
    comb, inv = torch.unique(g, dim=0, return_inverse=True)
    if kind != "joint":
        comb = comb[:0]
    net = make(X.shape[1], kind, len(comb))
    with torch.no_grad():
        net[-1].bias[:80].copy_(((counts + 0.1) * w / (len(g) - counts + 0.1)).log())
        net[-1].bias[80].copy_(torch.logit(mult.mean()))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    ramp = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0005)
    for epoch in range(epochs):
        net.train()
        for b in torch.randperm(len(g)).split(256):
            h = net(X[b])
            z = h[:, :80]
            if kind == "bce":
                loss = F.binary_cross_entropy_with_logits(z, g[b], pos_weight=w) * 25
            else:
                loss = multiloss(z, g[b])
            loss += 0.3 * F.binary_cross_entropy_with_logits(
                h[:, 80], mult[b], pos_weight=torch.tensor(2.0)
            )
            if kind == "joint":
                loss += 0.45 * F.cross_entropy(h[:, 81:], inv[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
        ramp.step()
    with torch.inference_mode():
        net.eval()
        p, c = scores(net(val), comb)
        return (
            p.numpy(),
            c.numpy(),
            dict(
                center=center,
                scale=scale,
                comb=comb,
                state=net.state_dict(),
                kind=kind,
                seed=s,
                epochs=epochs,
                labels=LAB,
            ),
        )


def run(key, mode, kind, fold=-1, seeds=SEEDS, ver="补", X=None):
    name = f"{key}-{mode}-{kind}-{ver}" + ("" if fold < 0 else f"-{fold}")
    dest = WORK / SUB
    dest.mkdir(exist_ok=True)
    pool, train, test = splits(fold, ver)
    truth = y(pool)
    if X is None:
        X = allx(key)
    x = X[:, [int(a) for a in mode]].reshape(len(pool), -1)
    P = []
    C = []
    rec = {}
    t = time.monotonic()
    for s in seeds:
        p, c, w = fit(x, truth, train, test, s, kind)
        rec[str(s)] = probe(truth[test], p)
        P.append(p)
        C.append(c)
        if fold < 0:
            w.update(key=key, mode=mode, ver=ver)
            torch.save(w, dest / f"{name}-{s}.pt")
    scores_ = np.mean(P, 0)
    rec["均分"] = probe(truth[test], scores_)
    info = dict(n=len(train), hold=len(test), model=name, scores=rec, sec=round(time.monotonic() - t, 1))
    dump(dest / f"{name}.json", info)
    np.savez_compressed(
        dest / f"{name}.npz",
        ids=np.array([pool[i]["id"] for i in test]),
        pos=test,
        seed=seeds,
        p=np.stack(P),
        count=np.stack(C),
    )
    g = rec["均分"]
    print(
        name,
        [q["ok"] for q in rec.values()],
        g["multiok"],
        g["miss"],
        g["extra"],
        info["sec"],
        flush=True,
    )
    return info


@torch.inference_mode()
def reload(name, X, seeds=SEEDS):
    P = []
    C = []
    for seed in seeds:
        w = torch.load(lookup(SUB / f"{name}-{seed}.pt"), weights_only=True, map_location="cpu")
        assert w["labels"] == LAB and w["seed"] == seed
        x = X[:, [int(a) for a in w["mode"]]].flatten(1)
        net = make(x.shape[1], w["kind"], len(w["comb"]))
        net.load_state_dict(w["state"])
        net.eval()
        p, c = scores(net((x - w["center"]) / w["scale"]), w["comb"])
        P.append(p.numpy())
        C.append(c.numpy())
    return np.mean(P, 0), np.mean(C, 0)


def search(key):
    X = allx(key)
    for mode, kind in [("0", "lse"), ("2", "lse"), ("1", "lse"), ("02", "joint"), ("0", "bce")]:
        info = run(key, mode, kind, 0, (42,), "补", X)
        run(key, mode, kind, -1, (42,), "补", X)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for x in sys.argv[1:]:
        if ":" not in x:
            search(x)
        else:
            key, mode, kind, *ver = x.split(":")
            run(key, mode, kind, -1, SEEDS, ver[0] if ver else "补")
