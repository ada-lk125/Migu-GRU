"""人为藏起少见的标签组合，检查模型能否把单项能力拼起来。全部来自训练区，结果不得并入200题。"""

from collections import Counter
import numpy as np, torch, time, sys
from torch.nn import functional as F
from .共用 import (
    LAB,
    WORK,
    OUT,
    dev,
    integer,
    ids,
    rawkey,
    dump,
    js,
    base,
    txt,
    y,
    decode,
    metrics,
    SEEDS,
)
from .向量学习 import splits, make, multiloss, probe
from .表征 import allx


def hold():
    rows, tr, va = splits(-1, "审")
    c = Counter(ids(rows[j]) for j in tr)
    # 优先选两个分项都单独见过的稀少组合。三项训练例中涉及同一对的也移出。
    unseen = {t for t, v in c.items() if len(t) == 2 and v <= 16 and min(c[(k,)] for k in t) >= 6}
    left = [i for i in tr if ids(rows[i]) in unseen]
    single = sorted(
        (i for i in tr if len(ids(rows[i])) == 1), key=lambda j: integer("pairs-2026-a" + rows[j]["id"])
    )[:300]
    block = {rawkey(rows[i]["input"]) for i in left + single}
    exclude = {z for z in c if any(set(t) <= set(z) for t in unseen)}
    a = [i for i in tr if rawkey(rows[i]["input"]) not in block and ids(rows[i]) not in exclude]
    # 先固定检查清单。没有看模型的输出。
    b = single + left
    assert not set(b) & set(a)
    x = Counter(ids(rows[i]) for i in a)
    assert all(x[(k,)] > 0 for t in unseen for k in t)
    info = dict(
        母本=len(tr),
        训练=len(a),
        稀少组合数=len(unseen),
        多项数=len(left),
        普通单项=len(single),
        移出但不计分=len(tr) - len(a) - len(b),
        组合=[dict(目录编号=z, 样本=c[z]) for z in sorted(unseen)],
        检查编号=[rows[j]["id"] for j in b],
    )
    return rows, np.array(a), np.array(b), info


def fit(xs, truth, tr, va, s, mode):
    torch.manual_seed(s)
    rng = np.random.default_rng(14119 + s)
    center = xs[tr].mean(0)
    scale = xs[tr].std(0).clamp_min(0.001)
    x = (xs[tr] - center) / scale
    v = (xs[va] - center) / scale
    g = torch.from_numpy(truth[tr]).float()
    tot = g.sum(1)
    one = (tot == 1).nonzero().flatten().numpy()
    a = g.sum(0)
    weight = ((len(g) - a) / a.clamp_min(1)).sqrt().clamp(1, 8)
    which = g.argmax(1).numpy()
    freq = np.bincount(which[one], minlength=80)
    select = [np.array([i for i in one if which[i] == k]) for k in range(80)]
    kset = np.where(freq >= 2)[0]
    prob = np.sqrt(freq[kset])
    prob /= prob.sum()
    net = make(x.shape[1], "lse", 0)
    mult = (tot > 1).float()
    with torch.no_grad():
        net[-1].bias[:80].copy_(((a + 0.1) * weight / (len(g) - a + 0.1)).log())
        net[-1].bias[80].copy_(torch.logit(mult.mean()))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18, eta_min=0.0005)

    def aux(one, other):
        n = len(one)
        # 两种原话只在特征空间相遇。没有添加拼造的字符串，也不改变训练集条数。
        coeff = x.new_tensor(rng.uniform(0.38, 0.62, (n, 1)))
        u = coeff * x[one] + (1 - coeff) * x[other]
        u = u / (coeff.square() + (1 - coeff).square()).sqrt()
        labels = torch.maximum(g[one], g[other])
        return u, labels

    def loss(z, t):
        c = F.binary_cross_entropy_with_logits(
            z[:, 80], (t.sum(1) > 1).float(), pos_weight=torch.tensor(2.0)
        )
        return multiloss(z[:, :80], t) + 0.3 * c

    for ep in range(18):
        net.train()
        batches = torch.randperm(len(tr)).split(256)
        for i, b in enumerate(batches):
            xb = x[b]
            gb = g[b]
            n = len(b)
            if mode.startswith("叠"):
                count = max(2, n // 3)
                c = rng.choice(kset, size=(count, 2), p=prob)
                j, k = ([int(rng.choice(select[z])) for z in l] for l in c.T)
                aug, tag = aux(j, k)
                h = net(torch.cat([xb, aug], 0))
                l = loss(h[:n], gb) + float(mode[1:]) * loss(h[n:], tag)
            else:
                h = net(xb)
                l = loss(h, gb)
                if mode == "强" and (gb.sum(1) > 1).any():
                    ix = gb.sum(1) > 1
                    l += 0.25 * loss(h[ix], gb[ix])
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
        lr.step()
    net.eval()
    with torch.inference_mode():
        z = net(v)
    return z[:, :80].sigmoid().numpy(), dict(
        center=center,
        scale=scale,
        comb=g[:0],
        state=net.state_dict(),
        kind="lse",
        seed=s,
        epochs=18,
        mode="0",
        ver="审",
        labels=LAB,
        training=mode,
    )


def test(modes, run="诊断", key="小鹰+"):
    torch.set_num_threads(1)
    rows, tr, va, meta = hold()
    name = key + run
    if run == "开发":
        rows, tr, va = splits(-1, "审")
    else:
        dump(OUT / "训练内藏组合.json", meta)
    gold = y(rows)
    g = gold[va]
    if key.startswith("语境"):
        from .语境 import stored

        xs = stored(int(key[-1]))[:, 1].contiguous()
    else:
        xs = allx(key)[:, 0].contiguous()
    path = WORK / "迁移"
    path.mkdir(exist_ok=True)
    res = {}
    for mode in modes:
        t = time.monotonic()
        ps = []
        for s in SEEDS:
            p, w = fit(xs, gold, tr, va, s, mode)
            if run == "开发":
                if key.startswith("语境"):
                    w["mode"] = "1"
                torch.save(w, path / f"{key}_{mode}_{s}.pt")
            ps.append(p)
        p = np.mean(ps, 0)
        res[mode] = dict(
            种子=[metrics(g, decode(z)) for z in ps],
            合并={str(t): metrics(g, decode(p, t)) for t in (0.2, 0.3, 0.4, 0.5)},
        )
        np.savez_compressed(path / f"{name}_{mode}.npz", pos=va, p=ps)
        print(
            name,
            mode,
            [(z["singleok"], z["multiok"], z["extra"]) for z in res[mode]["合并"].values()],
            round(time.monotonic() - t, 1),
            flush=True,
        )
        dump(OUT / f"组合学习_{name}.json", res)


@torch.inference_mode()
def infer(X, name):
    from .共用 import lookup

    out = []
    for s in SEEDS:
        w = torch.load(lookup(f"迁移/小鹰+_{name}_{s}.pt"), weights_only=True, map_location="cpu")
        assert w["training"] == name and w["seed"] == s and w["labels"] == LAB
        x = X[:, 0]
        net = make(x.shape[1], "lse", 0)
        net.load_state_dict(w["state"])
        net.eval()
        out.append(net((x - w["center"]) / w["scale"])[:, :80].sigmoid().numpy())
    return np.mean(out, 0)


if __name__ == "__main__":
    test(sys.argv[3:] or ("原", "强", "叠0.10", "叠0.25"), sys.argv[1], sys.argv[2])
