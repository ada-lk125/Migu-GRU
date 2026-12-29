"""双读 GRU。只用训练集拟合词表、归一化参数和标签搭配。"""
import argparse
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from 模型.公共 import DATA, LABELS, SEEDS, clean, encode, read
from 模型.双读 import Reader, decode, recheck, run_model
from 模型.语义 import vectors


def targets(rows):
    y = torch.zeros(len(rows), len(LABELS))
    for i, row in enumerate(rows):
        paths = row["target"].splitlines()
        if not paths or len(paths) != len(set(paths)):
            raise ValueError(f"标签缺失或重复 {row['id']}")
        y[i, [LABELS.index(p) for p in paths]] = 1
    return y


def multiloss(z, g):
    zero = z[:, 0:1] * 0

    def lse(x):
        return torch.logsumexp(torch.cat([x, zero], 1), dim=1)

    return (lse(z - 1000 * g) + lse(-z - 1000 * (1 - g))).mean()


def validpairs(freq):
    # 主项下同时有至少 10 个正例和 10 个反例才学习搭配。
    return [(i, j) for i, j in (freq >= 10).nonzero().tolist()
            if i != j and freq[i, i] - freq[i, j] >= 10]


def loss(net, chars, emb, labels, pairs, w, tw):
    z, c, b = net(chars, emb)
    v = multiloss(z, labels)
    binary = F.binary_cross_entropy_with_logits(z, labels, pos_weight=w) * 20.0
    n = F.binary_cross_entropy_with_logits(c, (labels.sum(1) > 1).float(), pos_weight=torch.tensor(2.0))
    if len(pairs):
        reference = labels[:, pairs[:, 0]]
        answer = labels[:, pairs[:, 1]]
        raw = F.binary_cross_entropy_with_logits(b, answer, pos_weight=tw, reduction="none")
        term = (reference * raw).sum() / reference.sum().clamp_min(1.0)
    else:
        term = 0.0
    return 0.75 * v + 0.25 * binary + 0.25 * n + 0.55 * term


def fit(train, dev, xs, seed, output, epochs):
    rows = train + dev
    tr = np.arange(len(train))
    va = np.arange(len(train), len(rows))
    tr_x = xs[tr]
    center = tr_x.mean(0)
    scale = tr_x.std(0).clamp_min(0.002)
    x = (xs - center) / scale
    g = targets(rows)
    Y = g[tr]
    voc = {c: i + 2 for i, c in enumerate(sorted(set("".join(clean(rows[k]["input"]) for k in tr))))}
    freq = Y.T @ Y
    pairs = validpairs(freq)
    pr = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)
    w = ((len(tr) - Y.sum(0)) / Y.sum(0).clamp_min(1)).sqrt().clamp(1, 8)
    tc = freq[pr[:, 0], pr[:, 1]]
    tw = ((freq[pr[:, 0], pr[:, 0]] - tc) / tc).sqrt().clamp(0.4, 5.0)
    torch.manual_seed(seed)
    q = [encode(r["input"], voc) for r in rows]
    rng = np.random.default_rng(seed)
    net = Reader(len(voc) + 2, x.shape[1], pairs)
    bias = ((w * Y.sum(0) + 0.5) / (len(tr) - Y.sum(0) + 0.5)).log().clamp(-8, 4)
    with torch.no_grad():
        net.out.bias.copy_(bias)
        net.total.bias.fill_(float(torch.logit((Y.sum(1) > 1).float().mean())))
        net.pair.bias.copy_(((tw * tc) / (freq[pr[:, 0], pr[:, 0]] - tc)).log())
    opt = torch.optim.AdamW(net.parameters(), lr=0.0027, weight_decay=0.012)
    ramp = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00025)
    lens = np.array(list(map(len, q)))
    history = []
    step = 0
    digest = hashlib.sha256()
    for epoch in range(epochs):
        order = rng.permutation(tr)
        net.train()
        # 保持历史训练的六分组、组内按长度分 13 批及随机顺序。
        batches = []
        for sub in np.array_split(order, 6):
            batches.extend(
                np.array_split(sub[np.argsort(lens[sub], kind="stable")], 13)
            )
        batches = [ix for ix in batches if len(ix)]
        rng.shuffle(batches)
        values = []
        for ix in batches:
            digest.update(ix.tobytes())
            opt.zero_grad(set_to_none=True)
            v = loss(net, [q[i] for i in ix], x[ix], g[ix], pr, w, tw)
            v.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            values.append(v.item())
            step += 1
        ramp.step()
        history.append(round(float(np.mean(values)), 5))
        print(f"种子 {seed}  第 {epoch+1}/{epochs} 轮  损失 {history[-1]}", flush=True)
    p, _, m = run_model(net, [q[i] for i in va], x[va])
    z = recheck(p, m, pairs)
    gold = g[va].numpy().astype(bool)
    ok = int((decode(z) == gold).all(1).sum())
    rec = dict(方法="协同", 编码器="联合", 搭配=pairs, 种子=seed, 样本数=len(train),
               更新=step, 损失=history, 批次哈希=digest.hexdigest(), 开发全对=ok)
    torch.save(dict(config=rec, vocab=voc, paths=LABELS, center=center, scale=scale,
                    state=net.state_dict()), output / f"{seed}.pt")
    print(f"更新 {step} 步，开发集 {ok}/{len(dev)}")
    return z


def run(output, smoke=False):
    train, dev = [read(DATA / name) for name in ("训练集.jsonl", "开发集.jsonl")]
    if {clean(r["input"]) for r in train} & {clean(r["input"]) for r in dev}:
        raise ValueError("训练和开发题重叠")
    if smoke:
        # 保证能练到搭配分支，随机取很小一批可能完全没有多项题。
        multi = [r for r in train if r["target"].splitlines() == [LABELS[2], LABELS[3]]]
        single = [r for r in train if r["target"] == LABELS[3]]
        other = [r for r in train if LABELS[3] not in r["target"]]
        train, dev = multi[:24] + single[:24] + other[:48], dev[:8]
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    x = vectors([r["input"] for r in train + dev])
    results = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        results.append(fit(train, dev, x, seed, output, 1 if smoke else 14))
    correct = (decode(np.mean(results, axis=0)) == targets(dev).numpy()).all(1)
    print(f"训练样本 {len(train)}，开发全对 {correct.sum()}/{len(dev)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    dest = ap.add_mutually_exclusive_group(required=True)
    dest.add_argument("--试跑", action="store_true", help="小批训练，临时权重自动清理")
    dest.add_argument("--输出", type=Path, help="完整训练，只写新目录")
    args = ap.parse_args()
    if args.试跑:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp) / "试跑", True)
    else:
        run(args.输出)
